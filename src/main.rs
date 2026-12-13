mod hugging_face;
mod model;

use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Tensor};
use candle_nn::{AdamW, Optimizer, VarBuilder, VarMap};
use clap::{Parser, Subcommand};
use model::{Config, Lora, Model, loss};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Create a randomly initialized native checkpoint.
    Init {
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 128)]
        context: usize,
        #[arg(long, default_value_t = 128)]
        width: usize,
        #[arg(long, default_value_t = 4)]
        heads: usize,
        #[arg(long, default_value_t = 2)]
        layers: usize,
    },
    /// Continue pretraining an existing checkpoint on a byte corpus.
    Train(Train),
    /// Continue pretraining a Hugging Face SafeTensors checkpoint.
    HfTrain(hugging_face::TrainArgs),
    /// Measure next-token loss for a Hugging Face model or PEFT adapter.
    HfEval(hugging_face::EvalArgs),
    /// Merge a PEFT LoRA adapter into full Hugging Face SafeTensors weights.
    HfMerge(hugging_face::MergeArgs),
    /// Convert a local Hugging Face checkpoint to GGUF with llama.cpp.
    ExportGguf(hugging_face::ExportArgs),
    /// Measure next-byte loss on a separate corpus.
    Eval {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        corpus: PathBuf,
    },
}

#[derive(clap::Args)]
struct Train {
    #[arg(long)]
    checkpoint: PathBuf,
    #[arg(long)]
    corpus: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 100)]
    steps: usize,
    #[arg(long, default_value_t = 4)]
    batch_size: usize,
    #[arg(long)]
    sequence_length: Option<usize>,
    #[arg(long, default_value_t = 0.0003)]
    learning_rate: f64,
    /// Enable LoRA on the attention projections with this rank.
    #[arg(long)]
    lora_rank: Option<usize>,
    /// LoRA scaling numerator. Defaults to the rank.
    #[arg(long, requires = "lora_rank")]
    lora_alpha: Option<f64>,
    /// Seed for sampling corpus windows.
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

const CHECKPOINT_VERSION: u32 = 1;
const WEIGHTS: &str = "model.safetensors";
const MANIFEST: &str = "model.json";
const DEVICE: Device = Device::Cpu;

#[derive(Serialize, Deserialize)]
struct Manifest {
    version: u32,
    config: Config,
}

fn read_config(directory: &Path) -> Result<Config> {
    let path = directory.join(MANIFEST);
    let manifest: Manifest = serde_json::from_slice(
        &fs::read(&path).with_context(|| format!("reading {}", path.display()))?,
    )
    .with_context(|| format!("decoding {}", path.display()))?;
    ensure!(
        manifest.version == CHECKPOINT_VERSION,
        "unsupported checkpoint version {}",
        manifest.version
    );
    manifest.config.validate()?;
    Ok(manifest.config)
}

fn save_checkpoint(
    directory: &Path,
    config: Config,
    weights: &HashMap<String, Tensor>,
) -> Result<()> {
    ensure!(
        !directory.exists(),
        "output already exists: {}",
        directory.display()
    );
    let parent = directory
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let staging = tempfile::tempdir_in(parent)?;
    let manifest = Manifest {
        version: CHECKPOINT_VERSION,
        config,
    };
    fs::write(
        staging.path().join(MANIFEST),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    candle_core::safetensors::save(weights, staging.path().join(WEIGHTS))?;
    fs::rename(staging.path(), directory)
        .with_context(|| format!("publishing checkpoint at {}", directory.display()))?;
    Ok(())
}

fn builder(variables: &VarMap) -> VarBuilder<'_> {
    VarBuilder::from_varmap(variables, DType::F32, &DEVICE)
}

fn tensors(variables: &VarMap) -> HashMap<String, Tensor> {
    variables
        .data()
        .lock()
        .unwrap()
        .iter()
        .map(|(name, var)| (name.clone(), var.as_tensor().detach()))
        .collect()
}

fn load_weights(checkpoint: &Path) -> Result<HashMap<String, Tensor>> {
    let path = checkpoint.join(WEIGHTS);
    candle_core::safetensors::load(&path, &DEVICE)
        .with_context(|| format!("loading {}", path.display()))
}

fn initialize(config: Config, output: &Path) -> Result<()> {
    config.validate()?;
    ensure!(
        config.width > 1,
        "layer normalization requires width >= 2 to retain input information"
    );
    let variables = VarMap::new();
    Model::new(&config, builder(&variables), None)?;
    save_checkpoint(output, config, &tensors(&variables))
}

fn read_corpus(path: &Path) -> Result<Vec<u8>> {
    let bytes = fs::read(path).with_context(|| format!("reading corpus {}", path.display()))?;
    ensure!(bytes.len() >= 2, "corpus must contain at least two bytes");
    Ok(bytes)
}

fn batch<'a>(
    windows: impl IntoIterator<Item = &'a [u8]>,
    count: usize,
    length: usize,
) -> Result<(Tensor, Tensor)> {
    let capacity = count.checked_mul(length).context("batch is too large")?;
    let mut inputs = Vec::new();
    let mut targets = Vec::new();
    inputs.try_reserve_exact(capacity)?;
    targets.try_reserve_exact(capacity)?;
    for window in windows {
        inputs.extend(window[..length].iter().copied().map(u32::from));
        targets.extend(window[1..].iter().copied().map(u32::from));
    }
    Ok((
        Tensor::from_vec(inputs, (count, length), &DEVICE)?,
        Tensor::from_vec(targets, (count, length), &DEVICE)?,
    ))
}

fn train(args: Train) -> Result<()> {
    let config = read_config(&args.checkpoint)?;
    let bytes = read_corpus(&args.corpus)?;
    let length = args
        .sequence_length
        .unwrap_or_else(|| config.context.min(bytes.len() - 1));
    ensure!(
        length > 0 && length <= config.context && length < bytes.len(),
        "sequence length must fit the model context and leave one byte for the final target"
    );
    ensure!(
        args.steps > 0 && args.batch_size > 0,
        "steps and batch size must be positive"
    );
    ensure!(
        args.learning_rate.is_finite() && args.learning_rate > 0.,
        "learning rate must be finite and positive"
    );
    ensure!(
        !args.output.exists(),
        "output already exists: {}",
        args.output.display()
    );

    let mut variables = VarMap::new();
    let adapters = VarMap::new();
    let (model, mut weights) = if let Some(rank) = args.lora_rank {
        let alpha = args.lora_alpha.unwrap_or(rank as f64);
        ensure!(
            rank > 0 && rank <= config.width,
            "LoRA rank must be between 1 and model width"
        );
        ensure!(
            alpha.is_finite() && alpha > 0.,
            "LoRA alpha must be finite and positive"
        );
        let weights = load_weights(&args.checkpoint)?;
        let model = Model::new(
            &config,
            VarBuilder::from_tensors(weights.clone(), DType::F32, &DEVICE),
            Some((builder(&adapters), Lora { rank, alpha })),
        )?;
        (model, weights)
    } else {
        let model = Model::new(&config, builder(&variables), None)?;
        variables
            .load(args.checkpoint.join(WEIGHTS))
            .context("loading base model weights")?;
        (model, HashMap::new())
    };
    let trainable = if args.lora_rank.is_some() {
        adapters.all_vars()
    } else {
        variables.all_vars()
    };
    let parameters: usize = trainable.iter().map(|var| var.elem_count()).sum();
    println!("trainable_parameters={parameters}");
    let mut optimizer = AdamW::new_lr(trainable, args.learning_rate)?;
    let mut rng = StdRng::seed_from_u64(args.seed);
    for step in 1..=args.steps {
        let windows = (0..args.batch_size).map(|_| {
            let start = rng.random_range(0..bytes.len() - length);
            &bytes[start..=start + length]
        });
        let (inputs, targets) = batch(windows, args.batch_size, length)?;
        let objective = loss(&model, &inputs, &targets)?;
        let value = objective.to_scalar::<f32>()?;
        ensure!(value.is_finite(), "non-finite training loss at step {step}");
        optimizer.backward_step(&objective)?;
        if step == 1 || step % 10 == 0 || step == args.steps {
            println!("step={step} loss={value:.6}");
        }
    }
    if args.lora_rank.is_some() {
        model.merge_adapters(&mut weights)?;
    } else {
        weights = tensors(&variables);
    }
    for (name, tensor) in &weights {
        let values = tensor.flatten_all()?.to_vec1::<f32>()?;
        ensure!(
            values.into_iter().all(f32::is_finite),
            "non-finite weights in {name}"
        );
    }
    save_checkpoint(&args.output, config, &weights)
}

fn evaluate(checkpoint: &Path, corpus: &Path) -> Result<f64> {
    let config = read_config(checkpoint)?;
    let vb = VarBuilder::from_tensors(load_weights(checkpoint)?, DType::F32, &DEVICE);
    let model = Model::new(&config, vb, None)?;
    let bytes = read_corpus(corpus)?;
    let count = bytes.len() - 1;
    let mut total = 0.;
    for start in (0..count).step_by(config.context) {
        let length = config.context.min(count - start);
        let (inputs, targets) = batch([&bytes[start..=start + length]], 1, length)?;
        total += f64::from(loss(&model, &inputs, &targets)?.to_scalar::<f32>()?) * length as f64;
    }
    let mean = total / count as f64;
    ensure!(mean.is_finite(), "non-finite evaluation loss");
    Ok(mean)
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Init {
            output,
            context,
            width,
            heads,
            layers,
        } => initialize(
            Config {
                context,
                width,
                heads,
                layers,
            },
            &output,
        ),
        Command::Train(args) => train(args),
        Command::HfTrain(args) => hugging_face::train(args),
        Command::HfEval(args) => hugging_face::evaluate(args),
        Command::HfMerge(args) => hugging_face::merge(args),
        Command::ExportGguf(args) => hugging_face::export(args),
        Command::Eval { checkpoint, corpus } => {
            let mean = evaluate(&checkpoint, &corpus)?;
            println!("loss={mean:.6} perplexity={:.6}", mean.exp());
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_config() -> Config {
        Config {
            context: 8,
            width: 16,
            heads: 2,
            layers: 1,
        }
    }

    fn max_difference(left: &Tensor, right: &Tensor) -> Result<f32> {
        Ok((left - right)?.abs()?.max_all()?.to_scalar::<f32>()?)
    }

    #[test]
    fn attention_cannot_see_future_bytes() -> Result<()> {
        let variables = VarMap::new();
        let model = Model::new(&tiny_config(), builder(&variables), None)?;
        let left = Tensor::new(&[[1u32, 2, 3, 4]], &DEVICE)?;
        let right = Tensor::new(&[[1u32, 2, 5, 6]], &DEVICE)?;
        let visible =
            |input: &Tensor| -> Result<Tensor> { Ok(model.forward(input)?.narrow(1, 0, 2)?) };
        assert!(max_difference(&visible(&left)?, &visible(&right)?)? < 1e-5);
        Ok(())
    }

    #[test]
    fn lora_starts_at_base_and_merges_without_changing_logits() -> Result<()> {
        let config = tiny_config();
        let base_vars = VarMap::new();
        let base = Model::new(&config, builder(&base_vars), None)?;
        let mut weights = tensors(&base_vars);
        let original = weights.clone();
        let adapters = VarMap::new();
        let adapted = Model::new(
            &config,
            VarBuilder::from_tensors(weights.clone(), DType::F32, &DEVICE),
            Some((builder(&adapters), Lora { rank: 2, alpha: 4. })),
        )?;
        let (input, target) = batch([b"abcdefgh".as_slice()], 1, 7)?;
        let before = base.forward(&input)?;
        assert!(max_difference(&before, &adapted.forward(&input)?)? < 1e-6);
        let mut optimizer = AdamW::new_lr(adapters.all_vars(), 0.01)?;
        for _ in 0..3 {
            let grads = loss(&adapted, &input, &target)?.backward()?;
            for var in adapters.all_vars() {
                assert!(grads.get(&var).is_some());
            }
            optimizer.step(&grads)?;
        }
        let trained = adapted.forward(&input)?;
        assert!(max_difference(&before, &trained)? > 1e-5);
        assert_eq!(max_difference(&before, &base.forward(&input)?)?, 0.);
        adapted.merge_adapters(&mut weights)?;
        for name in ["tokens.weight", "head.weight", "block_0.up.weight"] {
            assert_eq!(max_difference(&original[name], &weights[name])?, 0.);
        }
        let merged = Model::new(
            &config,
            VarBuilder::from_tensors(weights, DType::F32, &DEVICE),
            None,
        )?;
        assert!(max_difference(&trained, &merged.forward(&input)?)? < 1e-4);
        Ok(())
    }

    #[test]
    fn full_training_updates_and_reloads_base_weights() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let checkpoint = temp.path().join("base");
        let output = temp.path().join("trained");
        let corpus = temp.path().join("corpus.txt");
        fs::write(&corpus, b"aaaaaaaaaaaaaaaaaaaa")?;
        initialize(tiny_config(), &checkpoint)?;
        let before = evaluate(&checkpoint, &corpus)?;
        train(Train {
            checkpoint: checkpoint.clone(),
            corpus: corpus.clone(),
            output: output.clone(),
            steps: 20,
            batch_size: 2,
            sequence_length: None,
            learning_rate: 0.01,
            lora_rank: None,
            lora_alpha: None,
            seed: 7,
        })?;
        let base = load_weights(&checkpoint)?;
        let trained = load_weights(&output)?;
        assert!(max_difference(&base["head.weight"], &trained["head.weight"])? > 1e-5);
        assert!(evaluate(&output, &corpus)? < before);
        Ok(())
    }
}
