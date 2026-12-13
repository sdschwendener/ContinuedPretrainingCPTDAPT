use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{Context, Result, ensure};
use clap::{Args, ValueEnum};
use serde::Serialize;

#[derive(Clone, Copy, Default, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
enum Device {
    #[default]
    Auto,
    Cpu,
    Cuda,
    Mps,
}

#[derive(Clone, Copy, Default, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
enum Precision {
    #[default]
    Auto,
    Fp32,
    Bf16,
}

#[derive(Args, Serialize)]
pub struct ModelArgs {
    /// A Hugging Face repo ID or local model directory containing SafeTensors.
    #[arg(long)]
    model: String,
    /// Optional Hub commit, branch, or tag.
    #[arg(long)]
    revision: Option<String>,
    /// Local PEFT adapter to load on the specified base model.
    #[arg(long)]
    adapter: Option<PathBuf>,
    /// Intentionally use an adapter with a different base checkpoint or revision.
    #[arg(long, requires = "adapter")]
    allow_base_mismatch: bool,
    /// A separate text-only tokenizer, if needed.
    #[arg(long)]
    tokenizer: Option<String>,
    /// Use only local or already cached files.
    #[arg(long)]
    offline: bool,
    #[arg(long, value_enum, default_value = "auto")]
    device: Device,
    #[arg(long, value_enum, default_value = "auto")]
    precision: Precision,
    /// Load floating-point weights in 4-bit NF4 for LoRA training or evaluation.
    #[arg(long)]
    load_in_4bit: bool,
    /// Python interpreter with the Hugging Face training dependencies installed.
    #[arg(long, default_value = "python3")]
    #[serde(skip_serializing)]
    python: PathBuf,
}

#[derive(Args, Serialize)]
pub struct TrainArgs {
    #[command(flatten)]
    #[serde(flatten)]
    model: ModelArgs,
    /// UTF-8 training corpus.
    #[arg(long)]
    corpus: PathBuf,
    /// Tokenize in chunks and sample from a temporary memory-mapped file.
    #[arg(long)]
    disk_backed: bool,
    /// New output directory for the model or adapter.
    #[arg(long)]
    output: PathBuf,
    /// Local data-parallel workers. CUDA uses one GPU per worker.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    processes: u32,
    /// Number of optimizer updates.
    #[arg(long, default_value_t = 100, value_parser = clap::value_parser!(u32).range(1..))]
    steps: u32,
    /// Save intermediate training state every N optimizer steps.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    save_every: Option<u32>,
    /// Continue an interrupted run from a local training state file.
    #[arg(long)]
    resume_from: Option<PathBuf>,
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    batch_size: u32,
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    gradient_accumulation: u32,
    /// Sequence length in tokens, including the first context token.
    #[arg(long, default_value_t = 512, value_parser = clap::value_parser!(u32).range(2..))]
    sequence_length: u32,
    #[arg(long, default_value_t = 0.0001)]
    learning_rate: f64,
    /// Learning-rate schedule after warmup.
    #[arg(long, default_value = "constant", value_parser = ["constant", "linear", "cosine"])]
    lr_schedule: String,
    /// Optimizer steps to ramp up from zero.
    #[arg(long, default_value_t = 0)]
    warmup_steps: u32,
    /// Enable LoRA. Without a rank or an existing adapter, train full weights.
    #[arg(long, conflicts_with = "adapter", value_parser = clap::value_parser!(u32).range(1..))]
    lora_rank: Option<u32>,
    #[arg(long, requires = "lora_rank", value_parser = clap::value_parser!(u32).range(1..))]
    lora_alpha: Option<u32>,
    /// PEFT target modules. Pass a comma-separated list of suffixes or all-linear.
    #[arg(long, requires = "lora_rank", value_delimiter = ',')]
    lora_targets: Vec<String>,
    /// Save merged full weights instead of an adapter directory.
    #[arg(long)]
    merge_lora: bool,
    /// Recompute activations on backward to save GPU memory.
    #[arg(long)]
    gradient_checkpointing: bool,
    #[arg(long, default_value_t = 42)]
    seed: u32,
}

#[derive(Args, Serialize)]
pub struct EvalArgs {
    #[command(flatten)]
    #[serde(flatten)]
    model: ModelArgs,
    /// UTF-8 held-out evaluation corpus.
    #[arg(long)]
    corpus: PathBuf,
    /// Tokenize in chunks and evaluate from a temporary memory-mapped file.
    #[arg(long)]
    disk_backed: bool,
    #[arg(long, default_value_t = 512, value_parser = clap::value_parser!(u32).range(2..))]
    sequence_length: u32,
}

#[derive(Args, Serialize)]
pub struct MergeArgs {
    #[command(flatten)]
    #[serde(flatten)]
    model: ModelArgs,
    /// New directory for merged Hugging Face SafeTensors weights.
    #[arg(long)]
    output: PathBuf,
}

#[derive(Clone, Copy, ValueEnum)]
enum GgufType {
    F32,
    F16,
    Bf16,
    #[value(name = "q8_0", alias = "q8-0")]
    Q8_0,
}

#[derive(Args)]
pub struct ExportArgs {
    /// A local Hugging Face model with full SafeTensors weights.
    #[arg(long)]
    checkpoint: PathBuf,
    /// Path to llama.cpp's convert_hf_to_gguf.py.
    #[arg(long)]
    converter: PathBuf,
    /// New GGUF output file.
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value = "python3")]
    python: PathBuf,
    #[arg(long, value_enum, default_value = "f16")]
    outtype: GgufType,
}

fn worker(
    python: &Path,
    operation: &str,
    args: &impl Serialize,
    output: Option<&Path>,
    processes: u32,
) -> Result<()> {
    // Use a file so user-supplied paths do not become Python source or shell code.
    let mut job = tempfile::NamedTempFile::new()?;
    serde_json::to_writer(job.as_file_mut(), args)?;
    job.flush()?;
    let mut command = Command::new(python);
    let script = include_str!("../backend/hugging_face.py");
    let mut script_file;
    if processes > 1 {
        script_file = tempfile::Builder::new().suffix(".py").tempfile()?;
        script_file.write_all(script.as_bytes())?;
        script_file.flush()?;
        command
            .args([
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node",
            ])
            .arg(processes.to_string())
            .arg(script_file.path());
    } else {
        command.args(["-u", "-c", script]);
    }
    command.arg(operation).arg(job.path());
    if let Some(path) = output {
        command.arg(path);
    }
    let status = command
        .status()
        .with_context(|| format!("starting Hugging Face backend with {}", python.display()))?;
    ensure!(
        status.success(),
        "Hugging Face {operation} failed ({status})"
    );
    Ok(())
}

fn output_parent(path: &Path) -> Result<&Path> {
    ensure!(
        path.symlink_metadata()
            .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound),
        "output already exists or is inaccessible: {}",
        path.display()
    );
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    Ok(parent)
}

pub fn train(args: TrainArgs) -> Result<()> {
    ensure!(
        args.warmup_steps < args.steps,
        "warmup must be shorter than training"
    );
    ensure!(
        args.learning_rate.is_finite() && args.learning_rate > 0.,
        "learning rate must be finite and positive"
    );
    ensure!(
        !args.merge_lora || args.lora_rank.is_some() || args.model.adapter.is_some(),
        "--merge-lora requires --lora-rank or --adapter"
    );
    if args.model.load_in_4bit {
        ensure!(
            args.lora_rank.is_some() || args.model.adapter.is_some(),
            "4-bit training requires a LoRA adapter or rank"
        );
        ensure!(
            !args.merge_lora,
            "save the 4-bit training adapter and run hf-merge with its floating-point base"
        );
    }
    save_job(
        &args.model.python,
        "train",
        &args,
        &args.output,
        args.processes,
    )
}

fn save_job(
    python: &Path,
    operation: &str,
    job: &impl Serialize,
    output: &Path,
    processes: u32,
) -> Result<()> {
    let stage = tempfile::tempdir_in(output_parent(output)?)?;
    worker(python, operation, job, Some(stage.path()), processes)?;
    ensure!(
        stage.path().join("config.json").is_file()
            || stage.path().join("adapter_config.json").is_file(),
        "Hugging Face backend did not produce a checkpoint"
    );
    fs::rename(stage.path(), output)
        .with_context(|| format!("publishing checkpoint at {}", output.display()))?;
    Ok(())
}

pub fn merge(args: MergeArgs) -> Result<()> {
    ensure!(args.model.adapter.is_some(), "hf-merge requires --adapter");
    ensure!(
        !args.model.load_in_4bit,
        "hf-merge requires floating-point base weights"
    );
    save_job(&args.model.python, "merge", &args, &args.output, 1)
}

pub fn evaluate(args: EvalArgs) -> Result<()> {
    worker(&args.model.python, "eval", &args, None, 1)
}

pub fn export(args: ExportArgs) -> Result<()> {
    ensure!(
        args.checkpoint.join("config.json").is_file(),
        "GGUF export requires a local Hugging Face model directory with config.json"
    );
    ensure!(
        args.checkpoint.join("model.safetensors").is_file()
            || args
                .checkpoint
                .join("model.safetensors.index.json")
                .is_file(),
        "GGUF export requires full SafeTensors weights; merge adapter weights first"
    );
    ensure!(
        args.converter.is_file(),
        "GGUF converter script not found: {}",
        args.converter.display()
    );
    let parent = output_parent(&args.output)?;
    let stage = tempfile::tempdir_in(parent)?;
    let file = stage.path().join("model.gguf");
    let outtype = match args.outtype {
        GgufType::F32 => "f32",
        GgufType::F16 => "f16",
        GgufType::Bf16 => "bf16",
        GgufType::Q8_0 => "q8_0",
    };
    let status = Command::new(&args.python)
        .arg(&args.converter)
        .arg(&args.checkpoint)
        .arg("--outtype")
        .arg(outtype)
        .arg("--outfile")
        .arg(&file)
        .status()
        .context("starting llama.cpp GGUF converter")?;
    ensure!(status.success(), "GGUF conversion failed ({status})");
    // Use the converter's own GGUF reader to check tensor offsets and sizes before publication.
    let validate = r#"
import sys
sys.path.insert(0, sys.argv[1])
from gguf import GGUFReader
model = GGUFReader(sys.argv[2])
if not model.tensors or "general.architecture" not in model.fields:
    raise ValueError("GGUF lacks model tensors or architecture metadata")
"#;
    let status = Command::new(&args.python)
        .args(["-c", validate])
        .arg(args.converter.with_file_name("gguf-py"))
        .arg(&file)
        .status()
        .context("starting GGUF validation")?;
    ensure!(status.success(), "GGUF validation failed ({status})");
    fs::hard_link(&file, &args.output)
        .with_context(|| format!("publishing GGUF at {}", args.output.display()))?;
    Ok(())
}
