# cpt-dapt

`cpt-dapt` is a Rust CLI for continuing language model training on plain text.
Use a broad mix of text for **continued pretraining (CPT)** or a specialized
corpus such as technical manuals for **domain-adaptive pretraining (DAPT)**.

The trainer samples passages and teaches the model to predict the next token.
By default, AdamW updates all model weights. **Low-rank adaptation (LoRA)**
freezes those weights and trains a small adapter you can save separately or
merge into the base model.

## Build

Install [Rust via rustup](https://rustup.rs/), then build from the repository root.

```sh
cargo build --locked --release
export PATH="$PWD/target/release:$PATH"
```

## Adapt a Hugging Face model

The CLI runs a local Python worker using PyTorch, Transformers and PEFT.
For CUDA, replace the CPU install below with the matching
[PyTorch 2.9.1 wheel](https://pytorch.org/get-started/previous-versions/).

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python -m pip install -r backend/requirements.txt
```

- **Model** — Put `config.json`, the tokenizer and SafeTensors weights in
  `./model`, or set `base` to a Hub ID such as `Qwen/Qwen3.5-9B`. Start small on CPU.
- **Data** — Use separate UTF-8 files for training (`domain.txt`) and evaluation
  (`heldout.txt`). Keep the evaluation text out of training.
- **Output** — Choose a new directory for each run.

```sh
base=./model

# Measure the base model.
cpt-dapt hf-eval --model "$base" --corpus heldout.txt --sequence-length 128

# Train and save a LoRA adapter.
cpt-dapt hf-train --model "$base" --corpus domain.txt --output runs/domain \
  --lora-rank 8 --sequence-length 128 --steps 20 --save-every 10

# Measure the adapted model on the same text.
cpt-dapt hf-eval --model "$base" --adapter runs/domain \
  --corpus heldout.txt --sequence-length 128
```

Lower held-out loss and perplexity mean better next-token predictions on that
text. Keep the tokenizer and sequence length fixed when comparing runs.

For **full training**, omit `--lora-rank 8` and evaluate with `--model runs/domain`.
For **LoRA**, keep the original base. The CLI checks it when loading the adapter.
Use `hf-merge` to create a standalone SafeTensors checkpoint.

```sh
cpt-dapt hf-merge --model "$base" --adapter runs/domain --output runs/merged
```

## Hugging Face options

| Goal | How |
| --- | --- |
| Resume an interrupted run | If step 10 completed, repeat the training command with `--resume-from runs/domain.step-10.pt`. Keep the inputs and settings unchanged. Only load trusted snapshots. |
| Reduce RAM use | Add `--disk-backed` to training and evaluation. Each worker stores tokens in a temporary file. Chunk boundaries can affect tokenization. |
| Reduce GPU memory use | Use `--gradient-checkpointing`. For 4-bit NF4 LoRA, install `bitsandbytes==0.49.2` and add `--load-in-4bit`. Merge against the floating-point base. |
| Use multiple GPUs | Set `--device cuda --processes 2` for two GPUs. Each GPU must fit a model replica. |
| Export GGUF | Run `cpt-dapt export-gguf --help` for the llama.cpp converter options. GGUF is export-only. |

## Native Rust experiment

Train a small byte-level Transformer on CPU with Candle, using just Rust and
the two text files. Native LoRA runs save merged weights.

```sh
cpt-dapt init --output runs/initial
cpt-dapt train --checkpoint runs/initial --corpus domain.txt --steps 20 --output runs/native
cpt-dapt eval --checkpoint runs/native --corpus heldout.txt
```

## Compatibility and tests

The [offline smoke suite](tests/hf_smoke.py) exercises tiny Llama, Phi-3,
Gemma 3, Qwen3.5, DeepSeek V3, Kimi K2.5, Mistral and Mixtral checkpoints.
Training is text-only. Support depends on the installed Transformers version.
Full-size weights and CUDA runs need separate verification.

```sh
cargo test --locked
python tests/hf_smoke.py --binary target/release/cpt-dapt qwen
```

Omit `qwen` to test all eight architectures. Use `cpt-dapt hf-train --help`
for the full list of training options.
