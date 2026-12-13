# Continued pretraining and domain adaptation

A Rust CLI for next-token continued pretraining (CPT) and domain-adaptive
pretraining (DAPT). Both use the same causal language-modeling objective.
Use general or mixed text for CPT and domain text for DAPT. Training starts
from a checkpoint and supports full-parameter updates or LoRA.

The Rust CLI provides two training backends. The native Candle backend uses
a byte-level decoder-only Transformer on CPU. The Hugging Face backend uses
a local Python worker with Transformers, PyTorch, and PEFT to load model
architectures, tokenize text, and train on CPU or an accelerator. Both
backends start a fresh AdamW optimizer and read the corpus into memory.

## Build and validate

Install Rust with rustup. The repository pins the toolchain.

```sh
cargo build --locked --release
cargo test --locked
```

## Train and evaluate a native model

Place the training and held-out evaluation text in separate files. Keep
evaluation text out of both training corpora. For a local experiment, create
a native starting checkpoint and train it on general text first. If you
already have a trained native checkpoint, start directly from that checkpoint.

```sh
cargo run --locked --release -- init --output runs/initial
cargo run --locked --release -- train --checkpoint runs/initial \
  --corpus general.txt --output runs/base --steps 100

# Domain adaptation with full-parameter updates
cargo run --locked --release -- train --checkpoint runs/base \
  --corpus domain.txt --output runs/domain-full --steps 100

# Domain adaptation with LoRA
cargo run --locked --release -- train --checkpoint runs/base \
  --corpus domain.txt --output runs/domain-lora --steps 100 \
  --lora-rank 8 --lora-alpha 16

cargo run --locked --release -- eval --checkpoint runs/domain-lora \
  --corpus domain-heldout.txt
```

Without `--lora-rank`, AdamW updates all weights. With it, the base is
frozen and AdamW updates low-rank matrices on the query, key, value, and
output attention projections in each block. The saved checkpoint merges the
trained deltas into those projections and can be evaluated or used as the
input for another training run. Output directories must be new.

Training samples contiguous byte windows and predicts the next byte at each
position. Evaluation processes the entire held-out corpus in context-sized
windows, reports mean loss in nats per byte, and computes byte perplexity.
Use identical data and model context when comparing evaluation runs.

## Train a Hugging Face model

Use Python 3.12 and install the PyTorch 2.9.1 build appropriate for the
machine. The following example uses the CPU wheel. For CUDA, select the
matching PyTorch wheel from the PyTorch install instructions.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
.venv/bin/python -m pip install -r backend/requirements.txt
cargo build --locked --release
```

Use a Hugging Face repository ID or a local directory with `config.json`,
the tokenizer, and floating-point or bitsandbytes NF4 SafeTensors weights. Sharded checkpoints
are supported. For gated repositories, authenticate using Hugging Face's
normal login or `HF_TOKEN` mechanism after receiving access. Use
`--revision <commit>` to pin Hub weights and `--offline` for local or cached
checkpoints. Checkpoints that require executing custom Hub code are outside
this backend's support.

```sh
bin=target/release/cpt-dapt
py=.venv/bin/python
base=Qwen/Qwen3.5-9B

# Text-only domain adaptation on a BF16-capable CUDA machine.
"$bin" hf-train --python "$py" --model "$base" --corpus domain.txt \
  --output runs/qwen-lora --device cuda --precision bf16 \
  --sequence-length 512 --steps 100 --gradient-accumulation 8 \
  --lora-rank 8 --lora-alpha 16 --gradient-checkpointing

"$bin" hf-eval --python "$py" --model "$base" --adapter runs/qwen-lora \
  --corpus domain-heldout.txt --device cuda --sequence-length 512

# Start with a smaller model for full-parameter training.
"$bin" hf-train --python "$py" --model /path/to/local-model \
  --corpus domain.txt --output runs/domain-full --offline
```

For plain CPT use a general or mixed corpus in the same command. The input
is UTF-8 text and the original model tokenizer defines the tokens. Use the
same tokenizer, evaluation text, and sequence length when comparing evaluation
loss or token perplexity between checkpoints. Perplexities from different
tokenizers are generally incomparable.

`hf-train` uses a constant learning rate by default. Use `--lr-schedule linear`
or `--lr-schedule cosine` for decay. Optional `--warmup-steps` counts optimizer
steps and must be smaller than `--steps`.

The CLI checks an adapter's recorded base and revision. Use `--allow-base-mismatch`
for an intentional transfer, such as loading a separately packed NF4 copy.
New local adapters also record a SHA-256 digest of the base config and weights.
Checking it reads the local weights once more when loading the adapter.
Replacement tokenizers must match the base token-to-ID mapping when available.

LoRA saves a PEFT adapter by default. Use `--adapter` to evaluate it or
continue training it against the original base. Default LoRA targets are
linear modules, scoped to the text stack for multimodal models. Set
`--lora-targets q_proj,v_proj` to narrow the selection for a compatible
architecture. Expert weights stored as bare parameters are outside the
default LoRA targets. Full training uses FP32 parameters and AdamW states
with optional CUDA BF16 autocast. LoRA can load a frozen base in BF16 on CUDA.
Training defaults to one process. Set `--processes N` for single-node data
parallelism with one copy of the model per worker. CUDA workers use one
visible GPU each and synchronize gradients with NCCL. CPU workers use
Gloo. Effective batch size is `batch-size × gradient-accumulation × processes`.
Each worker samples windows independently. The CLI publishes the final model
after all workers succeed. Each GPU must fit its own model and activations.

### Long runs

For example, `--steps 500 --save-every 100 --output runs/domain` saves
`runs/domain.step-100.pt` through `runs/domain.step-400.pt`. After an interruption,
repeat the command with `--resume-from runs/domain.step-400.pt` using the latest
completed step. Keep the same inputs, worker count, training settings and total
steps. Each file contains trainable weights, AdamW, scheduler and per-worker
random state. Only load trusted local files. Budget disk space for each snapshot,
especially for full training. Existing snapshots are never overwritten.

For large corpora, `--disk-backed` on `hf-train` and `hf-eval` tokenizes groups
of complete lines into a temporary memory-mapped file per worker (8 bytes per
token). Very long lines still need to fit in memory. Tokenization can differ
at chunk boundaries, so keep this setting consistent when comparing scores.

### Four-bit LoRA on Qwen3.5

Install the optional NF4 backend in the Python environment that will run
training. To adapt Qwen3.5-9B on two CUDA GPUs from floating-point weights:

```sh
"$py" -m pip install bitsandbytes==0.49.2
"$bin" hf-train --python "$py" --model "$base" --corpus domain.txt \
  --output runs/qwen-qlora --device cuda --precision bf16 --processes 2 \
  --load-in-4bit --lora-rank 8 --gradient-checkpointing
"$bin" hf-eval --python "$py" --model "$base" --adapter runs/qwen-qlora \
  --corpus domain-heldout.txt --device cuda --precision bf16 --load-in-4bit
```

`--load-in-4bit` quantizes eligible linear weights to NF4 at load time.
For Qwen3.5 it leaves the vision tower and output head in floating point.
A checkpoint already packed in bitsandbytes NF4 uses its stored settings
automatically. QLoRA writes a PEFT adapter. For a merged model or GGUF,
run `hf-merge` with the adapter and the original floating-point base.
The merged model can produce slightly different logits from NF4 inference.

### Architecture compatibility

The backend uses the installed Transformers version's model registry.
The offline smoke suite uses the following **tiny generated checkpoints**
to exercise the family-specific code paths. Original published weights,
tokenizers, and large CUDA runs require separate verification.

| Publisher family | Architecture exercised by the smoke suite |
| --- | --- |
| Meta | Llama |
| Microsoft | Phi-3 |
| Google | Gemma 3 text |
| Alibaba | Qwen3.5 conditional generation, text-only |
| DeepSeek | DeepSeek V3 with routed experts |
| MoonshotAI | Kimi K2.5 conditional generation, text-only |
| Mistral | Mistral and Mixtral |

Other upstream causal or image-text generation architectures can use the
same loader when they accept text-only causal labels and floating-point
SafeTensors. Published low-precision formats such as FP8 or INT4 may
require a compatible floating-point checkpoint or prior conversion.
The supported packed training format is bitsandbytes NF4 for LoRA.

### Export GGUF

Use a llama.cpp checkout whose converter supports the target architecture
and install its converter dependencies in the selected Python environment.
For a LoRA run, merge the adapter first. Full training outputs can go
directly to the converter.

```sh
"$bin" hf-merge --python "$py" --model "$base" --adapter runs/qwen-lora \
  --output runs/qwen-merged
"$bin" export-gguf --python "$py" --checkpoint runs/qwen-merged \
  --converter /path/to/llama.cpp/convert_hf_to_gguf.py \
  --output runs/qwen.gguf --outtype f16
```

GGUF is an export format in this project. Train from the corresponding
Hugging Face SafeTensors checkpoint if you need to continue pretraining a
model that also ships in GGUF.

### Run the offline Hugging Face smoke suite

```sh
cargo build --locked
.venv/bin/python tests/hf_smoke.py
```

Pass family names to run a subset, or use `--converter /path/to/convert_hf_to_gguf.py llama`
to include a Llama GGUF export. Add `--llama-simple /path/to/llama-simple`
to run the exported model in llama.cpp. After installing bitsandbytes,
use `tests/hf_smoke.py --processes 2 --nf4 qwen` with the same Python
interpreter to test two workers, QLoRA, packed NF4 reload, and adapter merging.

For the Qwen3.5-9B architecture, each repeating group contains three gated
delta-network blocks followed by one full-attention block. The linear
attention blocks use a fused QKV input projection (`in_proj_qkv`), while
full attention uses separate projections such as `q_proj`. For LoRA on both
attention mechanisms, use the default text-stack targets or specify, for
example, `--lora-targets in_proj_qkv,q_proj`. The image encoder stays outside
the text adapter. CUDA loads weights directly onto the selected device.

To exercise this path with a small sharded checkpoint on a CUDA host, run
`.venv/bin/python tests/hf_smoke.py --device cuda qwen` after building the CLI.
The test checks updates in both attention mechanisms and compares the vision
weights before and after adapter merging.
