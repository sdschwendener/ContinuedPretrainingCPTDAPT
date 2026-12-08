# Continued pretraining and domain adaptation

A Rust CLI for next-token continued pretraining (CPT) and domain-adaptive
pretraining (DAPT). Both use the same causal language-modeling objective.
Use general or mixed text for CPT and domain text for DAPT. Training starts
from a checkpoint and supports full-parameter updates or LoRA.

The initial implementation uses a native decoder-only Transformer and a
256-token byte vocabulary. It runs on CPU with Candle. It accepts native
checkpoints in the format it writes. Hugging Face checkpoint import, GPU
training, streaming corpora, and optimizer-state resume are outside the
current implementation. Each invocation starts a fresh AdamW optimizer and
reads the corpus into memory.

## Build and validate

Install Rust with rustup. The repository pins the toolchain.

```sh
cargo build --locked --release
cargo test --locked
```

## Train and evaluate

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
