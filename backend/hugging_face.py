"""Local Transformers and PEFT worker invoked by the Rust CLI."""

import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
from array import array
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
from transformers.optimization import get_scheduler


def resolve_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable in this PyTorch installation")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable")
    return torch.device(requested)


def checkpoint_hash(directory):
    digest = hashlib.sha256()
    metadata = {"config.json", "model.safetensors.index.json", "adapter_config.json"}
    for path in sorted(Path(directory).iterdir()):
        if path.suffix == ".safetensors" or path.name in metadata:
            digest.update(path.name.encode())
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def load_model(job, training, *, merging=False):
    device = resolve_device(job["device"])
    if device.type == "cuda" and job.get("processes", 1) > 1:
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    has_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if job["precision"] == "bf16" and not has_bf16:
        raise ValueError("BF16 requires a BF16-capable CUDA device")
    bf16 = has_bf16 and job["precision"] != "fp32"
    lora = bool(job["adapter"] or job.get("lora_rank"))
    full_training = training and not lora

    base = job["model"]
    adapter = Path(job["adapter"]) if job["adapter"] else None
    if Path(base, "adapter_config.json").is_file():
        raise ValueError("pass the base checkpoint as --model and the PEFT directory as --adapter")
    if adapter and not (adapter / "adapter_model.safetensors").is_file():
        raise ValueError("--adapter must contain adapter_model.safetensors")
    revision = job["revision"]
    pinned = None
    expected_hash = None
    if adapter and not job["allow_base_mismatch"]:
        with (adapter / "adapter_config.json").open(encoding="utf-8") as stream:
            adapter_config = json.load(stream)
        expected = adapter_config.get("base_model_name_or_path")
        if expected and Path(expected).resolve() != Path(base).resolve():
            raise ValueError(f"adapter expects base {expected!r}, got {base!r}. Check --model or use --allow-base-mismatch")
        pinned = adapter_config.get("revision")
        revision = revision or pinned
        if (adapter / "base.sha256").is_file():
            expected_hash = (adapter / "base.sha256").read_text().strip()

    record_base = training and (lora or job["save_every"] or job["resume_from"])
    if Path(base).is_dir() and (expected_hash is not None or record_base):
        job["base_sha256"] = checkpoint_hash(base)
    if expected_hash is not None and expected_hash != job.get("base_sha256"):
        raise ValueError("base checkpoint contents changed since adapter training")

    options = {
        "revision": revision,
        "local_files_only": job["offline"],
        "trust_remote_code": False,
    }
    config = AutoConfig.from_pretrained(base, **options)
    options["revision"] = getattr(config, "_commit_hash", None) or revision
    job["revision"] = options["revision"]
    if pinned and pinned not in (revision, options["revision"]):
        raise ValueError(f"adapter expects revision {pinned!r}, got {revision!r}")
    stored_quant = getattr(config, "quantization_config", None)
    if stored_quant is not None:
        if hasattr(stored_quant, "to_dict"):
            stored_quant = stored_quant.to_dict()
        if not (stored_quant.get("quant_method") == "bitsandbytes" and stored_quant.get("load_in_4bit")
                and stored_quant.get("bnb_4bit_quant_type") == "nf4"):
            raise ValueError("supported checkpoint formats are floating-point and bitsandbytes NF4 SafeTensors")
        if full_training or merging or job.get("merge_lora"):
            raise ValueError("NF4 weights support adapter updates; merge against the original floating-point base")
    text_config = config.get_text_config()
    limit = getattr(text_config, "max_position_embeddings", None)
    if limit is not None and job.get("sequence_length", 0) > limit:
        raise ValueError(f"sequence length exceeds the model's configured limit of {limit}")

    # Use the original generation class for multimodal checkpoints so export
    # preserves their configuration and weights. The batches supply only text.
    architectures = config.architectures or []
    multimodal = any(name.endswith("ForConditionalGeneration") for name in architectures)
    if not architectures and getattr(config, "vision_config", None) is not None:
        multimodal = text_config is not config
    if multimodal and (
        type(config) in AutoModelForImageTextToText._model_mapping
    ):
        model_class = AutoModelForImageTextToText
    elif type(config) in AutoModelForCausalLM._model_mapping:
        model_class = AutoModelForCausalLM
    elif type(config) in AutoModelForImageTextToText._model_mapping:
        model_class = AutoModelForImageTextToText
    else:
        raise ValueError(f"no upstream causal or image-text generation model for {config.model_type!r}")

    tokenizer_source = base
    tokenizer_options = options.copy()
    if job["tokenizer"]:
        tokenizer_source = job["tokenizer"]
        if tokenizer_source != base:
            tokenizer_options["revision"] = None
    elif adapter and (adapter / "tokenizer_config.json").is_file():
        tokenizer_source = adapter
        tokenizer_options["revision"] = None
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, **tokenizer_options)
    if len(tokenizer) <= len(tokenizer.all_special_ids):
        raise ValueError("no vocabulary beyond special tokens. Supply --tokenizer")
    if tokenizer_source != base:
        try:
            original = AutoTokenizer.from_pretrained(base, **options)
        except (OSError, ValueError):
            original = None
        if original is None or len(original) <= len(original.all_special_ids):
            print("Base tokenizer unavailable. Cannot compare token IDs.", file=sys.stderr)
        elif original.get_vocab() != tokenizer.get_vocab():
            raise ValueError("tokenizer token-to-ID mapping differs from the base model")

    # Keep FP32 parameters and optimizer states for full AdamW training.
    # CUDA autocast below still runs eligible operations in BF16.
    dtype = torch.bfloat16 if bf16 and not full_training else torch.float32
    quantization = {}
    use_nf4 = job["load_in_4bit"] or stored_quant is not None
    if use_nf4:
        from transformers import BitsAndBytesConfig

        if device.type not in {"cuda", "cpu"}:
            raise ValueError("NF4 requires a supported CUDA or CPU bitsandbytes backend")
        # Prepacked weights carry their original module exclusions and packing settings.
        bnb_config = BitsAndBytesConfig.from_dict(stored_quant) if stored_quant is not None else BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            llm_int8_skip_modules=["lm_head", "model.visual"],
        )
        bnb_config.bnb_4bit_compute_dtype = dtype
        if stored_quant is not None:
            config.quantization_config = bnb_config.to_dict()
        else:
            quantization["quantization_config"] = bnb_config
    model, info = model_class.from_pretrained(
        base,
        config=config,
        dtype=dtype,
        device_map={"": str(device)} if device.type == "cuda" or use_nf4 else None,
        **quantization,
        use_safetensors=True,
        output_loading_info=True,
        **options,
    )
    if info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs"):
        raise ValueError(f"checkpoint did not initialize all expected parameters: {info}")
    if use_nf4 and device.type == "cpu":
        from bitsandbytes.nn import Linear4bit
        # The bnb 0.49 BF16 inference packer requires aligned matrix dimensions.
        # CPU evaluation uses FP32 and Qwen gate projections can be narrower than a block.
        for module in model.modules():
            if isinstance(module, Linear4bit):
                module.support_avx512bf16_for_cpu = False
    if device.type != "cuda" and not use_nf4:
        model.to(device)

    if lora:
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model

        if adapter:
            model = PeftModel.from_pretrained(
                model, adapter, is_trainable=training, local_files_only=True, strict_adapter_check="error"
            )
        else:
            targets = lora_targets(model, config, text_config, job["lora_targets"])
            rank = job["lora_rank"]
            model = get_peft_model(
                model,
                LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=rank,
                    lora_alpha=job["lora_alpha"] or rank,
                    target_modules=targets,
                ),
            )
            for suffix in job["lora_targets"]:
                if suffix != "all-linear" and not any(
                    name == suffix or name.endswith("." + suffix) for name in model.targeted_module_names
                ):
                    raise ValueError(f"unmatched LoRA target: {suffix!r}")
        if training:
            peft_config = model.peft_config["default"]
            peft_config.base_model_name_or_path = str(Path(base).resolve()) if Path(base).is_dir() else base
            peft_config.revision = options["revision"]
    if use_nf4:
        print("quantization=nf4")
    print(f"model_type={config.model_type} device={device} precision={'bf16' if bf16 else 'fp32'}")
    return model, tokenizer, device, bf16


def lora_targets(model, config, text_config, requested):
    if not requested or requested == ["all-linear"]:
        requested = None
    elif "all-linear" in requested or any(not target for target in requested):
        raise ValueError("use either all-linear or a comma-separated list of nonempty module suffixes")

    if text_config is config and requested is None:
        return "all-linear"
    if text_config is config:
        return requested

    # Restrict adapter selection to the text stack of a multimodal model.
    embeddings = model.get_input_embeddings()
    prefixes = [
        f"{name}." for name, module in model.named_modules()
        if name and type(getattr(module, "config", None)) is type(text_config)
        and any(child is embeddings for child in module.modules())
    ]
    if not prefixes:
        raise ValueError("could not identify a separate text stack for multimodal LoRA")
    names = [
        name for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and name.startswith(tuple(prefixes))
        and (requested is None or any(name == suffix or name.endswith("." + suffix) for suffix in requested))
    ]
    if not names:
        raise ValueError("no requested LoRA linear layers match the text stack")
    return "(?:" + "|".join(re.escape(name) for name in names) + ")"


def read_tokens(tokenizer, job, vocab_size):
    def encode(text):
        return tokenizer(text, add_special_tokens=False, return_attention_mask=False, verbose=False)["input_ids"]

    corpus = Path(job["corpus"])
    if job["disk_backed"]:
        with corpus.open(encoding="utf-8") as source, tempfile.NamedTemporaryFile() as cache:
            while lines := source.readlines(1 << 20):
                array("q", encode("".join(lines))).tofile(cache)
            cache.flush()
            tokens = torch.from_file(cache.name, size=cache.tell() // 8, dtype=torch.long)
    else:
        tokens = torch.tensor(encode(corpus.read_text(encoding="utf-8")), dtype=torch.long)
    if len(tokens) < 2:
        raise ValueError("corpus must tokenize to at least two tokens")
    low, high = torch.aminmax(tokens)
    if low < 0 or high >= vocab_size:
        raise ValueError("corpus contains token IDs outside the model vocabulary")
    return tokens


def objective(model, batch, device, bf16):
    batch = batch.to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        if not model.training:
            # MoE training loss can include an auxiliary router penalty.
            logits = model(input_ids=batch[:, :-1], use_cache=False).logits
            return torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), batch[:, 1:].flatten())
        loss = model(input_ids=batch, labels=batch, use_cache=False).loss
    if loss is None:
        raise ValueError("model did not return a causal language modeling loss")
    return loss


def train(job, output):
    torch.manual_seed(job["seed"])
    distributed = job["processes"] > 1
    rank = dist.get_rank() if distributed else 0
    sampler = random.Random(job["seed"] + rank)
    model, tokenizer, device, bf16 = load_model(job, training=True)
    tokens = read_tokens(tokenizer, job, model.get_input_embeddings().num_embeddings)
    length = min(job["sequence_length"], len(tokens))
    if job["gradient_checkpointing"]:
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    trainable = list(parameters.values())
    if not trainable:
        raise ValueError("model has no trainable parameters")
    print(f"trainable_parameters={sum(p.numel() for p in trainable)} sequence_length={length}")
    runner = model
    if distributed:
        # Text-only input can leave the vision tower or some experts unused.
        runner = DistributedDataParallel(
            model, device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True, broadcast_buffers=False,
        )
        torch.manual_seed(job["seed"] + rank)
    optimizer = torch.optim.AdamW(trainable, lr=job["learning_rate"])
    schedule = job["lr_schedule"]
    if schedule == "constant" and job["warmup_steps"]:
        schedule = "constant_with_warmup"
    scheduler = get_scheduler(schedule, optimizer, job["warmup_steps"], job["steps"])
    accumulation = job["gradient_accumulation"]
    start = 0
    if job["save_every"] or job["resume_from"]:
        settings = {k: v for k, v in job.items() if k not in {"output", "save_every", "resume_from"}}
        settings["tokens_sha256"] = hashlib.sha256(tokens.numpy()).hexdigest()
        settings["runtime"] = (device.type, bf16)
        if job["adapter"]:
            settings["adapter_sha256"] = checkpoint_hash(job["adapter"])
        accelerator = getattr(torch, device.type) if device.type != "cpu" else None
    if job["resume_from"]:
        state = torch.load(job["resume_from"], map_location="cpu", weights_only=True, mmap=True)
        if state["settings"] != settings or list(state["weights"]) != list(parameters):
            raise ValueError("resume requires the original checkpoint, corpus and training settings")
        if not 0 < state["step"] < job["steps"] or state["step"] != state["scheduler"]["last_epoch"]:
            raise ValueError("invalid training checkpoint step")
        for name, parameter in parameters.items():
            parameter.detach().copy_(state["weights"][name])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        sampling, cpu_rng, device_rng = state["rng"][rank]
        sampler.setstate(sampling)
        torch.set_rng_state(cpu_rng)
        if accelerator:
            accelerator.set_rng_state(device_rng)
        start = state["step"]
        del state

    for step in range(start + 1, job["steps"] + 1):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for microstep in range(accumulation):
            starts = [sampler.randrange(len(tokens) - length + 1) for _ in range(job["batch_size"])]
            batch = torch.stack([tokens[start:start + length] for start in starts])
            defer_sync = distributed and microstep + 1 < accumulation
            with runner.no_sync() if defer_sync else nullcontext():
                loss = objective(runner, batch, device, bf16)
                value = loss.detach().item()
                if not math.isfinite(value):
                    raise ValueError(f"non-finite training loss at step {step}")
                (loss / accumulation).backward()
            total += value
        if not any(parameter.grad is not None for parameter in trainable):
            raise ValueError("no trainable parameters received gradients from the text loss")
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        lr = scheduler.get_last_lr()[0]
        scheduler.step()
        if step == 1 or step % 10 == 0 or step == job["steps"]:
            mean = torch.tensor(total / accumulation, device=device)
            if distributed:
                dist.all_reduce(mean)
                mean /= dist.get_world_size()
            if rank == 0:
                print(f"step={step} loss={mean.item():.6f} lr={lr:.6g}")
        final = step == job["steps"]
        checkpoint = job["save_every"] and step % job["save_every"] == 0 and not final
        if final or checkpoint:
            torch.nn.utils.get_total_norm(trainable, error_if_nonfinite=True)
        if checkpoint:
            rng = (sampler.getstate(), torch.get_rng_state(), accelerator.get_rng_state() if accelerator else None)
            states = [rng] * job["processes"]
            if distributed:
                dist.all_gather_object(states, rng)
            if rank == 0:
                # Link only a complete file outside the disposable output staging directory.
                target = f"{Path(job['output'])}.step-{step}.pt"
                state = dict(
                    step=step, settings=settings, rng=states, weights=parameters,
                    optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                )
                with tempfile.NamedTemporaryFile(dir=output) as temporary:
                    torch.save(state, temporary)
                    temporary.flush()
                    os.link(temporary.name, target)
                print(f"saved={target}", flush=True)

    if rank != 0:
        return

    if job["merge_lora"]:
        model = model.merge_and_unload(safe_merge=True)
    save(model, tokenizer, output, job)


def save(model, tokenizer, output, job):
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    if job.get("base_sha256") and (Path(output) / "adapter_config.json").is_file():
        (Path(output) / "base.sha256").write_text(job["base_sha256"])
    if (Path(output) / "config.json").is_file() and getattr(model.config, "vision_config", None):
        # Tokenizer serialization excludes the image/video preprocessing settings.
        from transformers.utils import cached_file
        for name in ("processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json"):
            source = cached_file(
                job["model"], name, revision=getattr(model.config, "_commit_hash", None) or job["revision"],
                local_files_only=job["offline"], _raise_exceptions_for_missing_entries=False,
            )
            if source:
                shutil.copyfile(source, Path(output) / name)


@torch.no_grad()
def merge(job, output):
    model, tokenizer, _, _ = load_model(job, training=False, merging=True)
    save(model.merge_and_unload(safe_merge=True), tokenizer, output, job)


@torch.inference_mode()
def evaluate(job):
    model, tokenizer, device, bf16 = load_model(job, training=False)
    model.eval()
    tokens = read_tokens(tokenizer, job, model.get_input_embeddings().num_embeddings)
    length = job["sequence_length"]
    count = len(tokens) - 1
    total = 0.0
    # Adjacent windows overlap by one input token, so every target is counted once.
    for start in range(0, count, length - 1):
        window = tokens[start:start + length].unsqueeze(0)
        total += objective(model, window, device, bf16).item() * (window.shape[1] - 1)
    mean = total / count
    if not math.isfinite(mean):
        raise ValueError("non-finite evaluation loss")
    perplexity = math.exp(mean) if mean < 709 else math.inf
    print(f"tokens={count} loss={mean:.6f} perplexity={perplexity:.6f}")


if __name__ == "__main__":
    operation, job_path, *arguments = sys.argv[1:]
    with open(job_path, encoding="utf-8") as stream:
        job = json.load(stream)
    if operation == "train":
        if job["processes"] == 1:
            train(job, arguments[0])
        else:
            device = resolve_device(job["device"])
            if device.type == "cuda":
                if torch.cuda.device_count() < job["processes"]:
                    raise ValueError("each CUDA process requires its own visible GPU")
                torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
            elif device.type != "cpu":
                raise ValueError("data parallel training requires CPU or CUDA")
            dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
            try:
                train(job, arguments[0])
            finally:
                dist.destroy_process_group()
    elif operation == "merge":
        merge(job, arguments[0])
    elif operation == "eval":
        evaluate(job)
    else:
        raise ValueError(f"unknown operation {operation!r}")
