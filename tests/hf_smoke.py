"""Offline integration tests using tiny SafeTensors fixtures for each architecture."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from safetensors.torch import load_file
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    DeepseekV3Config,
    Gemma3TextConfig,
    Kimi_K25Config,
    LlamaConfig,
    LlamaTokenizer,
    MistralConfig,
    MixtralConfig,
    Phi3Config,
    Qwen3_5Config,
)


def fixtures():
    size = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                bos_token_id=1, eos_token_id=2, pad_token_id=0)
    vision = dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2,
                  out_hidden_size=32, num_position_embeddings=16)
    deepseek = dict(size, kv_lora_rank=8, q_lora_rank=8, qk_rope_head_dim=4,
                    qk_nope_head_dim=4, v_head_dim=8, n_group=1, topk_group=1,
                    n_routed_experts=2, num_experts_per_tok=1, first_k_dense_replace=1,
                    moe_intermediate_size=16, num_mtp_layers=0)
    return {
        "llama": LlamaConfig(**size),
        "phi": Phi3Config(**size, original_max_position_embeddings=128),
        "gemma": Gemma3TextConfig(**size, head_dim=8, sliding_window=32),
        "qwen": Qwen3_5Config(
            text_config=dict(size, num_hidden_layers=4, head_dim=8, attention_dropout=0.1,
                             linear_key_head_dim=8, linear_value_head_dim=8,
                             linear_num_key_heads=2, linear_num_value_heads=4,
                             layer_types=["linear_attention"] * 3 + ["full_attention"]),
            vision_config=vision, image_token_id=60, video_token_id=61,
            vision_start_token_id=62, vision_end_token_id=63,
        ),
        "deepseek": DeepseekV3Config(**deepseek),
        "kimi": Kimi_K25Config(
            text_config=dict(deepseek, model_type="deepseek_v3"),
            vision_config=dict(hidden_size=16, intermediate_size=32, num_attention_heads=2,
                               num_hidden_layers=1),
            projection_hidden_size=16, image_token_id=60, video_token_id=61,
            vision_start_token_id=62, vision_end_token_id=63,
        ),
        "mistral": MistralConfig(**size, sliding_window=32),
        "mixtral": MixtralConfig(**size, num_local_experts=2, num_experts_per_tok=1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/debug/cpt-dapt"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--processes", type=int, default=1, help="local workers for training")
    parser.add_argument("--nf4", action="store_true", help="exercise QLoRA and prepacked NF4 loading")
    parser.add_argument("--converter", type=Path)
    parser.add_argument("--llama-simple", type=Path, help="also load the exported GGUF in llama.cpp")
    parser.add_argument("families", nargs="*")
    args = parser.parse_args()
    if args.llama_simple and not args.converter:
        parser.error("--llama-simple requires --converter")
    binary = args.binary.resolve()
    torch.manual_seed(7)
    torch.set_num_threads(1)
    env = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    tokens = ["<unk>", "<s>", "</s>", "▁", "<0x0A>",
              *"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,!?012"]
    vocab = {token: index for index, token in enumerate(tokens)}
    assert len(vocab) == 64
    tokenizer = LlamaTokenizer(vocab=vocab, merges=[])
    configs = fixtures()
    with tempfile.TemporaryDirectory(prefix="cpt-hf-smoke-") as directory:
        root = Path(directory)
        corpus = root / "train.txt"
        corpus.write_text("river levels rise after rain. " * 8, encoding="utf-8")
        heldout = root / "eval.txt"
        heldout.write_text("rain can raise river levels.", encoding="utf-8")

        def run(command, *arguments, error=None):
            completed = subprocess.run(
                [binary, command, "--python", sys.executable, *arguments],
                env=env, text=True, capture_output=True,
            )
            if error:
                assert completed.returncode and error in completed.stderr, completed.stderr
            elif completed.returncode:
                raise RuntimeError(completed.stdout + completed.stderr)
            return completed.stdout

        for family in args.families or configs:
            config = configs[family]
            base = root / family
            auto = AutoModelForImageTextToText if family in {"kimi", "qwen"} else AutoModelForCausalLM
            model = auto.from_config(config)
            model.save_pretrained(base, max_shard_size="10KB")
            tokenizer.save_pretrained(base)
            assert (base / "model.safetensors.index.json").exists()
            processor_config = {"image_processor_type": "Qwen2VLImageProcessor", "patch_size": 16}
            if family == "qwen":
                (base / "preprocessor_config.json").write_text(json.dumps(processor_config))
                # Some repackaged checkpoints omit the optional class-name hint.
                manifest = json.loads((base / "config.json").read_text())
                manifest.pop("architectures", None)
                (base / "config.json").write_text(json.dumps(manifest))
            common = ("--offline", "--device", args.device, "--sequence-length", "12")
            train = ("--model", base, "--corpus", corpus, "--steps", "2",
                     "--processes", str(args.processes),
                     "--gradient-accumulation", "2", *common)
            adapter = root / f"{family}-adapter"
            quant = ("--load-in-4bit",) if args.nf4 else ()
            lora = ("hf-train", *train, "--lora-rank", "2", *quant)
            if family == "qwen":
                lora += ("--gradient-checkpointing", "--lr-schedule", "cosine", "--disk-backed", "--save-every", "1")
            training_log = run(*lora, "--output", adapter)
            assert training_log.count("step=2 loss=") == 1
            if args.nf4:
                assert "quantization=nf4" in training_log
            adapter_weights = load_file(adapter / "adapter_model.safetensors")
            assert any("lora_B" in name and weights.count_nonzero().item()
                       for name, weights in adapter_weights.items())
            if family == "qwen":
                assert "lr=5e-05" in training_log
                resumed = root / "resumed"
                run(*lora, "--resume-from", f"{adapter}.step-1.pt", "--output", resumed)
                replay = load_file(resumed / "adapter_model.safetensors")
                torch.testing.assert_close(replay, adapter_weights, rtol=0, atol=0)
                assert all(".language_model." in name for name in adapter_weights)
                for layer in ("linear_attn.in_proj_qkv", "self_attn.q_proj"):
                    assert any(layer in name and "lora_B" in name and weight.count_nonzero().item()
                               for name, weight in adapter_weights.items())
                merged = root / "qwen-merged"
                run("hf-merge", "--model", base, "--adapter", adapter, "--offline",
                    "--device", args.device, "--precision", "fp32", "--output", merged)
                assert json.loads((merged / "preprocessor_config.json").read_text()) == processor_config
                restored = auto.from_pretrained(merged, local_files_only=True).state_dict()
                vision = {name: weight for name, weight in model.state_dict().items() if ".visual." in name}
                assert vision and all(torch.equal(weight, restored[name]) for name, weight in vision.items())
                run("hf-eval", "--model", merged, "--adapter", adapter, "--corpus", heldout,
                    *common, error="adapter expects base")
            result = run("hf-eval", "--model", base, "--adapter", adapter, "--corpus", heldout, *common)
            assert "perplexity=" in result
            if args.nf4:
                assert "perplexity=" in run("hf-eval", "--model", base, "--adapter", adapter,
                                             "--corpus", heldout, *common, *quant)
                from transformers import BitsAndBytesConfig
                packed = root / f"{family}-nf4"
                packed_model = auto.from_pretrained(
                    base, quantization_config=BitsAndBytesConfig(
                        load_in_4bit=True, bnb_4bit_quant_type="nf4", llm_int8_skip_modules=["lm_head", "model.visual"],
                    ), device_map={"": args.device},
                )
                packed_model.save_pretrained(packed)
                tokenizer.save_pretrained(packed)
                assert "quantization=nf4" in run("hf-eval", "--model", packed,
                                                 "--adapter", adapter, "--allow-base-mismatch",
                                                 "--corpus", heldout, *common)
            full = root / f"{family}-full"
            run("hf-train", *train, "--output", full)
            full_eval = ("hf-eval", "--model", full, "--corpus", heldout, *common)
            metrics = run(*full_eval).splitlines()[-1]
            assert "perplexity=" in metrics
            reloaded = auto.from_pretrained(full, use_safetensors=True, local_files_only=True)
            if family == "mixtral":
                reloaded.config.output_router_logits = True
                reloaded.config.save_pretrained(full)
                assert run(*full_eval).splitlines()[-1] == metrics
            updated = reloaded.state_dict()
            assert any(not torch.equal(tensor, updated[name]) for name, tensor in model.state_dict().items())

            if family == "qwen":
                next(base.glob("model-*.safetensors")).write_bytes(b"replaced")
                run("hf-eval", "--model", base, "--adapter", adapter, "--corpus", heldout,
                    *common, error="base checkpoint contents changed")

            if family == "llama":
                run("hf-train", *train, "--lora-rank", "2", "--lora-targets", "q_proj,typo",
                    "--output", root / "invalid", error="unmatched LoRA target")
                merged = root / "llama-merged"
                run("hf-train", *train, "--adapter", adapter, "--merge-lora", "--output", merged)
                assert "perplexity=" in run("hf-eval", "--model", merged, "--corpus", heldout, *common)
                direct = root / "llama-direct-merge"
                run("hf-merge", "--model", base, "--adapter", adapter, "--offline", "--output", direct)
                direct_result = run("hf-eval", "--model", direct, "--corpus", heldout, *common)
                merged_metrics = dict(field.split("=") for field in direct_result.splitlines()[-1].split())
                adapter_metrics = dict(field.split("=") for field in result.splitlines()[-1].split())
                assert merged_metrics["tokens"] == adapter_metrics["tokens"]
                assert math.isclose(float(merged_metrics["loss"]), float(adapter_metrics["loss"]),
                                    abs_tol=2e-6)
                if args.converter:
                    gguf = root / "llama.gguf"
                    run("export-gguf", "--checkpoint", merged, "--converter",
                        args.converter.resolve(), "--output", gguf)
                    with gguf.open("rb") as stream:
                        assert stream.read(4) == b"GGUF"
                    if args.llama_simple:
                        completed = subprocess.run(
                            [args.llama_simple.resolve(), "-m", gguf, "-n", "10", "rain"],
                            env=env, text=True, capture_output=True,
                        )
                        if completed.returncode:
                            raise RuntimeError(completed.stdout + completed.stderr)
                        assert completed.stdout.strip()
                        print("llama.cpp loaded and ran the exported GGUF", flush=True)
            print(f"{family}: sharded load, LoRA, full training, and reload passed", flush=True)


if __name__ == "__main__":
    main()
