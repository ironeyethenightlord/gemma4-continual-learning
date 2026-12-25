"""Experimental Gemma4 PLE pair-sharing compressor and smoke tester.

IMPORTANT:
- This is an experimental custom architecture, not an official Transformers checkpoint.
- It never edits the source folder; conversion requires a new, empty destination folder.
- The compact checkpoint must be loaded through this script's `test` command, which
  patches Gemma4TextModel before AutoModelForCausalLM constructs the model.
- Pair sharing applies to the large token-identity PLE table only. The contextual
  per_layer_model_projection and per-layer gates/projections/norms remain unchanged.

Commands:
  python ple_share2_tools.py convert --src F:\\gemma4_exp00_baseline --dst F:\\gemma4_exp01_ple_share2
  python ple_share2_tools.py test --model F:\\gemma4_exp01_ple_share2
"""
import argparse
import gc
import json
import math
import shutil
from pathlib import Path

PLE_KEY = "model.embed_tokens_per_layer.weight"


def load_dims(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    text_cfg = cfg.get("text_config") or {}
    n_layers = cfg.get("num_hidden_layers", text_cfg.get("num_hidden_layers"))
    ple_dim = cfg.get(
        "hidden_size_per_layer_input",
        text_cfg.get("hidden_size_per_layer_input"),
    )
    if not n_layers or not ple_dim:
        raise ValueError(
            "Cannot find num_hidden_layers/hidden_size_per_layer_input in config.json"
        )
    return cfg, int(n_layers), int(ple_dim)


def _write_shard(tensors, dst, shard_name, weight_map, total_size):
    from safetensors.torch import save_file

    if not tensors:
        return total_size
    path = dst / shard_name
    save_file(tensors, str(path), metadata={"format": "pt"})
    for key, tensor in tensors.items():
        weight_map[key] = shard_name
        total_size += tensor.numel() * tensor.element_size()
    print(f"写入 {shard_name} ({path.stat().st_size / (1024**3):.2f} GiB)")
    return total_size


def convert(src_path, dst_path, group_size=2, max_shard_gib=1.25):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    src = Path(src_path)
    dst = Path(dst_path)
    src_weights = src / "model.safetensors"
    config_path = src / "config.json"
    if not src_weights.is_file() or not config_path.is_file():
        raise FileNotFoundError("Expected model.safetensors and config.json in source folder")
    if (src / "model.safetensors.index.json").exists():
        raise NotImplementedError("This first converter expects a single model.safetensors source")
    if dst.exists() and any(dst.iterdir()):
        raise FileExistsError(f"Destination is not empty; refusing to overwrite: {dst}")
    dst.mkdir(parents=True, exist_ok=True)

    cfg, n_layers, ple_dim = load_dims(config_path)
    groups = math.ceil(n_layers / group_size)
    out_width = groups * ple_dim

    with safe_open(str(src_weights), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        if PLE_KEY not in keys:
            raise KeyError(f"Missing expected PLE key: {PLE_KEY}")
        shape = f.get_slice(PLE_KEY).get_shape()
        expected_width = n_layers * ple_dim
        if len(shape) != 2 or shape[1] != expected_width:
            raise ValueError(
                f"PLE shape is {shape}; expected [vocab, {n_layers}*{ple_dim}="
                f"{expected_width}]"
            )
        vocab = shape[0]
        print(f"Source PLE table: [{vocab}, {shape[1]}]")
        print(f"Compact PLE table: [{vocab}, {out_width}] ({groups} slots)")
        print("正在按相邻层平均合并；源目录保持不变……")

        original = f.get_tensor(PLE_KEY)
        view = original.reshape(vocab, n_layers, ple_dim)
        compact = torch.empty((vocab, groups, ple_dim), dtype=original.dtype, device="cpu")
        for group in range(groups):
            start = group * group_size
            end = min(start + group_size, n_layers)
            # Accumulate in fp32, then restore the source dtype.
            compact[:, group, :] = view[:, start:end, :].float().mean(dim=1).to(original.dtype)
        compact = compact.reshape(vocab, out_width).contiguous()
        del view, original
        gc.collect()

        weight_map = {}
        total_size = 0
        ple_shard = "model-ple-share2.safetensors"
        save_file({PLE_KEY: compact}, str(dst / ple_shard), metadata={"format": "pt"})
        weight_map[PLE_KEY] = ple_shard
        total_size += compact.numel() * compact.element_size()
        print(f"写入 {ple_shard} ({(dst / ple_shard).stat().st_size / (1024**3):.2f} GiB)")
        del compact
        gc.collect()

        max_shard_bytes = int(max_shard_gib * (1024**3))
        current = {}
        current_bytes = 0
        shard_idx = 1
        for key in keys:
            if key == PLE_KEY:
                continue
            tensor = f.get_tensor(key)
            size = tensor.numel() * tensor.element_size()
            if current and current_bytes + size > max_shard_bytes:
                shard_name = f"model-shard-{shard_idx:05d}.safetensors"
                total_size = _write_shard(current, dst, shard_name, weight_map, total_size)
                shard_idx += 1
                current = {}
                current_bytes = 0
                gc.collect()
            current[key] = tensor
            current_bytes += size
        if current:
            shard_name = f"model-shard-{shard_idx:05d}.safetensors"
            total_size = _write_shard(current, dst, shard_name, weight_map, total_size)
        del current
        gc.collect()

    # Copy tokenizer/config/processor files, but never copy the original weight file or scripts.
    for item in src.iterdir():
        if not item.is_file():
            continue
        if item.name == "model.safetensors" or item.name.endswith(".safetensors"):
            continue
        if item.name.endswith(".safetensors.index.json") or item.suffix.lower() == ".py":
            continue
        shutil.copy2(item, dst / item.name)

    # Record the custom layout. The custom test loader below uses group size 2.
    cfg["ple_share_group_size"] = group_size
    with open(dst / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    index = {
        "metadata": {"total_size": total_size},
        "weight_map": weight_map,
    }
    with open(dst / "model.safetensors.index.json", "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)

    readme = (
        "# Gemma4 PLE pair-sharing experimental checkpoint\n\n"
        "This checkpoint stores adjacent-layer-shared token-identity PLE slots. "
        "Load it with `ple_share2_tools.py test`; stock Transformers expects the "
        "original packed PLE width and will not load this custom layout.\n"
    )
    (dst / "PLE_SHARE2_README.md").write_text(readme, encoding="utf-8")
    print(f"\n转换完成：{dst}")
    print("注意：这是实验性结构；用本脚本的 test 子命令验证，不覆盖基线。")


def install_compact_model_class():
    import torch
    import transformers.models.gemma4.modeling_gemma4 as modeling_gemma4

    TextModel = modeling_gemma4.Gemma4TextModel
    original_init = TextModel.__init__
    original_embedding_class = modeling_gemma4.Gemma4TextScaledWordEmbedding

    def compact_init(self, config):
        # Keep the full PLE config active so decoder layers still construct their
        # per_layer_input_gate/projection/norm weights. Intercept only the one
        # large packed token-identity embedding table and give it the compact width.
        n_layers = int(config.num_hidden_layers)
        ple_dim = int(config.hidden_size_per_layer_input)
        group_size = int(getattr(config, "ple_share_group_size", 2))
        groups = math.ceil(n_layers / group_size)
        original_width = n_layers * ple_dim
        compact_width = groups * ple_dim

        def compact_embedding(num_embeddings, embedding_dim, *args, **kwargs):
            if (
                int(num_embeddings) == int(config.vocab_size_per_layer_input)
                and int(embedding_dim) == original_width
            ):
                embedding_dim = compact_width
            return original_embedding_class(num_embeddings, embedding_dim, *args, **kwargs)

        modeling_gemma4.Gemma4TextScaledWordEmbedding = compact_embedding
        try:
            original_init(self, config)
        finally:
            modeling_gemma4.Gemma4TextScaledWordEmbedding = original_embedding_class
        self.ple_share_group_size = group_size

    def compact_get_per_layer_inputs(self, input_ids, inputs_embeds=None):
        if not self.hidden_size_per_layer_input:
            raise RuntimeError("This config does not enable PLE")
        if input_ids is None:
            # Keep the stock path for inputs_embeds-only calls. The smoke test
            # below always supplies input_ids.
            raise ValueError(
                "Compact PLE test loader requires input_ids; this test script supplies them."
            )
        n_layers = int(self.config.num_hidden_layers)
        ple_dim = int(self.hidden_size_per_layer_input)
        group_size = int(self.ple_share_group_size)
        groups = math.ceil(n_layers / group_size)
        packed = self.embed_tokens_per_layer(input_ids)
        expected = groups * ple_dim
        if packed.shape[-1] != expected:
            raise RuntimeError(f"Compact PLE width {packed.shape[-1]} != expected {expected}")
        group_inputs = packed.reshape(*input_ids.shape, groups, ple_dim)
        layer_to_group = torch.arange(n_layers, device=packed.device) // group_size
        return group_inputs.index_select(dim=-2, index=layer_to_group)

    # Patch methods in place so the model retains the stock class identity.
    TextModel.__init__ = compact_init
    TextModel.get_per_layer_inputs = compact_get_per_layer_inputs


def test(model_path, prompt="用一句话解释什么是持续学习？"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    install_compact_model_class()
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    print(f"加载压缩 PLE 模型 {model_path}（4-bit）……")
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()

    try:
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except ValueError:
        print("tokenizer 无 chat_template，改用 Gemma 手动格式")
        text = f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"

    inputs = tok(text, return_tensors="pt").to(model.device)
    print("生成中……")
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=120, do_sample=False)
    print("\n=== 回答 ===")
    print(tok.decode(out[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    p_convert = sub.add_parser("convert", help="Create a compact PLE pair-shared checkpoint")
    p_convert.add_argument("--src", required=True)
    p_convert.add_argument("--dst", required=True)
    p_convert.add_argument("--group-size", type=int, default=2)
    p_convert.add_argument("--max-shard-gib", type=float, default=1.25)

    p_test = sub.add_parser("test", help="Load and smoke-test the compact checkpoint")
    p_test.add_argument("--model", required=True)
    p_test.add_argument("--prompt", default="用一句话解释什么是持续学习？")

    args = ap.parse_args()
    if args.command == "convert":
        if args.group_size != 2:
            raise ValueError("This first custom loader is implemented for group size 2 only")
        convert(args.src, args.dst, args.group_size, args.max_shard_gib)
    else:
        test(args.model, args.prompt)


if __name__ == "__main__":
    main()
