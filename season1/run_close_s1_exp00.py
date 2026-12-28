import os, sys, torch
import transformers
import ple_share2_tools
import continual_test_v514 as H

# 1) 禁用压缩版自定义类补丁（使用原版 Gemma4ForCausalLM）
ple_share2_tools.install_compact_model_class = lambda *a, **k: None
H.install_compact_model_class = lambda *a, **k: None

# 2) 拦截 from_pretrained：纯无损 bf16，仅把巨大的 PLE 查表留 CPU
_orig_from_pretrained = transformers.AutoModelForCausalLM.from_pretrained.__func__

@classmethod
def _patched_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
    p = str(pretrained_model_name_or_path)
    if "exp00" not in p.lower() and "gemma4_exp01" in p.lower():
        return _orig_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs)
    kwargs.pop("quantization_config", None)
    kwargs["dtype"] = torch.bfloat16
    kwargs["device_map"] = "cpu"
    print(f"[exp00-loader] Loading FULL lossless bf16 (PLE-on-CPU): {p}", flush=True)
    m = _orig_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs)
    ple = m.model.embed_tokens_per_layer
    for name, child in m.model.named_children():
        if name != "embed_tokens_per_layer":
            child.to("cuda")
    for name, buf in m.model.named_buffers(recurse=False):
        setattr(m.model, name, buf.to("cuda"))
    if hasattr(m, "lm_head"):
        m.lm_head.to("cuda")
    ple.register_forward_pre_hook(lambda mod, a: (a[0].to("cpu"),))
    ple.register_forward_hook(lambda mod, a, out: out.to("cuda"))
    alloc = torch.cuda.memory_allocated() / 1024**3
    free, total = torch.cuda.mem_get_info()
    print(f"[exp00-loader] Ready! VRAM alloc={alloc:.2f} GiB, free={free/1024**3:.2f}/{total/1024**3:.2f} GiB", flush=True)
    return m

transformers.AutoModelForCausalLM.from_pretrained = _patched_from_pretrained

import close_s1
if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        close_s1.main()
    finally:
        if torch.cuda.is_available():
            print(f"[exp00-loader] Peak VRAM allocated: {torch.cuda.max_memory_allocated()/1024**3:.2f} GiB", flush=True)
