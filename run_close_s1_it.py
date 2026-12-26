import os, sys, torch
import transformers
import ple_share2_tools
import continual_test_v514 as H
import dev_v517 as D7

# 1) 禁用压缩版自定义类补丁
ple_share2_tools.install_compact_model_class = lambda *a, **k: None
H.install_compact_model_class = lambda *a, **k: None

# 2) chat_template 版 build_prompt（去掉模板自带 <bos>，避免双 <bos>）
def _it_build_prompt(tokenizer, question):
    s = tokenizer.apply_chat_template(
        [{"role": "user", "content": question.rstrip()}],
        tokenize=False, add_generation_prompt=True,
    )
    if getattr(tokenizer, "bos_token", None) and s.startswith(tokenizer.bos_token):
        s = s[len(tokenizer.bos_token):]
    return s

H.build_prompt = _it_build_prompt

# 3) 拦截 AutoTokenizer：挂上 chat_template.jinja 并把 eos 对准 <turn|>=106
_orig_tok_fp = transformers.AutoTokenizer.from_pretrained.__func__

@classmethod
def _patched_tok_fp(cls, pretrained_model_name_or_path, *args, **kwargs):
    p = str(pretrained_model_name_or_path)
    tok = _orig_tok_fp(cls, pretrained_model_name_or_path, *args, **kwargs)
    if "e2b_it" in p.lower() or "e2b-it" in p.lower():
        jt = os.path.join(p, "chat_template.jinja")
        if os.path.exists(jt):
            tok.chat_template = open(jt, encoding="utf-8").read()
        turn_id = tok.convert_tokens_to_ids("<turn|>")
        if isinstance(turn_id, int) and turn_id >= 0:
            tok.eos_token = "<turn|>"
            tok.eos_token_id = turn_id
        print(f"[e2bit-tok] chat_template={tok.chat_template is not None} eos={tok.eos_token!r}({tok.eos_token_id})", flush=True)
    return tok

transformers.AutoTokenizer.from_pretrained = _patched_tok_fp

# 4) 拦截 AutoModelForCausalLM：无损 bf16 + PLE-on-CPU
_orig_mod_fp = transformers.AutoModelForCausalLM.from_pretrained.__func__

@classmethod
def _patched_mod_fp(cls, pretrained_model_name_or_path, *args, **kwargs):
    p = str(pretrained_model_name_or_path)
    kwargs.pop("quantization_config", None)
    kwargs["dtype"] = torch.bfloat16
    kwargs["device_map"] = "cpu"
    print(f"[e2bit-mod] Loading FULL lossless bf16 (PLE-on-CPU): {p}", flush=True)
    m = _orig_mod_fp(cls, pretrained_model_name_or_path, *args, **kwargs)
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
    print(f"[e2bit-mod] Ready! VRAM alloc={alloc:.2f} GiB, free={free/1024**3:.2f}/{total/1024**3:.2f} GiB", flush=True)
    return m

transformers.AutoModelForCausalLM.from_pretrained = _patched_mod_fp

# 5) 对话模板换行掩码：只从 <|turn>model\n (105, 4368, 107) 开始触发冻结/读题键
def _sep_mask(row, nl_id):
    start = None
    for i in range(len(row) - 2):
        if row[i] == 105 and row[i + 1] == 4368 and row[i + 2] == nl_id:
            start = i + 2
            break
    if start is None:
        return [t == nl_id for t in row]
    return [i >= start and t == nl_id for i, t in enumerate(row)]

def _patch_widekey():
    @torch.no_grad()
    def _wk_fwd(self, _m, args, kw):
        ids = kw.get("input_ids", args[0] if args else None)
        if ids is None or ids.shape[0] != 1:
            raise RuntimeError("新键需要逐条输入的 input_ids")
        ids = ids[0]
        if len(ids) > 1:
            self.reset()
        row = ids.tolist()
        seps = _sep_mask(row, self.nl)
        raw, out = self._raw(ids), []
        for t, is_sep, x in zip(row, seps, raw):
            if t == self.bos:
                out.append(torch.zeros(len(x) * D7.HEADS, device=x.device)); continue
            if not self.frozen:
                self.sum, self.n = self.sum + x, self.n + 1
            self.frozen = self.frozen or is_sep
            u = x / x.norm().clamp_min(1e-9)
            self.tail = [u] if is_sep else ([u] + self.tail)[:D7.D6.WIN]
            loc = sum(D7.D6.RHO ** j * v[self.perm[j]] for j, v in enumerate(self.tail))
            c = self.sum / self.n - self.center
            c = c / c.norm().clamp_min(1e-9)
            c = (c - (c @ self.U.t()) @ self.U) / D7.HEADS ** 0.5
            out.append(torch.cat([c * torch.where(R @ loc >= 0, 1.0, -1.0) for R in self.Rs]))
        self.k = torch.stack(out)
    D7.WideKey._on_forward = _wk_fwd

_patch_widekey()


def _patch_raw_chunk():
    _orig_raw = D7.D6.ContentKey._raw
    def _chunk_raw(self, ids):
        if ids.shape[0] <= 2048:
            return _orig_raw(self, ids)
        return torch.cat([_orig_raw(self, ids[i:i+2048]) for i in range(0, ids.shape[0], 2048)], dim=0)
    D7.D6.ContentKey._raw = _chunk_raw
    print('[e2bit-patch] Chunked ContentKey._raw (2048 tok/slice)', flush=True)

_patch_raw_chunk()
import gc
_orig_cal = None
import confirm_v515 as _C515
_orig_cal = _C515.run_v514_calibration
def _cal_with_gc(*a, **k):
    res = _orig_cal(*a, **k)
    gc.collect(); torch.cuda.empty_cache()
    return res
_C515.run_v514_calibration = _cal_with_gc

import close_s1

def _patch_twoblock(tbk_cls, mod_ref):
    _wk_cls = D7.WideKey
    @torch.no_grad()
    def _tbk_fwd(self, _m, args, kw):
        ids = kw.get("input_ids", args[0] if args else None)
        fresh = ids is not None and ids.shape[-1] > 1
        _wk_cls._on_forward(self, _m, args, kw)
        if not self.lex_ready:
            return
        if fresh:
            self.seen, self.kr, self.fq = [], None, None
        row = ids[0].tolist()
        seps = _sep_mask(row, self.nl)
        self.rd = torch.tensor(seps, device=self.dev)
        for i, (t, is_sep) in enumerate(zip(row, seps)):
            if is_sep:
                if self.kr is None:
                    c = self.sum / self.n - self.center if self.frozen else None
                    c = c / c.norm().clamp_min(1e-9)
                    c = c - (c @ self.U.t()) @ self.U
                    lex = getattr(mod_ref, "LEX", 0.7)
                    c = (1 - lex) ** 0.5 * c / c.norm().clamp_min(1e-9) + lex ** 0.5 * self._lexical(self.seen)
                    c = c / c.norm().clamp_min(1e-9)
                    k = (self.Ra @ c) * (self.Rb @ c)
                    self.kr = k / k.norm().clamp_min(1e-9)
                self.k[i] = self.kr
            elif self.kr is None:
                self.seen.append(t)
        mix_w = getattr(mod_ref, "MIX", 0.25)
        if mix_w > 0:
            cur = self.fq
            for i, is_sep in enumerate(seps):
                if is_sep:
                    cur = self.k[i] / self.k[i].norm().clamp_min(1e-9)
                    self.fq = self.k[i].clone()
                    continue
                if cur is None:
                    continue
                kn = self.k[i] / self.k[i].norm().clamp_min(1e-9)
                mx = (1 - mix_w) * kn + mix_w * cur
                self.k[i] = self.k[i].norm() * mx / mx.norm().clamp_min(1e-9)
        if getattr(mod_ref, "FREEZE", False):
            if fresh:
                self.fq = self.k[-1].clone() if bool(self.rd[-1]) else None
            else:
                ks = self.k.clone()
                for i, is_sep in enumerate(seps):
                    if is_sep:
                        self.fq = self.k[i].clone()
                    elif self.fq is not None:
                        ks[i] = self.fq
                self.k = ks
    tbk_cls._on_forward = _tbk_fwd
    print(f"[e2bit-patch] Patched {tbk_cls.__module__}.{tbk_cls.__name__}._on_forward", flush=True)

_patched = False
for _mname, _m in list(sys.modules.items()):
    if _m is not None and hasattr(_m, "TwoBlockKey") and ("close_s1" in _mname or "accept_v528" in _mname):
        _patch_twoblock(_m.TwoBlockKey, _m)
        _patched = True
if not _patched:
    raise RuntimeError("未找到 TwoBlockKey，请检查 close_s1 导入名")

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        close_s1.main()
    finally:
        if torch.cuda.is_available():
            print(f"[e2bit-mod] Peak VRAM allocated: {torch.cuda.max_memory_allocated()/1024**3:.2f} GiB", flush=True)
