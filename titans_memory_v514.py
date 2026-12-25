r"""TitansMemoryV514 — v5.14-deltaM-AlphaRLS-EOS-DualView（固定 M[d×d] + 固定精度阵 P[d×d] + AlphaEdit/Hybrid 零空间 + EOS + 双视图联合写入）。

相对 titans_memory_v513.py 的最小变更（物理隔离 v5.7–v5.13）：
  1. 新文件名 titans_memory_v514.py，模块版本 "v5.14-deltaM-AlphaRLS-EOS-DualView"。
  2. 算法内核与 v5.13 严格一致（闭式 Woodbury/RLS + exact_ridge + mean + null_subspace_leak），
     双视图联合写入（fact + qa）与 hybrid P0 由 harness 侧接入，模块零新增参数、零门/LN/RAG/追加。
"""
import hashlib

import torch
import torch.nn as nn

MODULE_VERSION = "v5.14-deltaM-AlphaRLS-EOS-DualView"


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class TitansMemoryV57(nn.Module):
    def __init__(
        self,
        hidden_size,
        memory_dim=256,
        key_act="tanh",
        k_bias=False,
        freeze_k=True,
        freeze_wo=True,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.memory_dim = int(memory_dim)
        if key_act not in ("tanh", "silu"):
            raise ValueError(f"不支持的 key_act: {key_act}")
        self.key_act = key_act
        self.k_bias = bool(k_bias)
        self.freeze_k = bool(freeze_k)
        self.freeze_wo = bool(freeze_wo)

        # 与 v5.4/v5.5 完全一致的初始化顺序
        self.k_proj = nn.Linear(self.hidden_size, self.memory_dim, bias=self.k_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.memory_dim, bias=True)
        for p in self.v_proj.parameters():
            p.requires_grad = False
        if self.freeze_k:
            for p in self.k_proj.parameters():
                p.requires_grad = False

        # 无偏置读出矩阵（M=0 时严格输出 0；在线期可全程冻结以根除 W_o 漂移）
        self.out_proj = nn.Linear(self.memory_dim, self.hidden_size, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        if self.freeze_wo:
            self.out_proj.weight.requires_grad = False

        # 固定容量连续关联记忆矩阵（零起步）
        self.register_buffer("M", torch.zeros(self.memory_dim, self.memory_dim))
        # 固定容量 RLS 二阶精度矩阵（初始化为单位阵，可选零泄漏中性背景保护）
        self.register_buffer("P", torch.eye(self.memory_dim))
        # 冻结的键侧背景均值向量
        self.register_buffer("key_mu", torch.zeros(self.hidden_size))
        # 冻结的值侧背景均值向量
        self.register_buffer("v_mu", torch.zeros(self.memory_dim))

        self._staged = None
        self._override_v = None
        self._last_out_norm = 0.0
        self._key_mu_calibrated = False
        self._v_mu_calibrated = False

    def set_key_mu(self, mu_tensor):
        mu = mu_tensor.detach().to(device=self.key_mu.device, dtype=self.key_mu.dtype)
        if tuple(mu.shape) != (self.hidden_size,):
            raise ValueError(f"key_mu 形状错误：期望 ({self.hidden_size},)，实得 {tuple(mu.shape)}")
        if not bool(torch.isfinite(mu).all().item()):
            raise ValueError("key_mu 含 NaN/Inf")
        with torch.no_grad():
            self.key_mu.copy_(mu)
        self._key_mu_calibrated = True

    def clear_key_mu(self):
        with torch.no_grad():
            self.key_mu.zero_()
        self._key_mu_calibrated = False

    def set_v_mu(self, mu_tensor):
        mu = mu_tensor.detach().to(device=self.v_mu.device, dtype=self.v_mu.dtype)
        if tuple(mu.shape) != (self.memory_dim,):
            raise ValueError(f"v_mu 形状错误：期望 ({self.memory_dim},)，实得 {tuple(mu.shape)}")
        if not bool(torch.isfinite(mu).all().item()):
            raise ValueError("v_mu 含 NaN/Inf")
        with torch.no_grad():
            self.v_mu.copy_(mu)
        self._v_mu_calibrated = True

    def set_rls_p0(self, p0_tensor):
        p0 = p0_tensor.detach().to(device=self.P.device, dtype=self.P.dtype)
        expected = (self.memory_dim, self.memory_dim)
        if tuple(p0.shape) != expected:
            raise ValueError(f"P 形状错误：期望 {expected}，实得 {tuple(p0.shape)}")
        if not bool(torch.isfinite(p0).all().item()):
            raise ValueError("P0 含 NaN/Inf")
        with torch.no_grad():
            self.P.copy_(p0)

    def null_subspace_leak(self, u_r):
        if u_r is None:
            return None
        u = u_r.detach().float().to(self.M.device)
        m = self.M.detach().float()
        return float(torch.matmul(m, u).norm().item())

    def clear_v_mu(self):
        with torch.no_grad():
            self.v_mu.zero_()
        self._v_mu_calibrated = False

    def set_out_proj_weight(self, w_tensor):
        w = w_tensor.detach().to(device=self.out_proj.weight.device, dtype=self.out_proj.weight.dtype)
        expected = (self.hidden_size, self.memory_dim)
        if tuple(w.shape) != expected:
            raise ValueError(f"out_proj.weight 形状错误：期望 {expected}，实得 {tuple(w.shape)}")
        if not bool(torch.isfinite(w).all().item()):
            raise ValueError("out_proj.weight 含 NaN/Inf")
        with torch.no_grad():
            self.out_proj.weight.copy_(w)

    def set_wo_trainable(self, trainable):
        flag = bool(trainable)
        self.freeze_wo = not flag
        self.out_proj.weight.requires_grad = flag

    def set_override_v(self, v_tensor):
        """仅用于在线学习开始前的 vocab_fit 预校准，绕过 M 向 W_o 注入目标值。"""
        self._override_v = v_tensor

    def clear_override_v(self):
        self._override_v = None

    def _activate(self, z):
        return torch.tanh(z) if self.key_act == "tanh" else torch.nn.functional.silu(z)

    def _key(self, h):
        hc = h.to(self.k_proj.weight.dtype) - self.key_mu.to(self.k_proj.weight.dtype)
        k = self._activate(self.k_proj(hc))
        return k / (k.norm(dim=-1, keepdim=True) + 1e-6)

    def _value(self, y_emb):
        v = self.v_proj(y_emb.to(self.v_proj.weight.dtype))
        return v - self.v_mu.to(v.dtype)

    def stage(self, h_last):
        if h_last.dim() == 3:
            self._staged = h_last[0].detach()
        else:
            self._staged = h_last.detach()

    def read(self, h):
        if self._override_v is not None:
            mk = self._override_v.to(self.out_proj.weight.dtype)
        else:
            k_hat = self._key(h)
            mk = torch.matmul(k_hat, self.M.t())
        out = self.out_proj(mk)
        try:
            self._last_out_norm = float(out.detach().float().norm(dim=-1).mean().item())
        except Exception:
            self._last_out_norm = 0.0
        return out.to(h.dtype)

    def delta_update(
        self,
        input_ids,
        labels,
        surprise,
        embed,
        alpha=0.999,
        beta=0.05,
        s_ref=2.0,
        delta_update_form="mean",
        delta_ridge=0.10,
    ):
        if self._staged is None:
            return {
                "m_norm": float(self.M.norm().item()),
                "n_sup": 0,
                "v_norm_mean": 0.0,
                "err_norm_mean": 0.0,
                "eff_step": 0.0,
                "gate_g": 0.0,
                "key_cos_within": None,
                "khat_first": None,
                "out_norm_last": self._last_out_norm,
                "wo_norm": float(self.out_proj.weight.norm().item()),
                "wk_norm": float(self.k_proj.weight.norm().item()),
            }

        H = self._staged
        self._staged = None
        L = H.shape[0]
        if L < 2:
            return {
                "m_norm": float(self.M.norm().item()),
                "n_sup": 0,
                "v_norm_mean": 0.0,
                "err_norm_mean": 0.0,
                "eff_step": 0.0,
                "gate_g": 0.0,
                "key_cos_within": None,
                "khat_first": None,
                "out_norm_last": self._last_out_norm,
                "wo_norm": float(self.out_proj.weight.norm().item()),
                "wk_norm": float(self.k_proj.weight.norm().item()),
            }

        lab_next = labels[0, 1:L]
        mask = lab_next != -100
        if not bool(mask.any().item()):
            return {
                "m_norm": float(self.M.norm().item()),
                "n_sup": 0,
                "v_norm_mean": 0.0,
                "err_norm_mean": 0.0,
                "eff_step": 0.0,
                "gate_g": 0.0,
                "key_cos_within": None,
                "khat_first": None,
                "out_norm_last": self._last_out_norm,
                "wo_norm": float(self.out_proj.weight.norm().item()),
                "wk_norm": float(self.k_proj.weight.norm().item()),
            }

        idx = torch.nonzero(mask, as_tuple=False).reshape(-1)
        pos = idx.to(H.device)
        toks_next = lab_next[idx]

        emb_weight = getattr(embed, "weight", None)
        emb_dev = emb_weight.device if emb_weight is not None else self.M.device
        with torch.no_grad():
            h_sup = H[pos].to(self.M.device).float()
            k_hat = self._key(h_sup)
            y_emb = embed(toks_next.to(emb_dev)).detach().to(self.M.device).float()
            v = self._value(y_emb)

            pred = torch.matmul(k_hat, self.M.t())
            err = v - pred
            n_sup = int(k_hat.shape[0])

            g = min(1.0, max(0.0, float(surprise) / max(1e-6, float(s_ref))))
            eff_step = float(beta) * g

            if delta_update_form == "rls":
                lam = max(1e-4, float(delta_ridge))
                # 严格 Woodbury / RLS 闭式增量；0 < eff_step <= 1 保证 P 维持对称正定
                eff_rls = min(1.0, max(0.0, eff_step))
                p_mat = self.P.float()
                kp = torch.matmul(k_hat, p_mat)
                eye = torch.eye(n_sup, device=k_hat.device, dtype=k_hat.dtype)
                gram_p = lam * eye + torch.matmul(kp, k_hat.t())
                gain = torch.linalg.solve(gram_p, kp)
                delta_M = torch.matmul(err.t(), gain)
                self.M.mul_(float(alpha))
                self.M.add_(delta_M * eff_rls)
                if eff_rls > 0.0:
                    p_new = p_mat - torch.matmul(kp.t(), gain) * eff_rls
                    p_new = (p_new + p_new.t()) * 0.5
                    self.P.copy_(p_new.to(self.P.dtype))
                eff_step = eff_rls
            elif delta_update_form == "exact_ridge":
                gram = torch.matmul(k_hat, k_hat.t())
                eye = torch.eye(n_sup, device=k_hat.device, dtype=k_hat.dtype)
                lam = max(1e-4, float(delta_ridge))
                proj = torch.linalg.solve(gram + lam * eye, k_hat)
                delta_M = torch.matmul(err.t(), proj)
                self.M.mul_(float(alpha))
                self.M.add_(delta_M * eff_step)
            elif delta_update_form == "mean":
                delta_M = torch.matmul(err.t(), k_hat) / float(n_sup)
                self.M.mul_(float(alpha))
                self.M.add_(delta_M * eff_step)
            else:
                raise ValueError(f"不支持的 delta_update_form: {delta_update_form}")

            v_norm_mean = float(v.norm(dim=-1).mean().item())
            err_norm_mean = float(err.norm(dim=-1).mean().item())
            khat_first = k_hat[0].detach().float().cpu()
            key_cos_within = None
            if n_sup >= 2:
                gram = torch.matmul(k_hat, k_hat.t())
                off = (gram.sum() - gram.diagonal().sum()) / float(n_sup * (n_sup - 1))
                key_cos_within = float(off.item())

        return {
            "m_norm": float(self.M.norm().item()),
            "n_sup": n_sup,
            "v_norm_mean": v_norm_mean,
            "err_norm_mean": err_norm_mean,
            "eff_step": eff_step,
            "gate_g": g,
            "key_cos_within": key_cos_within,
            "khat_first": khat_first,
            "out_norm_last": self._last_out_norm,
            "wo_norm": float(self.out_proj.weight.norm().item()),
            "wk_norm": float(self.k_proj.weight.norm().item()),
        }


def _get_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise RuntimeError("无法定位模型 transformer layers")


def freeze_base(model):
    for p in model.parameters():
        p.requires_grad = False


def trainable_params(memory):
    return [p for p in memory.parameters() if p.requires_grad]


def install_memory_module(
    model,
    hidden_size,
    memory_dim=256,
    hook_layer=-4,
    key_act="tanh",
    k_bias=False,
    freeze_k=True,
    freeze_wo=True,
):
    layers = _get_layers(model)
    n_layers = len(layers)
    idx = hook_layer if hook_layer >= 0 else n_layers + hook_layer
    if not (0 <= idx < n_layers):
        raise ValueError(f"hook_layer={hook_layer} 越界（共 {n_layers} 层）")

    target_layer = layers[idx]
    dev = next(target_layer.parameters()).device
    memory = TitansMemoryV57(
        hidden_size=hidden_size,
        memory_dim=memory_dim,
        key_act=key_act,
        k_bias=k_bias,
        freeze_k=freeze_k,
        freeze_wo=freeze_wo,
    ).to(dev)

    def _hook(module, inp, out):
        is_tuple = isinstance(out, tuple)
        h = out[0] if is_tuple else out
        memory.stage(h)
        delta = memory.read(h)
        h_new = h + delta
        if is_tuple:
            return (h_new,) + out[1:]
        return h_new

    handle = target_layer.register_forward_hook(_hook)
    print(
        f"[{MODULE_VERSION}] hook layers[{idx}]/{n_layers} (hook_layer={hook_layer}) | "
        f"M[{memory_dim}x{memory_dim}] | key_act={key_act} | k_bias={bool(k_bias)} | "
        f"freeze_k={bool(freeze_k)} | freeze_wo={bool(freeze_wo)} | out_bias=False | "
        f"v_proj=frozen_random+v_mu | 无门无LN、M零起步"
    )
    return memory, handle
