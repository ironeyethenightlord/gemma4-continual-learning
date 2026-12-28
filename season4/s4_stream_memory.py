# -*- coding: utf-8 -*-
"""Season 4 streaming episodic memory core (Level-2 skeleton).

Dependency-injected design:

  fact_encoder   object with encode_fact(sentence) -> EncodedFact
                 and encode_query(text) -> hidden states
  addresser      object with encode_from_hidden(hidden) -> 1-D key

Real runs use GemmaFactEncoder (adapts s3_exp03_alias_2hop helpers).
Unit tests use a fake encoder/addresser (see s4_test_stream_memory_fake.py),
so the write/retrieve/update/delete/checkpoint logic can be verified
without a GPU or torch installed.

Modes:
  "kv"   slot value = quantized KV layers (no fact sentence retained)
  "text" slot value = fact sentence itself (plaintext twin baseline)

The retriever never sees gold labels: slots are addressed by sequential
slot_id only, and slot keys are computed from content by the addresser.
"""

import math
import os
import pickle
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Helpers: tensor/list conversion and byte accounting (torch-optional)
# ---------------------------------------------------------------------------

def _to_float_list(x) -> List[float]:
    if x is None:
        raise ValueError("addresser returned None")
    if hasattr(x, "detach") and hasattr(x, "cpu"):
        try:
            return [float(v) for v in x.detach().cpu().float().reshape(-1).tolist()]
        except Exception:
            pass
    if isinstance(x, (list, tuple)):
        if x and isinstance(x[0], (list, tuple)):
            return [float(v) for v in x[0]]
        return [float(v) for v in x]
    raise TypeError(f"cannot convert addresser output of type {type(x)} to a float list")


def _hidden_to_rows(hidden) -> List[List[float]]:
    if hasattr(hidden, "detach") and hasattr(hidden, "cpu"):
        return [[float(v) for v in row] for row in hidden.detach().cpu().float().tolist()]
    if isinstance(hidden, (list, tuple)):
        if not hidden:
            return []
        if isinstance(hidden[0], (int, float)):
            return [[float(v) for v in hidden]]
        return [[float(v) for v in row] for row in hidden]
    raise TypeError(f"unsupported hidden representation: {type(hidden)}")


def _mean_pool_list(hidden) -> List[float]:
    """Mean-pooled hidden states as a plain float list (re-ranker input)."""
    rows = _hidden_to_rows(hidden)
    if not rows:
        raise ValueError("empty hidden states")
    dim = len(rows[0])
    mean = [0.0] * dim
    for row in rows:
        for i, v in enumerate(row[:dim]):
            mean[i] += float(v)
    return [v / len(rows) for v in mean]


def _l2_normalize(vec: List[float]) -> List[float]:
    n = math.sqrt(sum(v * v for v in vec))
    if n == 0:
        return vec
    return [v / n for v in vec]


def _tensor_nbytes(x) -> int:
    if x is None:
        return 0
    if hasattr(x, "numel") and hasattr(x, "element_size"):
        try:
            return int(x.numel()) * int(x.element_size())
        except Exception:
            pass
    if isinstance(x, (bytearray, bytes)):
        return len(x)
    if isinstance(x, (list, tuple)):
        # Fake/scale lists in tests: count as fp16 placeholders.
        return int(sum(_tensor_nbytes(v) for v in x)) if x and isinstance(x[0], (list, tuple)) else len(x) * 2
    return 0


def _kv_nbytes(layers: Optional[Dict]) -> int:
    if not layers:
        return 0
    total = 0
    for pair in layers.values():
        if not isinstance(pair, dict):
            continue
        for part in ("k", "v"):
            entry = pair.get(part)
            if isinstance(entry, dict):
                total += _tensor_nbytes(entry.get("packed"))
                total += _tensor_nbytes(entry.get("scale"))
    return total


def _zero_obj(x) -> None:
    if x is None:
        return
    if hasattr(x, "zero_"):
        try:
            x.zero_()
            return
        except Exception:
            pass
    if isinstance(x, dict):
        for v in x.values():
            _zero_obj(v)
    elif isinstance(x, bytearray):
        for i in range(len(x)):
            x[i] = 0
    elif isinstance(x, list):
        if x and all(isinstance(v, (int, float)) for v in x):
            for i in range(len(x)):
                x[i] = 0.0
        else:
            for v in x:
                _zero_obj(v)
    elif isinstance(x, tuple):
        for v in x:
            _zero_obj(v)


def _zero_kv_layers(layers: Optional[Dict]) -> None:
    if not layers:
        return
    for pair in layers.values():
        if isinstance(pair, dict):
            for part in ("k", "v"):
                _zero_obj(pair.get(part))


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class EncodedFact:
    hidden: Any                       # token hidden states (tensor or rows)
    kv_layers: Optional[Dict] = None  # {layer: {"k": entry, "v": entry}}
    t_len: int = 0


@dataclass
class Slot:
    slot_id: int
    active: bool = True
    version: int = 1
    created_step: Optional[int] = None
    updated_step: Optional[int] = None
    key: Optional[List[float]] = None
    kv_layers: Optional[Dict] = None
    text: Optional[str] = None
    t_len: int = 0
    nbytes: int = 0
    pooled: Optional[List[float]] = None  # raw mean-pooled hidden (re-ranker input)


class MeanPoolAddresser:
    """Fallback addresser: mean-pool hidden states and L2-normalize.

    This is the frozen-dense baseline, not the learned Season-4 addresser.
    The learned addresser (Exp02) only needs the same encode_from_hidden
    interface to be dropped in.
    """

    def encode_from_hidden(self, hidden) -> List[float]:
        rows = _hidden_to_rows(hidden)
        if not rows:
            raise ValueError("empty hidden states")
        dim = len(rows[0])
        mean = [0.0] * dim
        for row in rows:
            for i, v in enumerate(row[:dim]):
                mean[i] += float(v)
        mean = [v / len(rows) for v in mean]
        return _l2_normalize(mean)


# ---------------------------------------------------------------------------
# Streaming memory
# ---------------------------------------------------------------------------

class StreamMemory:
    def __init__(self, fact_encoder, query_encoder, addresser, mode: str = "kv", dequantize_fn=None,
                 reranker=None, rerank_topk: int = 10):
        if mode not in ("kv", "text"):
            raise ValueError(f"unknown mode {mode!r}")
        self.fact_encoder = fact_encoder
        self.query_encoder = query_encoder
        self.addresser = addresser
        self.mode = mode
        self.dequantize_fn = dequantize_fn
        self.reranker = reranker
        self.rerank_topk = int(rerank_topk)
        self.slots: List[Slot] = []
        self.ops_log = {"create": 0, "update": 0, "delete": 0}

    def _pooled_for(self, hidden):
        return _mean_pool_list(hidden) if self.reranker is not None else None

    # -- internal ---------------------------------------------------------

    def _encode_key(self, hidden) -> List[float]:
        return _l2_normalize(_to_float_list(self.addresser.encode_from_hidden(hidden)))

    def _slot_nbytes(self, kv_layers, text) -> int:
        if self.mode == "text":
            return len((text or "").encode("utf-8"))
        return _kv_nbytes(kv_layers)

    # -- write / update / delete -----------------------------------------

    def write(self, fact_sentence: str, step: Optional[int] = None) -> int:
        enc = self.fact_encoder.encode_fact(fact_sentence)
        key = self._encode_key(enc.hidden)
        if self.mode == "kv":
            if enc.kv_layers is None:
                raise ValueError("kv mode requires encoder to return kv_layers")
            kv_layers, text = enc.kv_layers, None
        else:
            kv_layers, text = None, fact_sentence
        slot = Slot(
            slot_id=len(self.slots),
            active=True,
            version=1,
            created_step=step,
            updated_step=None,
            key=key,
            kv_layers=kv_layers,
            text=text,
            t_len=int(getattr(enc, "t_len", 0) or 0),
            nbytes=self._slot_nbytes(kv_layers, text),
            pooled=self._pooled_for(enc.hidden),
        )
        self.slots.append(slot)
        self.ops_log["create"] += 1
        return slot.slot_id

    def update(self, slot_id: int, new_sentence: str, step: Optional[int] = None) -> int:
        slot = self._get_active(slot_id)
        enc = self.fact_encoder.encode_fact(new_sentence)  # encode first, zero old second
        new_key = self._encode_key(enc.hidden)
        _zero_kv_layers(slot.kv_layers)
        if self.mode == "kv":
            if enc.kv_layers is None:
                raise ValueError("kv mode requires encoder to return kv_layers")
            slot.kv_layers, slot.text = enc.kv_layers, None
        else:
            slot.kv_layers, slot.text = None, new_sentence
        slot.key = new_key
        slot.pooled = self._pooled_for(enc.hidden)
        slot.t_len = int(getattr(enc, "t_len", 0) or 0)
        slot.nbytes = self._slot_nbytes(slot.kv_layers, slot.text)
        slot.version += 1
        slot.updated_step = step
        self.ops_log["update"] += 1
        return slot.version

    def delete(self, slot_id: int) -> bool:
        if slot_id < 0 or slot_id >= len(self.slots):
            return False
        slot = self.slots[slot_id]
        if not slot.active:
            return False
        _zero_kv_layers(slot.kv_layers)
        slot.active = False
        slot.kv_layers = {} if self.mode == "kv" else None
        slot.text = None
        slot.key = None
        if slot.pooled is not None:
            slot.pooled = [0.0] * len(slot.pooled)
            slot.pooled = None
        slot.nbytes = 0
        self.ops_log["delete"] += 1
        return True

    def _get_active(self, slot_id: int) -> Slot:
        if slot_id < 0 or slot_id >= len(self.slots) or not self.slots[slot_id].active:
            raise KeyError(f"slot {slot_id} is missing or deleted")
        return self.slots[slot_id]

    # -- retrieve / decide / read ----------------------------------------

    def retrieve(self, query_text: str, topk: int = 5) -> List[Dict]:
        active = [s for s in self.slots if s.active and s.key]
        if not active:
            return []
        hidden = self.query_encoder.encode_query(query_text)
        qkey = self._encode_key(hidden)
        scored = []
        for s in active:
            score = float(sum(a * b for a, b in zip(qkey, s.key)))
            scored.append({"slot_id": s.slot_id, "score": score, "addresser_score": score})
        scored.sort(key=lambda r: (-r["score"], r["slot_id"]))

        if self.reranker is not None:
            pool_n = min(len(scored), max(int(topk), self.rerank_topk))
            cand = scored[:pool_n]
            pooled_ok = all(self.slots[r["slot_id"]].pooled is not None for r in cand[:self.rerank_topk])
            if pooled_ok and cand:
                q_pooled = _mean_pool_list(hidden)
                head = cand[:self.rerank_topk]
                logits = self.reranker.score_pairs(
                    q_pooled, [self.slots[r["slot_id"]].pooled for r in head])
                for row, lg in zip(head, logits):
                    row["rerank_logit"] = float(lg)
                    row["score"] = float(lg)
                head_sorted = sorted(head, key=lambda r: (-r["score"], r["slot_id"]))
                scored = head_sorted + cand[self.rerank_topk:]

        top = scored[:topk]
        for i, row in enumerate(top):
            nxt = scored[i + 1]["score"] if i + 1 < len(scored) else 0.0
            row["margin_to_next"] = float(row["score"] - nxt)
        return top

    def decide(self, query_text: str, tau: float, delta: float = 0.0) -> Dict:
        ranked = self.retrieve(query_text, topk=2)
        if not ranked:
            return {"accepted": False, "reason": "empty_memory", "ranked": []}
        top = ranked[0]
        margin = top.get("margin_to_next", 0.0)
        accepted = top["score"] >= tau and margin >= delta
        return {
            "accepted": bool(accepted),
            "slot_id": top["slot_id"] if accepted else None,
            "top_score": top["score"],
            "margin": margin,
            "reason": "accepted" if accepted else ("below_tau" if top["score"] < tau else "below_margin"),
            "ranked": ranked,
        }

    def read(self, slot_id: int) -> Dict:
        slot = self._get_active(slot_id)
        if self.mode == "text":
            return {"type": "text", "slot_id": slot_id, "text": slot.text, "t_len": slot.t_len}
        if self.dequantize_fn is not None:
            kv_map = {}
            for li, pair in (slot.kv_layers or {}).items():
                kv_map[int(li)] = (self.dequantize_fn(pair["k"]), self.dequantize_fn(pair["v"]))
            return {"type": "kv", "slot_id": slot_id, "kv_map": kv_map, "t_len": slot.t_len}
        return {"type": "kv_raw", "slot_id": slot_id, "kv_layers": slot.kv_layers, "t_len": slot.t_len}

    # -- stats / checkpoint ----------------------------------------------

    def stats(self) -> Dict:
        active = [s for s in self.slots if s.active]
        return {
            "mode": self.mode,
            "total_slots": len(self.slots),
            "active_slots": len(active),
            "value_bytes": int(sum(s.nbytes for s in active)),
            "key_bytes_fp16_est": int(sum(len(s.key) * 2 for s in active if s.key)),
            "pooled_slots": int(sum(1 for s in active if s.pooled is not None)),
            "reranker": bool(self.reranker is not None),
            "ops_log": dict(self.ops_log),
        }

    def _slot_to_dict(self, s: Slot) -> Dict:
        return {
            "slot_id": s.slot_id, "active": s.active, "version": s.version,
            "created_step": s.created_step, "updated_step": s.updated_step,
            "key": s.key, "kv_layers": s.kv_layers, "text": s.text,
            "t_len": s.t_len, "nbytes": s.nbytes, "pooled": s.pooled,
        }

    def save_checkpoint(self, path: str, next_offset: Optional[int] = None, metadata: Optional[Dict] = None) -> str:
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        payload = {
            "format_version": 1,
            "mode": self.mode,
            "next_offset": next_offset,
            "metadata": metadata or {},
            "stats": self.stats(),
            "slots": [self._slot_to_dict(s) for s in self.slots],
        }
        try:
            import torch
            torch.save(payload, path)
        except Exception:
            with open(path, "wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    @classmethod
    def load_checkpoint(cls, path: str, fact_encoder, query_encoder, addresser, dequantize_fn=None,
                        reranker=None, rerank_topk: int = 10):
        payload = None
        try:
            import torch
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except Exception:
            with open(path, "rb") as f:
                payload = pickle.load(f)
        obj = cls(fact_encoder, query_encoder, addresser,
                  mode=payload.get("mode", "kv"), dequantize_fn=dequantize_fn,
                  reranker=reranker, rerank_topk=rerank_topk)
        obj.slots = []
        for row in payload.get("slots", []):
            kv = row.get("kv_layers") or {}
            # Normalize layer keys that may have been stringified by a round-trip.
            kv = {int(k): v for k, v in kv.items()}
            obj.slots.append(Slot(
                slot_id=int(row["slot_id"]),
                active=bool(row.get("active", True)),
                version=int(row.get("version", 1)),
                created_step=row.get("created_step"),
                updated_step=row.get("updated_step"),
                key=row.get("key"),
                kv_layers=kv if kv else row.get("kv_layers"),
                text=row.get("text"),
                t_len=int(row.get("t_len", 0)),
                nbytes=int(row.get("nbytes", 0)),
                pooled=row.get("pooled"),
            ))
        obj.ops_log = dict(payload.get("stats", {}).get("ops_log", obj.ops_log))
        return obj, payload.get("next_offset"), payload.get("metadata", {})


# ---------------------------------------------------------------------------
# Gemma adapter (real runs; imports are lazy so unit tests need no torch)
# ---------------------------------------------------------------------------

class GemmaFactEncoder:
    """Adapts s3_exp03_alias_2hop helpers: one forward gives the addresser
    hidden states and (for kv mode) the quantized KV layers."""

    def __init__(self, model, tok, device: str = "cuda:0", group_size: int = 32):
        self.model = model
        self.tok = tok
        self.device = device
        self.group_size = group_size
        self._helpers = None

    def _get_helpers(self):
        if self._helpers is None:
            from s3_exp03_alias_2hop import _make_torch_helpers
            self._helpers = _make_torch_helpers()
        return self._helpers

    def encode_fact(self, sentence: str) -> EncodedFact:
        import torch
        quantize_fn, _deq, extract_fn, _build, _concat = self._get_helpers()
        text = (sentence or "").strip()
        if not text.startswith("<bos>"):
            text = "<bos>" + text
        if not text.endswith("\n"):
            text += "\n"
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        with torch.no_grad():
            out = self.model.model(input_ids=ids, use_cache=True)
            hidden = out.last_hidden_state[0].detach().cpu()
            stored, kv_map = extract_fn(out.past_key_values)
            layers = {
                li: {"k": quantize_fn(kv_map[li][0].detach(), self.group_size),
                     "v": quantize_fn(kv_map[li][1].detach(), self.group_size)}
                for li in stored
            }
        t_len = int(ids.shape[1])
        del ids, out, kv_map
        return EncodedFact(hidden=hidden, kv_layers=layers, t_len=t_len)

    def encode_query(self, text: str):
        import torch
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        with torch.no_grad():
            out = self.model.model(input_ids=ids, use_cache=False)
            hidden = out.last_hidden_state[0].detach().cpu()
        del ids, out
        return hidden

    def dequantize_layers(self, layers: Dict, device: Optional[str] = None) -> Dict:
        _qf, dequantize_fn, _ex, _build, _concat = self._get_helpers()
        dev = device or self.device
        return {int(li): (dequantize_fn(pair["k"], device=dev),
                           dequantize_fn(pair["v"], device=dev))
                for li, pair in layers.items()}


def make_gemma_stream_memory(model_dir: str, addresser, mode: str = "kv", reranker=None, rerank_topk: int = 10):
    """Load Gemma-4 E2B-it (PLE-on-CPU) via the Season-3 loader and wire a
    StreamMemory.  Returns (memory, model, tok, stop_ids)."""
    from s3_exp03_alias_2hop import get_stop_ids, load_e2b_ple_cpu

    tok, model = load_e2b_ple_cpu(model_dir)
    encoder = GemmaFactEncoder(model, tok)
    dequantize_fn = None
    if mode == "kv":
        _qf, deq, _ex, _build, _concat = encoder._get_helpers()
        # read() passes a single K or V entry to dequantize_fn.
        dequantize_fn = lambda entry: deq(entry, device=encoder.device)  # noqa: E731
    memory = StreamMemory(encoder, encoder, addresser, mode=mode, dequantize_fn=dequantize_fn,
                          reranker=reranker, rerank_topk=rerank_topk)
    return memory, model, tok, get_stop_ids(tok)
