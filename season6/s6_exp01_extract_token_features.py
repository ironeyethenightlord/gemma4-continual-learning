# -*- coding: utf-8 -*-
"""S6 / S1 -- extract PER-TOKEN features for MaxSim.  Fixed epoch 120, k = 18 (S6_PREREG 6.4).

HARD-BOUND TO S4 (2026-12-28, after reading s4_stream_memory.GemmaFactEncoder)

    GemmaFactEncoder(model, tok, device='cuda:0', group_size=32)

    fact   encode_fact(sentence):
               text = "<bos>" + sentence.strip() + "\\n"
               ids  = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
               h    = model.model(input_ids=ids).last_hidden_state[0].detach().cpu()
           encode_fact defaults to use_cache=True with 4-bit KV quantisation. This
           script only needs `h`, so it replicates the four lines above with
           use_cache=False: bitwise-equal hidden states, without the KV
           quantisation cost and its VRAM.

    query  encode_query(q["text"]) -> [T, 1536], add_special_tokens=False,
           use_cache=False. Called directly; nothing replicated.

    No binding fallbacks. Sentence comes from rec["sentence"], query text from
    rec["text"]. A record missing its field is an error, not an inference.

WHY PER-TOKEN
    Every season so far froze a pooled head. The one hard number that survived is
    R@1 0.2934 vs R@10 0.7796 -- the right fact is nearly always in the top 10 but
    rarely at rank 1. That is pooled similarity throwing away WHICH token matched:

        score(q, d) = sum_{i in q} max_{j in d} q_i . d_j

    This script produces q_i and d_j and nothing else. No training, no selection,
    no test peeking.

WHY stream IS A SPLIT
    The S6 sibling-leakage gate is scored on checkpoint_step0600 against the
    stream memory, so `stream` must come out of the same encoder settings as
    train/val/test or the gate compares two feature spaces.

MODES
    --probe    ~5 s, no torch, no GPU. Resolves every path against the real
               folder, prints the JSONL schema and split histogram, greps S4's own
               sources, and prints the exact --smoke line.
    --smoke    = --run --limit 32. Shapes, lengths, exact truncation rate, go/no-go.
    --run      full extraction. Refuses to start without s1_probe.json or if row
               counts drifted since the probe.

    --fake-backend swaps the model for a hash encoder so the pipeline can be
    exercised with no torch. Pipeline test only; never for real numbers.

OUTPUT (results_s6/)
    s1_probe.json                    what the probe found
    s1_facts_tok.npz                 ids, lens, vecs(fp16), pre
    s1_queries_<split>_tok.npz       same, one per split
    s1_tokfeat_manifest.json         shape/dtype/provenance/ledger/binding

    npz, ragged: ids (N,) str | lens (N,) int32 | vecs (sum(lens), D) fp16 |
    pre (N,) int32 pre-cap length. Rows are L2-normalised.

TWO THINGS THE NUMBERS DEPEND ON
    * dim defaults to native (--proj-dim 0). A 128-d projection can always be
      applied offline later; one baked in now cannot be undone.
    * --max-tokens 22 is the ledger's slot budget (22 x 128 x 2 B = 5.5 KiB).
      Token counts include the "<bos>" and trailing newline that encode_fact adds,
      so they are 1-2 above the sentence's own length. Truncation is measured
      exactly (pre-cap length > cap) and reported per split.
"""

import argparse
import glob
import hashlib
import json
import math
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s6_paths import resolve, resolve_any, results_dir  # noqa: E402

DEFAULT_MODEL = r"F:\gemma4_E2B_it_textonly"
EXPECTED_SPLITS = ("train", "val", "test", "stream")
FACT_FIELD = "sentence"          # rec["sentence"] is what encode_fact takes
QUERY_FIELD = "text"             # q["text"] is what encode_query takes
ID_HINTS = ("id", "idx", "gold", "label", "split", "qtype", "type", "count", "n_")
S4_SOURCES = ("s4_stream_memory.py", "s4_exp02_extract_features.py", "s4_addresser.py",
              "s4_build_stream_v2.py")
GREP_PATTERNS = (
    "GemmaFactEncoder", "def encode_fact", "def encode_query", "use_cache",
    "<bos>", "add_special_tokens", "last_hidden_state", "group_size", "model_dir",
    "from_pretrained", "device_map", "dtype", "MAX_", "980", "slot",
)
# the four lines encode_fact performs, reproduced with use_cache=False
FACT_TEMPLATE = "<bos>%s\n"


# ---------------------------------------------------------------- small utils
def human(n):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024 or unit == "GiB":
            return "%.1f %s" % (n, unit) if unit != "B" else "%d B" % n
        n /= 1024.0


def sha256_file(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        left = limit
        while True:
            take = 1 << 20 if left is None else min(1 << 20, left)
            if take <= 0:
                break
            b = f.read(take)
            if not b:
                break
            h.update(b)
            if left is not None:
                left -= len(b)
    return h.hexdigest()


def pct(vals, q):
    if not len(vals):
        return 0.0
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[i]


def detect_split_field(rec):
    for k in ("split", "partition", "fold", "set"):
        if k in rec:
            return k
    return None


def detect_id_field(rec):
    for k in ("id", "fact_id", "qid", "query_id", "item_id", "key", "uid"):
        if k in rec:
            return k
    for k, v in rec.items():
        if isinstance(v, str) and k.endswith("_id"):
            return k
    return None


def field_text(rec, field, kind):
    """One named field, or a clean error. No joining, no inferring."""
    v = rec.get(field)
    if isinstance(v, str) and v.strip():
        return v
    raise SystemExit(
        "%s record has no usable %r field.\n  keys present: %s\n"
        "  pass --fact-text-field / --query-text-field if the name differs.\n"
        "  (S4 reads rec[%r] for facts and q[%r] for queries.)"
        % (kind, field, list(rec.keys()), FACT_FIELD, QUERY_FIELD))


# ---------------------------------------------------------------- jsonl scan
class Scan(object):
    def __init__(self, path, kind="fact", field="", max_rows=0):
        self.path = path
        self.kind = kind
        self.field = field
        self.n = 0
        self.keys = []
        self.first = []
        self.splits = {}
        self.split_field = None
        self.id_field = None
        self.bad = 0
        self.field_ok = None
        self._run(max_rows)

    def _run(self, max_rows):
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    self.bad += 1
                    continue
                self.n += 1
                if not self.keys:
                    self.keys = list(rec.keys())
                    self.split_field = detect_split_field(rec)
                    self.id_field = detect_id_field(rec)
                    v = rec.get(self.field)
                    self.field_ok = isinstance(v, str) and bool(v.strip())
                if len(self.first) < 3:
                    self.first.append(rec)
                sf = self.split_field
                sp = rec.get(sf, "<none>") if sf else "<no split field>"
                self.splits[sp] = self.splits.get(sp, 0) + 1

    def iter_records(self):
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except ValueError:
                        continue


def print_scan(sc):
    print("  file       : %s" % sc.path)
    print("  bytes      : %s   sha256[:16] %s"
          % (human(os.path.getsize(sc.path)), sha256_file(sc.path, 1 << 16)[:16]))
    print("  rows       : %d%s" % (sc.n, ("   (bad json: %d)" % sc.bad) if sc.bad else ""))
    print("  id field   : %r    split field: %r" % (sc.id_field, sc.split_field))
    print("  keys       : %s" % ", ".join(sc.keys))
    if sc.splits:
        print("  splits     : %s" % ", ".join("%s=%d" % kv for kv in sorted(sc.splits.items())))
    for i, r in enumerate(sc.first):
        txt = json.dumps(r, ensure_ascii=False)
        print("  sample[%d]  : %s%s" % (i, txt[:220], " ..." if len(txt) > 220 else ""))
    print("  text field : %r  -> %s" % (sc.field,
                                        "present" if sc.field_ok else "MISSING -- will not run"))


def grep_source(path, patterns):
    hits = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f, 1):
                low = line.lower()
                if any(p.lower() in low for p in patterns):
                    hits.append((i, line.rstrip()[:150]))
    except OSError:
        return []
    return hits


def inspect_model_dir(d):
    out = {"dir": d, "exists": os.path.isdir(d), "files": [], "bytes": 0, "config": None}
    if not out["exists"]:
        return out
    for e in os.scandir(d):
        if e.is_file():
            sz = e.stat().st_size
            out["files"].append({"name": e.name, "bytes": sz})
            out["bytes"] += sz
    for name in ("config.json", "text_config.json"):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            try:
                with open(p, encoding="utf-8") as f:
                    c = json.load(f)
                inner = c.get("text_config", c)
                out["config"] = out["config"] or {}
                out["config"].update({
                    "hidden_size": inner.get("hidden_size"),
                    "num_hidden_layers": inner.get("num_hidden_layers"),
                    "vocab_size": inner.get("vocab_size"),
                    "model_type": c.get("model_type"),
                    "architectures": c.get("architectures"),
                })
            except ValueError:
                pass
    return out


# ---------------------------------------------------------------- encoders
# The PLE-on-CPU layout is NOT re-implemented here. G:\ has 6 GB of VRAM and
# Gemma 4 E2B with the per-layer embeddings resident simply does not fit, which
# is why S4 loads it its own way. `model.to(device)` is exactly the wrong move
# and it is gone. The loader is called out of S4's own module instead.
S4_LIB_MODULES = ("s4_stream_memory",)   # library only; see _s4_modules
LOADER_NAMES = ("load_model_and_tok", "load_encoder", "load_model", "build_encoder",
                "build_model", "get_encoder", "get_model", "load_gemma",
                "load_backbone", "make_encoder", "create_encoder", "init_model",
                "_load_model", "load_model_for_features", "load")


_IMPORT_FAILURES = []


def _s4_modules(preferred="", verbose=False):
    """Import S4's library module.

    s4_exp02_extract_features.py is NOT imported by default: it is a script, so
    importing it runs its top level, which may load the model or start an
    extraction. If the PLE-on-CPU loader lives there, name it explicitly with
    --loader-module and accept that side effect.
    """
    import importlib
    names = ([preferred] if preferred else []) + list(S4_LIB_MODULES)
    out = []
    for n in names:
        try:
            out.append(importlib.import_module(n))
        except Exception as e:
            msg = "import %s failed: %s" % (n, str(e)[:120])
            if msg not in _IMPORT_FAILURES:
                _IMPORT_FAILURES.append(msg)
            if verbose:
                print("  [loader] " + msg)
    if preferred:
        print("  [loader] NOTE: %r was imported on request; if it is a script, its "
              "top-level code ran." % preferred)
    return out


def _print_loaders(preferred=""):
    """Show every callable S4 exposes, so a missing name costs one line, not a run."""
    import inspect
    print("=" * 100)
    print("S4 LOADERS  (PLE-on-CPU lives in these functions; this script calls them)")
    print("=" * 100)
    for m in _s4_modules(preferred, verbose=True):
        path = getattr(m, "__file__", "?")
        print("\n--- %s\n    %s" % (m.__name__, path))
        fns = []
        for name, obj in vars(m).items():
            if name.startswith("__") or not callable(obj):
                continue
            if inspect.isclass(obj):
                fns.append("  class %-28s %s" % (name, inspect.signature(obj.__init__)))
            elif inspect.isfunction(obj):
                fns.append("  def   %-28s %s" % (name, inspect.signature(obj)))
        for line in fns:
            print(line)
        for pat in ("cpu", "embed_tokens", "device_map", "to(", "max_memory",
                    "offload", "quantiz"):
            for i, ln in enumerate(open(path, encoding="utf-8", errors="replace"), 1):
                if pat in ln:
                    print("   %5d | %s" % (i, ln.rstrip()[:140]))
    return 0


def _is_model(o):
    """nn.Module if torch is importable, plus duck-typing that survives any version."""
    try:
        from torch import nn
        if isinstance(o, nn.Module):
            return True
    except Exception:
        pass
    return any(hasattr(o, k) for k in ("forward", "parameters", "named_parameters"))


def _is_tok(o):
    if _is_model(o):
        return False
    return (any(hasattr(o, k) for k in ("encode", "decode", "convert_tokens_to_ids"))
            or callable(o))


def _probe_tok(tok):
    """Does this object behave like a tokenizer? One call on a one-character string."""
    try:
        out = tok("x", return_tensors="pt", add_special_tokens=False)
    except Exception as e:
        return False, "%s: %s" % (type(e).__name__, str(e)[:90])
    if hasattr(out, "input_ids"):
        return True, ""
    if isinstance(out, dict) and "input_ids" in out:
        return True, ""
    return False, "returned %r, no input_ids" % (type(out),)


def _order_model_tok(a, b):
    """Do not assume the loader returns (model, tok). load_e2b_ple_cpu returns (tok, model)."""
    am, bm = _is_model(a), _is_model(b)
    if am and not bm:
        return a, b, "as-returned (model, tok)"
    if bm and not am:
        return b, a, "REORDERED -- loader returned (tok, model)"
    # both or neither look like a model: settle it by using the tokenizer
    ok_a, err_a = _probe_tok(a)
    ok_b, err_b = _probe_tok(b)
    if ok_a and not ok_b:
        return b, a, "REORDERED by tokenizer probe -- loader returned (tok, model)"
    if ok_b and not ok_a:
        return a, b, "as-returned by tokenizer probe (model, tok)"
    raise SystemExit(
        "cannot tell which of the two returned objects is the tokenizer.\n"
        "  first : %r  (tokenizer probe: %s)\n"
        "  second: %r  (tokenizer probe: %s)\n"
        "  pass --loader-func for a loader that returns an unambiguous pair."
        % (type(a), err_a or "ok", type(b), err_b or "ok"))


def load_via_s4(model_dir, device, preferred_module="", preferred_func=""):
    """Call S4's own loader. No from_pretrained here, no .to(device) here.

    Returns (model, tok, where). `where` names the exact function used, and it
    lands in the manifest so a later reader can tell which loading path produced
    the features.
    """
    import inspect
    mods = _s4_modules(preferred_module)
    if not mods:
        raise SystemExit(
            "cannot import s4_stream_memory.\n"
            "  This script deliberately does NOT load the model itself: 6 GB of VRAM\n"
            "  and Gemma 4 E2B with resident PLE needs S4's loader.\n"
            "  Put s4_stream_memory.py next to this script, or point at another module\n"
            "  with --loader-module / --loader-func.")

    cands = []
    if preferred_func:
        for m in mods:
            fn = getattr(m, preferred_func, None)
            if callable(fn):
                cands.append((m, preferred_func, fn))
    else:
        for m in mods:
            for name in LOADER_NAMES:
                fn = getattr(m, name, None)
                if callable(fn) and not inspect.isclass(fn):
                    cands.append((m, name, fn))
        if not cands:                      # e.g. load_e2b_ple_cpu
            for m in mods:
                for name, fn in vars(m).items():
                    if name.startswith("_") or not inspect.isfunction(fn):
                        continue
                    if not name.startswith(("load", "build", "make", "get", "init")):
                        continue
                    try:
                        ps = inspect.signature(fn).parameters
                    except (TypeError, ValueError):
                        continue
                    if any(k in ps for k in ("model_dir", "model_path", "path",
                                             "model_name_or_path", "ckpt")):
                        cands.append((m, name, fn))

    tried = []
    for m, name, fn in cands:
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            params = {}
        kw = {}
        for keys, val in ((("model_dir", "model_path", "path", "model_name_or_path",
                            "model", "checkpoint_dir", "ckpt"), model_dir),
                          (("device", "dev"), device)):
            for k in keys:
                if k in params:
                    kw[k] = val
                    break
        try:
            got = fn(**kw)
        except Exception as e:
            tried.append("%s.%s(%s) -> %s: %s"
                         % (m.__name__, name, ", ".join(sorted(kw)), type(e).__name__,
                            str(e)[:140]))
            continue
        model = tok = enc = None
        order = ""
        if isinstance(got, tuple) and len(got) >= 2:
            model, tok, order = _order_model_tok(got[0], got[1])
        elif isinstance(got, dict):
            model = got.get("model")
            tok = got.get("tok") or got.get("tokenizer")
            order = "dict keys"
        elif got is not None:
            if hasattr(got, "encode_query"):
                enc = got
                model = getattr(got, "model", None)
                tok = getattr(got, "tok", getattr(got, "tokenizer", None))
            else:
                model = getattr(got, "model", None)
                tok = getattr(got, "tok", getattr(got, "tokenizer", None))
        if enc is not None or (model is not None and tok is not None):
            where = "%s.%s(%s)" % (m.__name__, name, ", ".join(sorted(kw)) or "no args")
            print("  [loader] %s" % where)
            if order:
                print("  [loader] order: %s" % order)
                if "REORDER" in order:
                    print("  [loader] the loader returns (tok, model); unpacking accordingly")
            if model is not None and tok is not None:
                ok, err = _probe_tok(tok)
                if not ok:
                    raise SystemExit(
                        "the object taken as the tokenizer does not tokenize: %s\n"
                        "  (this is the failure that surfaces as "
                        "'must be Tensor, not str' deep inside the encoder)" % err)
            if enc is not None:
                print("  [loader] returned a ready encoder, GemmaFactEncoder not rebuilt")
            return model, tok, where + (" [%s]" % order if order else ""), enc
        tried.append("%s.%s -> returned %r (no model/tok)" % (m.__name__, name, type(got)))

    print("  [loader] no usable loader found. Tried:")
    for t in tried:
        print("    " + t)
    for f in _IMPORT_FAILURES:
        print("  [loader] " + f)
    _print_loaders(preferred_module)
    raise SystemExit(
        "\nCould not get (model, tok) out of S4. Point at the right function with\n"
        "  --loader-module s4_stream_memory --loader-func <name>\n"
        "and re-run. The list above is every callable S4 exposes.")


class S4Encoder(object):
    """Hard-bound. Facts replicate encode_fact with use_cache=False; queries delegate."""

    def __init__(self, model_dir, device, group_size=32, loader_module="",
                 loader_func=""):
        import importlib
        mods = _s4_modules(loader_module)
        if not mods:
            raise SystemExit("cannot import s4_stream_memory")
        self.model, self.tok, where, ready = load_via_s4(
            model_dir, device, loader_module, loader_func)
        self.device = device
        self.torch = __import__("torch")
        if ready is not None:
            self.inner = ready
        else:
            C = None
            for m in mods:
                C = getattr(m, "GemmaFactEncoder", None)
                if C is not None:
                    break
            if C is None:
                raise SystemExit("no GemmaFactEncoder in S4's modules")
            print("  [s4] GemmaFactEncoder(model, tok, device=%r, group_size=%r)"
                  % (device, group_size))
            self.inner = C(self.model, self.tok, device=device, group_size=group_size)
        self.binding = {
            "facts": "replicated encode_fact body, use_cache=False (bitwise equal, "
                     "no 4-bit KV quantisation)",
            "queries": "GemmaFactEncoder.encode_query(text)",
            "fact_template": repr(FACT_TEMPLATE),
            "device": str(self.device), "group_size": group_size,
            "use_cache": False, "model_loader": where,
        }
        self._use_cache_kw = True

    def _inner_forward(self, ids):
        """model.model(input_ids=...), use_cache=False.

        The kwarg is passed only while the model accepts it. If a given
        transformers build rejects it, it is dropped once and recorded -- hidden
        states are unaffected either way, but leaving use_cache at its default
        would allocate a KV cache we have no use for, which is the whole cost
        this path exists to avoid.
        """
        kw = {"input_ids": ids}
        if self._use_cache_kw:
            kw["use_cache"] = False
        try:
            return self.model.model(**kw)
        except TypeError as e:
            if self._use_cache_kw and "use_cache" in str(e):
                self._use_cache_kw = False
                self.binding["use_cache"] = "kwarg rejected by model.model, omitted"
                return self.model.model(input_ids=ids)
            raise

    def _fact_hidden(self, sentence):
        torch = self.torch
        text = FACT_TEMPLATE % sentence.strip()
        try:
            enc = self.tok(text, return_tensors="pt", add_special_tokens=False)
        except TypeError as e:
            if "Tensor" in str(e):
                raise SystemExit(
                    "self.tok(...) raised %r.\n"
                    "  That is a MODEL being called with a string: the loader's\n"
                    "  return order was not what this script assumed. The order\n"
                    "  check should have caught it -- run with --print-loaders and\n"
                    "  pass --loader-func explicitly." % str(e)[:120])
            raise
        ids = enc.input_ids.to(self.device)
        with torch.inference_mode():
            o = self._inner_forward(ids)
            h = o.last_hidden_state[0]
        return h.detach().float().cpu().numpy()

    def _query_hidden(self, text):
        import numpy as np
        h = self.inner.encode_query(text)
        if hasattr(h, "detach"):
            h = h.detach().float().cpu().numpy()
        a = np.asarray(h, dtype="float32")
        while a.ndim > 2 and a.shape[0] == 1:
            a = a[0]
        if a.ndim != 2:
            raise SystemExit("encode_query(%r) gave shape %s, expected [T, D]"
                             % (text[:40], a.shape))
        return a

    def encode(self, items, max_tokens, is_query=False, batch_size=8):
        import numpy as np
        outs, lens, pre = [], [], []
        for it in items:
            h = self._query_hidden(it) if is_query else self._fact_hidden(it)
            t = h.shape[0]
            pre.append(t)
            if max_tokens and t > max_tokens:
                h = h[:max_tokens]
            n = np.linalg.norm(h, axis=1, keepdims=True)
            n[n == 0] = 1.0
            outs.append((h / n).astype("float16"))
            lens.append(h.shape[0])
        return (np.concatenate(outs, 0), np.asarray(lens, "int32"),
                outs[0].shape[1] if outs else 0, np.asarray(pre, "int32"))


class BuiltinEncoder(object):
    """Independent forward, kept only as --encoder builtin for an A/B of the inputs."""

    def __init__(self, model_dir, device, layer, add_special, loader_module="",
                 loader_func=""):
        self.model, self.tok, where, _ready = load_via_s4(
            model_dir, device, loader_module, loader_func)
        self.device = device
        self.torch = __import__("torch")
        self.layer = layer
        self.add_special = add_special
        self.binding = {"facts": "builtin forward, hidden_states[%d]" % layer,
                        "queries": "same", "device": str(device),
                        "model_loader": where}

    def encode(self, items, max_tokens, is_query=False, batch_size=8):
        import numpy as np
        torch = self.torch
        outs, lens, pre = [], [], []
        for i in range(0, len(items), batch_size):
            chunk = items[i:i + batch_size]
            if not is_query:
                chunk = [FACT_TEMPLATE % s.strip() for s in chunk]
            enc = self.tok(chunk, return_tensors="pt", padding=True, truncation=True,
                           max_length=max_tokens, add_special_tokens=self.add_special)
            mask = enc["attention_mask"]
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.inference_mode():
                o = self.model(**enc, output_hidden_states=True, use_cache=False)
                h = o.hidden_states[self.layer]
            h = h.float().cpu().numpy()
            m = mask.cpu().numpy()
            for b in range(h.shape[0]):
                keep = int(m[b].sum())
                v = h[b, :keep, :]
                n = np.linalg.norm(v, axis=1, keepdims=True)
                n[n == 0] = 1.0
                outs.append((v / n).astype("float16"))
                lens.append(keep)
                pre.append(keep)
        return (np.concatenate(outs, 0), np.asarray(lens, "int32"),
                outs[0].shape[1] if outs else 0, np.asarray(pre, "int32"))


class FakeEncoder(object):
    """Deterministic hash encoder for pipeline tests. Not for real numbers."""

    def __init__(self, dim=64):
        self.dim = dim
        self.binding = {"facts": "fake", "queries": "fake"}

    def encode(self, items, max_tokens, is_query=False, batch_size=8):
        import numpy as np
        rows, lens = [], []
        for t in items:
            toks = (t or "").split()[:max_tokens] or [""]
            for j, tok in enumerate(toks):
                h = hashlib.sha256(("%s|%d" % (tok, j)).encode("utf-8")).digest()
                v = np.frombuffer((h * (self.dim // 32 + 1))[:self.dim], dtype=np.uint8)
                v = v.astype("float32") - 127.5
                rows.append(v / (float(np.linalg.norm(v)) or 1.0))
            lens.append(len(toks))
        lens = np.asarray(lens, "int32")
        return np.asarray(rows, dtype="float16"), lens, self.dim, lens.copy()


# ---------------------------------------------------------------- probe
def probe(args):
    print("=" * 100)
    print("S1 PROBE   cwd=%s" % os.getcwd())
    print("=" * 100)
    apex = resolve("s4_exp02_train_addresser.py", required=False)
    anchor = os.path.dirname(apex) if apex else None
    print("\n[0] PATHS  (each resolved independently; anchor=%s)" % (anchor or "none"))

    found = {}
    for name, req in (("s4_exp02_train_addresser.py", True),
                      ("s4_stream_memory.py", True),
                      ("s4_facts_aug.jsonl", False),
                      ("s4_facts.jsonl", False),
                      ("s4_queries.jsonl", True),
                      ("exp02_features_aug_meta.json", False),
                      ("s4_build_stream_v2.py", False),
                      ("s4_addresser.py", False)):
        p = resolve(name, required=False, anchor=anchor)
        found[name] = p
        if p:
            st = os.stat(p)
            print("  OK    %-34s %-10s %s"
                  % (name, human(st.st_size),
                     time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime))))
        else:
            print("  MISS  %-34s %s" % (name, "REQUIRED" if req else "(optional)"))

    facts_path = found["s4_facts_aug.jsonl"] or found["s4_facts.jsonl"]
    queries_path = found["s4_queries.jsonl"]
    if not facts_path or not queries_path:
        raise SystemExit("facts or queries jsonl not found -- set S6_DATA_DIR")

    print("\n[1] FACTS")
    facts = Scan(facts_path, kind="fact", field=args.fact_text_field)
    print_scan(facts)

    print("\n[2] QUERIES")
    queries = Scan(queries_path, kind="query", field=args.query_text_field)
    print_scan(queries)

    missing = [s for s in EXPECTED_SPLITS if s not in queries.splits]
    print("\n  split check : %s" % ("all of %s present" % (EXPECTED_SPLITS,)
                                    if not missing else "MISSING %s" % missing))
    if missing:
        print("  !! the S6 sibling gate is scored on checkpoint_step0600 against")
        print("     the stream split. Do not extract until stream is located.")

    print("\n[3] S4 SOURCES  (what this script is hard-bound to)")
    for src in S4_SOURCES:
        p = found.get(src) or resolve(src, required=False, anchor=anchor)
        if not p:
            continue
        hits = grep_source(p, GREP_PATTERNS)
        print("\n  --- %s  (%d hits)" % (os.path.basename(p), len(hits)))
        for ln, line in hits[:30]:
            print("   %5d | %s" % (ln, line))
        if len(hits) > 30:
            print("   ... %d more" % (len(hits) - 30))

    print("\n[4] MODEL DIR")
    mi = inspect_model_dir(args.model_dir)
    print("  dir     : %s   exists=%s   total=%s"
          % (mi["dir"], mi["exists"], human(mi["bytes"])))
    if mi["config"]:
        for k, v in mi["config"].items():
            print("  %-20s: %s" % (k, v))
    if not mi["exists"]:
        print("  !! pass the real folder with --model-dir")

    print("\n[5] STREAM CANDIDATES")
    seen = set()
    for root in {os.getcwd(), anchor or os.getcwd()}:
        for pat in ("*stream*", "*slot*"):
            for p in glob.glob(os.path.join(root, pat))[:20]:
                if os.path.isfile(p):
                    seen.add(p)
            for sub in ("season4/data", "results_s4", "results_s5"):
                for p in glob.glob(os.path.join(root, sub, pat))[:20]:
                    if os.path.isfile(p):
                        seen.add(p)
    for p in sorted(seen)[:40]:
        print("  %-10s %s" % (human(os.path.getsize(p)), p))
    if not seen:
        print("  (none -- stream data may need s4_build_stream_v2.py to rebuild)")

    cmd = ('python s6_exp01_extract_token_features.py --smoke --splits %s '
           '--model-dir "%s"' % (",".join(EXPECTED_SPLITS), args.model_dir))
    print("\n[6] SMOKE LINE")
    print("  " + cmd)

    bad = 0
    if missing:
        bad += 1
    if not mi["exists"]:
        bad += 1
    if not facts.field_ok:
        bad += 1
    if not queries.field_ok:
        bad += 1
    if not found.get("s4_stream_memory.py"):
        bad += 1

    out = os.path.join(results_dir(), "s1_probe.json")
    payload = {
        "when": time.strftime("%Y-%m-%d %H:%M:%S"), "cwd": os.getcwd(), "anchor": anchor,
        "paths": found,
        "facts": {"path": facts.path, "rows": facts.n, "keys": facts.keys,
                  "id_field": facts.id_field, "split_field": facts.split_field,
                  "splits": facts.splits, "text_field": args.fact_text_field,
                  "field_ok": facts.field_ok,
                  "sha256_16k": sha256_file(facts.path, 1 << 16)},
        "queries": {"path": queries.path, "rows": queries.n, "keys": queries.keys,
                    "id_field": queries.id_field, "split_field": queries.split_field,
                    "splits": queries.splits, "text_field": args.query_text_field,
                    "field_ok": queries.field_ok,
                    "sha256_16k": sha256_file(queries.path, 1 << 16)},
        "missing_splits": missing, "model": mi, "smoke_line": cmd,
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("\n[saved] %s" % out)
    print("\nPROBE %s" % ("OK -- run the smoke line" if not bad
                          else "INCOMPLETE (%d issue(s)) -- fix first" % bad))
    return 0 if not bad else 2


# ---------------------------------------------------------------- extraction
def shard_path(d, name, k):
    return os.path.join(d, "%s_shard%03d.npz" % (name, k))


def _project(vecs, dim):
    import numpy as np
    rs = np.random.RandomState(20261228)
    m = rs.randn(vecs.shape[1], dim).astype("float32") / (vecs.shape[1] ** 0.5)
    q, _ = np.linalg.qr(m)
    out = vecs.astype("float32") @ q[:, :dim].astype("float32")
    n = np.linalg.norm(out, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (out / n).astype("float16")


def extract_split(name, ids, items, enc, args, out_dir, resume):
    import numpy as np
    n = len(items)
    if n == 0:
        print("  [%s] empty, skipped" % name)
        return None
    is_query = name.startswith("s1_queries")
    max_tok = args.max_query_tokens if is_query else args.max_tokens
    final = os.path.join(out_dir, "%s.npz" % name)
    if resume and os.path.isfile(final):
        with np.load(final, allow_pickle=True) as z:
            zz = dict((k, z[k]) for k in z.files)
        if len(zz["ids"]) == n:
            l0, pre0 = zz["lens"], zz.get("pre", zz["lens"])
            print("  [%s] resume: reusing %s (rows=%d)" % (name, final, n))
            return {"file": final, "rows": int(len(zz["ids"])), "tokens": int(l0.sum()),
                    "dim": int(zz["vecs"].shape[1]), "mean_len": float(l0.mean()),
                    "max_len": int(l0.max()), "p50": int(pct(list(l0), .5)),
                    "p90": int(pct(list(l0), .9)), "p99": int(pct(list(l0), .99)),
                    "cap": max_tok, "trunc_pct": float((pre0 > max_tok).mean()),
                    "pre_p50": int(pct(list(pre0), .5)),
                    "pre_p90": int(pct(list(pre0), .9)),
                    "pre_p99": int(pct(list(pre0), .99)), "pre_max": int(pre0.max()),
                    "bytes": os.path.getsize(final)}
        print("  [%s] resume: %s has %d rows, expected %d -- re-extracting"
              % (name, final, len(zz["ids"]), n))

    n_shards = int(math.ceil(n / float(args.shard_size)))
    t0 = time.time()
    for k in range(n_shards):
        sp = shard_path(out_dir, name, k)
        if resume and os.path.isfile(sp):
            continue
        lo, hi = k * args.shard_size, min(n, (k + 1) * args.shard_size)
        vecs, lens, dim, pre = enc.encode(items[lo:hi], max_tok, is_query=is_query)
        np.savez(sp, ids=np.asarray(ids[lo:hi], dtype=object).astype("U"),
                 lens=lens, vecs=vecs, pre=pre)
        el = time.time() - t0
        done = hi
        rate = done / el if el > 0 else 0
        print("  [%s] shard %d/%d  rows %d..%d  dim=%d  %.1f item/s  eta %.0fs"
              % (name, k + 1, n_shards, lo, hi, dim, rate,
                 (n - hi) / rate if rate else 0))

    parts = []
    for k in range(n_shards):
        with np.load(shard_path(out_dir, name, k), allow_pickle=True) as z:
            parts.append((z["ids"], z["lens"], z["vecs"], z["pre"]))
    all_ids = np.concatenate([p[0] for p in parts])
    all_lens = np.concatenate([p[1] for p in parts])
    all_vecs = np.concatenate([p[2] for p in parts], 0)
    all_pre = np.concatenate([p[3] for p in parts])
    if args.proj_dim > 0:
        all_vecs = _project(all_vecs, args.proj_dim)
    np.savez(final, ids=all_ids, lens=all_lens, vecs=all_vecs, pre=all_pre)
    if not args.keep_shards:
        for k in range(n_shards):
            try:
                os.remove(shard_path(out_dir, name, k))
            except OSError:
                pass
    trunc = float((all_pre > max_tok).mean())
    print("  [%s] wrote %s  %s  rows=%d tokens=%d dim=%d  "
          "len p50/p99/max=%d/%d/%d  truncated %.1f%%  %.1fs"
          % (name, final, human(os.path.getsize(final)), len(all_ids),
             int(all_lens.sum()), all_vecs.shape[1],
             int(pct(list(all_pre), .5)), int(pct(list(all_pre), .99)),
             int(all_pre.max()), trunc * 100, time.time() - t0))
    return {"file": final, "rows": int(len(all_ids)), "tokens": int(all_lens.sum()),
            "dim": int(all_vecs.shape[1]), "mean_len": float(all_lens.mean()),
            "max_len": int(all_lens.max()), "p50": int(pct(list(all_lens), .5)),
            "p90": int(pct(list(all_lens), .9)), "p99": int(pct(list(all_lens), .99)),
            "cap": max_tok, "trunc_pct": trunc,
            "pre_p50": int(pct(list(all_pre), .5)), "pre_p90": int(pct(list(all_pre), .9)),
            "pre_p99": int(pct(list(all_pre), .99)), "pre_max": int(all_pre.max()),
            "bytes": os.path.getsize(final)}


def selfcheck(entry, enc, args, items, sample=3, cap=None, is_query=False):
    import numpy as np
    problems = []
    with np.load(entry["file"], allow_pickle=True) as z:
        ids, lens, vecs = z["ids"], z["lens"], z["vecs"]
    if len(ids) != entry["rows"]:
        problems.append("ids/lens length mismatch")
    if int(lens.sum()) != vecs.shape[0]:
        problems.append("lens.sum() != vecs rows")
    if len(set(map(str, ids))) != len(ids):
        problems.append("duplicate ids")
    v32 = vecs.astype("float32")
    if not np.isfinite(v32).all():
        problems.append("NaN/Inf in vecs")
    norms = np.linalg.norm(v32[:2000], axis=1)
    if abs(float(norms.mean()) - 1.0) > 1e-2:
        problems.append("unit norm off: mean %.4f" % norms.mean())
    if sample and items:
        v2, _, _, _ = enc.encode(items[:sample], cap or args.max_tokens, is_query=is_query)
        n1 = int(lens[:sample].sum())
        if np.array_equal(v2, vecs[:n1]):
            det = "identical"
        else:
            d = float(np.abs(v2.astype("float32") - v2[:n1].astype("float32")).max()) \
                if v2.shape[0] >= n1 else float("nan")
            det = "differs (max |d| = %.3g)" % d
            problems.append("re-extraction not bitwise identical")
    else:
        det = "skipped"
    return problems, det


def ledger(entries, dim, n_slots):
    print("\n[5] LEDGER  (bytes and MACs, so S3/S5 gates are argued before training)")
    print("  %-24s %-7s %-8s %-5s %-5s %-5s %-5s %-12s %s"
          % ("split", "rows", "tokens", "p50", "p90", "p99", "cap",
             "B/slot@dim", "B/slot@128"))
    for name, e in entries.items():
        if not e:
            continue
        b_native = e["mean_len"] * dim * 2
        b_128 = e["mean_len"] * 128 * 2
        print("  %-24s %-7d %-8d %-5d %-5d %-5d %-5d %-12s %s"
              % (name, e["rows"], e["tokens"], e["p50"], e["p90"], e["p99"], e["cap"],
                 human(b_native), human(b_128)))
    doc = entries.get("s1_facts_tok")
    if not doc:
        return
    qk = [k for k in entries if k.startswith("s1_queries_")]
    mean_q = statistics.fmean([entries[k]["mean_len"] for k in qk]) if qk else 32.0
    md = doc["mean_len"]
    for tag, d in (("native dim %d" % dim, dim), ("projected 128", 128)):
        print("\n  %-16s : %.1f KiB/slot  ->  %s for %d slots"
              % (tag, md * d * 2 / 1024.0, human(md * d * 2 * n_slots), n_slots))
    print("  MaxSim MAC/query at %d slots, %.1f doc tok x %.1f query tok:"
          % (n_slots, md, mean_q))
    print("    native dim %d : %.1f M MAC" % (dim, n_slots * md * mean_q * dim / 1e6))
    print("    projected 128: %.1f M MAC" % (n_slots * md * mean_q * 128 / 1e6))
    print("  (S5 gate: bytes <= 12 MiB, p50 <= +20 ms, VRAM <= 4.6 GiB -- measure)")

    print("\n  TRUNCATION  (token counts include the <bos> and trailing newline)")
    for name, e in entries.items():
        if not e:
            continue
        flag = "  <-- tail is being cut" if e["trunc_pct"] > 0.02 else ""
        print("    %-24s pre-cap p50=%-3d p99=%-3d max=%-4d cap=%-3d  truncated %5.1f%%%s"
              % (name, e["pre_p50"], e["pre_p99"], e["pre_max"], e["cap"],
                 e["trunc_pct"] * 100, flag))


def run(args):
    import numpy as np
    out_dir = results_dir()
    probe_path = os.path.join(out_dir, "s1_probe.json")
    meta = {}
    if os.path.isfile(probe_path):
        with open(probe_path, encoding="utf-8") as f:
            meta = json.load(f)
        print("[probe] using %s (%s)" % (probe_path, meta.get("when")))
    elif not args.fake_backend:
        raise SystemExit("No s1_probe.json in %s.\n  Run --probe first." % out_dir)

    apex = resolve("s4_exp02_train_addresser.py", required=False)
    anchor = os.path.dirname(apex) if apex else None
    facts_path = (resolve("s4_facts_aug.jsonl", anchor=anchor)
                  or resolve("s4_facts.jsonl", anchor=anchor))
    queries_path = resolve("s4_queries.jsonl", anchor=anchor)
    if not facts_path or not queries_path:
        raise SystemExit("facts/queries jsonl not found -- run --probe")

    print("=" * 100)
    print("S1 EXTRACT   facts=%s" % facts_path)
    print("             queries=%s" % queries_path)
    print("             encoder=%s  fake=%s  max_tokens=%d  max_query_tokens=%d"
          % (args.encoder, args.fake_backend, args.max_tokens, args.max_query_tokens))
    print("=" * 100)

    facts = Scan(facts_path, kind="fact", field=args.fact_text_field)
    queries = Scan(queries_path, kind="query", field=args.query_text_field)
    if meta:
        for tag, sc in (("facts", facts), ("queries", queries)):
            old = (meta.get(tag) or {}).get("rows")
            if old and old != sc.n:
                raise SystemExit("row count drift in %s: probe %d, now %d -- re-run --probe"
                                 % (tag, old, sc.n))
        print("[probe] row counts match (%d facts, %d queries)" % (facts.n, queries.n))

    splits_wanted = [s.strip() for s in args.splits.split(",") if s.strip()]
    missing = [s for s in splits_wanted if s not in queries.splits]
    if missing:
        raise SystemExit("requested splits not present: %s\n  present: %s"
                         % (missing, sorted(queries.splits)))

    # ---- collect, one pass
    def collect(path, scan, field, want, kind):
        buckets = {}
        for rec in scan.iter_records():
            sp = rec.get(scan.split_field, "<all>") if scan.split_field else "<all>"
            if want is not None and sp not in want:
                continue
            b = buckets.setdefault(sp, {"ids": [], "items": [], "raw": []})
            if args.limit and len(b["items"]) >= args.limit:
                continue
            b["ids"].append(str(rec.get(scan.id_field)))
            b["items"].append(field_text(rec, field, kind))
            b["raw"].append(rec)
        return buckets

    fb = collect(facts_path, facts, args.fact_text_field, None, "fact")
    fact_ids = [i for sp in sorted(fb) for i in fb[sp]["ids"]]
    fact_items = [i for sp in sorted(fb) for i in fb[sp]["items"]]
    print("\nfacts: %d rows across %s" % (len(fact_items), sorted(fb)))

    qb = collect(queries_path, queries, args.query_text_field, set(splits_wanted), "query")
    for sp in splits_wanted:
        print("queries[%-7s]: %d rows" % (sp, len(qb.get(sp, {"items": []})["items"])))

    # ---- encoder
    if args.fake_backend:
        enc = FakeEncoder(dim=args.fake_dim)
        print("\n[fake] deterministic hash encoder, dim=%d -- pipeline test only" % args.fake_dim)
    elif args.encoder == "s4":
        print("")
        enc = S4Encoder(args.model_dir, args.device, group_size=args.group_size,
                        loader_module=args.loader_module, loader_func=args.loader_func)
        for k, v in enc.binding.items():
            print("  [bind] %-8s : %s" % (k, v))
    else:
        print("")
        enc = BuiltinEncoder(args.model_dir, args.device, args.layer,
                             args.add_special_tokens,
                             loader_module=args.loader_module,
                             loader_func=args.loader_func)

    entries = {}
    t_all = time.time()
    entries["s1_facts_tok"] = extract_split("s1_facts_tok", fact_ids, fact_items,
                                            enc, args, out_dir, args.resume)
    for sp in splits_wanted:
        b = qb.get(sp)
        if not b or not b["items"]:
            continue
        nm = "s1_queries_%s_tok" % sp
        entries[nm] = extract_split(nm, b["ids"], b["items"], enc, args, out_dir, args.resume)

    print("\n[6] SELF-CHECK")
    problems = []
    for name, entry in entries.items():
        if not entry:
            continue
        iq = name.startswith("s1_queries")
        cap = args.max_query_tokens if iq else args.max_tokens
        items = fact_items if not iq else qb[name.replace("s1_queries_", "").replace("_tok", "")]["items"]
        p, det = selfcheck(entry, enc, args, items, sample=args.selfcheck_sample,
                           cap=cap, is_query=iq)
        print("  %-24s rows=%-6d tokens=%-7d determinism=%s %s"
              % (name, entry["rows"], entry["tokens"], det,
                 "OK" if not p else "PROBLEMS: " + "; ".join(p)))
        problems += p
    if not problems:
        print("  all checks passed")

    dim = next((v["dim"] for v in entries.values() if v), 0)
    ledger(entries, dim, args.n_slots)

    if args.smoke:
        print("\n" + "=" * 100)
        print("SMOKE SUMMARY  (a --limit run: shapes and lengths, not results)")
        print("=" * 100)
        f = entries.get("s1_facts_tok")
        if f:
            print("  fact hidden shape       : [T, %d]   (T varies per record: per-token)"
                  % f["dim"])
            print("  fact len p50/p90/p99/max: %d/%d/%d/%d   cap=%d"
                  % (f["pre_p50"], f["pre_p90"], f["pre_p99"], f["pre_max"], f["cap"]))
            print("  facts truncated         : %.1f%% exact" % (f["trunc_pct"] * 100))
        for sp in splits_wanted:
            e = entries.get("s1_queries_%s_tok" % sp)
            if e:
                print("  queries[%-6s] p50/max   : %d/%d   truncated %.1f%%"
                      % (sp, e["pre_p50"], e["pre_max"], e["trunc_pct"] * 100))
        print("  binding                 : %s" % json.dumps(enc.binding, ensure_ascii=False))
        print("\n  go / no-go:")
        print("   * dim equals the model hidden size            -> %s" % (dim > 256))
        print("   * fact truncation <= 5%%                       -> %s"
              % (bool(f and f["trunc_pct"] <= 0.05)))
        print("   * every split non-empty                       -> %s"
              % all(entries.get("s1_queries_%s_tok" % sp) for sp in splits_wanted))
        print("  If fact truncation is high, raise --max-tokens NOW: the byte ledger")
        print("  and the MaxSim cost both scale with it.")

    manifest = {
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "S6_PREREG 6.4: fixed epoch 120, k=18 seeds/arm",
        "facts_path": facts_path, "queries_path": queries_path,
        "facts_sha256_16k": sha256_file(facts_path, 1 << 16),
        "queries_sha256_16k": sha256_file(queries_path, 1 << 16),
        "text_fields": {"facts": args.fact_text_field, "queries": args.query_text_field},
        "fact_template": FACT_TEMPLATE,
        "encoder": args.encoder, "encoder_binding": getattr(enc, "binding", {}),
        "layer": args.layer, "dim": dim, "dtype": "float16",
        "max_tokens": args.max_tokens, "max_query_tokens": args.max_query_tokens,
        "fake_backend": args.fake_backend, "model_dir": args.model_dir,
        "splits": splits_wanted, "entries": entries,
        "elapsed_s": time.time() - t_all, "problems": problems,
    }
    if not args.fake_backend:
        try:
            import torch
            if torch.cuda.is_available():
                manifest["vram_peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
        except Exception:
            pass
    mp = os.path.join(out_dir, "s1_tokfeat_manifest.json")
    with open(mp, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    print("\n[saved] %s" % mp)
    print("TOTAL %.1fs" % (time.time() - t_all))
    return 0 if not problems else 3


def main():
    ap = argparse.ArgumentParser(description="S6 S1: per-token features for MaxSim")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="= --run --limit 32")
    ap.add_argument("--splits", default="train,val,test,stream")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL)
    ap.add_argument("--fact-text-field", default=FACT_FIELD)
    ap.add_argument("--query-text-field", default=QUERY_FIELD)
    ap.add_argument("--encoder", default="s4", choices=("s4", "builtin"))
    ap.add_argument("--max-tokens", type=int, default=22)
    ap.add_argument("--max-query-tokens", type=int, default=32)
    ap.add_argument("--group-size", type=int, default=32,
                    help="passed to GemmaFactEncoder; only affects encode_fact, which this skips")
    ap.add_argument("--layer", type=int, default=-1, help="builtin encoder only")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--loader-module", default="",
                    help="module holding the PLE-on-CPU loader (default: s4_stream_memory)")
    ap.add_argument("--loader-func", default="",
                    help="loader function name; empty = try the usual names")
    ap.add_argument("--print-loaders", action="store_true",
                    help="list every callable S4 exposes, no model load")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--shard-size", type=int, default=512)
    ap.add_argument("--keep-shards", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--add-special-tokens", action="store_true", default=False)
    ap.add_argument("--n-slots", type=int, default=980)
    ap.add_argument("--proj-dim", type=int, default=0)
    ap.add_argument("--selfcheck-sample", type=int, default=3)
    ap.add_argument("--fake-backend", action="store_true")
    ap.add_argument("--fake-dim", type=int, default=64)
    args = ap.parse_args()
    if args.smoke:
        args.run = True
        args.limit = args.limit or 32
    if args.print_loaders:
        return _print_loaders(args.loader_module)
    if args.probe:
        return probe(args)
    if args.run:
        return run(args)
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
