# -*- coding: utf-8 -*-
"""S6 / S2 -- train three heads on the S1 token features.  S6_PREREG 6.4.

    mean_head   pooled mean over tokens -> Linear(1536,128) -> L2 -> dot
    idf_head    SAME code, tokens weighted by frequency (IDF) before pooling
    maxsim      per-token Linear(1536,128) -> L2 -> sum_i max_j (q_i . d_j)

PROTOCOL (S6_PREREG 6.4, decided before this file existed)
    * fixed last epoch, no val-based selection, no early stopping
    * k = 18 seeds per arm, the same 18 seeds in every arm
    * the headline number is test R@1 over the 320 gold>=0 queries (S0 denominator)
    * test is read ONCE, at the final epoch. It is never used to pick anything.

WHY THESE THREE ARMS
    maxsim either beats a properly retrained pooled head or it does not. Beating
    S4's old number proves nothing, because the protocol changed (epoch 120
    fixed) and the features changed (new S1 dump). So mean_head is retrained
    here, on these features, under this protocol, with the same seed list.
    idf_head exists to answer the obvious objection -- "MaxSim is just frequency
    weighting" -- with the same protocol and the same pooling code, differing
    only in the token weights.

WHAT idf_head IS NOT
    IDF here is computed over hashed token clusters, not tokenizer ids, because
    the npz stores vectors and not token ids. Each token vector is hashed into
    one of --idf-buckets buckets; df[bucket] counts distinct facts containing it.
    That is a frequency-weighting control, not a re-run of S5's tokenizer-level
    IDF, and the report says so.

MODES
    --probe   no training: validates every path, loads the npz headers, resolves
              the query -> gold-fact join, prints per-arm MAC counts.
    --smoke   = --run --seeds 1 --epochs 3 --eval-every 1. VRAM, speed, format.
    --run     the real thing. 3 arms x 18 seeds x 120 epochs.

OUTPUT
    results_s6/s2_<arm>_seed<seed>.json     one file per run
    results_s6/s2_maxsim_report.json        aggregate, deltas, McNemar, gate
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
from s6_paths import resolve, results_dir  # noqa: E402

ARMS = ("mean_head", "idf_head", "maxsim")
TEST_POSITIVES = 320        # S0 denominator; the gate is scored on these
GOLD_NAMES = ("gold_slot_id", "gold", "gold_id", "gold_idx", "gold_fact", "gold_fact_id",
              "gold_index", "gold_slot", "answer", "answer_id", "answer_slot_id",
              "target", "label", "fact_id", "gt", "positive")
ID_NAMES = ("slot_id", "id", "fact_id", "uid", "key", "item_id", "doc_id", "passage_id")
QID_NAMES = ("qid", "q_id", "slot_id", "id", "query_id", "uid", "key")
SPLIT_NAMES = ("split", "partition", "fold", "set")
QTYPE_NAMES = ("qtype", "type", "kind", "query_type")


# ---------------------------------------------------------------- utils
def human(n):
    for u in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024 or u == "GiB":
            return "%.1f %s" % (n, u) if u != "B" else "%d B" % n
        n /= 1024.0


def read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def find_input(name, extra_dirs=()):
    """results_s6 first, then the independent resolver. Never a guessed layout."""
    for d in list(extra_dirs) + [results_dir()]:
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    return resolve(name, required=False)


def load_tokfile(path, keep_dtype="float16"):
    """npz (ids, lens, vecs, pre) -> ids, padded X [N,T,D], mask [N,T]."""
    import numpy as np
    with np.load(path, allow_pickle=True) as z:
        ids = [str(x) for x in z["ids"]]
        lens = z["lens"].astype("int64")
        vecs = z["vecs"]
        pre = z["pre"] if "pre" in z.files else lens
    n = len(ids)
    T = int(lens.max()) if n else 0
    D = vecs.shape[1]
    X = np.zeros((n, T, D), dtype=keep_dtype)
    M = np.zeros((n, T), dtype=bool)
    off = 0
    for i in range(n):
        L = int(lens[i])
        X[i, :L] = vecs[off:off + L]
        M[i, :L] = True
        off += L
    if off != vecs.shape[0]:
        raise SystemExit("%s: lens.sum()=%d but vecs has %d rows"
                         % (os.path.basename(path), off, vecs.shape[0]))
    return ids, X, M, lens, pre.astype("int64")


def detect_field(rec, names):
    for n in names:
        if n in rec:
            return n
    for k in rec:
        if k.lower() in names:
            return k
    return None


# ---------------------------------------------------------------- inputs
class Inputs(object):
    def __init__(self, args):
        self.args = args
        self.dir = results_dir()
        self.manifest_path = find_input("s1_tokfeat_manifest.json")
        if not self.manifest_path:
            raise SystemExit("s1_tokfeat_manifest.json not found. Run s6_exp01 first.")
        with open(self.manifest_path, encoding="utf-8") as f:
            self.manifest = json.load(f)

        need = {"facts": "s1_facts_tok.npz"}
        for sp in ("train", "val", "test"):
            need[sp] = "s1_queries_%s_tok.npz" % sp
        self.paths = {}
        missing = []
        for k, name in need.items():
            p = find_input(name)
            self.paths[k] = p
            if not p:
                missing.append(name)
        if missing:
            raise SystemExit("missing npz: %s\n  looked in %s and via s6_paths"
                             % (missing, self.dir))

        self.dim = self.manifest.get("dim")
        self.facts_ids, self.facts_X, self.facts_M, self.facts_lens, _ = \
            load_tokfile(self.paths["facts"], args.keep_dtype)
        self.q = {}
        for sp in ("train", "val", "test"):
            ids, X, M, lens, pre = load_tokfile(self.paths[sp], args.keep_dtype)
            self.q[sp] = {"ids": ids, "X": X, "M": M, "lens": lens}

        # gold join
        self.facts_rec = read_jsonl(self.manifest["facts_path"])
        self.q_rec = {}          # split -> list of records aligned to npz rows
        self.gold = {}           # split -> int array of fact indices, -1 = negative
        self.qtype = {}
        self._build_gold()

    def _field_from_probe(self, probe, section, key):
        return ((probe.get(section) or {}).get(key)) or None

    def _fields(self):
        """Every field name comes from s1_probe.json when it is there.

        Hard-won: the S1 manifest does not record the id/split field names, so
        this script used to guess and guessed wrong on slot_id. The probe file
        S1 already wrote does record them, so read it. Precedence:
            --flag  >  s1_probe.json  >  exact-name match  >  error
        """
        probe = {}
        self.probe_path = find_input("s1_probe.json")
        if self.probe_path:
            with open(self.probe_path, encoding="utf-8") as f:
                probe = json.load(f)
        args = self.args
        f0 = self.facts_rec[0]
        q0 = read_jsonl(self.manifest["queries_path"])[0]

        def pick(cli, probe_val, rec, names, label):
            if cli:
                return cli, "CLI"
            if probe_val:
                if probe_val not in rec:
                    raise SystemExit(
                        "%s: s1_probe.json says %r, but the record has %s"
                        % (label, probe_val, list(rec.keys())))
                return probe_val, "s1_probe.json"
            for n in names:
                if n in rec:
                    return n, "exact-name match"
            for k in rec:
                if k.lower().endswith("_id") or k.lower() in names:
                    return k, "suffix match"
            return None, "MISSING"

        self.fact_id_field, s1 = pick(args.fact_id_field, self._field_from_probe(probe, "facts", "id_field"),
                                      f0, ID_NAMES, "fact id")
        self.fact_split_field, s2 = pick(args.fact_split_field,
                                         self._field_from_probe(probe, "facts", "split_field"),
                                         f0, SPLIT_NAMES, "fact split")
        self.query_id_field, s3 = pick(args.query_id_field,
                                       self._field_from_probe(probe, "queries", "id_field"),
                                       q0, QID_NAMES, "query id")
        self.query_split_field, s4 = pick(args.query_split_field,
                                          self._field_from_probe(probe, "queries", "split_field"),
                                          q0, SPLIT_NAMES, "query split")
        self.gold_field, s5 = pick(args.gold_field, None, q0, GOLD_NAMES, "gold")
        self.qtype_field, _ = pick(args.qtype_field, None, q0, QTYPE_NAMES, "qtype")
        self.field_src = {"fact_id": s1, "fact_split": s2, "query_id": s3,
                          "query_split": s4, "gold": s5}
        if not self.fact_id_field:
            raise SystemExit("cannot identify the fact id field in %s\n  keys=%s\n"
                             "  names tried=%s\n  pass --fact-id-field"
                             % (self.manifest["facts_path"], list(f0.keys()), ID_NAMES))
        if not self.gold_field:
            raise SystemExit("no gold field in the queries jsonl.\n  keys=%s\n"
                             "  names tried=%s\n  pass --gold-field"
                             % (list(q0.keys()), GOLD_NAMES))
        return probe

    def _build_gold(self):
        """Join queries to facts, and PROVE which interpretation is right.

        gold may be a slot id or a positional index, and on this data both can
        resolve without error while pointing at different facts. Resolution count
        alone is not enough, so the tie-breaker is semantic: a train query's gold
        fact should live in the facts' train split. Whichever interpretation
        agrees with that more often wins, and both are printed.
        """
        import numpy as np
        probe = self._fields()
        nf = len(self.facts_ids)

        # The npz row order is NOT the jsonl row order (measured: all 2290 rows
        # differ). Gold indices come from the jsonl, but the feature matrix is in
        # npz order, so indexing one with the other scores against the wrong
        # facts -- silently, with a perfect-looking split agreement. Build the
        # map from the npz ids array and index EVERYTHING by npz row.
        npz_idx_of = {}
        for i, sid in enumerate(self.facts_ids):
            npz_idx_of[str(sid)] = i
        self.fact_npz_idx = npz_idx_of
        id_to_idx = npz_idx_of

        mismatch = sum(1 for i, r in enumerate(self.facts_rec)
                       if self.facts_ids[min(i, nf - 1)] != str(r.get(self.fact_id_field)))
        self.facts_order_mismatch = mismatch
        self.facts_order_ok = (mismatch == 0 and nf == len(self.facts_rec))

        # coverage: every jsonl fact must exist in the npz, or a gold id cannot
        # be turned into a row
        missing = [str(r.get(self.fact_id_field)) for r in self.facts_rec
                   if str(r.get(self.fact_id_field)) not in npz_idx_of]
        self.facts_coverage = (nf - len(missing)) / float(nf) if nf else 0.0
        self.facts_missing = missing[:5]
        if missing:
            raise SystemExit(
                "%d of %d jsonl facts are absent from s1_facts_tok.npz (e.g. %s).\n"
                "  The feature dump and the jsonl disagree; re-run S1 or point at the\n"
                "  right npz."
                % (len(missing), len(self.facts_rec), missing[:5]))

        # fact split, re-indexed into NPZ order
        fact_split = [None] * nf
        for r in self.facts_rec:
            i = npz_idx_of.get(str(r.get(self.fact_id_field)))
            if i is not None and self.fact_split_field:
                fact_split[i] = r.get(self.fact_split_field)
        if not self.fact_split_field:
            fact_split = None

        qrows = read_jsonl(self.manifest["queries_path"])
        by_split = {}
        for r in qrows:
            by_split.setdefault(r.get(self.query_split_field, "<all>"), []).append(r)

        def interpret(v, mode):
            if v is None or v == -1 or v == "-1":
                return -1
            if mode == "index":
                try:
                    gi = int(v)
                except (TypeError, ValueError):
                    return -1
                return gi if 0 <= gi < nf else -1
            return id_to_idx.get(str(v), -1)

        aligned = {}
        for sp in ("train", "val", "test"):
            npz_ids = self.q[sp]["ids"]
            rmap = {}
            for r in by_split.get(sp, []):
                rmap.setdefault(str(r.get(self.query_id_field)), r)
            aligned[sp] = [rmap.get(i) for i in npz_ids]

        stats = {}
        for mode in ("id", "index"):
            nres = 0
            nsplit_ok = 0
            for sp in ("train", "val", "test"):
                for r in aligned[sp]:
                    if r is None:
                        continue
                    gi = interpret(r.get(self.gold_field), mode)
                    if gi < 0:
                        continue
                    nres += 1
                    if fact_split is None:
                        nsplit_ok += 1
                    else:
                        want = sp if sp != "test" else sp
                        if fact_split[gi] == want:
                            nsplit_ok += 1
            stats[mode] = {"resolved": nres,
                           "split_agree": nsplit_ok,
                           "split_rate": (nsplit_ok / float(nres)) if nres else 0.0}

        self.interp_stats = stats
        if max(st["resolved"] for st in stats.values()) == 0:
            raise SystemExit("gold resolves under neither interpretation (id or index).\n"
                             "  field=%r  sample values=%s"
                             % (self.gold_field,
                                [r.get(self.gold_field) for r in qrows[:5]]))
        self.gold_mode = ("id" if stats["id"]["split_rate"] >= stats["index"]["split_rate"]
                          else "index")
        self.gold_ambiguous = (abs(stats["id"]["split_rate"]
                                   - stats["index"]["split_rate"]) < 0.02
                               and stats["id"]["resolved"] and stats["index"]["resolved"])

        # Hard assertion, requested explicitly: once the mapping is npz-indexed,
        # split agreement must be 100% (or the whole gold join is wrong).
        got = stats[self.gold_mode]["split_rate"]
        self.split_agree = got
        if self.args.max_split_disagree >= 0 and (1.0 - got) > self.args.max_split_disagree:
            raise SystemExit(
                "ASSERTION FAILED: after remapping gold into NPZ row order, split\n"
                "  agreement is %.2f%% (need %.2f%%).\n"
                "  chosen interpretation=%r  stats=%s\n"
                "  That means the slot_id -> npz row map is not the identity this\n"
                "  join needs. Check --fact-id-field and that s1_facts_tok.npz ids\n"
                "  are the same field as %r."
                % (got * 100, (1 - self.args.max_split_disagree) * 100,
                   self.gold_mode, stats, self.fact_id_field))

        self.gold, self.q_rec, self.qtype, self.gold_report = {}, {}, {}, {}
        for sp in ("train", "val", "test"):
            rows = aligned[sp]
            g = np.full(len(rows), -1, dtype="int64")
            unres = 0
            for j, r in enumerate(rows):
                if r is None:
                    unres += 1
                    continue
                gi = interpret(r.get(self.gold_field), self.gold_mode)
                g[j] = gi
                if gi < 0 and r.get(self.gold_field) not in (None, -1, "-1"):
                    unres += 1
            self.gold[sp] = g
            self.q_rec[sp] = rows
            self.qtype[sp] = [(r.get(self.qtype_field) if (r and self.qtype_field) else None)
                              for r in rows]
            self.gold_report[sp] = {"rows": len(rows),
                                    "aligned": sum(1 for a in rows if a is not None),
                                    "positives": int((g >= 0).sum()),
                                    "negatives": int((g < 0).sum()),
                                    "unresolved": unres}

# ---------------------------------------------------------------- models
def build_torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


class MaxSimHead(object):
    def __init__(self, d_in, d_out, torch, nn):
        self.torch, self.nn = torch, nn
        self.proj = nn.Linear(d_in, d_out, bias=False)
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def params(self):
        return list(self.proj.parameters()) + [self.log_scale]

    def encode(self, x, mask):
        import torch.nn.functional as F
        z = F.normalize(self.proj(x), p=2, dim=-1)
        return z, mask

    def score(self, qz, qm, dz, dm, chunk=128):
        torch = self.torch
        B, N = qz.shape[0], dz.shape[0]
        out = qz.new_zeros((B, N))
        for s in range(0, N, chunk):
            d = dz[s:s + chunk]
            m = dm[s:s + chunk]
            sim = torch.einsum("bqd,ckd->bqck", qz, d)
            sim = sim.masked_fill(~m[None, None], -4.0)   # keep C and Td separate
            best = sim.max(dim=-1).values * qm.unsqueeze(-1).to(sim.dtype)
            out[:, s:s + chunk] = best.sum(dim=1)
        return out * self.log_scale.exp()


class PooledHead(object):
    """mean_head and idf_head are THE SAME CODE; only the token weights differ."""

    def __init__(self, d_in, d_out, torch, nn, name):
        self.torch, self.nn, self.name = torch, nn, name
        self.proj = nn.Linear(d_in, d_out, bias=False)
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def params(self):
        return list(self.proj.parameters()) + [self.log_scale]

    def encode(self, x, mask, w=None):
        import torch.nn.functional as F
        if w is None:
            w = mask.to(x.dtype)
        else:
            w = (w * mask.to(x.dtype)).to(x.dtype)
        denom = w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        pooled = (x * w.unsqueeze(-1)).sum(dim=1) / denom
        z = F.normalize(self.proj(pooled), p=2, dim=-1)
        return z, None

    def score(self, qz, qm, dz, dm, chunk=None):
        return qz @ dz.t() * self.log_scale.exp()


# ---------------------------------------------------------------- idf weights
def build_idf(facts_X, facts_M, n_buckets, seed=20261228):
    """Frequency weights per token from hashed token clusters.

    Not tokenizer IDF: the npz has vectors, not ids. Each token vector is hashed
    to a bucket; df[bucket] = number of distinct facts containing that bucket.
    """
    import numpy as np
    n = facts_X.shape[0]
    df = np.zeros(n_buckets, dtype="int64")
    tok_bucket = []
    for i in range(n):
        L = int(facts_M[i].sum())
        b = np.empty(L, dtype="int64")
        for j in range(L):
            v = np.ascontiguousarray(facts_X[i, j].astype("float16"))
            h = hashlib.blake2b(v.tobytes(), digest_size=8).digest()
            b[j] = int.from_bytes(h, "little") % n_buckets
        tok_bucket.append(b)
        df[np.unique(b)] += 1
    idf = np.log((n + 1.0) / (df + 1.0)) + 1.0
    return tok_bucket, df, idf.astype("float32")


def weights_for(tok_bucket, idf, lens, T):
    import numpy as np
    n = len(tok_bucket)
    W = np.zeros((n, T), dtype="float32")
    for i in range(n):
        L = int(lens[i])
        W[i, :L] = idf[tok_bucket[i]]
    return W


# ---------------------------------------------------------------- eval
def evaluate(head, qz, qm, dz, dm, gold, chunk=128):
    """R@1 / R@10 over gold>=0 rows; negatives are reported, not scored."""
    import numpy as np
    torch = head.torch
    pos = np.where(gold >= 0)[0]
    if len(pos) == 0:
        return {"n": 0, "r1": 0.0, "r10": 0.0, "hits1": []}
    scores = head.score(qz, qm, dz, dm).detach().float().cpu().numpy()
    sub = scores[pos]
    g = gold[pos]
    order = np.argsort(-sub, axis=1)
    rank1 = order[:, 0]
    top10 = order[:, :10]
    hit1 = (rank1 == g)
    hit10 = (top10 == g[:, None]).any(axis=1)
    return {"n": int(len(pos)), "r1": float(hit1.mean()), "r10": float(hit10.mean()),
            "hits1": hit1.astype(int).tolist()}


def mcnemar(b, c):
    """Two-sided. Exact when small, normal approximation with continuity otherwise."""
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p": 1.0, "method": "degenerate"}
    if n <= 1000:
        k = min(b, c)
        tail = sum(math.comb(n, i) for i in range(0, k + 1)) / float(2 ** n)
        return {"b": b, "c": c, "p": min(1.0, 2 * tail), "method": "exact binomial"}
    chi2 = (abs(b - c) - 1) ** 2 / float(n)
    p = math.erfc(math.sqrt(max(0.0, chi2) / 2.0))
    return {"b": b, "c": c, "p": p, "method": "normal approx (continuity corrected)"}


# ---------------------------------------------------------------- one run
def run_one(arm, seed, inputs, args):
    import numpy as np
    torch, nn, F = build_torch()
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))
    dev = args.device
    t0 = time.time()

    def dev_f32(a):
        return torch.from_numpy(np.ascontiguousarray(a, dtype="float32")).to(dev)

    def dev_bool(a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(dev)

    facts_X = dev_f32(inputs.facts_X)
    facts_M = dev_bool(inputs.facts_M)
    tr = inputs.q["train"]
    qX = dev_f32(tr["X"])
    qM = dev_bool(tr["M"])

    # weights (idf arm reuses the same pooling code with different weights)
    if arm == "idf_head":
        tok_bucket, df, idf = inputs.idf
        W_f = torch.from_numpy(weights_for(tok_bucket, idf, inputs.facts_lens,
                                           inputs.facts_M.shape[1]).astype("float32")).to(dev)
        W_q = torch.from_numpy(weights_for(
            inputs.qbuckets_tr, idf, tr["lens"], tr["M"].shape[1]).astype("float32")).to(dev)
    else:
        W_f = W_q = None

    if arm == "maxsim":
        head = MaxSimHead(inputs.dim, args.proj_dim, torch, nn)
    else:
        head = PooledHead(inputs.dim, args.proj_dim, torch, nn, arm)
    head.proj.to(dev)
    head.log_scale = torch.nn.Parameter(head.log_scale.to(dev))
    opt = torch.optim.Adam(head.params(), lr=args.lr)

    gold_tr = torch.from_numpy(inputs.gold["train"]).to(dev)
    train_idx = torch.from_numpy(np.where(inputs.gold["train"] >= 0)[0]).to(dev)
    val = inputs.q["val"]
    vX = dev_f32(val["X"])
    vM = dev_bool(val["M"])
    if arm == "idf_head":
        W_v = torch.from_numpy(weights_for(inputs.qbuckets_val, idf, val["lens"],
                                           val["M"].shape[1]).astype("float32")).to(dev)
    else:
        W_v = None

    n_train = int(train_idx.numel())
    curve = []
    for ep in range(1, args.epochs + 1):
        perm = train_idx[torch.randperm(n_train)]
        head.proj.train()
        tot, nb = 0.0, 0
        for s in range(0, n_train, args.batch_size):
            bi = perm[s:s + args.batch_size]
            qb, qmb = qX[bi], qM[bi]
            if arm == "maxsim":
                qz, _ = head.encode(qb, qmb)
                dz, dm = head.encode(facts_X, facts_M)
                logits = head.score(qz, qmb, dz, dm, args.doc_chunk)
            else:
                qz, _ = head.encode(qb, qmb, None if W_q is None else W_q[bi])
                dz, _ = head.encode(facts_X, facts_M, W_f)
                logits = head.score(qz, None, dz, None)
            loss = F.cross_entropy(logits, gold_tr[bi])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1

        if args.eval_every and (ep % args.eval_every == 0 or ep == args.epochs):
            with torch.inference_mode():
                if arm == "maxsim":
                    vz, _ = head.encode(vX, vM)
                    dz, dm = head.encode(facts_X, facts_M)
                    ev = evaluate(head, vz, vM, dz, dm, inputs.gold["val"])
                else:
                    vz, _ = head.encode(vX, vM, W_v)
                    dz, _ = head.encode(facts_X, facts_M, W_f)
                    ev = evaluate(head, vz, None, dz, None, inputs.gold["val"])
            curve.append({"epoch": ep, "loss": tot / max(1, nb), "val_r1": ev["r1"],
                          "val_r10": ev["r10"]})

    # ---- final readout: test is read exactly once
    te = inputs.q["test"]
    tX = dev_f32(te["X"])
    tM = dev_bool(te["M"])
    if arm == "idf_head":
        W_t = torch.from_numpy(weights_for(inputs.qbuckets_test, idf, te["lens"],
                                           te["M"].shape[1]).astype("float32")).to(dev)
    else:
        W_t = None
    with torch.inference_mode():
        if arm == "maxsim":
            tz, _ = head.encode(tX, tM)
            dz, dm = head.encode(facts_X, facts_M)
            test = evaluate(head, tz, tM, dz, dm, inputs.gold["test"])
        else:
            tz, _ = head.encode(tX, tM, W_t)
            dz, _ = head.encode(facts_X, facts_M, W_f)
            test = evaluate(head, tz, None, dz, None, inputs.gold["test"])

    peak = None
    try:
        if torch.cuda.is_available():
            peak = torch.cuda.max_memory_allocated() / 2 ** 30
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass

    out = {"arm": arm, "seed": seed, "epochs": args.epochs, "lr": args.lr,
           "proj_dim": args.proj_dim, "batch_size": args.batch_size,
           "fixed_epoch": args.epochs, "val_based_selection": False,
           "train_positives": n_train, "curve": curve,
           "test": {"n": test["n"], "r1": test["r1"], "r10": test["r10"],
                    "hits1": test["hits1"]},
           "elapsed_s": time.time() - t0, "vram_peak_gib": peak,
           "device": str(dev), "torch": torch.__version__}
    path = os.path.join(inputs.dir, "s2_%s_seed%d.json" % (arm, seed))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("  [%s seed %d] val_r1=%.4f test_r1=%.4f (n=%d) r10=%.4f  %.1fs%s"
          % (arm, seed, curve[-1]["val_r1"] if curve else float("nan"),
             test["r1"], test["n"], test["r10"], out["elapsed_s"],
             "  vram %.2f GiB" % peak if peak else ""))
    return out


# ---------------------------------------------------------------- aggregate
def aggregate(inputs, args, seed_list, arms):
    res = {}
    for arm in arms:
        rows = []
        for s in seed_list:
            p = os.path.join(inputs.dir, "s2_%s_seed%d.json" % (arm, s))
            if os.path.isfile(p):
                with open(p, encoding="utf-8") as f:
                    rows.append(json.load(f))
        if not rows:
            continue
        r1 = [r["test"]["r1"] * 100 for r in rows]
        r10 = [r["test"]["r10"] * 100 for r in rows]
        res[arm] = {"n_seeds": len(rows), "r1_mean": statistics.fmean(r1),
                    "r1_sd": statistics.pstdev(r1) if len(r1) > 1 else 0.0,
                    "r10_mean": statistics.fmean(r10),
                    "r10_sd": statistics.pstdev(r10) if len(r10) > 1 else 0.0,
                    "per_seed": {r["seed"]: r["test"]["r1"] * 100 for r in rows},
                    "hits": {r["seed"]: r["test"]["hits1"] for r in rows},
                    "elapsed_mean_s": statistics.fmean([r["elapsed_s"] for r in rows]),
                    "vram_peak_gib": max([r["vram_peak_gib"] or 0 for r in rows])}
        if len(r1) > 1:
            res[arm]["r1_sem"] = res[arm]["r1_sd"] / (len(r1) ** 0.5)
    return res


def compare(res, base="mean_head"):
    out = {}
    if base not in res:
        return out
    b = res[base]
    for arm in res:
        if arm == base:
            continue
        a = res[arm]
        seeds = sorted(set(a["per_seed"]) & set(b["per_seed"]))
        diffs = [a["per_seed"][s] - b["per_seed"][s] for s in seeds]
        d = statistics.fmean(diffs) if diffs else float("nan")
        sd = statistics.pstdev(diffs) if len(diffs) > 1 else 0.0
        se = sd / (len(diffs) ** 0.5) if diffs else float("nan")
        bb = cc = 0
        for s in seeds:
            ha, hb = a["hits"].get(s), b["hits"].get(s)
            if not ha or not hb:
                continue
            for x, y in zip(ha, hb):
                if x == 1 and y == 0:
                    bb += 1
                elif x == 0 and y == 1:
                    cc += 1
        mc = mcnemar(bb, cc)
        out[arm] = {"vs": base, "delta_pp": d, "sem_pp": se,
                    "sigma": (d / se) if se else float("nan"),
                    "per_seed_delta": dict(zip(seeds, diffs)),
                    "mcnemar": mc}
    return out


def print_table(res, cmp, epochs=None, seeds=18, smoke_epochs=None,
                target_epochs=None):
    print("\n" + "=" * 100)
    print("S2 RESULT   fixed epoch %s, no val selection, k seeds per arm" % (epochs,))
    print("=" * 100)
    print("  %-12s %-6s %-10s %-8s %-10s %-8s %-10s %-7s %s"
          % ("arm", "seeds", "test R@1", "sd", "sem", "R@10", "sd", "s/run", "VRAM"))
    order = [a for a in ARMS if a in res]
    for arm in order:
        r = res[arm]
        vr = r.get("vram_peak_gib") or 0
        print("  %-12s %-6d %-10.2f %-8.2f %-10.2f %-8.2f %-10.2f %-7.0f %s"
              % (arm, r["n_seeds"], r["r1_mean"], r["r1_sd"],
                 r.get("r1_sem", 0.0), r["r10_mean"], r["r10_sd"],
                 r["elapsed_mean_s"], ("%.2f GiB" % vr) if vr else "-"))
    if smoke_epochs and target_epochs and smoke_epochs < target_epochs:
        full = sum(r["elapsed_mean_s"] * (target_epochs / float(smoke_epochs)) * seeds
                   for r in res.values())
        per_epoch = sum(r["elapsed_mean_s"] / float(smoke_epochs) for r in res.values())
        print("\n  PROJECTION to %d epochs x %d seeds per arm, from this %d-epoch smoke:"
              % (target_epochs, seeds, smoke_epochs))
        print("    %.1f s per (all arms, one epoch)  ->  full run %.1f min (%.1f h)"
              % (per_epoch, full / 60.0, full / 3600.0))
        print("    maxsim dominates; if that is too long, say so before the full run,")
        print("    do not quietly drop seeds -- k=18 is what makes +3pp a 3 sigma read.")

    if not cmp:
        return
    print("\n  deltas vs mean_head (paired by seed):")
    print("  %-12s %-9s %-9s %-7s %-9s %s"
          % ("arm", "delta", "sem", "sigma", "McNemar b/c", "p"))
    for arm, c in cmp.items():
        mc = c["mcnemar"]
        print("  %-12s %+9.2f %+9.2f %-7.2f %-9s %.4g"
              % (arm, c["delta_pp"], c["sem_pp"], c["sigma"],
                 "%d/%d" % (mc["b"], mc["c"]), mc["p"]))
    print("\n  GATE (S6_PREREG): maxsim - mean_head >= +3.00 pp AND McNemar p < 0.05")
    if "maxsim" in cmp:
        c = cmp["maxsim"]
        ok = (c["delta_pp"] >= 3.0) and (c["mcnemar"]["p"] < 0.05)
        print("  -> delta %+.2f pp (%.2f sigma), p=%.4g  :  %s"
              % (c["delta_pp"], c["sigma"], c["mcnemar"]["p"],
                 "PASS" if ok else "FAIL"))
        if c["delta_pp"] < 3.0:
            print("     the arm did not clear +3pp; +3pp was fixed before the run and is not moved")
    print("\n  idf_head is a frequency-weighting control on HASHED clusters, not S5's")
    print("  tokenizer-level IDF. It answers 'is MaxSim just frequency weighting?',")
    print("  and nothing more.")


# ---------------------------------------------------------------- probe
def probe(inputs, args):
    print("=" * 100)
    print("S2 PROBE   dir=%s" % inputs.dir)
    print("=" * 100)
    print("\n[0] PATHS")
    print("  %-24s %s" % ("manifest", inputs.manifest_path))
    for k, p in inputs.paths.items():
        ok = p and os.path.isfile(p)
        print("  %-24s %-10s %s" % (k, human(os.path.getsize(p)) if ok else "MISSING", p))
    if inputs.manifest.get("fake_backend"):
        print("  !! the manifest says fake_backend=True: these features are a pipeline")
        print("     test, not real model output. Refusing to train on them.")
        return 2

    print("\n[1] SHAPES")
    nf, Tf, D = inputs.facts_X.shape
    print("  facts   : %d x [%d tokens] x %d   (manifest dim=%s)"
          % (nf, Tf, D, inputs.dim))
    if inputs.dim and D != inputs.dim:
        print("  !! dim mismatch: npz %d vs manifest %s" % (D, inputs.dim))
    for sp in ("train", "val", "test"):
        x = inputs.q[sp]
        print("  %-8s: %d x [%d tokens]" % (sp, len(x["ids"]), x["X"].shape[1]))

    print("\n[2] FIELDS  (source: %s)"
          % (os.path.basename(inputs.probe_path) if inputs.probe_path else "no s1_probe.json"))
    print("  %-14s %-16s %s" % ("", "field", "source"))
    for k, src in inputs.field_src.items():
        name = {"fact_id": inputs.fact_id_field, "fact_split": inputs.fact_split_field,
                "query_id": inputs.query_id_field, "query_split": inputs.query_split_field,
                "gold": inputs.gold_field}[k]
        print("  %-14s %-16r %s" % (k, name, src))
    print("  %-14s %-16r %s" % ("qtype", inputs.qtype_field, "exact-name match"))
    if not inputs.probe_path:
        print("  !! no s1_probe.json: field names came from name matching. If a name")
        print("     below looks wrong, pass --fact-id-field / --gold-field explicitly.")

    print("\n[3] GOLD JOIN   interpretation chosen: %r" % inputs.gold_mode)
    print("  facts npz order == jsonl order : %s (row mismatches: %d)"
          % (inputs.facts_order_ok, inputs.facts_order_mismatch))
    if not inputs.facts_order_ok:
        print("  -> order differs, so gold is mapped slot_id -> NPZ row (%d/%d covered)"
              % (int(round(inputs.facts_coverage * len(inputs.facts_ids))),
                 len(inputs.facts_ids)))
    print("  split agreement after remap    : %.2f%%  (asserted, must be 100%%)"
          % (inputs.split_agree * 100))
    st = inputs.interp_stats
    print("  interpretation: as-id resolves %d (split agreement %.1f%%), "
          "as-index resolves %d (split agreement %.1f%%)"
          % (st["id"]["resolved"], st["id"]["split_rate"] * 100,
             st["index"]["resolved"], st["index"]["split_rate"] * 100))
    if inputs.gold_ambiguous:
        print("  !! both interpretations agree with the splits about equally well.")
        print("     This is the case where a wrong guess scores against the wrong")
        print("     facts silently. Pass --gold-field / check the values by hand.")
    for sp, r in inputs.gold_report.items():
        print("  %-6s rows=%-5d aligned=%-5d positives=%-5d negatives=%-5d unresolved=%d"
              % (sp, r["rows"], r["aligned"], r["positives"], r["negatives"],
                 r["unresolved"]))

    if not getattr(inputs, "join_ok", True):
        return 2
    if inputs.gold_report["test"]["positives"] != TEST_POSITIVES:
        print("  !! test positives = %d, but the S0 denominator is %d."
              % (inputs.gold_report["test"]["positives"], TEST_POSITIVES))
        print("     The gate is scored on the S0 denominator. Stop and check the join.")
    if inputs.gold_report["train"]["positives"] < 100:
        print("  !! too few train positives: the gold join is probably wrong")

    # Zero-shot check: mean-pooled cosine, no training at all. A correct join puts
    # the gold fact near the top; a scrambled join cannot beat chance. This is the
    # only cheap test that sees an id/vector misalignment, which the split check
    # cannot: both sides are remapped through the same (possibly wrong) table.
    print("\n[4] ZERO-SHOT JOIN CHECK   (no training: mean-pooled cosine, train split)")
    import numpy as np
    np.random.seed(20261228)
    ntest = min(300, int((inputs.gold["train"] >= 0).sum()))
    pos_all = np.where(inputs.gold["train"] >= 0)[0]
    pick = np.random.choice(pos_all, ntest, replace=False)
    fx = inputs.facts_X.astype("float32")
    fm = inputs.facts_M
    fp = (fx * fm[:, :, None]).sum(1) / np.maximum(fm.sum(1, keepdims=True), 1)
    fp /= np.maximum(np.linalg.norm(fp, axis=1, keepdims=True), 1e-9)
    qx = inputs.q["train"]["X"][pick].astype("float32")
    qm = inputs.q["train"]["M"][pick]
    qp = (qx * qm[:, :, None]).sum(1) / np.maximum(qm.sum(1, keepdims=True), 1)
    qp /= np.maximum(np.linalg.norm(qp, axis=1, keepdims=True), 1e-9)
    sims = qp @ fp.T
    hit = (sims.argmax(1) == inputs.gold["train"][pick])
    r1 = float(hit.mean())
    chance = 1.0 / len(inputs.facts_ids)
    print("  train R@1 (zero-shot, %d queries) = %.3f%%   chance = %.3f%%  (%.1fx)"
          % (ntest, r1 * 100, chance * 100, r1 / chance if chance else 0))
    if r1 <= 2 * chance:
        print("  !! at or near chance: the gold join is almost certainly scrambled.")
        print("     The split check cannot see this -- gold and fact_split are remapped")
        print("     through the same table, so a wrong table keeps both consistent.")
        print("     Check that s1_facts_tok.npz ids and vecs are in the same order.")
        inputs.join_ok = False
    else:
        inputs.join_ok = True
    print("  this is a sanity band, not a target: the trained arms should land far")
    print("  above it. A join that is off by a permutation still looks fine to the")
    print("  split check, because both sides go through the same table.")

    print("\n[5] COST (MAC per epoch, all train positives against all facts)")
    ntr = inputs.gold_report["train"]["positives"]
    Tq = int(inputs.q["train"]["lens"].mean())
    Td = int(inputs.facts_lens.mean())
    pairs = ntr * nf
    print("  train positives %d, facts %d, mean tokens q=%d d=%d, proj %d"
          % (ntr, nf, Tq, Td, args.proj_dim))
    print("  maxsim   : %.1f G MAC/epoch  (x120 epochs = %.0f G)"
          % (pairs * Tq * Td * args.proj_dim / 1e9,
             pairs * Tq * Td * args.proj_dim * args.epochs / 1e9))
    print("  pooled   : %.1f G MAC/epoch  (dominated by the projection of all doc tokens)"
          % (nf * Td * D * args.proj_dim / 1e9 + pairs * args.proj_dim / 1e9))
    print("  smoke measures the real number; 3 arms x 18 seeds follows from it")

    print("\n[6] PLAN")
    print("  arms   : %s" % ", ".join(args.arms))
    print("  seeds  : %d per arm, base %d" % (args.seeds, args.seed_base))
    print("  epochs : %d (fixed last epoch, no val selection, no early stopping)"
          % args.epochs)
    print("  test   : read once at the final epoch, n=%d positives" % TEST_POSITIVES)
    print("\n  smoke line:")
    print("    python s6_exp02_train_maxsim.py --smoke --device cuda:0")
    return 0


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="S6 S2: three heads, one protocol")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="= --run --seeds 1 --epochs 3")
    ap.add_argument("--arms", default="mean_head,idf_head,maxsim")
    ap.add_argument("--seeds", type=int, default=18)
    ap.add_argument("--seed-base", type=int, default=20261228)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--proj-dim", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--doc-chunk", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--idf-buckets", type=int, default=4096)
    ap.add_argument("--fact-id-field", default="", help="default: from s1_probe.json")
    ap.add_argument("--fact-split-field", default="")
    ap.add_argument("--query-id-field", default="")
    ap.add_argument("--query-split-field", default="")
    ap.add_argument("--gold-field", default="", help="default: from s1_probe.json / exact match")
    ap.add_argument("--max-split-disagree", type=float, default=0.0,
                    help="allowed fraction of gold facts whose split != query split (default 0)")
    ap.add_argument("--qtype-field", default="")
    ap.add_argument("--resume", action="store_true",
                    help="skip (arm, seed) whose result json already exists")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--keep-dtype", default="float16", choices=("float16", "float32"))
    args = ap.parse_args()
    args.arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in args.arms:
        if a not in ARMS:
            raise SystemExit("unknown arm %r, choose from %s" % (a, ARMS))
    target_epochs, target_seeds = args.epochs, args.seeds
    smoke_epochs = None
    if args.smoke:
        args.run = True
        args.seeds = 1
        args.epochs = 3
        args.eval_every = 1
        smoke_epochs = args.epochs        # the epochs actually run

    t0 = time.time()
    inputs = Inputs(args)

    if args.probe:
        return probe(inputs, args)

    if args.arms.count("idf_head") or args.arms.count("mean_head"):
        if "idf_head" in args.arms:
            print("[idf] hashing %d fact tokens into %d buckets..."
                  % (inputs.facts_X.shape[0] * inputs.facts_X.shape[1], args.idf_buckets))
            tb, df, idf = build_idf(inputs.facts_X, inputs.facts_M, args.idf_buckets)
            inputs.idf = (tb, df, idf)
            qb = {}
            for sp in ("train", "val", "test"):
                lens = inputs.q[sp]["lens"]
                buckets = []
                for i in range(len(lens)):
                    L = int(lens[i])
                    b = []
                    import numpy as np
                    for j in range(L):
                        v = inputs.q[sp]["X"][i, j].astype("float16")
                        b.append(int.from_bytes(
                            hashlib.blake2b(v.tobytes(), digest_size=8).digest(),
                            "little") % args.idf_buckets)
                    buckets.append(b)
                qb[sp] = buckets
            inputs.qbuckets_tr = qb["train"]
            inputs.qbuckets_val = qb["val"]
            inputs.qbuckets_test = qb["test"]
            seen = float((df > 0).mean())
            print("[idf] buckets touched by >=1 fact: %.1f%%   mean df=%.1f"
                  % (seen * 100, df.mean()))

    seed_list = [args.seed_base + i for i in range(args.seeds)]
    print("=" * 100)
    print("S2 TRAIN   arms=%s  seeds=%d  epochs=%d  lr=%g  proj=%d  device=%s"
          % (args.arms, args.seeds, args.epochs, args.lr, args.proj_dim, args.device))
    print("           fixed last epoch, NO val selection (S6_PREREG 6.4)")
    print("=" * 100)

    for arm in args.arms:
        print("\n--- %s ---" % arm)
        for s in seed_list:
            done = os.path.join(inputs.dir, "s2_%s_seed%d.json" % (arm, s))
            if args.resume and os.path.isfile(done):
                print("  [%s seed %d] resume: %s exists, skipped"
                      % (arm, s, os.path.basename(done)))
                continue
            run_one(arm, s, inputs, args)

    res = aggregate(inputs, args, seed_list, args.arms)
    cmp = compare(res, "mean_head")
    print_table(res, cmp, args.epochs, target_seeds, smoke_epochs=smoke_epochs,
                target_epochs=target_epochs)
    report = {"when": time.strftime("%Y-%m-%d %H:%M:%S"),
              "protocol": "S6_PREREG 6.4: fixed epoch %d, no val selection, k=%d"
                          % (args.epochs, args.seeds),
              "config": {"lr": args.lr, "proj_dim": args.proj_dim,
                         "batch_size": args.batch_size, "epochs": args.epochs,
                         "idf_buckets": args.idf_buckets,
                         "keep_dtype": args.keep_dtype},
              "gold": inputs.gold_report, "arms": res, "compare": cmp}
    p = os.path.join(inputs.dir, "s2_maxsim_report.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("\n[saved] %s" % p)
    print("TOTAL %.1fs" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
