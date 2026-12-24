"""E5a stage 0: which DiT blocks and denoising steps carry behaviour, from pooled activations
already recorded in closed-loop sweeps (see docs/plan_e5_e6.md). CPU only.

  extract: for every k-th chunk of every finished cell, read the server record (pooled activations
           per block x executed DiT step x token type), randomly project each 5120-d vector to
           `dim` dims (one fixed Gaussian projection; linear decodability is roughly preserved),
           and compute the chunk's targets. Writes <out>/dataset.npz.
  fit:     per (block, step, token type), ridge probes with grouped cross-validation by
           (scene, seed), and leave-one-scene-out. Writes <out>/probe_scores.json and a summary.

Targets per chunk (from the chunk's own action output and episode outcome):
  plan_dz      planned fingertip height change over the chunk (m), forward kinematics
  plan_dxy     planned horizontal fingertip travel (m)
  plan_step    mean commanded joint step (rad per tick)
  gripper      gripper command at the end of the chunk (closed = 1)
  placed       episode outcome (classification, AUC)
  strength     guidance strength (classification when the sweeps vary it, e.g. E1)

  python scripts/probe_blocks.py extract --sweeps e1-strength x8-e4-closed-loop --out $RUNS/e5a-stage0
  python scripts/probe_blocks.py fit --out $RUNS/e5a-stage0
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tyro

from sim_evals.kinematics import tcp_position

TOKENS = ("video", "action", "state")


@dataclass
class Extract:
    sweeps: list[str]
    out: Path
    runs: Path = Path(os.environ.get("RUNS", "runs"))
    every: int = 3  # use every k-th chunk
    dim: int = 256
    workers: int = 16
    seed: int = 0


@dataclass
class Fit:
    out: Path
    alphas: list[float] = field(default_factory=lambda: [1.0, 10.0, 100.0, 1000.0])
    folds: int = 5


def projection(d_in: int, dim: int, seed: int) -> np.ndarray:
    return (np.random.default_rng(seed).standard_normal((d_in, dim)) / np.sqrt(dim)).astype(np.float32)


def chunk_targets(q0: np.ndarray, act: np.ndarray) -> dict[str, float]:
    q = np.vstack([q0[None, :7], act[:, :7]])
    tcp = tcp_position(q)
    return {"plan_dz": float(tcp[-1, 2] - tcp[0, 2]),
            "plan_dxy": float(np.linalg.norm(tcp[-1, :2] - tcp[0, :2])),
            "plan_step": float(np.linalg.norm(np.diff(q, axis=0), axis=1).mean()),
            "gripper": float(act[-1, 7] > 0.5)}


def read_record(path: str, proj: np.ndarray) -> tuple[dict[tuple[str, int, int], np.ndarray], list[int]] | None:
    """{(token, step_rank, block): projected vector}, cond branch only; step ranks over the
    executed denoising passes of this chunk (prefill passes, whose layout lacks the split, skipped)."""
    try:
        r = np.load(path)
    except (OSError, ValueError):
        return None
    out = {}
    steps = None
    for tok in TOKENS:
        key = f"act_{tok}_mean"
        if key not in r.files:
            continue
        idx = r[f"{key}_index"]  # rows (branch, step, block)
        a = r[key].reshape(len(idx), -1).astype(np.float32)
        keep = idx[:, 0] == 0
        idx, a = idx[keep], a[keep]
        steps = sorted(set(idx[:, 1].tolist()))
        rank = {s: i for i, s in enumerate(steps)}
        pa = a @ proj
        for (_, st, bl), v in zip(idx, pa):
            out[(tok, rank[int(st)], int(bl))] = v.astype(np.float16)
    return (out, steps) if out else None


def _cell_rows(args: tuple[Path, int, np.ndarray, str]) -> list[dict]:
    cell, every, proj, sweep = args
    try:
        meta = json.loads((cell / "meta.json").read_text())
        feats = json.loads((cell / "features.json").read_text()) if (cell / "features.json").exists() else {}
        cj = [json.loads(line) for line in (cell / "chunks.jsonl").open()]
        cz = np.load(cell / "chunks.npz")
        q0s, acts = cz["state/joint_position"], cz["action_chunk"]
    except (OSError, ValueError, KeyError):
        return []
    rows = []
    for i, c in enumerate(cj):
        if i % every or "record_path" not in (c.get("debug") or {}):
            continue
        rec = read_record(c["debug"]["record_path"], proj)
        if rec is None:
            continue
        vecs, _ = rec
        rows.append({"sweep": sweep, "cell": cell.name, "scene": meta["scene"], "seed": meta.get("seed", -1),
                     "chunk": i, "cfg_scale": float(c["control"].get("cfg_scale", 5.0)),
                     "condition": json.loads((cell / "cell.json").read_text()).get("condition", {}),
                     "placed": float(bool(feats.get("success"))),
                     **chunk_targets(q0s[i], acts[i]), "vecs": vecs})
    return rows


def extract(cfg: Extract) -> None:
    proj = projection(5120, cfg.dim, cfg.seed)
    jobs = [(c, cfg.every, proj, s) for s in cfg.sweeps
            for c in sorted((cfg.runs / s / "cells").iterdir()) if (c / "meta.json").exists()]
    print(f"{len(jobs)} cells", flush=True)
    rows = []
    with ProcessPoolExecutor(cfg.workers) as ex:
        for i, r in enumerate(ex.map(_cell_rows, jobs, chunksize=4)):
            rows += r
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)} cells, {len(rows)} chunks", flush=True)
    keys = sorted({k for r in rows for k in r["vecs"]})
    # keep sites present in >= 95% of chunks (step counts can differ chunk to chunk)
    count = {k: sum(k in r["vecs"] for r in rows) for k in keys}
    keys = [k for k in keys if count[k] >= 0.95 * len(rows)]
    rows = [r for r in rows if all(k in r["vecs"] for k in keys)]
    X = np.stack([np.stack([r["vecs"][k] for k in keys]) for r in rows])  # (n, sites, dim)
    meta = {k: np.array([r[k] for r in rows]) for k in
            ("sweep", "cell", "scene", "seed", "chunk", "cfg_scale", "placed", "plan_dz", "plan_dxy", "plan_step",
             "gripper")}
    meta["condition"] = np.array([json.dumps(r["condition"], sort_keys=True) for r in rows])
    cfg.out.mkdir(parents=True, exist_ok=True)
    np.savez(cfg.out / "dataset.npz", X=X, sites=np.array(keys, dtype=object), **meta)
    print(f"wrote {X.shape} ({X.nbytes / 1e9:.1f} GB) to {cfg.out / 'dataset.npz'}", flush=True)


def ridge_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, alphas: list[float], folds: int,
             classify: bool) -> tuple[float, float]:
    """Grouped k-fold; returns (score, best alpha). Score: R^2 (regression) or AUC (binary) or
    accuracy (multiclass, one-vs-rest ridge)."""
    ug = np.unique(groups)
    fold_of = {g: i % folds for i, g in enumerate(np.random.default_rng(0).permutation(ug))}
    f = np.array([fold_of[g] for g in groups])
    classes = np.unique(y) if classify else None
    Y = (y[:, None] == classes[None]).astype(np.float32) if classify else y[:, None].astype(np.float32)
    best = (-np.inf, None)
    for a in alphas:
        pred = np.zeros_like(Y)
        for k in range(folds):
            tr, te = f != k, f == k
            if not te.any() or not tr.any():
                continue
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
            ym = Y[tr].mean(0)
            W = np.linalg.solve(Xtr.T @ Xtr + a * np.eye(X.shape[1]), Xtr.T @ (Y[tr] - ym))
            pred[te] = Xte @ W + ym
        s = score(Y, pred, classify, classes)
        if s > best[0]:
            best = (s, a)
    return best


def sep3_cv(X: np.ndarray, yb: np.ndarray, groups: np.ndarray, folds: int) -> float:
    """Linear separability in the top-3 principal components, after
    "Steering robustness into world action models via mechanistic interpretability and optimal control" (Hong et al., Georgia Tech, arXiv 2607.14943), who find it predicts steerability. Their version: PCA on per-pair contrastive
    differences, linear SVM, hinge loss. Ours (a variant, not a replication): PCA on the
    activations and a logistic classifier, both fit on the training folds, balanced accuracy on
    held-out (scene, seed) groups (0.5 = chance, 1 = separable)."""
    ug = np.unique(groups)
    fold_of = {g: i % folds for i, g in enumerate(np.random.default_rng(0).permutation(ug))}
    f = np.array([fold_of[g] for g in groups])
    correct = np.zeros(len(yb), bool)
    seen = np.zeros(len(yb), bool)
    for k in range(folds):
        tr, te = f != k, f == k
        if not te.any() or len(np.unique(yb[tr])) < 2:
            continue
        mu = X[tr].mean(0)
        _, _, vt = np.linalg.svd(X[tr] - mu, full_matrices=False)
        Z = lambda A: np.c_[(A - mu) @ vt[:3].T, np.ones(len(A))]  # noqa: E731
        Ztr, Zte = Z(X[tr]), Z(X[te])
        sd = Ztr[:, :3].std(0) + 1e-6
        Ztr[:, :3] /= sd
        Zte[:, :3] /= sd
        w = np.zeros(4)
        for _ in range(25):  # Newton steps, small ridge
            pr = 1 / (1 + np.exp(-Ztr @ w))
            H = Ztr.T @ (Ztr * (pr * (1 - pr))[:, None]) + 1e-3 * np.eye(4)
            w -= np.linalg.solve(H, Ztr.T @ (pr - yb[tr]) + 1e-3 * w)
        correct[te] = (Zte @ w > 0) == (yb[te] > 0.5)
        seen[te] = True
    acc = [correct[seen & (yb == c)].mean() for c in (0, 1) if (seen & (yb == c)).any()]
    return float(np.mean(acc)) if len(acc) == 2 else float("nan")


def leave_out(X: np.ndarray, y: np.ndarray, held: np.ndarray, alpha: float, classify: bool) -> float:
    """Train on ~held, score on held (e.g. one scene)."""
    classes = np.unique(y) if classify else None
    Y = (y[:, None] == classes[None]).astype(np.float32) if classify else y[:, None].astype(np.float32)
    mu, sd = X[~held].mean(0), X[~held].std(0) + 1e-6
    Xtr, Xte = (X[~held] - mu) / sd, (X[held] - mu) / sd
    ym = Y[~held].mean(0)
    W = np.linalg.solve(Xtr.T @ Xtr + alpha * np.eye(X.shape[1]), Xtr.T @ (Y[~held] - ym))
    if classify and len(np.unique(y[held])) < len(classes):
        return float("nan")
    return round(score(Y[held], Xte @ W + ym, classify, classes), 3)


def score(Y: np.ndarray, pred: np.ndarray, classify: bool, classes) -> float:
    if not classify:
        return float(1 - ((Y - pred) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())
    if len(classes) == 2:  # AUC by ranks
        s, lab = pred[:, 1] - pred[:, 0], Y[:, 1]
        r = s.argsort().argsort() + 1
        n1 = lab.sum()
        n0 = len(lab) - n1
        return float((r[lab == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))
    return float((pred.argmax(1) == Y.argmax(1)).mean())


def fit(cfg: Fit) -> None:
    d = np.load(cfg.out / "dataset.npz", allow_pickle=True)
    X, sites = d["X"], [(str(a), int(b), int(c)) for a, b, c in d["sites"]]  # fp16; cast per site
    groups = np.array([f"{a}-{b}" for a, b in zip(d["scene"], d["seed"])])
    targets = {"plan_dz": False, "plan_dxy": False, "plan_step": False, "gripper": True, "placed": True}
    if len(np.unique(d["cfg_scale"])) > 1:
        targets["strength"] = True
    ys = {t: (d["cfg_scale"] if t == "strength" else d[t]).astype(np.float32) for t in targets}
    res = {"n": int(len(X)), "sites": [list(map(str, s)) for s in sites], "scores": {}}
    for t, cls in targets.items():
        if len(np.unique(ys[t])) < 2:
            print(f"{t}: constant in this data, skipped", flush=True)
            continue
        sc, sep = [], []
        # binary version for the separability score: the class, or above/below the median
        yb = ((ys[t] == np.unique(ys[t])[-1]) if cls else (ys[t] > np.median(ys[t]))).astype(np.float64)
        for j in range(len(sites)):
            Xj = X[:, j].astype(np.float32)
            s, a = ridge_cv(Xj, ys[t], groups, cfg.alphas, cfg.folds, cls)
            sc.append(s)
            sep.append(sep3_cv(Xj.astype(np.float64), yb, groups, cfg.folds))
        res["scores"][t] = sc
        res.setdefault("sep3", {})[t] = sep
        print(f"{t:10s} best 3-PC separability {np.nanmax(sep):.3f} at {sites[int(np.nanargmax(sep))]}", flush=True)
        best = int(np.nanargmax(sc))
        print(f"{t:10s} best site {sites[best]} score {sc[best]:.3f}", flush=True)
        # leave-one-scene-out at the best site
        lo = [leave_out(X[:, best].astype(np.float32), ys[t], d["scene"] == sc_, cfg.alphas[1], cls)
              for sc_ in np.unique(d["scene"])]
        res.setdefault("leave_scene_out_at_best", {})[t] = lo
    (cfg.out / "probe_scores.json").write_text(json.dumps(res))
    write_summary(cfg.out, res, sites)


def write_summary(out: Path, res: dict, sites: list[tuple]) -> None:
    blocks = sorted({s[2] for s in sites})
    steps = sorted({s[1] for s in sites})
    lines = [f"# E5a stage 0: probe scores per block ({res['n']} chunks)", "",
             "Score: R^2 for continuous targets, AUC for binary, accuracy for strength. "
             "Grouped 5-fold CV by (scene, seed). Rows: block; columns: token type @ executed DiT step.", ""]
    for t, sc in res["scores"].items():
        lines += [f"## {t}", "", "| block | " + " | ".join(f"{tok[0]}@{st}" for tok in TOKENS for st in steps) + " |",
                  "|---|" + "---|" * (len(TOKENS) * len(steps))]
        for b in blocks:
            cells = []
            for tok in TOKENS:
                for st in steps:
                    j = sites.index((tok, st, b)) if (tok, st, b) in sites else None
                    cells.append("–" if j is None else f"{sc[j]:.2f}")
            lines.append(f"| {b} | " + " | ".join(cells) + " |")
        lines += ["", f"Leave-one-scene-out at the best site: {res['leave_scene_out_at_best'][t]}", ""]
        if t in res.get("sep3", {}):
            sp = res["sep3"][t]
            top = np.argsort(np.nan_to_num(sp, nan=-1))[::-1][:5]
            lines += ["3-PC linear separability (balanced accuracy; after Hong et al., arXiv 2607.14943), top sites: "
                      + ", ".join(f"{sites[j]} {sp[j]:.2f}" for j in top), ""]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines[:4]))


if __name__ == "__main__":
    cmd = tyro.extras.subcommand_cli_from_dict({"extract": Extract, "fit": Fit})
    extract(cmd) if isinstance(cmd, Extract) else fit(cmd)
