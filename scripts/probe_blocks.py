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
  placed       episode outcome (classification, AUC; NaN and skipped without features.json). Also
               reported: AUC of a P(placed | condition, scene) lookup on the same folds, and the
               probe's AUC within each condition (condition alone gives 0.5 there)
  strength     guidance strength, E1 rows only (sweep name contains "e1"; balanced accuracy, so
               the majority class doesn't score)

Every target's chance level is printed. The best site is picked on the same folds it's scored on
(optimistic); leave-one-scene-out reuses its alpha.

  python scripts/probe_blocks.py extract --sweeps e1-strength x8-e4-closed-loop --out $RUNS/e5a-stage0
  python scripts/probe_blocks.py fit --out $RUNS/e5a-stage0
"""

from __future__ import annotations

import json
import os
from collections import Counter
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
    # If set, re-read each cell's 'placed' label from <relabel_runs>/<sweep>/cells/<cell>/features.json
    # (the current success definition) instead of the label frozen into dataset.npz at extraction.
    relabel_runs: Path | None = None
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


def read_record(path: str, proj: np.ndarray) -> tuple[dict[tuple[str, int, int], np.ndarray], int] | None:
    """({(token, step_rank, block): projected vector}, number of token types missing), cond branch
    only; step ranks over the executed denoising passes of this chunk (prefill passes, whose layout
    lacks the split, skipped). None if the record can't be read or holds no activations."""
    try:
        r = np.load(path)
    except (OSError, ValueError):
        return None
    out = {}
    missing = 0
    for tok in TOKENS:
        key = f"act_{tok}_mean"
        if key not in r.files:
            missing += 1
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
    return (out, missing) if out else None


def _cell_rows(args: tuple[Path, int, np.ndarray, str]) -> tuple[list[dict], Counter]:
    """Rows for one cell, and a count of everything dropped or defaulted on the way."""
    cell, every, proj, sweep = args
    n = Counter()
    try:
        meta = json.loads((cell / "meta.json").read_text())
        cj = [json.loads(line) for line in (cell / "chunks.jsonl").open()]
        cz = np.load(cell / "chunks.npz")
        q0s, acts = cz["state/joint_position"], cz["action_chunk"]
    except (OSError, ValueError, KeyError):
        n["cells dropped: meta.json / chunks.jsonl / chunks.npz unreadable"] += 1
        return [], n
    feats = None
    try:
        feats = json.loads((cell / "features.json").read_text())
    except (OSError, ValueError):
        n["cells without readable features.json (placed = NaN, skipped for that target)"] += 1
    if feats is not None and "success" not in feats:
        n["cells whose features.json lacks 'success' (placed = NaN)"] += 1
    placed = float(bool(feats["success"])) if feats is not None and "success" in feats else float("nan")
    try:
        condition = json.loads((cell / "cell.json").read_text()).get("condition", {})
    except (OSError, ValueError):
        condition = {}
    if not condition:
        n["cells without a condition in cell.json (condition = {})"] += 1
    if "seed" not in meta:
        n["cells without a seed in meta.json (seed = -1; CV groups merge)"] += 1
    rows = []
    for i, c in enumerate(cj):
        if i % every:
            continue
        n["chunks considered"] += 1
        if "record_path" not in (c.get("debug") or {}):
            n["chunks dropped: no record_path"] += 1
            continue
        rec = read_record(c["debug"]["record_path"], proj)
        if rec is None:
            n["chunks dropped: record unreadable or without activations"] += 1
            continue
        vecs, missing = rec
        if missing:
            n["chunks whose record lacks a token type (kept; sites may be filtered below)"] += 1
        control = c.get("control") or {}
        if "cfg_scale" not in control:
            n["chunks without cfg_scale in control (strength = 5.0)"] += 1
        rows.append({"sweep": sweep, "cell": cell.name, "scene": meta["scene"], "seed": meta.get("seed", -1),
                     "chunk": i, "cfg_scale": float(control.get("cfg_scale", 5.0)), "condition": condition,
                     "placed": placed, **chunk_targets(q0s[i], acts[i]), "vecs": vecs})
    return rows, n


def extract(cfg: Extract) -> None:
    proj = projection(5120, cfg.dim, cfg.seed)
    counts = Counter()
    jobs = []
    for s in cfg.sweeps:
        for c in sorted((cfg.runs / s / "cells").iterdir()):
            if (c / "meta.json").exists():
                jobs.append((c, cfg.every, proj, s))
            else:
                counts["cells dropped: no meta.json (unfinished)"] += 1
    print(f"{len(jobs)} cells", flush=True)
    rows = []
    with ProcessPoolExecutor(cfg.workers) as ex:
        for i, (r, n) in enumerate(ex.map(_cell_rows, jobs, chunksize=4)):
            rows += r
            counts.update(n)
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)} cells, {len(rows)} chunks", flush=True)
    keys = sorted({k for r in rows for k in r["vecs"]})
    # keep sites present in >= 95% of chunks (step counts can differ chunk to chunk)
    count = {k: sum(k in r["vecs"] for r in rows) for k in keys}
    kept = [k for k in keys if count[k] >= 0.95 * len(rows)]
    counts["sites dropped: present in < 95% of chunks"] = len(keys) - len(kept)
    keys = kept
    n_before = len(rows)
    rows = [r for r in rows if all(k in r["vecs"] for k in keys)]
    counts["chunks dropped: missing a kept site"] = n_before - len(rows)
    print("dropped / defaulted:", flush=True)
    for k, v in sorted(counts.items()):
        print(f"  {v:6d}  {k}", flush=True)
    X = np.stack([np.stack([r["vecs"][k] for k in keys]) for r in rows])  # (n, sites, dim)
    meta = {k: np.array([r[k] for r in rows]) for k in
            ("sweep", "cell", "scene", "seed", "chunk", "cfg_scale", "placed", "plan_dz", "plan_dxy", "plan_step",
             "gripper")}
    meta["condition"] = np.array([json.dumps(r["condition"], sort_keys=True) for r in rows])
    cfg.out.mkdir(parents=True, exist_ok=True)
    (cfg.out / "extract_counts.json").write_text(json.dumps(dict(counts), indent=1))
    np.savez(cfg.out / "dataset.npz", X=X, sites=np.array(keys, dtype=object), **meta)
    print(f"wrote {X.shape} ({X.nbytes / 1e9:.1f} GB) to {cfg.out / 'dataset.npz'}", flush=True)


def fold_ids(groups: np.ndarray, folds: int) -> np.ndarray:
    """Grouped k-fold assignment (fixed permutation of the groups), shared by every scorer below."""
    ug = np.unique(groups)
    fold_of = {g: i % folds for i, g in enumerate(np.random.default_rng(0).permutation(ug))}
    return np.array([fold_of[g] for g in groups])


def one_hot(y: np.ndarray, classify: bool) -> tuple[np.ndarray, np.ndarray | None]:
    classes = np.unique(y) if classify else None
    Y = (y[:, None] == classes[None]).astype(np.float32) if classify else y[:, None].astype(np.float32)
    return Y, classes


def ridge_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, alphas: list[float], folds: int,
             classify: bool) -> tuple[float, float, np.ndarray]:
    """Grouped k-fold; returns (score, best alpha, out-of-fold predictions at that alpha).
    Score: R^2 (regression), AUC (binary) or balanced accuracy (multiclass, one-vs-rest ridge)."""
    f = fold_ids(groups, folds)
    Y, classes = one_hot(y, classify)
    best = (-np.inf, None, None)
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
            best = (s, a, pred)
    return best


def sep3_cv(X: np.ndarray, yb: np.ndarray, groups: np.ndarray, folds: int) -> float:
    """Linear separability in the top-3 principal components, after
    "Steering robustness into world action models via mechanistic interpretability and optimal control" (Hong et al., Georgia Tech, arXiv 2607.14943), who find it predicts steerability. Their version: PCA on per-pair contrastive
    differences, linear SVM, hinge loss. Ours (a variant, not a replication): PCA on the
    activations and a logistic classifier, both fit on the training folds, balanced accuracy on
    held-out (scene, seed) groups (0.5 = chance, 1 = separable)."""
    f = fold_ids(groups, folds)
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
    Y, classes = one_hot(y, classify)
    if classify and len(np.unique(y[held])) < len(classes):
        return float("nan")
    mu, sd = X[~held].mean(0), X[~held].std(0) + 1e-6
    Xtr, Xte = (X[~held] - mu) / sd, (X[held] - mu) / sd
    ym = Y[~held].mean(0)
    W = np.linalg.solve(Xtr.T @ Xtr + alpha * np.eye(X.shape[1]), Xtr.T @ (Y[~held] - ym))
    return round(score(Y[held], Xte @ W + ym, classify, classes), 3)


def auc(s: np.ndarray, lab: np.ndarray) -> float:
    """ROC AUC by average ranks (ties count half: a constant score gives exactly 0.5)."""
    lab = lab.astype(bool)
    n1, n0 = int(lab.sum()), int((~lab).sum())
    if not n1 or not n0:
        return float("nan")
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    return float((r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def score(Y: np.ndarray, pred: np.ndarray, classify: bool, classes) -> float:
    if not classify:
        return float(1 - ((Y - pred) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())
    if len(classes) == 2:
        return auc(pred[:, 1] - pred[:, 0], Y[:, 1])
    # balanced accuracy: mean per-class recall (chance = 1 / n_classes whatever the class shares)
    true, hit = Y.argmax(1), pred.argmax(1)
    return float(np.mean([(hit[true == c] == c).mean() for c in range(len(classes)) if (true == c).any()]))


def chance(classify: bool, classes) -> tuple[float, str]:
    if not classify:
        return 0.0, "R^2"
    if len(classes) == 2:
        return 0.5, "AUC"
    return 1.0 / len(classes), "balanced accuracy"


def lookup_auc(y: np.ndarray, keys: np.ndarray, fallback: np.ndarray, groups: np.ndarray, folds: int) -> float:
    """AUC of P(y | key) estimated on the training folds (same grouped folds as the probes);
    unseen keys fall back to P(y | fallback key), then to the training-fold mean."""
    f = fold_ids(groups, folds)
    pred = np.zeros(len(y))
    for k in range(folds):
        tr, te = f != k, f == k
        if not te.any():
            continue
        p_key = {kk: y[tr][keys[tr] == kk].mean() for kk in np.unique(keys[tr])}
        p_fb = {kk: y[tr][fallback[tr] == kk].mean() for kk in np.unique(fallback[tr])}
        base = y[tr].mean()
        pred[te] = [p_key.get(kk, p_fb.get(fb, base)) for kk, fb in zip(keys[te], fallback[te])]
    return auc(pred, y)


def within_auc(s: np.ndarray, y: np.ndarray, cond: np.ndarray) -> tuple[float, int]:
    """Mean AUC within each condition that has both classes (condition can't explain it); and
    how many conditions entered."""
    a = [auc(s[cond == c], y[cond == c]) for c in np.unique(cond) if len(np.unique(y[cond == c])) == 2]
    return (float(np.mean(a)) if a else float("nan")), len(a)


def relabel_placed(runs: Path, sweep: np.ndarray, cell: np.ndarray, old: np.ndarray) -> np.ndarray:
    """'placed' per row from the cells' current features.json ('success'); NaN where unreadable.
    Prints how many rows and cells changed label."""
    new, cache, flips = np.full(len(old), np.nan, np.float32), {}, Counter()
    for i, (s, c) in enumerate(zip(sweep, cell)):
        key = (str(s), str(c))
        if key not in cache:
            try:
                f = json.loads((runs / key[0] / "cells" / key[1] / "features.json").read_text())
                cache[key] = float(bool(f["success"])) if "success" in f else float("nan")
            except (OSError, ValueError):
                cache[key] = float("nan")
            if not (np.isnan(cache[key]) and np.isnan(old[i])) and cache[key] != old[i]:
                flips[f"{old[i]:.0f}->{cache[key]:.0f}"] += 1
        new[i] = cache[key]
    changed = int(np.sum(~((new == old) | (np.isnan(new) & np.isnan(old)))))
    print(f"placed relabelled from {runs}: {changed}/{len(old)} rows changed; cells by change "
          f"{dict(flips)}; positives {np.nanmean(old):.3f} -> {np.nanmean(new):.3f}", flush=True)
    return new


def fit(cfg: Fit) -> None:
    d = np.load(cfg.out / "dataset.npz", allow_pickle=True)
    X, sites = d["X"], [(str(a), int(b), int(c)) for a, b, c in d["sites"]]  # fp16; cast per site
    groups_all = np.array([f"{a}-{b}" for a, b in zip(d["scene"], d["seed"])])
    is_e1 = np.array(["e1" in str(s) for s in d["sweep"]])
    targets = {"plan_dz": False, "plan_dxy": False, "plan_step": False, "gripper": True, "placed": True}
    if len(np.unique(d["cfg_scale"][is_e1])) > 1:
        targets["strength"] = True  # fit on E1 rows only (the sweep that varies strength by design)
    else:
        print("strength: no E1 rows (sweep name containing 'e1') with more than one strength, skipped", flush=True)
    ys = {t: (d["cfg_scale"] if t == "strength" else d[t]).astype(np.float32) for t in targets}
    if cfg.relabel_runs is not None:
        ys["placed"] = relabel_placed(cfg.relabel_runs, d["sweep"], d["cell"], ys["placed"])
    res = {"n": int(len(X)), "sites": [list(map(str, s)) for s in sites], "scores": {}, "chance": {},
           "n_rows": {}, "rows": {}, "alphas": {}}
    for t, cls in targets.items():
        mask = np.isfinite(ys[t]) & (is_e1 if t == "strength" else True)
        y, groups = ys[t][mask], groups_all[mask]
        if len(np.unique(y)) < 2:
            print(f"{t}: constant in this data, skipped", flush=True)
            continue
        ch, metric = chance(cls, np.unique(y) if cls else None)
        res["chance"][t], res["n_rows"][t] = [ch, metric], int(mask.sum())
        res["rows"][t] = "E1 rows only" if t == "strength" else (
            f"{int((~mask).sum())} rows without a known value skipped" if (~mask).any() else "all rows")
        print(f"{t:10s} {metric}, chance {ch:.3f}, {mask.sum()} rows ({res['rows'][t]})", flush=True)
        cond = d["condition"][mask]
        if t == "placed":
            scn = np.array([str(s) for s in d["scene"][mask]])
            res.setdefault("baseline", {})[t] = lookup_auc(y, np.char.add(np.char.add(cond.astype(str), "|"), scn),
                                                           cond.astype(str), groups, cfg.folds)
            print(f"{t:10s} condition+scene lookup AUC (same folds) {res['baseline'][t]:.3f}", flush=True)
        sc, sep, al, wc = [], [], [], []
        # binary version for the separability score: the class, or above/below the median
        yb = ((y == np.unique(y)[-1]) if cls else (y > np.median(y))).astype(np.float64)
        for j in range(len(sites)):
            Xj = X[:, j].astype(np.float32)
            Xj = Xj if mask.all() else Xj[mask]
            s, a, pred = ridge_cv(Xj, y, groups, cfg.alphas, cfg.folds, cls)
            sc.append(s)
            al.append(a)
            if t == "placed":
                w, n_c = within_auc(pred[:, 1] - pred[:, 0], y, cond)
                wc.append(w)
                res.setdefault("within_condition_n", {})[t] = n_c
            sep.append(sep3_cv(Xj.astype(np.float64), yb, groups, cfg.folds))
        res["scores"][t] = sc
        res["alphas"][t] = al
        res.setdefault("sep3", {})[t] = sep
        if wc:
            res.setdefault("within_condition", {})[t] = wc
        print(f"{t:10s} best 3-PC separability {np.nanmax(sep):.3f} at {sites[int(np.nanargmax(sep))]}", flush=True)
        best = int(np.nanargmax(sc))
        extra = f", within-condition AUC {wc[best]:.3f}" if wc else ""
        print(f"{t:10s} best site {sites[best]} score {sc[best]:.3f} (selected on the same folds: optimistic; "
              f"chance {ch:.3f}){extra}", flush=True)
        # leave-one-scene-out at the best site, with the alpha selected there
        Xb = X[:, best].astype(np.float32)
        Xb = Xb if mask.all() else Xb[mask]
        scenes = d["scene"][mask]
        lo = [leave_out(Xb, y, scenes == sc_, al[best], cls) for sc_ in np.unique(scenes)]
        res.setdefault("leave_scene_out_at_best", {})[t] = lo
    (cfg.out / "probe_scores.json").write_text(json.dumps(res))
    write_summary(cfg.out, res, sites)


def write_summary(out: Path, res: dict, sites: list[tuple]) -> None:
    blocks = sorted({s[2] for s in sites})
    steps = sorted({s[1] for s in sites})
    lines = [f"# E5a stage 0: probe scores per block ({res['n']} chunks)", "",
             "Score: R^2 for continuous targets, AUC for binary, balanced accuracy for strength (E1 rows only). "
             "Grouped 5-fold CV by (scene, seed). Rows: block; columns: token type @ executed DiT step. "
             "The best site is selected on the same folds it is scored on, so its score is optimistic.", ""]
    for t, sc in res["scores"].items():
        ch, metric = res["chance"][t]
        wc = res.get("within_condition", {}).get(t)
        lines += [f"## {t}", "", f"{metric} on {res['n_rows'][t]} rows ({res['rows'][t]}); chance {ch:.3f}."]
        if t in res.get("baseline", {}):
            lines += [f"Condition+scene lookup baseline (P({t} | condition, scene) from the training folds): "
                      f"AUC {res['baseline'][t]:.3f}. Cells: AUC / within-condition AUC (mean over "
                      f"{res['within_condition_n'][t]} conditions with both outcomes; chance 0.5)."]
        lines += ["", "| block | " + " | ".join(f"{tok[0]}@{st}" for tok in TOKENS for st in steps) + " |",
                  "|---|" + "---|" * (len(TOKENS) * len(steps))]
        for b in blocks:
            cells = []
            for tok in TOKENS:
                for st in steps:
                    j = sites.index((tok, st, b)) if (tok, st, b) in sites else None
                    cells.append("–" if j is None else f"{sc[j]:.2f}" + (f" / {wc[j]:.2f}" if wc else ""))
            lines.append(f"| {b} | " + " | ".join(cells) + " |")
        best = int(np.nanargmax(sc))
        lines += ["", f"Best site {sites[best]}: {sc[best]:.3f} (selected on the same folds: optimistic; "
                      f"alpha {res['alphas'][t][best]:g}). Leave-one-scene-out there, same alpha: "
                      f"{res['leave_scene_out_at_best'][t]}", ""]
        if t in res.get("sep3", {}):
            sp = res["sep3"][t]
            top = np.argsort(np.nan_to_num(sp, nan=-1))[::-1][:5]
            lines += ["3-PC linear separability (balanced accuracy, chance 0.5; after Hong et al., arXiv 2607.14943), "
                      "top sites: " + ", ".join(f"{sites[j]} {sp[j]:.2f}" for j in top), ""]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines[:4]))


if __name__ == "__main__":
    cmd = tyro.extras.subcommand_cli_from_dict({"extract": Extract, "fit": Fit})
    extract(cmd) if isinstance(cmd, Extract) else fit(cmd)
