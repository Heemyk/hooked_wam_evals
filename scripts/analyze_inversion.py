"""Analyse E6 / B1 (scripts/invert_chunks.py) into summary.md / summary.json. Reads the server
records named in the results (true noise, recovered noise, final latents), so run it where
those records are (the cluster).

Action distances: RMS over the 24 x 7 joint targets of a chunk, divided by the seed-to-seed
distance at the same state and strength (P vs P2). E6's falsifier: round-trip error > 1.

  python scripts/analyze_inversion.py $RUNS/e6-inversion
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import tyro


def rms(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(((a[:, :7] - b[:, :7]) ** 2).mean()))


def typicality(z: np.ndarray) -> tuple[float, float]:
    """(isotropy, spectral flatness) of a video noise tensor (B, C, F, H, W), after StressDream.
    Isotropy: min/max per-channel variance (1 = every channel equally spread, as for N(0, I)).
    Spectral flatness: geometric/arithmetic mean of the 2-D power spectrum over H, W, averaged over
    channels and frames (white noise ~0.56 for a periodogram; structure lowers it)."""
    z = np.asarray(z, np.float64).reshape(-1, *np.asarray(z).shape[-3:])  # (B*C, F, H, W)
    var = z.reshape(z.shape[0], -1).var(1)
    iso = float(var.min() / var.max()) if var.max() > 0 else float("nan")
    ps = np.abs(np.fft.fft2(z - z.mean(axis=(-2, -1), keepdims=True))) ** 2
    ps = ps.reshape(-1, ps.shape[-2] * ps.shape[-1])[:, 1:] + 1e-12  # drop DC
    flat = float(np.mean(np.exp(np.log(ps).mean(1)) / ps.mean(1)))
    return iso, flat


def cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel(), b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main(sweep_dir: tyro.conf.Positional[Path]) -> None:
    rows, A = [], {}
    for f in sorted((sweep_dir / "invert").glob("task*.jsonl")):
        rows += [json.loads(line) for line in f.open()]
        if f.with_suffix(".npz").exists():
            A.update(dict(np.load(f.with_suffix(".npz"))))
    by_unit = defaultdict(dict)
    for r in rows:
        if f"{r['key']}|actions" in A:
            by_unit[r["unit"]][r["name"]] = r
    rec_cache: dict[str, dict] = {}

    def rec(r: dict) -> dict:
        p = r.get("record_path")
        if p not in rec_cache:
            try:
                rec_cache[p] = dict(np.load(p))
            except (OSError, TypeError, ValueError):
                rec_cache[p] = {}
        return rec_cache[p]

    act = lambda u, n: A[f"{by_unit[u][n]['key']}|actions"]  # noqa: E731
    stats = defaultdict(list)
    strengths = sorted({r["cfg_scale"] for r in rows if not r["name"].startswith("b1")}, reverse=True)
    steps = sorted({int(r["name"].split("/E")[1]) for r in rows if "/E" in r["name"]})
    for u, q in by_unit.items():
        for s in strengths:
            w = f"w{s:g}"
            if f"{w}/P" not in q or f"{w}/P2" not in q:
                continue
            d_seed = rms(act(u, f"{w}/P"), act(u, f"{w}/P2"))
            if d_seed <= 0:
                continue
            stats[(w, "seed_spread_rad")].append(d_seed)
            rP = rec(q[f"{w}/P"])
            for n in steps:
                g = lambda k: q.get(f"{w}/{k}{n}")  # noqa: E731
                if g("E") is not None:
                    stats[(w, f"euler{n}_vs_production")].append(rms(act(u, f"{w}/E{n}"), act(u, f"{w}/P")) / d_seed)
                if g("R") is not None and g("E") is not None:
                    stats[(w, f"euler{n}_roundtrip")].append(rms(act(u, f"{w}/R{n}"), act(u, f"{w}/E{n}")) / d_seed)
                if g("RP") is not None:
                    stats[(w, f"production_roundtrip_{n}")].append(rms(act(u, f"{w}/RP{n}"), act(u, f"{w}/P")) / d_seed)
                for inv, label in (("I", "euler"), ("IP", "production")):  # recovered vs true noise
                    rr = rec(g(inv)) if g(inv) is not None else {}
                    for stream in ("video", "action"):
                        eh, e = rr.get(f"final_{stream}"), rP.get(f"noise_{stream}")
                        if eh is None or e is None:
                            continue
                        if stream == "action":
                            # (1, 24, 32): only the first 8 action dims are used; the other 24 are
                            # padding the model may pass through untouched, which would inflate the
                            # cosine (code review 2026-12-24). Report used dims, and padding separately.
                            pad_h, pad = eh[..., 8:], e[..., 8:]
                            stats[(w, f"{label}{n}_noise_cos_action_padding")].append(cos(pad_h, pad))
                            eh, e = eh[..., :8], e[..., :8]
                        stats[(w, f"{label}{n}_noise_cos_{stream}")].append(cos(eh, e))
                        stats[(w, f"{label}{n}_noise_norm_ratio_{stream}")].append(
                            float(np.linalg.norm(eh) / np.sqrt(eh.size)))
                        if stream == "video":  # StressDream typicality: does it still look like noise?
                            iso, flat = typicality(eh)
                            stats[(w, f"{label}{n}_noise_isotropy_video")].append(iso)
                            stats[(w, f"{label}{n}_noise_spectral_flatness_video")].append(flat)
                            if label == "euler" and n == steps[0]:  # reference: the true noise
                                iso0, flat0 = typicality(e)
                                stats[(w, "true_noise_isotropy_video")].append(iso0)
                                stats[(w, "true_noise_spectral_flatness_video")].append(flat0)
                rr, re_ = (rec(g("R")) if g("R") else {}), (rec(g("E")) if g("E") else {})
                rp2 = rec(q[f"{w}/P2"])
                if "final_video" in rr and "final_video" in re_ and "final_video" in rP and "final_video" in rp2:
                    dv_seed = np.linalg.norm(rP["final_video"] - rp2["final_video"])
                    stats[(w, f"euler{n}_video_roundtrip")].append(
                        float(np.linalg.norm(rr["final_video"] - re_["final_video"]) / dv_seed))
        if "w5/P" in q and "w5/P2" in q:  # B1
            d_seed = rms(act(u, "w5/P"), act(u, "w5/P2"))
            for k in ("video", "action"):
                ds = [rms(act(u, n), act(u, "w5/P")) / d_seed for n in q if n.startswith(f"b1/{k}")]
                if ds:
                    stats[("b1", f"vary_{k}_noise_only")].append(float(np.mean(ds)))
    out = [f"# E6 flow reversal and B1 noise split: {len(by_unit)} (state, seed) units", "",
           "Action distances are in units of the seed-to-seed distance at the same state and strength "
           "(1.0 = as different as a fresh noise draw). E6 fails if round-trip error > 1.", "",
           "| strength | quantity | mean | median | n |", "|---|---|---|---|---|"]
    summary = {}
    for (w, k), v in sorted(stats.items()):
        v = np.array(v)
        summary[f"{w}/{k}"] = {"mean": float(v.mean()), "median": float(np.median(v)), "n": int(len(v))}
        out.append(f"| {w} | {k} | {v.mean():.3f} | {np.median(v):.3f} | {len(v)} |")
    out += ["", "Noise norm ratio: ||recovered|| / sqrt(dim); a Gaussian draw gives 1.0 (typical set).",
            "Noise cosine: recovered vs the true noise of the production chunk (or of the Euler chunk)."]
    (sweep_dir / "summary.md").write_text("\n".join(out))
    (sweep_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(out))


if __name__ == "__main__":
    tyro.cli(main)
