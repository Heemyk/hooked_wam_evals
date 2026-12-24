"""Local dashboard for sim-evals on the Kempner cluster: jobs, GPU caps, GPU-hours, sweep progress,
and results (per-condition summaries and every finished episode's videos and metrics).

  python3 infra/kempner/dashboard.py            # then open http://127.0.0.1:8765

Stdlib only. Read-only on the cluster: it never submits or cancels. All data comes over the SSH
master connection (`ssh -fN kempner` in a terminal first): ONE scheduler command per minute (the
handbook asks for >= 60 s between scheduler queries); sweep progress and a results sync every
5 minutes. The sync rsyncs each finished cell's small files (cell.json, meta.json, features.json)
and both exterior-camera videos into runs/kempner/ here; wrist videos are fetched when opened.
GPU-hours come from `sreport` (hourly rollups, so the last hour may be missing) and `sacct`
(this cluster rejects sacct windows wider than ~3 days).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
from sim_evals.results import load_cells, spec_total, summarise  # noqa: E402  (stdlib-only module)

LOCAL_RUNS = REPO / "runs" / "kempner"  # synced results (runs/ is gitignored)
ENV = re.search(r"^export LAB=(\S+)", (HERE / "env.sh").read_text(), re.M)
REMOTE_ENV = f"{ENV.group(1)}/sim-evals/infra/kempner/env.sh" if ENV else ""
USER_CAP, LAB_CAP = 16, 96  # concurrent GPUs on kempner, kempner_h100, kempner_h200, kempner_rtx
CAPPED = {"kempner", "kempner_h100", "kempner_h200", "kempner_rtx"}
SCHED_EVERY, SWEEP_EVERY = 60, 300

REMOTE = r"""
source {env}
echo '##QUEUE'; squeue --me -h -o '%i|%j|%P|%T|%M|%l|%D|%b|%R|%V|%S'
echo '##LABQ'; squeue -A $KEMPNER_ACCOUNT -h -t R -o '%u|%P|%b|%D'
echo '##HIST'; sacct -X -n -P -S now-3days -o JobID,JobName,Partition,State,ElapsedRaw,AllocTRES,Start,End,ExitCode
echo '##SHARE'; sshare -n -P -U -u $USER -o Account,FairShare,RawUsage
for d in 1 7 30; do
  echo "##REPORT $d"
  sreport -nP -t hours cluster AccountUtilizationByUser Accounts=$KEMPNER_ACCOUNT Start=$(date -d "-$d days" +%FT%H:00) End=now -T gres/gpu
done
"""
REMOTE_SWEEPS = r"""
source {env}
echo "##RUNS $RUNS"
for f in $RUNS/*/sweep.json; do
  [ -e "$f" ] || continue; d=$(dirname "$f")
  done=$(ls "$d"/cells/*/meta.json 2>/dev/null | grep -v '\.partial-' | wc -l); partial=$(ls -d "$d"/cells/*.partial-* 2>/dev/null | wc -l)
  echo "$(basename "$d")|$done|$partial|$(tr -d '\n' < "$f")"
done
for f in $RUNS/*/screen_spec.json; do
  [ -e "$f" ] || continue; d=$(dirname "$f")
  echo "$(basename "$d")|$(cat "$d"/screen/*.jsonl 2>/dev/null | wc -l)|0|$(tr -d '\n' < "$f")"
done
"""
# rsync filter for the results sync: finished cells only (no .partial-*), small files + exterior videos
SYNC_FILTER = ["--exclude=*.partial-*", "--include=*/", "--include=sweep.json", "--include=screen_spec.json",
               "--include=summary.md", "--include=cells/*/cell.json", "--include=cells/*/meta.json",
               "--include=cells/*/features.json", "--include=cells/*/cam_ext1.mp4",
               "--include=cells/*/cam_ext2.mp4", "--include=screen/*.jsonl", "--exclude=*"]
SYNC_NOW = threading.Event()

STATE: dict = {"error": "starting…", "updated": None}
RESULTS: dict = {"sweeps": [], "synced": None, "error": None}
REMOTE_RUNS: dict = {"path": None}
LOCK = threading.Lock()


sweep_total = spec_total


def ssh(script: str, timeout: int = 90) -> str:
    out = subprocess.run(["ssh", "-o", "BatchMode=yes", "kempner", "bash -s"], input=script, text=True,
                         capture_output=True, timeout=timeout)
    if out.returncode != 0 and not out.stdout:
        raise RuntimeError(out.stderr.strip() or f"ssh exit {out.returncode}")
    return out.stdout


def sections(text: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    cur = None
    for line in text.splitlines():
        if line.startswith("##"):
            cur = line[2:].strip()
            out[cur] = []
        elif cur and line.strip():
            out[cur].append(line)
    return out


def gpus(tres: str) -> int:
    """GPU count from squeue %b ('gres/gpu:2', 'gres:gpu:nvidia_x:1') or sacct AllocTRES ('gres/gpu=2')."""
    m = re.search(r"gres/gpu[=:](\d+)\b", tres) or re.search(r"gpu(?::[\w.-]+)?:(\d+)", tres)
    return int(m.group(1)) if m else 0


def parse(text: str) -> dict:
    s = sections(text)
    queue = []
    for line in s.get("QUEUE", []):
        jid, name, part, st, t, lim, nodes, gres, reason, submit, start = (line.split("|") + [""] * 11)[:11]
        queue.append({"id": jid, "name": name, "partition": part, "state": st, "time": t, "limit": lim,
                      "nodes": nodes, "gpus": gpus(gres) * max(1, int(nodes or 1)), "where": reason,
                      "submitted": submit, "start": start})
    held = sum(j["gpus"] for j in queue if j["state"] == "RUNNING" and j["partition"] in CAPPED)
    lab_held = 0
    lab_users: dict[str, int] = {}
    for line in s.get("LABQ", []):
        u, part, gres, nodes = (line.split("|") + [""] * 4)[:4]
        g = gpus(gres) * max(1, int(nodes or 1))
        if part in CAPPED:
            lab_held += g
        lab_users[u] = lab_users.get(u, 0) + g
    hist, my_gpu_h_3d = [], 0.0
    for line in s.get("HIST", []):
        jid, name, part, st, el, tres, start, end, ec = (line.split("|") + [""] * 9)[:9]
        g = gpus(tres)
        gh = g * int(el or 0) / 3600
        my_gpu_h_3d += gh
        hist.append({"id": jid, "name": name, "partition": part, "state": st.split()[0] if st else "",
                     "elapsed_h": int(el or 0) / 3600, "gpus": g, "gpu_h": gh, "start": start, "end": end,
                     "exit": ec})
    share = [dict(zip(("account", "fairshare", "raw_usage"), line.split("|"))) for line in s.get("SHARE", [])]
    reports = {}
    for key, lines in s.items():
        if key.startswith("REPORT"):
            days = key.split()[1]
            rows = [line.split("|") for line in lines]
            lab = next((float(r[5]) for r in rows if len(r) > 5 and r[2] == ""), 0.0)
            users = sorted(((r[2], float(r[5])) for r in rows if len(r) > 5 and r[2]), key=lambda x: -x[1])
            reports[days] = {"lab_gpu_h": lab, "users": users}
    return {"queue": queue, "held": held, "user_cap": USER_CAP, "lab_held": lab_held, "lab_cap": LAB_CAP,
            "lab_users": lab_users, "history": hist[::-1], "my_gpu_h_3d": my_gpu_h_3d, "share": share,
            "reports": reports}


def poll() -> None:
    last_sweep = 0.0
    while True:
        try:
            data = parse(ssh(REMOTE.format(env=REMOTE_ENV)))
            if time.time() - last_sweep > SWEEP_EVERY:
                sweeps = []
                for line in ssh(REMOTE_SWEEPS.format(env=REMOTE_ENV)).splitlines():
                    if line.startswith("##RUNS "):
                        REMOTE_RUNS["path"] = line.split(" ", 1)[1].strip()
                        continue
                    name, done, partial, spec = line.split("|", 3)
                    sp = json.loads(spec)
                    sweeps.append({"name": name, "done": int(done), "running": int(partial),
                                   "total": sweep_total(sp), "kind": sp.get("kind", "sweep"),
                                   "description": sp.get("description", "")})
                data["sweeps"], last_sweep = sweeps, time.time()
                SYNC_NOW.set()
            else:
                data["sweeps"] = STATE.get("sweeps", [])
            data.update(error=None, updated=time.strftime("%H:%M:%S"))
            with LOCK:
                STATE.clear()
                STATE.update(data)
        except Exception as e:  # noqa: BLE001 - shown in the UI; keep polling
            with LOCK:
                STATE.update(error=f"{type(e).__name__}: {e}", updated=time.strftime("%H:%M:%S"))
        time.sleep(SCHED_EVERY)


def sync_results() -> None:
    """Every SWEEP_EVERY seconds (or when asked): rsync finished cells, then rebuild summaries."""
    while True:
        SYNC_NOW.wait(SWEEP_EVERY)
        SYNC_NOW.clear()
        try:
            if REMOTE_RUNS["path"]:
                LOCAL_RUNS.mkdir(parents=True, exist_ok=True)
                out = subprocess.run(["rsync", "-rltz", "--no-perms", "--prune-empty-dirs", *SYNC_FILTER,
                                      f"kempner:{REMOTE_RUNS['path']}/", f"{LOCAL_RUNS}/"],
                                     capture_output=True, text=True, timeout=1800)
                # 24: files vanished mid-transfer (cells being renamed). macOS openrsync also exits 23
                # when it can't copy the cluster's setgid directory modes; the files themselves arrive.
                errs = [ln for ln in out.stderr.splitlines() if ln.strip() and "fchmodat" not in ln
                        and "unable to escalate mode" not in ln]
                if out.returncode not in (0, 24) and (out.returncode != 23 or errs):
                    raise RuntimeError("\n".join(errs)[-300:] or out.stderr.strip()[-300:])
            sweeps = []
            for spec_path in sorted(LOCAL_RUNS.glob("*/sweep.json")):
                d = spec_path.parent
                rows = load_cells(d)
                sp = json.loads(spec_path.read_text())
                sweeps.append({"name": d.name, "description": sp.get("description", ""), "done": len(rows),
                               "total": sweep_total(sp), "summary": summarise(rows) if rows else []})
            with LOCK:
                RESULTS.update(sweeps=sweeps, synced=time.strftime("%H:%M:%S"), error=None)
        except Exception as e:  # noqa: BLE001 - shown in the UI
            with LOCK:
                RESULTS.update(error=f"{type(e).__name__}: {e}", synced=time.strftime("%H:%M:%S"))


SAFE = re.compile(r"(?!\.\.?$)[\w.-]+")  # no "." or ".." path parts


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a) -> None:
        pass

    def _send(self, body: bytes, ctype: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/api/state":
            with LOCK:
                self._send(json.dumps(STATE).encode(), "application/json")
        elif url.path == "/api/log":
            jid = parse_qs(url.query).get("job", [""])[0]
            if not re.fullmatch(r"\d+(_\d+)?", jid):
                return self._send(b"bad job id", "text/plain", 400)
            try:
                txt = ssh(f'source {REMOTE_ENV}; f=$(ls "$LOGS"/*-{jid}.out 2>/dev/null | head -1); '
                          f'[ -n "$f" ] && {{ echo "== $f"; tail -n 80 "$f"; }} || echo "no log for {jid}"')
            except Exception as e:  # noqa: BLE001
                txt = str(e)
            self._send(txt.encode(), "text/plain; charset=utf-8")
        elif url.path == "/api/results":
            with LOCK:
                self._send(json.dumps(RESULTS, default=str).encode(), "application/json")
        elif url.path == "/api/cells":
            name = parse_qs(url.query).get("sweep", [""])[0]
            if not SAFE.fullmatch(name):
                return self._send(b"bad sweep", "text/plain", 400)
            self._send(json.dumps(load_cells(LOCAL_RUNS / name), default=str).encode(), "application/json")
        elif url.path == "/api/sync":
            SYNC_NOW.set()
            self._send(b"ok", "text/plain")
        elif url.path.startswith("/files/"):
            self._file(url.path[len("/files/"):])
        elif url.path == "/":
            self._send((HERE / "dashboard.html").read_bytes(), "text/html; charset=utf-8")
        else:
            self._send(b"not found", "text/plain", 404)


    def _file(self, rel: str) -> None:
        """Serve runs/kempner/<sweep>/cells/<cell>/<file>, with Range support (video seeking).
        A missing wrist video is fetched from the cluster on first request."""
        parts = rel.split("/")
        if len(parts) != 4 or parts[1] != "cells" or not all(SAFE.fullmatch(x) for x in parts):
            return self._send(b"bad path", "text/plain", 400)
        path = LOCAL_RUNS.joinpath(*parts)
        if not path.exists() and parts[3] == "cam_wrist.mp4" and REMOTE_RUNS["path"]:
            subprocess.run(["scp", "-q", f"kempner:{REMOTE_RUNS['path']}/{rel}", str(path)], timeout=120)
        if not path.exists():
            return self._send(b"not found", "text/plain", 404)
        data = path.read_bytes()
        ctype = "video/mp4" if path.suffix == ".mp4" else "application/json"
        rng = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if rng and path.suffix == ".mp4":
            a = int(rng.group(1) or 0)
            b = int(rng.group(2)) if rng.group(2) else len(data) - 1
            chunk = data[a:b + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{a + len(chunk) - 1}/{len(data)}")
        else:
            chunk = data
            self.send_response(200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        self.wfile.write(chunk)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    threading.Thread(target=poll, daemon=True).start()
    threading.Thread(target=sync_results, daemon=True).start()
    print(f"dashboard on http://127.0.0.1:{args.port}  (needs `ssh -fN kempner` open)")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
