"""Print (comma-separated, repo-relative) the LFS files that USD scenes reference but that are
still LFS pointers, following references through files already pulled. Used by
infra/kempner/jobs/fetch_robolab.sbatch; plain text parsing, no USD library needed.

  python scripts/usd_deps.py <repo root> assets/scenes/banana_bowl.usda ...
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REF = re.compile(r"@([^@]+\.(?:usda?|usdc|usdz|png|jpg|jpeg|exr|hdr|mdl))@", re.I)
POINTER = b"version https://git-lfs"


def is_pointer(p: Path) -> bool:
    with p.open("rb") as f:
        return f.read(len(POINTER)) == POINTER


def refs(p: Path) -> list[Path]:
    data = p.read_bytes()
    if not p.suffix.lower() == ".usda" and b"#usda" not in data[:8]:
        # binary crate files: references are stored as plain strings too
        text = data.decode("latin-1")
    else:
        text = data.decode("utf-8", "replace")
    return [(p.parent / m).resolve() for m in REF.findall(text) if "://" not in m]


def main() -> None:
    root = Path(sys.argv[1]).resolve()
    todo = [root / s for s in sys.argv[2:]]
    seen: set[Path] = set()
    need: set[str] = set()
    while todo:
        p = todo.pop()
        if p in seen or not p.exists():
            continue
        seen.add(p)
        if is_pointer(p):
            need.add(str(p.relative_to(root)))
            continue
        if p.suffix.lower() in (".usd", ".usda", ".usdc"):
            todo.extend(refs(p))
    print(",".join(sorted(need)))


if __name__ == "__main__":
    main()
