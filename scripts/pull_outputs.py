"""Unpack results exported by a notebook's export cell (see build_notebook.py) into the local repo.

    python scripts/pull_outputs.py notebooks/colab_m1.ipynb     # one notebook, once
    python scripts/pull_outputs.py --watch                      # every notebooks/*.ipynb, on each save

--watch is what the VS Code task in .vscode/tasks.json runs when the folder is opened: saving a notebook after its
export cell has run makes the outputs appear in outputs/ without any manual step.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BEGIN, END = "===VDSTEER-EXPORT-BEGIN===", "===VDSTEER-EXPORT-END==="
STATE = ROOT / "outputs" / ".pulled.json"  # notebook -> hash of the last unpacked export


def export_block(nb_path: Path) -> str | None:
    try:
        nb = json.loads(nb_path.read_text())
    except (json.JSONDecodeError, OSError):
        return None  # mid-save or unreadable: try again later
    text = "".join("".join(o.get("text", "")) for c in nb.get("cells", []) if c.get("cell_type") == "code"
                   for o in c.get("outputs", []) if o.get("output_type") == "stream")
    if BEGIN not in text or END not in text:
        return None
    return text.rsplit(BEGIN, 1)[1].split(END, 1)[0].strip()


def unpack(b64: str) -> list[str]:
    written = []
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(b64))) as z:
        for name in z.namelist():
            dest = (ROOT / name).resolve()
            if ROOT.resolve() not in dest.parents:  # never write outside the repo
                raise ValueError(f"refusing unsafe path in export: {name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(name))
            written.append(name)
    return written


def pull(nb_path: Path, state: dict, force: bool = False) -> bool:
    b64 = export_block(nb_path)
    if b64 is None:
        return False
    h = hashlib.sha1(b64.encode()).hexdigest()
    key = str(nb_path.resolve().relative_to(ROOT))
    if not force and state.get(key) == h:
        return False
    files = unpack(b64)
    state[key] = h
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=1))
    print(f"[{time.strftime('%H:%M:%S')}] {key}: unpacked {len(files)} files "
          f"({', '.join(sorted({f.split('/')[1] for f in files if f.count('/') >= 1}))})", flush=True)
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook", nargs="?", default=None)
    ap.add_argument("--watch", action="store_true", help="poll notebooks/*.ipynb and unpack on every save")
    ap.add_argument("--interval", type=float, default=2.0)
    args = ap.parse_args()
    state = json.loads(STATE.read_text()) if STATE.exists() else {}

    if not args.watch:
        nb = Path(args.notebook or "notebooks/colab_m1.ipynb")
        if not pull(nb, state, force=True):
            raise SystemExit("No export block found: run the export cell, then SAVE the notebook and retry.")
        return

    print(f"watching {ROOT / 'notebooks'}/*.ipynb (Ctrl+C to stop)", flush=True)
    mtimes: dict[Path, float] = {}
    while True:
        for nb in sorted((ROOT / "notebooks").glob("*.ipynb")):
            m = nb.stat().st_mtime
            if mtimes.get(nb) != m:
                mtimes[nb] = m
                try:
                    pull(nb, state)
                except Exception as err:  # keep watching even if one export is broken
                    print(f"{nb.name}: {err}", flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
