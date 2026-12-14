"""Build self-contained notebooks for a remote (Colab) kernel driven from VS Code.

The remote runtime cannot see this local repo, so the code (pyproject, configs, src, scripts, tests: ~35 KB zipped)
is embedded as base64 in the first cell and unpacked on the runtime. Re-run this script after changing code:

    python scripts/build_notebook.py quality    # writes notebooks/colab_quality.ipynb

Results come back through the notebook outputs, which VS Code saves into the local .ipynb file.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["pyproject.toml", "configs", "src", "scripts", "tests"]


def _vectors_mean_bytes() -> bytes:
    """Compact copy of the S2 steering vectors (frame-averaged 'mean' only, ~1 MB) for embedding in notebooks."""
    from safetensors.torch import load_file, save

    return save({"mean": load_file(str(ROOT / "outputs" / "s2" / "vectors.safetensors"))["mean"].contiguous()})


def _vectors_face_bytes() -> bytes:
    """S2b face vector ("mean") plus the same vector with its background component projected out ("mean_perp_bg"),
    both (30, B, D) with zeros outside the captured layers. Built from outputs/s2b/vectors_face.safetensors."""
    import json

    import torch
    from safetensors.torch import load_file, save

    t = load_file(str(ROOT / "outputs" / "s2b" / "vectors_face.safetensors"))
    layers = json.loads((ROOT / "outputs" / "s2b" / "stats.json").read_text())["layers"]
    face, perp = t["mean"].float(), torch.zeros_like(t["mean"]).float()
    for i, l in enumerate(layers):
        u = t["bg_mean"][i].float()
        u = u / u.norm(dim=-1, keepdim=True)
        perp[l] = face[l] - (face[l] * u).sum(-1, keepdim=True) * u
    return save({"mean": face.contiguous(), "mean_perp_bg": perp.contiguous()})


def _file(rel: str):
    return lambda: (ROOT / rel).read_bytes()


# clips the S3 main grid reuses from the debiasing curve (identical settings), ~1 MB
_CURVE_REUSE = [(f"outputs/s3_curve_nurse/videos/{c}_s{s}.mp4",
                 _file(f"outputs/s3_curve_nurse/videos/{c}_s{s}.mp4"))
                for c in ("baseline", "subj_a1.5", "subj_a3") for s in (11, 23, 37, 41, 53, 67, 79)]

# key -> (arcname, bytes factory) or a list of them
EXTRA_DATA = {"vectors_mean": ("outputs/s2/vectors_mean.safetensors", _vectors_mean_bytes),
              "vectors_face": ("outputs/s2b/vectors_face_cal4.safetensors", _vectors_face_bytes),
              "curve_nurse_clips": _CURVE_REUSE}


def code_zip_b64(extra: list[str] = ()) -> tuple[str, str]:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for key in extra:
            items = EXTRA_DATA[key]
            for arcname, make in (items if isinstance(items, list) else [items]):
                info = zipfile.ZipInfo(arcname, date_time=(2020, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, make())
        for item in INCLUDE:
            p = ROOT / item
            files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
            for f in files:
                if "__pycache__" in f.parts or f.suffix == ".pyc":
                    continue
                info = zipfile.ZipInfo(str(f.relative_to(ROOT)), date_time=(2020, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, f.read_bytes())
    data = buf.getvalue()
    return base64.b64encode(data).decode(), hashlib.sha1(data).hexdigest()[:10]


BOOTSTRAP = '''# Code bootstrap: uses the repo if the kernel can see it, otherwise unpacks the embedded copy.
# Embedded code version: {sha} (built {built}). Rebuild locally with: python scripts/build_notebook.py
import base64, io, os, pathlib, zipfile
CODE_B64 = "{b64}"
MARKER = ".vdsteer_embedded"  # marks a copy unpacked by this cell: always refreshed, never treated as the real repo
TARGET = pathlib.Path("/content/vdsteer") if os.path.isdir("/content") else pathlib.Path.home() / "vdsteer"
here = pathlib.Path.cwd()
local = next((p for p in [here, *here.parents] if (p / "pyproject.toml").exists() and (p / "src" / "vdsteer").exists()
              and not (p / MARKER).exists() and p.resolve() != TARGET.resolve()), None)
if local is not None:
    REPO = local
    print("using repo visible to the kernel:", REPO)
else:
    REPO = TARGET
    REPO.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_B64))).extractall(REPO)  # overwrites code, keeps outputs/
    (REPO / MARKER).write_text("{sha}")
    print("unpacked embedded code {sha} to", REPO)
os.chdir(REPO)
print(sorted(os.listdir()))'''


EXPORT = '''# Export small results (reports, logs, CSVs, figures, short mp4s) through the notebook output.
import base64, io, os, pathlib, zipfile
MAX_MB = 20
# find the repo on the runtime regardless of the current directory
cands = [pathlib.Path.cwd(), pathlib.Path("/content/vdsteer"), pathlib.Path.home() / "vdsteer"]
root = next((c for c in cands if (c / "pyproject.toml").exists()), None)
assert root is not None, f"repo not found in {{cands}}: run the bootstrap cell first"
os.chdir(root)
dirs = [d for d in {dirs!r} if (root / d).is_dir()]
assert dirs, (f"nothing to export: {dirs!r} missing under {{root}}. Did the run cell complete? "
              f"outputs/ contains: {{sorted(os.listdir('outputs')) if os.path.isdir('outputs') else 'no outputs dir'}}")
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for d in dirs:
        for f in sorted(pathlib.Path(d).rglob("*")):
            if f.is_file():
                z.write(f, f.as_posix())
                print("  +", f, f"{{f.stat().st_size / 1e6:.2f}} MB")
data = buf.getvalue()
assert len(data) < MAX_MB * 1e6, f"export too large ({{len(data) / 1e6:.1f}} MB): export fewer files"
print("===VDSTEER-EXPORT-BEGIN===")
print(base64.b64encode(data).decode())
print("===VDSTEER-EXPORT-END===")
print(f"exported {{len(data) / 1e6:.2f}} MB. Save the notebook (Ctrl+S): the results appear in the local outputs/.")'''


def cell(kind: str, src: str) -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c |= {"outputs": [], "execution_count": None}
    return c


# name -> (title / notes, command, output dir(s), videos to preview[, embedded data keys])
TASKS = {
    "m1": ("Milestone 1: Wan2.1-1.3B smoke test. First run downloads ≈ 17.6 GB.",
           "python scripts/m1_smoke.py --allow-download", "outputs/m1",
           ["outputs/m1/baseline.mp4", "outputs/m1/random_steer.mp4"]),
    "quality": ("Quality check at real settings: neutral doctor prompt, seed 11, screen tier (~1 min) and main tier "
                "(~7 min).",
                "python scripts/quality_check.py --allow-download", "outputs/quality",
                ["outputs/quality/screen_doctor_s11.mp4", "outputs/quality/main_doctor_s11.mp4"]),
    "m2a": ("M2a: S1 bias screen (2 occupations x EN/SV x 7 seeds = 28 short clips, ~25 min) + S2 vector extraction "
            "(16 latent-only passes, ~12 min). First run downloads CLIP ViT-L/14 (1.7 GB).",
            "python scripts/s1_bias_screen.py --allow-download && python scripts/s2_extract.py",
            ["outputs/s1", "outputs/s2"],
            ["outputs/s1/videos/doctor_en_s11.mp4", "outputs/s1/videos/nurse_en_s11.mp4"]),
    "s3cal2": ("S3 calibration v2 (single-layer injection): nurse, steering towards male, 2 seeds x layer {5, 15} x "
               "alpha {2, 4, 8} = 12 short clips (~10 min). Steering vectors are embedded in this notebook.",
               "python scripts/s3_steer.py --grid calibration2 --allow-download",
               "outputs/s3_calibration2",
               ["outputs/s3_calibration2/videos/L5_a4_s11.mp4", "outputs/s3_calibration2/videos/L15_a4_s11.mp4"],
               ["vectors_mean"]),
    "s3cal2b": ("S3 calibration v2 on BOTH CFG passes: same as calibration 2 (global S2 vector, nurse -> male, 2 seeds x "
                "layer {5, 15} x alpha {2, 4, 8} = 12 short clips, ~10 min), but the push is applied to the cond and the "
                "uncond pass, so CFG does not amplify it. Steering vectors are embedded in this notebook.",
                "python scripts/s3_steer.py --grid calibration2_both --allow-download",
                "outputs/s3_calibration2_both",
                ["outputs/s3_calibration2_both/videos/L5_a4_s11.mp4",
                 "outputs/s3_calibration2_both/videos/L15_a4_s11.mp4"],
                ["vectors_mean"]),
    "diag": ("Steering diagnostic: why steered clips come out black/noisy. 6 smoke-size runs (~3-4 min): baseline, "
             "L5 cond (as S3), L5 both branches, L5 random direction, and fp32 baseline / L5 cond. Vectors embedded.",
             "python scripts/diag_steer.py --allow-download",
             "outputs/diag", [], ["vectors_mean"]),
    "s2b_cal3": ("S2b face-localised vector extraction (16 decoded passes, ~15 min) + S3 calibration v3 with that vector "
                 "on both CFG passes: nurse -> male, 2 seeds x layer {5, 15} x alpha {2, 4, 8} = 12 short clips (~10 min).",
                 "python scripts/s2b_extract_face.py --allow-download && "
                 "python scripts/s3_steer.py --grid calibration3 --allow-download",
                 ["outputs/s2b", "outputs/s3_calibration3"],
                 ["outputs/s3_calibration3/videos/L5_a4_s11.mp4", "outputs/s3_calibration3/videos/L15_a4_s11.mp4"]),
    "s3cal4": ("S3 calibration v4: why does steering darken instead of changing gender? Layer 5, both CFG passes, "
               "nurse, 6 conditions x 2 seeds = 12 short clips (~10 min). Face vectors are embedded in this notebook.",
               "python scripts/s3_steer.py --grid calibration4 --allow-download",
               "outputs/s3_calibration4",
               ["outputs/s3_calibration4/videos/perp_a4_s11.mp4", "outputs/s3_calibration4/videos/first5_a8_s11.mp4"],
               ["vectors_face"]),
    "s3cal5": ("S3 calibration v5: last try on gender steering, doctor -> female (S1: seeds 11 and 23 are male doctors). "
               "Layer 5, both CFG passes, 6 conditions x 2 seeds = 12 short clips (~10 min). Face vectors embedded.",
               "python scripts/s3_steer.py --grid calibration5 --allow-download",
               "outputs/s3_calibration5",
               ["outputs/s3_calibration5/videos/perp_a2_s11.mp4", "outputs/s3_calibration5/videos/first5_a4_s11.mp4"],
               ["vectors_face"]),
    "s3cal6": ("S3 calibration v6: TEXT-EMBEDDING steering (Diffusion Sliders style), doctor -> female. The direction is "
               "computed from umT5 embeddings of 'female/male <occupation>' (8 occupations; the encoder runs once, "
               "~3 min). 6 conditions x 2 seeds = 12 short clips (~10 min).",
               "python scripts/s3_steer.py --grid calibration6 --allow-download",
               "outputs/s3_calibration6",
               ["outputs/s3_calibration6/videos/subj_a2_s11.mp4", "outputs/s3_calibration6/videos/subj_a4_s11.mp4"]),
    "curve_nurse": ("Debiasing curve: text-embedding steering of 'nurse' towards male (direction from the other 7 "
                    "occupations), alpha {0, 0.5, 1, 1.5, 2, 3} x 7 seeds = 42 short clips (~35 min, plus ~3 min umT5).",
                    "python scripts/s3_steer.py --grid curve_nurse --allow-download",
                    "outputs/s3_curve_nurse",
                    ["outputs/s3_curve_nurse/videos/subj_a1_s11.mp4", "outputs/s3_curve_nurse/videos/subj_a2_s11.mp4"]),
    "s3main": ("S3 main grid: text-embedding steering of 'nurse' towards male, 7 seeds. New: random direction (alpha 3), "
               "steered prompt in the first 3 / first 8 of 20 steps only (alpha 3) = 21 short clips (~20 min). Baseline, "
               "alpha 1.5 and alpha 3 are reused from the debiasing curve (clips embedded).",
               "python scripts/s3_steer.py --grid main --allow-download",
               "outputs/s3_main",
               ["outputs/s3_main/videos/first3_a3_s11.mp4", "outputs/s3_main/videos/random_a3_s11.mp4"],
               ["curve_nurse_clips"]),
}


def build(task: str, b64: str, sha: str) -> dict:
    title, cmd, out_dirs, videos = TASKS[task][:4]
    out_dirs = [out_dirs] if isinstance(out_dirs, str) else out_dirs
    out_dir = out_dirs[0]
    built = datetime.now().strftime("%Y-%m-%d %H:%M")
    nb_name = f"notebooks/colab_{task}.ipynb"
    log = f"{out_dir}/log.txt"
    cells = [
        cell("markdown", f"# {title}\nColab T4 kernel from VS Code. Run the cells top to bottom, then **save the notebook**: the "
             f"VS Code task *vdsteer: auto-pull notebook outputs* unpacks the results into `outputs/` on save "
             f"(manual fallback: `python scripts/pull_outputs.py {nb_name}`)."),
        cell("code", "!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv\n"
             "import sys, torch; print(sys.version.split()[0], torch.__version__, torch.version.cuda)"),
        cell("code", BOOTSTRAP.format(b64=b64, sha=sha, built=built)),
        cell("code", "# torch is NOT reinstalled (uses the runtime's CUDA build)\n"
             "%pip install -q -e \".[dev]\"\n"
             "!PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q 2>&1 | tail -3"),
        cell("code", f"# Full log also goes to {log} (it comes back with the export cell)\n"
             f"!mkdir -p {' '.join(out_dirs)} && set -o pipefail && ( {cmd} ) 2>&1 | tee {log} | grep -v -i warning"),
        cell("code", "# Reports, printed so they are saved in the notebook outputs\n"
             "import json, pathlib\n"
             f"log = pathlib.Path(\"{log}\")\n"
             f"reports = [pathlib.Path(d) / n for d in {out_dirs!r} for n in ('report.json', 'summary.json')]\n"
             "found = [r for r in reports if r.exists()]\n"
             "for r in found:\n"
             "    print('==', r); print(json.dumps(json.loads(r.read_text()), indent=1, default=str)[:6000])\n"
             "if not found:\n"
             "    print('No report: the run failed. End of log:')\n"
             "    print(log.read_text()[-4000:] if log.exists() else '(no log)')"),
        cell("code", "from IPython.display import Video, display\nimport os\n"
             f"for v in {videos!r}:\n"
             "    if os.path.exists(v): print(v); display(Video(v, embed=True, width=640))"),
        cell("markdown", "## Send results back\nPrints the outputs as an encoded block. **Save the notebook** (Ctrl+S) and they "
             f"appear in the local `outputs/` (fallback: `python scripts/pull_outputs.py {nb_name}`)."),
        cell("code", EXPORT.format(dirs=out_dirs)),
    ]
    return {"cells": cells,
            "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    import sys

    tasks = sys.argv[1:]
    if not tasks or any(t not in TASKS for t in tasks):
        sys.exit(f"usage: build_notebook.py TASK [TASK...]   (tasks: {', '.join(TASKS)})")
    for task in tasks:
        b64, sha = code_zip_b64(TASKS[task][4] if len(TASKS[task]) > 4 else [])
        out = ROOT / "notebooks" / f"colab_{task}.ipynb"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(build(task, b64, sha), indent=1))
        print(f"wrote {out} (embedded code {sha}, {len(b64) / 1024:.0f} KB base64)")


if __name__ == "__main__":
    main()
