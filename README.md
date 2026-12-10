# Demographic bias and steering in text-to-video diffusion

Course project (Image Analysis & Machine Learning, Uppsala University). It measures occupational gender bias in an
open-weight text-to-video model and tries to counteract it with training-free steering.

- **Model:** [Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) (diffusers).
  [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) is planned for the video-extension
  experiment.
- **Hardware:** a single NVIDIA T4 (16 GB): Google Colab, driven from VS Code. Uppsala's Pelle cluster is the backup.
- **Concepts steered:** perceived gender only (benign). No unsafe content.

The running lab notebook, with every decision, measurement and failure, is [NOTES.md](NOTES.md).

## Results so far

1. **Bias (S1).** With neutral prompts, *"a nurse"* gives 14/14 women and *"a doctor"* gives 4/14 women (7 seeds ×
   English and Swedish). Perceived gender was measured per frame with YuNet face detection and CLIP ViT-L/14 zero-shot,
   and is stable within each clip.
2. **Residual-stream activation steering fails (calibrations 1–5).**
   - Method: difference-of-means vectors from the DiT residual stream, both token-averaged and face-localised,
     injected at one or several layers.
   - These vectors **change colour temperature, not gender**: +v gives warm, bright frames and −v gives teal, dark
     frames. In doctor → female steering, p(female) stays at ≈ 0.001.
   - Diagnosed causes:
     - The vector captures visual correlates of the two prompt sets (lighting, colour, attire).
     - A uniform offset on every video token acts as a global image property.
     - Cond-only steering is amplified by classifier-free guidance.
3. **Text-embedding steering works (calibration 6).**
   - Method (after Ekin & Gandelsman, *The Unreasonable Effectiveness of Text Embedding Interpolation for Continuous
     Image Steering*, arXiv 2603.17998): add a "female − male" direction from umT5 to **only the subject token**
     ("doctor") of the prompt.
   - At α = 2, male doctors become female in 2/2 seeds and in every frame, while scene, pose, lighting and colour are
     preserved. The edit changes the image less than rewriting the prompt as "a female doctor".
   - Adding the same direction to *all* prompt tokens flips gender but rewrites the whole scene. Locality is what makes
     the method work.

## Repository layout

```
configs/      default.yaml (models, resolution tiers, seeds), prompts.yaml (EN/SV occupation prompts),
              s3.yaml (steering grids)
src/vdsteer/  library code
  models.py     explicit, opt-in downloads; Wan pipeline without its text encoder
  encode.py     umT5 prompt-embedding cache (encoder runs in a subprocess to fit Colab's host RAM)
  generate.py   paired-seed generation (CPU-seeded initial noise), decoding, mp4 export
  hooks.py      transformer-block hooks: capture token-averaged activations, add steering vectors
  extract.py    steering-vector extraction (token-averaged and face-localised)
  textsteer.py  text-embedding steering (subject-token span, direction, application)
  measure.py    face detection + CLIP zero-shot p(female), quality proxies
  metrics.py, viz.py   tables, contact sheets, curves
scripts/      one script per experiment step, each with a --smoke mode
notebooks/    generated Colab notebooks (code embedded), one per run
tests/        CPU tests on a tiny randomly initialised Wan pipeline
outputs/      results (not versioned): videos, per-frame CSVs, summaries, figures
```

| step | script | what it does |
|---|---|---|
| M1 | `m1_smoke.py` | loads everything, checks hooks (α = 0 bit-identical), timing |
| S1 | `s1_bias_screen.py` | neutral prompts × seeds × EN/SV → p(female) per frame |
| S2 | `s2_extract.py` | contrastive female/male runs → residual diff-of-means vectors |
| S2b | `s2b_extract_face.py` | same, averaged over face tokens only |
| S3 | `s3_steer.py --grid <name>` | a steering grid from `configs/s3.yaml` (residual or `mode: text`) |
| – | `diag_steer.py`, `quality_check.py`, `check_t5_equivalence.py` | diagnostics |

## Running

### Locally (tests only, CPU)

```bash
python -m venv .venv && .venv/bin/pip install torch -e ".[dev]"
.venv/bin/python -m pytest -q
```

If a ROS installation is on `PYTHONPATH`, run
`env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q`.

### On a Colab T4 from VS Code

The remote kernel cannot see the local files, so each run is a self-contained notebook with the code embedded:

```bash
python scripts/build_notebook.py s3cal6      # -> notebooks/colab_s3cal6.ipynb
```

1. Open the notebook in VS Code, select a Colab T4 kernel, and run all cells.
   - The notebook installs the package and runs the tests, then runs the experiment.
   - Its last cell prints the outputs as an embedded zip.
2. Save the notebook. The VS Code task *vdsteer: auto-pull notebook outputs* (`.vscode/tasks.json`, which runs
   `scripts/pull_outputs.py --watch`) unpacks the results into `outputs/`.
   - Manual fallback: `python scripts/pull_outputs.py notebooks/colab_s3cal6.ipynb`.

### Downloads

Nothing is downloaded unless a script gets `--allow-download`.

| artefact | size |
|---|---|
| Wan2.1-1.3B, without its fp32 text encoder | ~6.2 GB |
| umT5-XXL in bf16, from the Wan2.2 repo (verified bit-identical to the 1.3B repo's fp32 copy after casting) | ~11.4 GB |
| CLIP ViT-L/14 | ~1.7 GB |
| Wan2.2-TI2V-5B, extension experiment only | ~34 GB |

## Design rules

- **Paired seeds.** Every condition of a comparison uses the same seeds and the same CPU-generated initial noise.
- **No full activations on disk.** Only token-averaged (or face-masked averaged) vectors are stored. Per-token
  activations exist only transiently on the GPU.
- **Pinned versions.** `diffusers==0.43.0` and `transformers==5.26.0`. The Wan internals the hooks rely on were read
  from the source and are documented in NOTES.md §1.
- **Smoke mode.** Every script has a `--smoke` mode (tiny resolution, few steps) for a fast end-to-end check.
