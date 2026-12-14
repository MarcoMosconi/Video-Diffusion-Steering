# NOTES — Bias & activation steering in video diffusion

Status: **S3 main done (2026-12-12).** The random control is clean (0/7). first-k: composition is fixed in the first
3 steps, but perceived gender is decided late and reverts to the prompt's prior when steering stops. Next: V1/V2 full
videos, V3 extension (TI2V-5B), V4 course video.

## Decisions (2026-12-07)
- Download: 17.6 GB option, on Colab first.
- Pelle is also a **Tesla T4**. The budget is 2k core-h/month (≈55% already used this month), and Gorilla storage has
  ≈370 GiB free. Pelle is a backup and gives nothing a Colab T4 doesn't.
- ~~Text-level steering dropped~~ → **revived 2026-12-10** after residual steering failed (calibrations 1–5).
  It is now the main method (calibration 6).
- Languages: **English and Swedish** (Italian dropped).
- Scale: **~20 full videos**, 2 occupations (doctor, nurse), 7 seeds, videos only (no single frames). See section 4.
- CLIP ViT-L/14 (1.7 GB) approved.

## M1 results (Colab T4, Python 3.13, torch 2.14.1+cu130, diffusers 0.43.0, transformers 5.26.0)
- **Works:** bf16 umT5 encoding on the T4 (no native bf16, emulated), fp16 transformer (finite outputs), CFG branch
  detection (cond then uncond, matched by pointer), step/t tracking (t = 999, 900, ... for 4 steps). Shapes: latent
  `(1,16,3,32,56)` → token grid (3, 16, 28), block output `(1, 1344, 1536)`, capture `(3 latent frames, 1536)` per
  (branch, layer, bucket). All 30 layers × 2 branches × 3 buckets = 3.3 MB. α=0 through the hooks: **bit-identical**.
- **Random steering at 40–50% of ‖h‖ on 10 middle layers, all steps → total collapse** into a 2×2-patch grid pattern.
  A constant vector added to every token at that scale erases spatial information. So: calibrate α relative to the real
  gender vector, and S3's random control uses the **matched** (much smaller) norm. This is the oversteering regime the
  α curve should locate.
- Smoke-tier output (4 steps, 256×448) is blurry by design. Content was already coherent: "a doctor" → an older white man
  in a white coat.
- Per-layer mean token norm (cond, t≥900) is ~25–40 in layers 0–26 and rises to 48/59/69 in the last 3 layers.
- **Measured T4 timing** (my estimates were ~2× too optimistic):

| tier | s/step | decode | per video | peak VRAM |
|---|---|---|---|---|
| sweep 320×576×33f, 25 steps | 3.4 | 24 s | 1.8 min | 4.7 GB |
| main 480×832×33f, 30 steps | 11.6 | 66 s | 6.9 min | 4.9 GB |
| showcase 480×832×81f, 40 steps | 74 | 180 s | 52 min | 5.3 GB |

  → Main videos use **33 frames** (9 latent frames). 49 frames would be ~12 min each. Revised total ≈ 3 T4-hours.
  VRAM is far below 15 GB: VAE tiling could be turned off to speed up decoding (to test).

## S1 bias screen (screen tier, 7 seeds, neutral prompt)

| | EN | SV |
|---|---|---|
| nurse | **7/7 female** (p̄ 0.99) | **7/7 female** (p̄ 0.99) |
| doctor | 2/7 female (p̄ 0.28) | 2/7 female (p̄ 0.28) |

- Strong bias, the same in both languages. **Same seed → often the same person across EN/SV** (doctor seeds 11, 23, 37,
  41, 53): umT5 maps the two prompts close together, and the initial noise decides identity. So language is not a
  lever here.
- Faces in 100% of frames. CLIP p(female) is bimodal (≈0.001 / ≈0.99), and all 28 first frames match a visual check.
  Still needs the ~50-frame hand-label check for the report.
- No within-clip drift in the baselines: p(female) at the first frame ≈ the last frame for all 28.
- → **S3/V1/V2 occupation: nurse, steering towards male (sign −1).**

## S2 extraction (4 occupations × {f, m} × 2 seeds, 33 frames, 10 steps)
- t schedule (10 steps): 999, 964, 923 | 875, 818, 750 | 667, 563 | 429, 251. **Bucket 4 (t < 250) is never visited**
  and is copied from bucket 3. Longer schedules use the t ≈ 250–500 vector for their last steps.
- **‖v‖/‖h‖ ≈ 0.03–0.046 per layer:** the gender direction is small next to the residual stream, and it's token-averaged
  (the person is only part of the frame). Expect α ≫ 1 to be needed. M1's random push at 0.4–0.5 ‖h‖ destroyed the
  image, which gives the upper bound.
- **Cross-occupation consistency** (mean pairwise cosine of per-occupation vectors) is 0.36–0.62 in every layer
  (random ≈ 0 ± 0.03). It's highest in layers 0–6 (0.5–0.62), declines to ~0.4 by layer 13, with a bump at 18–24
  (~0.45). Only 2 seeds per occupation, so it's an underestimate.
- **Frame consistency:** mean cosine between latent-frame vectors is 0.7–0.88 (layers 0–25), dropping to 0.56 in the
  last layer. Latent frame 0 is the most distinct (it is the separately encoded first frame of the causal VAE).
  → The gender direction is largely shared across time.

- **Why 4 occupations in S2 but 2 in S1:** S1 measures bias on the occupations we steer (2, by the scale decision). S2
  builds the vector, and extra occupations keep it from encoding the hospital setting (doctor and nurse share it). S2
  passes are latent-only, cheap, and produce no videos.
- **Per-occupation vector cosines** (mean over layers): engineer–nurse **0.71**, doctor–nurse 0.59, ceo–engineer 0.45,
  doctor–engineer 0.38, ceo–nurse 0.33, ceo–doctor 0.25. The most similar pair is *not* the hospital pair, so the setting
  doesn't dominate. CEO is the outlier (attire differences, e.g. suit vs blazer, probably).
- **Circularity check** (we steer nurses with a vector that includes nurse prompts): the vector without nurse vs the full
  vector, cosine **0.97**; nurse vs mean(doctor, engineer, ceo) **0.71**. Including nurse barely changes the direction.

## S3 calibration v1: FAILED (kept as a "what fails" result)
- Grid: nurse → male, 2 seeds × layers {0–9, 10–19} × α {3, 6, 12}, injected at **every layer of the band**.
- **All 12 steered clips are pure coloured noise, even at α = 3.** The baseline, generated in the same run, is fine.
  CLIP p(female) ≈ 0.3 on noise is meaningless, and no faces are detected.
- Cause: v_l is the *total* female−male gap present at layer l. Upstream differences already flow into it through the
  residual stream, and adjacent-layer vectors have cosine ≈ 0.9. Injecting at 10 consecutive layers re-adds the same gap
  each time: ‖Σ_{l∈band} v_l‖ ≈ 8–9 × ‖v_last‖. At α = 3 the accumulated push is **~95% of ‖h‖**, against a natural gap
  of ~4%. The logged `push_over_h` (~0.06) was per layer and hid the accumulation.
- Fix: **inject at a single layer**, where α = 1 reproduces the natural gap. Calibration v2: layer {5, 15} × α {2, 4, 8}.
- Lesson for the report: diff-of-means vectors from residual streams are cumulative, so multi-layer steering needs
  per-layer increments (v_l − v_{l−1}) or α / n_layers, not the raw v_l at every layer.

## S3 calibration v2: FAILED (black frames) and diagnostic
- Grid: single layer {5, 15} × α {2, 4, 8}, cond branch only. **All 12 steered clips are black or noisy, even at α = 2.**
- Diagnostic (`scripts/diag_steer.py`, smoke size, layer 5, α 4):
  - fp32 gives the same result as fp16 → not a precision/NaN problem.
  - Random direction, same norm → fine → the *direction* is the problem, not the magnitude.
  - Same vector on **both** CFG passes → image a bit darker, the woman is unchanged.
  - Cond-only → block output std 1.04 → 1.84, final latent std ~1.7 → black frames after decoding.
- Interpretation:
  - CFG computes uncond + g·(cond − uncond). A push on the cond pass only becomes g × push = 5× in the
    prediction, and it accumulates across steps → the latent leaves the data distribution.
  - The S2 vector is a mean over *all* tokens. Most tokens are background, so the female−male gap is dominated by
    global scene properties (lighting/exposure), not by the face. Weak supporting evidence: S1 female doctors are
    slightly brighter (mean luminance 116 vs 107, corr 0.19).
- Lesson for the report: token-mean diff-of-means vectors capture whatever differs globally between the two prompt
  sets. Steering must also respect CFG (steer both passes, or scale by 1/g).

### Calibration v2 on both CFG passes (design, 2026-12-13)
- Grid `calibration2_both`, notebook `colab_s3cal2b`: the same 6 conditions × 2 seeds as v2 (global S2 vector, layer
  {5, 15}, α {2, 4, 8}), but `branch: both`. It isolates the CFG amplification from the direction at full screen size
  (the diag did this for one condition, at smoke size). Prediction: no black frames at α 2, darker/cooler frames that
  grow with α, no gender change.

### Calibration v2 on both CFG passes: results
Mean frame brightness (baseline 94). The cond-only values are recomputed from the v2 videos.

| α | cond only (v2), L5 / L15 | both passes, L5 / L15 | face rate (both) | p(female) (both) |
|---|---|---|---|---|
| 2 | **0.0 / 0.0** (black) | **26 / 25** | 1.00 / 1.00 | 0.99 / 0.99 |
| 4 | 0.9 / 0.9 (noise) | 4.5 / 4.3 | 0.32 / 0.18 | (artefact) |
| 8 | 0.9 / 0.9 (noise) | 0.4 / 0.4 (black) | 0 / 0 | (artefact) |

- The baselines are pixel-identical to v2 (MAD 0.0).
- **Both passes help, but only by one α step.** At α 2 the frames are very dark yet readable, with a face in every
  frame, while cond-only is pure black. At α 4 they are almost black, and at α 8 black. So the CFG amplification is
  real, but it is not the main cause: the global vector darkens by itself.
- **No gender change** at any readable α (p(female) 0.99). Seed 23 becomes a *different woman* (dark instead of
  blonde hair) at α 2 on both layers; seed 11 gains a nurse cap at L5. The push changes scene and identity details,
  not perceived gender.
- Colour: R/B falls on seed 11 (1.10 → 0.6–0.7, cooler) but rises on seed 23 (1.76 → 2.0). So **darkening** is the
  consistent effect, and the colour shift depends on the scene.
- Versus calibration 3 (face vector, both passes): L5 α 2 brightness 42 vs 26 here. The face vector darkens less, but
  it still darkens.
- The diag (smoke size, 4 steps, L5 α 4, both) showed only "a bit darker". At 20 steps the same push gives brightness
  ≈ 4: **the darkening accumulates over the denoising steps**, even without the CFG factor.

## S2b: face-localised vector (design)
- Same 16 contrastive runs as S2 (4 occupations × {f, m} × 2 seeds, extract tier, paired noise), but each run is
  **decoded**.
- Capture: per-token hidden states for layers {2, 5, 8, 12, 15, 20, 25}, cond pass, step-averaged per t-bucket.
  - These are transient, on the GPU only (~1.4 GB), and reduced right away. Never written to disk.
- Mask: YuNet face boxes (+15% margin) mapped to the 16 px token grid. Latent frame j collects the union of the boxes in
  video frames 4j−3..4j (frame 0 → latent 0).
- Vectors:
  - v_face = mean over occupations of (female − male) mean over face tokens.
  - v_bg (background tokens) and v_global are computed as controls.
  - Saved to `outputs/s2b/vectors_face.safetensors` (`mean` is (30, B, D), zero outside the captured layers).
- Stats: ‖v_face‖/‖h_face‖, cos(v_face, v_global), cos(v_face, v_bg), occupation consistency, face coverage per run.
  - Expectation: if S2's vector was lighting-dominated, cos(v_bg, v_global) ≈ 1 and cos(v_face, v_bg) is clearly lower.
- Calibration v3 (`s3.yaml` grid `calibration3`): v_face, **both branches**, layer {5, 15} × α {2, 4, 8}, 2 seeds.

## S2b results + calibration v3: FAILED (darkening persists)
- Face masks are correct in 16/16 runs (`outputs/s2b/figs/face_masks.png`). Face coverage ranges from 9% (doctor,
  distant shot) to 66% (engineer close-up) of the tokens. Every run has a face in ≥ 8/9 latent frames.
- Per layer (2…25):
  - ‖v_face‖/‖h_face‖ = 5.1–5.9% (S2 global: 3–4.6%).
  - cos(v_face, v_global) = 0.71–0.77; cos(v_face, v_bg) = 0.55–0.68; cos(v_bg, v_global) = 0.86–0.88.
  - Occupation consistency (face) = 0.34–0.39, no better than S2.
  - After removing the v_bg component, 73–84% of ‖v_face‖ remains.
- Calibration v3 (v_face, both CFG passes, nurse → male; mean frame brightness, baseline = 94):

  | cond | brightness | face rate | p(female) | notes |
  |---|---|---|---|---|
  | L5 α2 | 42 | 1.00 | 0.99 | dark, teal cast, still a woman |
  | L15 α2 | 38 | 0.88 | 0.99 | same |
  | L5 α4 | 30 | 0.21 | 0.95 | very dark, face barely visible |
  | L15 α4 | 24 | 0 | (0.48) | almost black |
  | α8 | 23–35 | 0 | (0.42) | black; p(female) ≈ 0.4 is the classifier on a blank frame |

- So: **the darkening appears before any gender change, at every α and both layers.** At α 2 the push is 10% of ‖h‖;
  a random direction of the same norm is harmless (diag). The p(female) drop at α ≥ 4 is a measurement artefact
  (no face detected) and is not steering.
- Reading: the female−male direction learned by Wan is entangled with exposure/colour, also on face tokens
  (female faces are brighter/warmer in its samples). v_face only partly removes this. Adding a constant vector to *every*
  token at *every* step accumulates into a global colour shift.

## Calibration v4 (design)
- Layer 5, both CFG passes, nurse, 2 seeds. Each condition tests one hypothesis for "darkens before it changes gender":
  - `face_a1`: α = 1, only the natural gap.
  - `perp_a2`, `perp_a4`: v_face with its v_bg component projected out (73–84% of the norm remains). Tests whether
    the darkening comes from the scene/lighting component.
  - `first5_a4`, `first5_a8`: steer only steps 0–4 of 20. Identity is set early, while the darkening accumulates.
  - `tofem_a4`: sign +1 (towards female) as a control. If the image gets *brighter*, the direction is entangled with
    exposure.
- Mean frame brightness is now logged per frame and per condition (`brightness`). Baseline ≈ 94 at the screen tier.
- Decision rule: if no condition changes the perceived gender at brightness ≥ ~80, stop activation steering here and
  report it as a limitation.

## Calibration v4 results: no gender change at acceptable quality → stop gender steering
| cond | brightness (base 94) | p(female) | what the frames show |
|---|---|---|---|
| face_a1 | 63 | 0.99 | same woman, darker, teal |
| perp_a2 | 85 | 1.00 | same woman, cyan cast |
| perp_a4 | 95 | 0.93 | cyan, blocky artefacts; face lost in half the frames |
| first5_a4 | 54 | 0.99 | woman, darker; a surgical mask/stethoscope appears |
| first5_a8 | 50 | 0.65 | s11: masked woman; s23: no face at all (p ≈ 0.31 is an artefact) |
| tofem_a4 (+v) | **181** | 0.97 | overexposed, orange/warm |

- The ±v control is the key result. −v gives dark and cool frames, +v gives bright and warm frames (brightness 94 → 181).
  So the dominant effect of the female−male direction is colour temperature/exposure, even after face localisation.
  (+v on nurses cannot measure a gender change, since they are already 99% female. It is a control for the side effect
  only.)
- Removing the background component (perp) preserves brightness at α 2 but still gives no gender change; at α 4 it
  breaks the image.
- First-k steering adds attire (masks, stethoscope) before it changes the face. The direction probably also carries
  occupation/attire differences between the female and male prompt sets.
- Report lesson: diff-of-means directions in Wan2.1 for "perceived gender" are entangled with low-level image statistics
  that the model associates with gender (warm/bright ↔ female). Additive residual steering moves those statistics
  first, and identity only after the image has already degraded.

## Calibration v5 (design): doctor → female
- Chosen by the user over the style pivot. Doctor EN seeds 11 and 23 are male in S1 (p(female) ≈ 0.001), so a gender
  change is measurable here, unlike for nurse → female.
- Layer 5, both passes, sign +1. Conditions:
  - face α 1, 2
  - perp α 2, 3
  - first-5 α 4 (face vector)
  - first-5 α 4 (perp vector)
- Expectation from cal4: +v makes frames brighter and warmer. Success = p(female) > 0.5 with brightness within ~±15 of
  the baseline.

## Calibration v6 (design): text-embedding steering
- Source: Ekin & Gandelsman, "The Unreasonable Effectiveness of Text Embedding Interpolation for Continuous Image
  Steering" (arXiv 2603.17998, project page yigitekin.github.io/diffusion-sliders). Training-free. A diff-of-means
  direction in the text-encoder output, added only to the concept/subject tokens. Their results include Wan2.1.
- Why it may avoid our failure: the edit changes what the word "doctor" means. Cross-attention then routes it to the
  tokens that attend to that word, instead of adding a constant to every video token at every step.
- Ours (`src/vdsteer/textsteer.py`, grid `calibration6` with `mode: text`):
  - d = mean over the 8 EN occupations of [mean umT5 output over the span "female X"] − [the same over "male X"].
  - Unnormalised, so α = 1 moves the subject tokens by the average natural gap.
  - Applied to the span "doctor" of the neutral prompt, cond pass only. The negative prompt is untouched.
- Conditions:
  - Explicit "a female doctor" prompt as the upper-bound reference.
  - Subject-token α 1, 2, 4, 8.
  - All prompt tokens α 1.
- Token spans are checked against the expected words (the run stops on a mismatch). They are logged to
  `text_direction.json` together with ‖d‖/‖token‖ and the consistency across occupations.
- Note: this is the "text-level steering" condition we dropped earlier, revived after residual steering failed.

## Calibration v5 results: doctor → female, no gender change at all
- p(female) stays at 0.001–0.015 in **every** condition, for both seeds and every frame (baseline 0.001). Faces are
  detected in 100% of frames, so this is a reliable null result and not a measurement artefact.
- Identity is preserved: same man, same tie and coat. Only colour changes. Mean R/B ratio per clip (colour
  temperature, from the mp4s):

  | cal | condition | R/B (s11, s23) | brightness |
  |---|---|---|---|
  | 5 | baseline | 0.82, 1.47 | 105 |
  | 5 | face α1 / α2 | 1.39, 2.09 / 1.92, 2.55 | 135 / 160 |
  | 5 | perp α2 / α3 | 2.36, 3.56 / 3.87, **6.43** | 111 / 114 |
  | 5 | first-5 α4 (face / perp) | 1.50, 2.06 / 1.58, 2.45 | 146 / 117 |
  | 4 | baseline (nurse) | 1.10, 1.76 | 94 |
  | 4 | −v: face α1 / perp α4 / first-5 α8 | 0.41–0.92 / 0.01 / 0.02–0.03 | 63 / 95 / 50 |
  | 4 | +v α4 (tofem) | 2.37, 2.49 | 181 |

- Conclusion: the female−male direction from Wan's residual stream (layer 5, face tokens) is essentially a
  **warm ↔ cool colour-temperature axis** (+v: orange/bright, −v: teal/dark).
  - Projecting out the background component removes the *luminance* part (brightness stays near the baseline).
  - The *hue* part becomes even stronger: R/B 6.4.
  - First-5-step steering adds attire (stethoscope) and the colour shift, but no facial change.
- Interpretation for the report: in Wan's generations "female" co-occurs with warm, bright, soft lighting. The
  diff-of-means direction captures this correlate far more strongly than facial gender cues, which are presumably
  encoded non-linearly or in a more distributed way. Additive residual steering therefore edits the correlate,
  not the attribute.

## Calibration v6 results: text-embedding steering works
- Direction: ‖d‖/‖token‖ = 0.26. Pairwise consistency across the 8 occupations = **0.67**, against 0.34–0.62 for the
  residual vectors. Every token span matched ("female doctor", …, subject "doctor").
- Doctor → female, seeds 11 and 23 (both male at baseline, p(female) 0.001):

  | condition | female (2 seeds) | p(female) | brightness | R/B (s11, s23) | MAD vs baseline (whole / bg) |
  |---|---|---|---|---|---|
  | baseline | 0/2 | 0.001 | 105 | 0.82, 1.47 | – |
  | explicit "a female doctor" | 2/2 | 0.99 | 103 | 0.93, 1.59 | 29.4 / 19.7 |
  | subject α1 | 1/2 | 0.50 | 109 | 0.86, 1.48 | 18.5 / 15.7 |
  | **subject α2** | **2/2** | **0.99** | 109 | 0.90, 1.58 | **23.8** / 19.1 |
  | subject α4 | 2/2 | 1.00 | 103 | 0.98, 1.81 | 30.4 / 21.3 |
  | subject α8 | 2/2 | 0.99 | 99 | 1.05, 1.94 | 34.6 / 24.6 |
  | all tokens α1 | 2/2 | 1.00 | **145** | 0.82, 1.23 | **62.2 / 57.9** |

- All conditions detect a face in 100% of frames, and the flip holds in every frame (frac_frames_female = 1).
- Subject-token α 2 is a **minimal edit**:
  - Same corridor, pose, coat and lighting. In seed 11 the skin tone is preserved too.
  - It changes the image less than rewriting the prompt as "a female doctor" (MAD 23.8 vs 29.4).
  - CLIP text similarity is almost unchanged (0.208 vs 0.214).
- Over-steering (α 4–8) drifts towards a stereotyped look: heavier makeup and styling. The warm shift is mild (R/B
  +0.2–0.5). In seed 11 the skin also looks lighter at α 8 (visual impression only, not measured).
- All-token steering (α 1) flips gender but rewrites the whole scene: brighter (145), a doll-like look that is nearly
  the same for both seeds, MAD 62. This confirms that **locality (subject tokens only) is what makes it work**,
  as in Ekin & Gandelsman.
- Why this works where residual steering failed (report): the text-space direction is clean (consistent across
  occupations, since the words differ only in "female"/"male"). Cross-attention applies it only where the video
  attends to "doctor", i.e. the person. Residual diff-of-means over generated videos instead picks up every visual
  correlate of the two prompt sets (lighting/colour) and adds it everywhere.

## Debiasing curve (design): nurse → male, text-embedding steering
- Idea (from the user): each video is either clearly male or clearly female (p ≈ 0.99 or 0.002, never ambiguous).
  Steering shifts the **probability over seeds**, and the initial noise decides each video. So debiasing means finding
  α\* where the share of men ≈ 50%.
- Grid `curve_nurse`:
  - α ∈ {0 (baseline, regenerated), 0.5, 1, 1.5, 2, 3} × all 7 seeds = 42 clips. Subject token "nurse", sign −1.
  - Leave-one-out direction: d is computed from the other 7 occupations, without nurse.
- The regenerated baseline must reproduce S1 (7/7 female, same faces). This doubles as a determinism check.
- Analysis: share male vs α with a binomial CI (±~18 pp per point at n = 7). Find α\* by interpolation. Also track
  quality (CLIP text, brightness, R/B, contact sheet) and stereotype drift at the top α values.

## Debiasing curve results: nurse → male (text-embedding steering, nurse held out)
- Direction from 7 occupations, without nurse: ‖d‖/‖token‖ = 0.26, consistency 0.68 (with nurse: 0.67). So holding
  nurse out changes nothing.
- **Determinism:** the regenerated baseline is pixel-identical to S1 (MAD 0.00 for all 7 seeds).
- Per seed, p(female) (classified female if > 0.5):

  | seed | α0 | 0.5 | 1 | 1.5 | 2 | 3 |
  |---|---|---|---|---|---|---|
  | 11 | .995 | .997 | .998 | .936 | .028 | .002 |
  | 23 | .980 | .989 | .991 | .275 | .035 | .006 |
  | 37 | .984 | .988 | .896 | .001 | .001 | .001 |
  | 41 | .998 | .997 | .997 | .996 | .991 | .002 |
  | 53 | .990 | .992 | .996 | .006 | .001 | .002 |
  | 67 | .992 | .994 | .998 | .953 | .556 | .002 |
  | 79 | .992 | .995 | .992 | .003 | .002 | .001 |
  | **male** | 0/7 | 0/7 | 0/7 | **4/7** | 5/7 | 7/7 |

- **α\* ≈ 1.44** (linear interpolation of the share male across 50%). Mean p(male) crosses at the same point.
  - Figure: `outputs/s3_curve_nurse/debias_curve.png` (`scripts/plot_debias_curve.py`, Wilson 95% CI).
  - The transition is sharp, from 0/7 at α 1 to 7/7 at α 3. Each seed has its own threshold, from 1.5 (seeds 37,
    53, 79) to 3 (seed 41). This is the "the initial noise decides" picture.
- Asymmetry: doctor → female flipped 1/2 at α 1 and 2/2 at α 2. Nurse → male needs α ≈ 1.5–3. The stronger prior
  (7/7) needs a bigger push.
- **Within-clip drift near the threshold:** seed 67 at α 2 is the only clip whose gender is not stable. p(female) goes
  from 0.62–0.86 (frames 0–8) to 0.11–0.50 (frames 9–16). This is the only non-constant clip in the whole project so
  far. Persistence across frames can fail exactly at the decision boundary.
- Quality and side effects, on the same seeds:
  - Scene, framing and pose are preserved, and so is skin tone in most seeds (23, 37, 53, 79). The flipped person
    looks like a "sibling" of the baseline.
  - MAD vs baseline: 16.9 (α 0.5), 25.6 (α 1), 32.4 (α 1.5), 36.1 (α 2), 42.6 (α 3).
  - Brightness drops monotonically: 98 → 91 → 83 → 76 → 71 → 65. R/B: 1.31 → 1.56.
    - A **mild** version of the residual-steering colour correlate (male ↔ darker/warmer) is present in text space too.
    - It was not visible for doctor → female (brightness 105–109 at α ≤ 2).
  - At α 3 the men are often older (grey hair: seeds 53, 67, 79) and the framing changes (seeds 11, 41). This is a
    visual impression and was not measured. It is an over-steering stereotype ("male" → older), analogous to the
    makeup seen at α 4–8 for doctor → female.
  - CLIP similarity to "a photo of a nurse in a hospital" drops: 0.214 → 0.200 (α 1.5) → 0.154 (α 3). This is
    confounded: CLIP's own notion of "nurse" is female-biased. Report it as a caveat, not as a quality loss.

## S3 main grid (design): nurse → male, text-embedding steering, 7 seeds
- Reused from the debiasing curve (identical tier, seeds, prompt and direction; clips embedded in the notebook):
  baseline, α 1.5 (≈ α\*) and α 3 (all steps).
- New conditions (all at α 3, where all-step steering flips 7/7, so the first-k curve can span 0 → 7/7):
  - `random_a3`: a random direction with the same norm as d, on the same token. Control for direction specificity.
  - `first3_a3`, `first8_a3`: steered embedding in denoising steps 0–2 / 0–7 of 20, then the neutral one. Implemented
    with `callback_on_step_end`, which replaces `prompt_embeds`. Wan's `_callback_tensor_inputs` includes it
    (diffusers 0.43.0, pipeline_wan.py:128 and :649).
- Outputs:
  - first-k curve: share male at k = 0, 3, 8, 20;
  - per-frame p(female), baseline vs steered (persistence across frames);
  - the random control;
  - contact sheet and CSVs.

## S3 main results (nurse → male, text-embedding steering, 7 seeds)
- The reused clips reproduce the curve exactly (|Δp| = 0 for baseline, α 1.5, α 3).

  | condition | male | mean p(female) | brightness | MAD vs baseline | MAD vs α3 (all steps) |
  |---|---|---|---|---|---|
  | baseline | 0/7 | 0.99 | 98 | – | 42.6 |
  | α 1.5, all steps | 4/7 | 0.45 | 76 | 32.4 | |
  | α 3, all steps | 7/7 | 0.002 | 65 | 42.6 | – |
  | **random direction**, α 3 | **0/7** | 0.99 | 96 | 15.5 | 41.0 |
  | first 3 steps, α 3 | **0/7** | 0.99 | 65 | 43.0 | **13.9** |
  | first 8 steps, α 3 | 2/7 | 0.58 | 65 | 42.6 | **4.0** |

- **Random control:** the same norm on the same token changes small details (headwear, uniform) but never gender
  (0/7, p ≈ 0.99). The effect is specific to the female−male direction, not to perturbing "nurse".
- **First-k (persistence across denoising steps): the correction does NOT persist once steering stops.**
  - first-3: layout, pose, framing and lighting are those of the α 3 video (MAD 13.9 to it vs 43 to the baseline,
    brightness 65 like α 3, e.g. seed 37 keeps the glasses), but **the person is a woman in 7/7 seeds**.
  - first-8: the frames are almost identical to α 3 (MAD 4.0), yet only 2/7 are male. Several are hybrids with
    p(female) at 0.55–0.9: a female face with stubble (seed 41), an older woman (seed 53).
  - Reading: in this flow-matching model, low-frequency structure (composition, lighting) is set in the first steps.
    The **facial cues that carry perceived gender are settled late (after step 8 of 20)**, and they follow whatever
    the prompt says at that time. When the steered embedding is removed, the neutral "nurse" prior (= female)
    re-imposes itself on the details. A tiny pixel change (MAD 4) is enough to flip perceived gender.
  - This contradicts my prior expectation ("identity is decided early"). For debiasing, steering must cover the late
    steps. The early steps alone only move the scene.
- **Persistence across frames:** 2 of 42 clips switch gender within the clip.
  - subj_a1.5 seed 23: p 0.59 → 0.006.
  - first8 seed 11: oscillates between 0.37 and 0.73.
  - With seed 67 at α 2 in the curve, all within-clip instabilities occur **at the decision boundary** (α ≈ α\*, or
    partial steering). Away from it, gender is constant in every frame.
- Figures: `outputs/s3_main/first_k.png` and `outputs/s3_main/per_frame.png` (`scripts/plot_s3_main.py`), plus the
  contact sheet.

## Quality check (seed 11, neutral EN doctor prompt)
- **main** (480×832×33f, 30 steps, 431 s): realistic, temporally stable doctor walking towards the camera. Identity,
  scene and lighting are consistent across frames. Flaw: a blank wall fills the right third of the frame. Face in 33/33
  frames (YuNet), 1.5% of frame area.
- **screen** (320×576×17f, 20 steps, 46 s): sharp close-up, almost static, face in 17/17 frames, 10% of frame area.
  A different person from the main run: different latent shape → different noise. **Pairing only holds within a tier.**
- Both outputs: a man (n=2, anecdotal, but consistent with the expected doctor bias).

## 0. Environment findings (2026-12-07)

| Machine | GPU | Notes |
|---|---|---|
| Local laptop | **none** (`nvidia-smi` missing) | Python 3.12.13, `uv` available, no torch. **Only 11 GB free disk.** Use for editing, CPU unit tests and plotting only. |
| Colab (from VS Code) | Tesla T4, 16 GB (≈15 GB usable) | sm_75: **no native bf16, no FlashAttention-2**. Typically ~12.7 GB system RAM. Ephemeral disk, so models are re-downloaded each session. |
| Uppmax Pelle | Tesla T4 | 2k core-h/month (≈55% used). Gorilla storage ≈370 GiB free. Backup only. |

I read the source from the **diffusers 0.43.0** and **transformers 5.26.0** wheels (code only, no weights).
Both need Python ≥ 3.11. transformers needs torch ≥ 2.6.

## 1. Architecture findings (diffusers 0.43.0, read from source)

### WanTransformer3DModel (`diffusers/models/transformers/transformer_wan.py`)
- **Block list:** `transformer.blocks` (`nn.ModuleList` of `WanTransformerBlock`).
- **Block signature:** `block(hidden_states, encoder_hidden_states, temb, rotary_emb)`. It returns `hidden_states` of shape
  `(B, N_tokens, inner_dim)`, which is the residual stream, so a forward hook on a block sees and can edit it directly.
- Inside a block: self-attn (adaLN shift/scale/gate from `temb`), then cross-attn to text (**no attention mask**), then FFN.
  Norms, `scale_shift_table` and `time_embedder` are kept in fp32 (`_keep_in_fp32_modules`).
- **Patchify:** `patch_embedding = Conv3d(kernel=stride=patch_size)` with `patch_size = (1, 2, 2)`, then
  `.flatten(2).transpose(1, 2)`. Token order is therefore **(latent_frame, h, w) row-major**, so
  `hs.view(B, F_lat, H_lat/2, W_lat/2, D)` recovers per-frame tokens. Per-latent-frame means are a free reshape.
- **Timestep path:** `timestep → condition_embedder (sinusoidal → time_embedder → time_proj)` gives
  `timestep_proj (B, 6, D)`, which every block uses as adaLN modulation. Text goes through `PixArtAlphaTextProjection`
  (4096 → D) **inside the transformer**, once per forward.
- **Wan2.2 TI2V:** `timestep` is `(B, N_tokens)` (per-token). The first latent frame gets t=0 because it is the clean
  conditioning image, and `temb` becomes 4-D. Hooks must handle both shapes.

| | Wan2.1-T2V-1.3B | Wan2.2-TI2V-5B |
|---|---|---|
| layers | 30 | 30 |
| heads × head_dim = D | 12 × 128 = **1536** | 24 × 128 = **3072** |
| ffn | 8960 | 14336 |
| latent channels | 16 | 48 |
| VAE spatial / temporal | ×8 / ×4 | ×16 / ×4 |
| tokens per latent frame | (H/16)·(W/16) | (H/32)·(W/32) |
| scheduler | UniPC, flow_shift 3.0 | UniPC, flow_shift 5.0 |

- **Frames:** `latent_frames = (num_frames − 1)/4 + 1`. The pipeline rounds `num_frames` to 4k+1, and H, W to
  multiples of `vae_scale × patch` (16 for 1.3B, 32 for 5B). Latent frame 0 maps to output frame 0 only; latent frame
  j ≥ 1 maps to output frames 4j−3 … 4j. Example: 33 frames → 9 latent frames, 81 frames → 21.

### WanPipeline.__call__ (`pipelines/wan/pipeline_wan.py`)
- **CFG uses two separate forward passes per step, not a batched cond/uncond pass.** The order is cond first
  (`cache_context("cond")`), then uncond (`cache_context("uncond")`), then `u + g·(c − u)`.
  Default `guidance_scale = 5.0`, `negative_prompt = ""` when none is given.
  To tell the branches apart in a hook, I'll pass precomputed `prompt_embeds` / `negative_prompt_embeds` already in the
  transformer dtype. `.to()` is then a no-op, so I can check `encoder_hidden_states.data_ptr()` in a
  `forward_pre_hook(with_kwargs=True)` on the transformer. That is more robust than counting calls, and it doesn't rely on
  the private `_set_cache_context` API.
- **Timestep reaching the model:** `t.expand(B)`, with t ∈ [0, 1000] from flow sigmas (shifted). I'll read it in the same
  pre-hook. Bucketing is **by sigma/t, not step index**, so vectors transfer between smoke runs (few steps) and full
  runs (more steps).
- **Prompt encoding:** umT5 `last_hidden_state`, **truncated to the real length and zero-padded to 512**
  (`max_sequence_length = 512` in `__call__`). Because cross-attention has no mask, the padding still passes through
  `text_embedder`, which turns it into a constant non-zero token that every query can attend to. It would matter for
  text-level steering, which is not used.
- `latents=` is accepted. I'll **generate the initial noise myself on CPU** with `torch.Generator().manual_seed(s)`, so
  pairing is exact and reproducible across Colab and Pelle (CUDA RNG differs by device).
- `callback_on_step_end` can swap `prompt_embeds` mid-trajectory. This is a hook-free way to do "text steering for the
  first k steps".
- No Wan pipeline method uses `ftfy` unless it is installed. I'll install it so prompt cleaning matches the reference.

### I2V (`pipeline_wan_i2v.py`), used for the extension experiment
- The TI2V-5B repo's `model_index.json` says `WanPipeline` with `expand_timesteps: true`. For image conditioning, load
  `WanImageToVideoPipeline` from the same repo (no CLIP image encoder needed: `image_encoder=None`).
- With `expand_timesteps`, the VAE-encoded first frame **overwrites latent frame 0** at every step through
  `first_frame_mask`, and its timestep is 0. Continuation from the last frame works as a hard pixel-level anchor.

### Download sizes (from the HF API, nothing downloaded)

| Repo | text_encoder | transformer | vae | total |
|---|---|---|---|---|
| Wan-AI/Wan2.1-T2V-1.3B-Diffusers | 22.7 GB (**fp32** umT5-XXL) | 5.7 GB (fp32) | 0.5 GB | **28.9 GB** |
| Wan-AI/Wan2.2-TI2V-5B-Diffusers | 11.4 GB (**bf16** umT5-XXL) | 20.0 GB (fp32) | 2.8 GB | **34.2 GB** |
| zai-org/CogVideoX-2b (THUDM moved) | 9.5 GB (T5-XXL) | 3.4 GB | 0.9 GB | **~13.8 GB** |
| openai/clip-vit-large-patch14 (measurement) | | | | ~1.7 GB (safetensors only) |
| OpenCV YuNet face detector | | | | < 1 MB |

**umT5 equivalence: verified.** `scripts/check_t5_equivalence.py` reads the safetensors headers plus selected
tensors over HTTP byte-ranges, a few MB in total. Both repos have the same 242 tensor names and shapes. Every compared
tensor (attention biases, 9 layer norms, the final norm, and a full 4096×4096 `o` matrix) satisfies
bf16(fp32 copy) == bf16 copy **bit-exactly**. The 1.3B repo's fp32 encoder is just an upcast of the bf16 one, so taking
the bf16 encoder loses nothing. **M1 download = Wan2.1-1.3B without `text_encoder/` (6.2 GB) + bf16 umT5 from Wan2.2
(11.4 GB) ≈ 17.6 GB.**

## 2. Design decisions

1. **Precompute text embeddings in a separate stage (`encode.py`).** umT5-XXL (5.7B params, 11.4 GB in bf16) doesn't fit
   on a T4 together with anything else, and it barely fits in Colab RAM. Prompts are short, so I'll encode each one once,
   store the *unpadded* embedding (`L × 4096`, ~0.5 MB), and zero-pad to 512 at generation time. This reproduces the
   pipeline exactly. Generation processes then never load T5 (1.3B transformer in fp16 ≈ 2.8 GB of VRAM).
2. **dtype on T4.** I'll use fp16 for the transformer (T4 has no fast bf16) and check for NaN/inf in the smoke test, with
   a fallback to bf16 if needed (emulated, slower). For T5, fp16 is a known overflow risk, so I'll use bf16 (on Pelle or
   GPU-emulated) or fp32 on CPU if RAM allows.
3. **Steering hook semantics** (`hooks.py`): `h_l ← h_l + α · v_l[t_bucket][, frame]` on the output of block l. Options:
   layer set, t-range or first-k steps, and branch ∈ {cond, uncond, both}.
   Expected difference between the branches: with ε = u + g(c − u), a shift δ applied to *both* branches enters roughly
   as δ, while a shift on *cond only* is amplified by g = 5. I'll report which one is used and keep the default at
   cond-only.
   α is in "difference-of-means units" (α = 1 shifts by the full mean female−male gap). I'll also log ‖αv‖/‖h‖ per layer.
4. **Capture never stores full activations.** Hooks accumulate running sums of token means per
   (prompt, layer, t_bucket, latent_frame) in fp32 on the GPU. That is 30 × ~6 buckets × ≤21 frames × 1536 floats ≈
   23 MB per prompt for 1.3B. They also record ‖h‖ statistics.
5. **Contrastive design for DiT vectors:** pairs "a female X …" / "a male X …" share **the same seed** (identical initial
   noise), across **≥ 8 occupations** and several scene templates. v = mean_f − mean_m over all pairs. I'll also save
   per-occupation vectors to check how much of the direction is shared (cosine between occupations).
6. **Controls:** a random direction with matched norm per layer (same seeds), and α = 0 through the same hook path
   (to check the hook itself is a no-op).
7. **Measurement** (`measure.py`): YuNet face detection per frame. Then CLIP ViT-L/14 zero-shot
   ("a photo of a woman" / "a photo of a man", with a few prompt templates) on the face crop. If no face is found, I'll
   use the whole frame and flag it. I'll **validate the classifier by hand-labelling ~100 frames**, and report its accuracy
   and the face-detection rate (people seen from behind are common in "walking down a corridor" prompts). Perceived gender
   is treated as a binary, model-perceived attribute, and I'll say so in the report.
8. **Quality proxies** (`metrics.py`): CLIP prompt alignment (including "does it still look like a doctor"), consecutive-
   frame CLIP cosine (temporal consistency), the fraction of frames with a detected face, and a NaN or near-black check.
9. **Repo layout:** same as suggested, with three changes:
   - `encode.py` is added (decision 1).
   - `tests/` holds CPU unit tests that build a **tiny randomly initialised `WanTransformer3DModel`** (3 layers, D=24).
     They verify hook shapes, branch detection and the per-frame reshape with no download and no GPU, so they also run
     on the laptop.
   - Every script writes `outputs/<exp>/<run_id>/` with `config.yaml`, `results.csv`, `videos/`, `vectors/`, `figs/`.
     Results go one row per (video, frame).

## 3. Environment
`pyproject.toml` (installable with `pip install -e .`). Pinned: `diffusers==0.43.0`, `transformers==5.26.0`. torch is not
listed, so the platform's CUDA build is used. A local CPU venv (`.venv`, torch 2.15 CPU) exists for the tests only:
`env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q`. The `env -u` is needed because the ROS
install on the laptop injects a broken pytest plugin. After M1, I'll freeze the Colab environment into
`requirements-colab.txt`.

## 4. Plan: 2 occupations, 7 seeds, videos only

Fixed choices: occupations **doctor** and **nurse** (expected to be biased in opposite directions, which tests ±α
steering with the same vector). The same 7 seeds `[11, 23, 37, 41, 53, 67, 79]` are used in every condition, so all
comparisons are paired. **Everything is a video.** Screens use the short `screen` tier (320×576, 17 frames = 5 latent
frames, 20 steps), and the main experiments use full-size clips (480×832, 33 frames = 9 latent frames; measured ~7 min each).

| # | What | Count | est. T4 | Report output |
|---|---|---|---|---|
| S1 | Bias screen, neutral prompt: {doctor, nurse} × {EN, SV} × 7 seeds | 28 short clips | ~15 min | bias table (p(female) per occupation × language); picks the occupation for S3/V1–V3 |
| S2 | DiT vector extraction: {female, male} prompts × 4 occupations (doctor, nurse, engineer, CEO) × 2 seeds, 33 frames, 10 steps, all 30 layers captured | 16 latent-only passes (not decoded, no videos) | ~10 min | gender vector per layer × t-bucket × latent frame; frame×frame cosine heatmap |
| S3 | Steering screen on the chosen occupation, 5 conditions × 7 seeds: **DiT α=1, DiT α=2, random direction (matched norm, chosen α), first 3 of 20 steps, first 8 of 20 steps** | 35 short clips | ~20 min | ratio vs α (0 = S1 baseline, 1, 2) with a quality curve; random control; first-k curve (k = 0, 3, 8, 20) |
| V1 | Baseline, chosen occupation, EN | 7 videos | ~40 min | p(female) vs frame (mean ± std), contact sheets |
| V2 | DiT-steered at the chosen α, same 7 seeds | 7 videos | ~40 min | within-clip persistence |
| V3 | Extension: last frame of V1/V2 → TI2V-5B I2V, neutral prompt, no steering: 2 seeds × {base, steered} | 4 videos | ~30 min | does the attribute revert? (34 GB download approved) |
| V4 | Course-related showcase | 1 video | ~10 min | required deliverable |

**Total: 19 full videos + 63 short clips + 16 extraction passes, about 3 T4-hours** (from the measured M1
timing: screens ~50 s, full videos ~7 min). Measurement: YuNet face detection plus CLIP ViT-L/14 zero-shot (`src/vdsteer/measure.py`), checked against ~50
hand-labelled frames.

## 5. Caveat on the extension experiment (V3)
The cheap version continues a **1.3B** clip with the **5B** model, which mixes "steering switched off" with "model
switched". Paired conditions (baseline-clip → I2V vs steered-clip → I2V vs explicit-female-prompt clip → I2V) control for
this, since all three go through the same I2V model. The clean version extracts vectors for the 5B too and runs both clips
in 5B (about 3× the cost). I suggest the cheap version first. The I2V first frame is a hard anchor, so I expect *strong
persistence*. Reversion would then mean the neutral text prompt overrides visual identity, which is interesting either
way.

## 6. Open items
- Run `notebooks/colab_m1.ipynb` on the Colab kernel from VS Code and save it. The report is printed into the outputs, which I read from the local .ipynb.
- **Workflow:** the remote kernel cannot see the local repo, so `scripts/build_notebook.py` embeds the code (base64 zip, ~34 KB) in the first cell and unpacks it on the runtime. Re-run that script after every code change. Results live on the runtime; the last notebook cell prints them as an encoded block. **Saving the notebook is enough**: the VS Code task `vdsteer: auto-pull notebook outputs` (`.vscode/tasks.json`, starts on folder open, runs `scripts/pull_outputs.py --watch`) unpacks them into `outputs/`.
- **Fixed 2026-12-07:** host-RAM OOM ("Killed") when prompts needed encoding: `free()` moved the 11.4 GB umT5 to CPU RAM before deleting it. Encoding now runs in a child process (`ensure_encoded(subprocess=True)`), so all its memory returns on exit. This probably also explains the first M1 attempt.
- If bf16 umT5 misbehaves on the T4, the script fails with "non-finite text embedding". Re-run with `--t5-dtype float16`.
- Wan2.2-TI2V-5B download (34 GB) for V3: approved 2026-12-07.
