> **Note for reviewers.** This file is the working log kept while the experiments were run. It
> is included because it records *why* each script is written the way it is, not as a statement of
> results — where its wording differs from the paper, **the paper is the claim of record**. In
> particular it predates the finding that the sentence embedding contributes nothing beyond
> ordering. The internal figures it refers to are not shipped; the paper's own three figures and
> the program that draws them are in `paper_figures/`. For the environment, follow
> `requirements.txt` at the archive root rather than the conda environment named here.

# Olfactory EEG → intensity-TEXT alignment (Plans 1–3)

The project's one honest **weak positive** for the EEG→text goal, plus the Kato negative that
motivates it. All experiments run 2026-07-21. Env: conda `light_estimation`,
`OMP_NUM_THREADS=1` (CPU-parallel over subjects via joblib). Scripts are self-contained and
re-runnable from this folder (paths were repointed here from the original scratchpad).

## TL;DR

> **Within-subject, single-trial olfactory EEG can be aligned to a natural-language INTENSITY
> scale. The alignment is ODOR-GENERAL — a map trained on 2 odorants predicts (and retrieves the
> intensity phrase for) a 3rd, unseen odorant — and it survives detrending + shuffle-text/target
> nulls. It is confined to the intensity dimension (NOT odor quality), is within-subject only, is
> weak (ρ≈0.08–0.13), and on the scalar the text ≈ a random ordinal code (language adds value only
> via retrieval smoothness).**

Mechanism figure: `fig_pipeline_align_retrieve.png`.

## What each plan showed

### Plan 1 — Kato: valence-text alignment is a single-outlier artifact (NEGATIVE)
`kato_plan1_valence.py`, `kato_plan1_diag.py`, `kato_plan1_figure.py` → `fig_plan1_valence.png`,
`kato_plan1_valence.json`.

Re-did the earlier "Route 1" affect-target zero-shot with the **correct null** (real vs the
shuffle-text distribution, not vs 0 — a leave-one-odor-out correlation has a complement-mean floor
near −0.9, not 0) and an **independent** text target (canonical odor-character descriptions, not
built from the subjects' own ratings).

- With all 10 odors there **is** a genuine above-null alignment (valence-text ρ=+0.244, p=.004;
  intensity ρ=+0.263, p=.001; null-of-nulls 5–6% → a real axis, not geometry inflation). So the
  old "−0.88" was the null floor, not the effect.
- **But it is an intensity / single-outlier (Cyc) artifact:** the text-valence axis correlates
  **−0.61** with panel intensity; partial-out-intensity → +0.09; **drop-Cyc → +0.025 (p=.34)**.
  No odor-quality/semantic content. → the honest intensity positive does **not** live on Kato
  (one intense outlier); it needs a graded dataset → Plan 3.

### Plan 3 — t7hj2: within-subject EEG→intensity-TEXT retrieval (POSITIVE, weak)
`t7hj2_intensity_text.py`, `t7hj2_intensity_text_figure.py` → `fig_plan3_intensity_text.png`,
`t7hj2_intensity_text_{cv,timeblock,detrend}.json`.

t7hj2 = interleaved / confound-free, 45 subjects, per-trial intensity ratings readable. Per
subject, quantize ratings into a 7-rung natural-language ladder, multi-output ridge
EEG(24-d band-power)→SBERT(rung phrase), retrieve nearest rung.

- **Mixed-time CV:** text-retrieval ρ=+0.037 (vs shuffle-target null p=.006), text-axis readout
  +0.069 (p=.0004), numeric baseline +0.080 (p=.0001, reproduces the audited +0.079);
  **shuffle-text ladder = +0.002 ns** (control passes); **text ordinal-MAE 1.91 < random 2.24**
  (p=3.6e-18 → the smooth phrase geometry helps retrieval).
- **Detrend (drift out):** text-axis +0.055 (p=.005), numeric +0.060 (p=.003) → survives.
- **Strict chronological holdout:** ns (+0.011) — underpowered / mild nonstationarity (honest limit).

### Plan 2 — t7hj2: zero-shot to an UNSEEN odorant → the intensity code is ODOR-GENERAL
`t7hj2_plan2_loodor.py`, `t7hj2_plan2_figure.py` → `fig_plan2_zeroshot_odor.png`,
`t7hj2_plan2_loodor.json`.

Leave-one-odorant-out: train on 2 of the 3 odorants, retrieve intensity for the held-out 3rd.

- **Score WITHIN each held-out odorant** (mean per-fold Spearman), NOT pooled — pooling across
  odorants with different rating offsets is a **Simpson's-paradox** trap that flips numeric to a
  spurious −0.02/−0.08 while the true within value is +0.126.
- Within-held-odorant: numeric ρ=**+0.126 (p<1e-4, 39/45)**, text-axis +0.099 (p=.0002),
  text-retrieval +0.076 (p=.005), shuffle-text −0.018 ns. → **not per-odor lookup; odor-general.**
- **Detrend:** numeric +0.084 (p=.004) and text-axis +0.076 (p=.006) **survive**; discrete
  argmax retrieval drops to +0.013 ns (works at +0.10 raw; the strictest control eats the discrete
  version).

### Sensor-space control — t7hj2 positive is not a source artifact (2026-07-21)
`t7hj2_sensor_plan23.py` (needs `mne`). Plan 2/3 above used the 4 source-space OB/piriform ROI
channels; Kato/perfume use raw sensor EEG → to make the comparison fair, re-ran Plan 2/3 on **raw
scalp EEG** (MNE BDF, 64 scalp ch band-power; only 16 subjects have raw BDF → lower power).

| | source (45 subj) | sensor scalp EEG (16 subj) |
|---|---|---|
| Plan 2 zero-shot numeric (raw) | +0.126 (p<1e-4) | **+0.125 (p=.005, 12/16)** |
| Plan 2 zero-shot numeric (detrend) | +0.084 (p=.004) | **+0.108 (p=.007; vsNull p=.019)** |
| Plan 3 numeric (detrend) | +0.060 (p=.003) | **+0.081 (p=.033)** |
| timeblock | ns | ns |

⇒ the intensity effect reproduces at near-identical size on **raw scalp EEG** — not a source-
reconstruction artifact — and the cross-dataset story holds once all datasets use sensor EEG. At
n=16 the text-specific readouts (text_axis/text_rho) are noisier/borderline (direction consistent);
the robust core is the numeric intensity. (Raw EBG *sensors* carry little — scalp +0.071 ≫ EBG +0.022;
the OB *source* carries it only because it is reconstructed from the whole montage.)

### Trial-averaging curve (2026-07-22) — `t7hj2_averaging_curve.py`, `report_averaging_curve.png`
A suggested variant: average trials instead of single-trial. Standard pseudo-trial averaging (group
trials of similar rating, average → cleaner pseudo-trials; train/test formed separately per fold).
Intensity ρ climbs monotonically: k=1 **0.062** → k=6 **0.152** (≈2×), all p<.01, plateaus by k≈6–8
(only ~120 trials/subj). ⇒ the signal is real and noise-limited. Keep single-trial as headline (it's
in the title + the deployable number); use this curve as a robustness/dose-response figure. Don't
average by odor (destroys the within-odor perceived-intensity signal) — average within intensity-level.

### Metric / model / α robustness — discrete "retrieval" is gameable, ρ is honest (2026-07-21)
`t7hj2_ordinal_metric.py`, `t7hj2_model_loss_test.py`, `t7hj2_tuned_rerun.py`, `t7hj2_top1_sig.py`.

- **Adjacent-tolerant metric** (exact=1, ±1=0.5): within-subject CV real 0.275 ≈ shuffle-chance 0.284
  (ns) → discrete retrieval is at chance; exact top-1 = 0.129 < 1/7 (ridge shrinks to middle rungs).
- **"Dare to predict extremes"**: rank-calibration lifts top-1 0.141→0.154 and extreme-rate 0.1%→28.5%
  but **ρ is identical (+0.062)** → distribution-matching, not information.
- **Tuned-α (nested RidgeCV/GCV)**: did NOT help; Plan 3 got WORSE (GCV minimizes MSE → picks huge
  α~3500 → ρ collapses to 0.026 ns). α=100 is already near-ρ-optimal. **Plan 2 zero-shot is α-robust**
  (tuned ≈ α=100 ≈ +0.12/+0.08). Lesson: MSE-optimal α ≠ ρ-optimal α — don't RidgeCV a rank target.
- **Top-1 significance**: a distribution-calibrated classifier reaches **16.4% > chance 14.3%
  (p=.0017, 35/45)** — significant but ~2 pts above chance (wrong ~84%), calibration-dependent, ρ
  unchanged. Report ρ as headline; report top-1 only with the "calibration-effect, ρ-unchanged" caveat.

### Perfume & EegDot follow-up (2026-07-21)
`perfume_intensity_text.py`, `perfume_confound_check.py`.

- **EegDot**: cannot test — only raw `.ns2` + delivered concentration (no subject ratings); delivered
  concentration is the variable t7hj2 showed does NOT decode.
- **Perfume** (in-house, INTERLEAVED once the true `_TRIAL_SCENT_ORDER` is used; 10 scents × 3 reps ×
  10 subj; 23-rater PANEL intensity/pleasantness, per-scent not subject-matched):
  - Naive LOO-scent shows a **pleasantness** "positive" (rho +0.41, p=.051; +0.56 drop-outlier) — **but
    it is the RUN/TIME confound**: run1=unpleasant, run2=pleasant; Spearman(position, pleasant)=0.486;
    EEG→acquisition-position rho=+0.773 (p=.004); pleasantness|position → −0.07 ns; **within-run
    pleasantness → −0.26 (p=.92, null)**.
  - **Removing time (two ways) kills valence and uncovers intensity** (`perfume_cvcr.py`): CVCR
    (detrend features on position) → pleasant +0.41→**−0.33** (p=.96), intensity +0.04→**+0.275**
    (p=.027); within-run → pleasant −0.26 (p=.92), intensity **+0.235** (p=.044). The two independent
    time-controls CONVERGE on intensity → corroborated (not leakage: leakage would inflate the
    position-correlated variable = pleasantness, which instead went negative).
  - ⇒ perfume is a **third dataset agreeing the only alignable axis is INTENSITY, not valence** (weak,
    panel-not-subject, per-scent). Deconfounding REMOVES time but cannot CREATE absent valence.
  - Lesson: even interleaved perfume has a strong EEG→time signal (EEG→position ρ=+0.77); always
    partial position / test within-run / CVCR before trusting a valence positive.
  - **Detrend-then-aggregate** (`perfume_detrend_average.py`): removing time lifts perfume intensity
    from +0.04 (ns) to **+0.28 (p=.027)** — real-but-time-obscured signal rescued — but per-scent
    (3 trials/scent) → cannot build a t7hj2-style climbing averaging curve. ⚠️ use the no-per-fold-
    intercept response-matrix + shuffle-null; sklearn Ridge's per-fold intercept = complement-mean → −0.3 artifact.

### Kato detrend-intensity + cross-dataset synthesis (2026-07-22) — `kato_detrend_intensity.py`
Kato is interleaved → **detrend is a no-op** (all-10 intensity ρ 0.263→0.267; drop-Cyc 0.138→0.144)
= no time confound to remove. Drop-Cyc halves it (0.263→0.138, p=.036) but is **window-fragile**
(null at 500–1000 ms) and per-odor → not a clean substrate. **Why only t7hj2 works:** it alone has
per-trial subject-matched intensity + enough trials + a noise-(not outlier/structure)-limited signal,
so it supports both a clean intensity-text alignment and a climbing averaging curve. Perfume: detrend
rescues intensity but can't climb (3 trials/scent). Kato: half-Cyc/fragile, no time to remove. EegDot:
no ratings. "Deconfound-then-aggregate" only helps a real-but-obscured signal (perfume) — not
outlier-driven (Kato) or absent (quality/valence, EegDot).

### Plan 4 — skipped (subsumed by Plan 3)
The ordinal natural-language ladder *is* Plan 3's core; running it separately (esp. on Kato) adds
nothing.

## Files

| file | role |
|---|---|
| `kato_plan1_valence.py` / `_diag.py` / `_figure.py` | Plan 1 main / diagnostic (null-of-nulls, intensity partial) / figure |
| `t7hj2_intensity_text.py` / `_figure.py` | Plan 3 retrieval (cv/timeblock/detrend) / figure |
| `t7hj2_plan2_loodor.py` / `t7hj2_plan2_figure.py` | Plan 2 leave-one-odorant-out / figure |
| `plan_pipeline_diagram.py` | mechanism schematic |
| `*.json` | per-subject result arrays |
| `fig_*.png` | the four figures (also in `../results/`) |

## Re-running

```bash
conda activate light_estimation
cd <PROJECT_ROOT>
python olfactory_e2t_pretrain/plan123_intensity_text/kato_plan1_valence.py     # then _diag, _figure
python olfactory_e2t_pretrain/plan123_intensity_text/t7hj2_intensity_text.py   # then _figure
python olfactory_e2t_pretrain/plan123_intensity_text/t7hj2_plan2_loodor.py     # then _figure
```

Data (absolute repo paths, persistent): Kato `raw_data/external_olfactory/kato_pnas2022/Kato_et_al.zip`,
t7hj2 `raw_data/external_olfactory/lundstrom_t7hj2/data/<1..46>/source_data.mat`
(trialinfo: col0=condition code, col1=acquisition index, col2=perceived intensity, col3=pleasantness).

Memory: [[olfactory-eeg-zeroshot-collapse]] (Plan 1), [[olfactory-eeg-interleaved-dataset-osf]] (Plan 2/3).

---

## Kato window profile — the +0.138 is a lone spike (2026-07-25)

`kato_intensity_window_profile.py` — all 5 windows × {ALL 10, DROP Cyc}, LOO-odor response matrix + shuffle-null.

| window (ms) | ALL 10 | DROP Cyc |
|---|---|---|
| 100–600 | +0.175 (p=.081) | +0.059 (.300) |
| 300–800 | +0.212 (.042) | +0.042 (.310) |
| 500–1000 | **+0.272 (.002)** | **+0.019 (.346)** |
| 700–1200 | +0.263 (.002) | **+0.138 (.036)** |
| 100–1300 | +0.238 (.013) | +0.057 (.247) |

With Cyc: a smooth, late-peaking, 4-of-5-significant gradient. Drop Cyc: the gradient **evaporates** and one
isolated window survives. Two kills — (a) the peak jumps from 500–1000 to 700–1200 although those windows
**overlap by 500 ms** (a real component cannot leave its half-overlapping neighbour at +0.019); (b) p=.036 is
1-of-5 windows ⇒ Bonferroni ≈ .18, ns. Literature check: **Kato et al. 2022 PNAS 119(21)** (`10.1073/pnas.2114966119`)
*is* a timing paper but its response window is **early** — above chance at 100 ms, **peak 350 ms** — and drop-Cyc's
closest window (100–600) is null (+0.059, p=.300). So 700–1200 ms was motivated by our own late amp-RSA, not by Kato.

## Time-frequency sweep — "why average the whole segment instead of LSTM?" (2026-07-25)

`t7hj2_timefreq_features.py` (12 variants × 4 regimes × 10 rating-shuffles, 45 subj, nperseg=256 matched),
`t7hj2_matched_window_profile.py` (+ `.png`), `t7hj2_T2_robustness.py`.
Data fact: epoch is **−1.000…+3.850 s @ 512 Hz** ⇒ the audited `whole` feature includes 1 s of pre-stimulus baseline.

1. **No temporal-resolution variant beats whole-trial averaging.** `post_T2`/`post_T3` tie with `whole`
   (paired p=.28–.95); `post_T4`/`post_T6` are significantly worse (96/144-d on ~120 trials); `post` ≈ `whole`.
   **`erp6` (24-d, dimension-matched) and `erp12` are null in all 4 regimes** ⇒ formal confirmation of "ERP = 0".
   `dB`/`dB_T*` (ERSP-style baseline normalisation) destroy the effect. ⇒ time carries no extra information
   here, so a sequence model has nothing to exploit at this sample size.
2. **Pre-stimulus control.** `pre` is null in cv/detrend but **above null in raw zero-shot (+0.040, p=.022)** —
   drift/anticipation, since the stimulus has not happened. **Detrend removes it (+0.007, ns) while the real
   effect survives (+0.126→+0.084, p<1e-4)** ⇒ justifies headlining the *detrended* zero-shot ρ.
3. **Matched 1 s windows** (every window exactly 512 samples, so estimation quality is identical): no post
   window beats pre after Bonferroni over 4 windows (best p=.017) — the earlier unmatched pre-vs-post contrast
   was partly a **window-length artifact**, so claim "direction consistent, underpowered", not "proved".
   But **all four post windows exceed their own nulls and rise monotonically to p4[2.85,3.85] = +0.102 (zs) /
   +0.067 (zs_detrend)** — the graded every-window-lit shape that Kato's drop-Cyc lacks.
4. **A candidate positive killed by our own fragility test.** The sweep threw up `post_T2` text +0.077 vs
   `whole` +0.013 in zs_detrend (diff +0.064, CI [+.029,+.097], p=.0008, clears Bonferroni over 11 variants).
   Same test as Kato got — 48-cell grid over α∈{10,100,1000} × detrend order × 4 segmentations: **FRAGILE**
   (everything dies at α=1000; T2 above null in only 4/6 cells; gap sign flips once) ⇒ sweep artifact, `whole`
   stays the feature. Also: "whole's text collapses under detrend" is itself an α=100 artifact (α=10 → +0.053,
   p<.001). Pre-declared gating honoured — the sensor replication was *not* run once the verdict was FRAGILE.
5. **⚠️ A random 7-vector ladder is MORE robust than the intensity-phrase ladder** — above null in **6/6**
   α×detrend cells including α=1000 (+0.054/+0.056) where the text ladder is dead. SBERT phrases are mutually
   similar, so ridge shrinkage collapses them onto the middle rung; near-orthogonal random targets keep their
   ordering. ⇒ the text-retrieval metric measures **ordinality, not language**; upgrade the caveat from
   "text ≈ random-ordinal" to "**text ≤ random-ordinal** on the strict zero-shot+detrend ρ". (Nuance: Plan 3's
   text-beats-random ordinal-MAE result was within-subject CV on a different metric.) **Must be stated in
   Limitations** given the title "…Brain-to-Text Alignment…". The numeric zero-shot headline is untouched.
