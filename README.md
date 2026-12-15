# Confound-Controlled Audit of Brain-to-Text Alignment for Perceived Odor Intensity from Single-Trial Olfactory EEG

Code and reference outputs for the AAAI-27 paper by **Chia-Chin Hsieh**\*, **Yen-Ting Chen**\*
and **Po-Chih Kuo**, National Tsing Hua University (\*equal contribution).

**What the paper finds.** Across four olfactory EEG datasets (five experiments, 133 participants),
single-trial EEG band power is mapped into a frozen sentence-embedding space and read out against a
seven-phrase intensity ladder. In the largest interleaved experiment (45 participants), single-trial
EEG predicts each participant's own intensity rating for odorants never seen in training (Spearman
ρ = 0.064 under magnitude and cross-model controls), and the result replicates on a second dataset
with different participants and odorants (ρ = 0.060). What survives the audit is an ordinal
intensity scale, not language: random seven-point codes and a plain integer scale do as well as the
sentence embedding, and the 95% CI of the text-minus-random gap excludes a language benefit above
0.012.

This repository contains every analysis script behind the numbers in the paper, the reference output
each script produced, the console transcripts of those runs, and the programs that draw the
figures. Any number in the paper can be traced to the program that computed it and checked without
re-running anything.

## Citation

```bibtex
@inproceedings{hsieh2027audit,
  title     = {Confound-Controlled Audit of Brain-to-Text Alignment for Perceived Odor
               Intensity from Single-Trial Olfactory {EEG}},
  author    = {Hsieh, Chia-Chin and Chen, Yen-Ting and Kuo, Po-Chih},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

Volume and page numbers will be added once the proceedings are published.

---

## 1. Layout

```
README.md                                  this file
LICENSE                                    MIT
requirements.txt                           pip specification, exact versions used
environment.yml                            equivalent conda specification
paper_figures/
    make_figures_7pp.py                    draws Figures 1 and 2 of the published paper
    published/                             those two figures exactly as they appear in the published paper
    make_figures.py                        draws the submitted version's three figures
    fig0_concept.png  fig1_main.png        renderings from the submitted version
    fig2_random_axis.png
    make_figures_camera_ready.py           draws two figures of a longer, unpublished draft (§2)
    camera_ready/                          that draft's four figures
run_logs/                                  console transcripts of the runs that wrote the JSONs
olfactory_e2t_pretrain/
    eegdot_retrieval_gate.py               band-power extraction shared with the side dataset
    plan123_intensity_text/
        *.py                               analysis scripts of the submitted version
        *.json  *.log                      their reference outputs
        README.md                          per-experiment notes written while the work was done
        rebuttal/                          analyses added after peer review, for the published version
            r1_*.py ... r23_*.py           one script per analysis
            *.json  *.log                  their reference outputs and console transcripts
```

Every result file sits next to the script that wrote it and carries its name, e.g.
`t7hj2_random_axis_control.py` → `t7hj2_random_axis_control.json`. The scripts in `rebuttal/` call
themselves "Camera-ready analysis A, B, …" in their docstrings; their console output labels the same
runs "Rebuttal A, B, …".

`run_logs/` is the provenance layer. Each file is the console output of a run that wrote one of the
shipped JSONs, and several state their configuration explicitly: `run_logs/table2_N200.log` opens
with *"k=1 | per-split in-fold detrend | 200 matched nulls | WHOLE-EPOCH"*, prints the headline
rows, and ends with `[saved] t7hj2_table2_clean_WHOLE-EPOCH.json`, the file shipped here. Reading a
log against its JSON shows that the shipped reference outputs are the runs the paper reports.

## 2. Table and figure numbers

The tables and figures have been numbered three times. Scripts written before the published
version, and their console output, use the submitted version's numbers (for example "the Table-2
estimator" or "must equal Table 2"). The Wilcoxon scripts `rebuttal/r17`–`r20` use the numbers of
a longer camera-ready draft that was not published. The published version has seven pages: it keeps
five tables and two figures, and the rest became text or was dropped.

| Submitted version | Longer draft (used by `r17`–`r20`) | Published version |
|---|---|---|
| Table 1, datasets | Table 1 | Table 1 |
| — | Table 2, analysis map | Table 2 |
| Table 2, headline results | Table 3 | Table 3 |
| — | Table 4, confound controls | Table 4 |
| — | Table 5, where the effect lives | text, "Gamma Carries the Effect, with a Personal Sign"; the full table is `rebuttal/r9_roi_band.log` |
| Table 3, text vs random codes vs integer | Table 6 | Table 5 |
| Table 4, temporal-resolution variants | Table 7 | text, paragraph "Time resolution does not help." |
| Figure 1, the system | Figure 1 | Figure 1, redrawn to fit one column |
| Figure 2, trial averaging | Figure 2 | text, pitfall "Gains from pseudo-trial averaging cannot be attributed." |
| — | Figure 3, every participant | Figure 2 |
| Figure 3, random axis | Figure 4, redrawn from the in-fold rerun | dropped; Table 5 gives the same comparison |

From here on, table and figure numbers are the published version's unless stated otherwise.

## 3. Environment

```bash
conda env create -f environment.yml && conda activate olfactory-e2t   # or: pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

Everything runs on the CPU except the two deep baselines. Single-threaded BLAS with `joblib`
parallelism across participants is why the environment variables above matter for both speed and
determinism. Reference platform: Ubuntu 24.04.3 LTS, Python 3.10.19, 20 cores. The core experiments
take about four hours on it; a single table takes minutes.
`sentence_transformers` downloads `all-MiniLM-L6-v2` (frozen, never fine-tuned) on first use.

The two deep baselines, `rebuttal/r10_time_resolved.py` (EEGNet and ShallowConvNet on the raw
waveform) and `rebuttal/r10b_grid.py` (their training grid), use PyTorch and ran on one NVIDIA
RTX 5090. They also run on a CPU, much more slowly.

## 4. Data

The scripts locate the datasets through one variable:

```bash
export OLFEEG_ROOT=/path/to/tree     # the tree that contains raw_data/ and data/
```

If it is unset, it defaults to this repository's root, so placing (or symlinking) `raw_data/` and
`data/` here also works. Expected locations:

| Paper | Source | Path under `$OLFEEG_ROOT` |
|---|---|---|
| `Int-A` (45 participants) | public release accompanying Nordén et al. (2026), *PLOS Biology*; OSF repository `t7hj2` | `raw_data/external_olfactory/lundstrom_t7hj2/` |
| `Int-B1`, `Int-B2` (38, 18) | public release accompanying Nordén et al. (2024), *PLOS Biology*; OSF repository `fqw2m`, its `exp_1` and `exp_2` | `raw_data/external_olfactory/lundstrom_fqw2m/exp_{1,2}/data/` |
| `Kato` (22) | public release accompanying Kato et al. (2022), *PNAS*; Zenodo record `6387085` | `raw_data/external_olfactory/kato/` |
| `Perf` (10) | in-house, from an earlier study in our group (S.-L. Yu, master's thesis, National Tsing Hua University, 2023); **not** a public release and **not** redistributed here | `raw_data/EEG/`, `data/` |

**Why no raw data is shipped.** The three datasets that carry the paper's positive claims are
public and can be downloaded from the records above; redistributing tens of gigabytes of
third-party EEG is neither necessary nor ours to do. `Perf` is not ours to release either, and it
appears in the paper only as a negative control. The `Perf`-dependent scripts are included in full
so that their procedure can be read even where their input cannot be re-run. Every `Perf` claim in
the paper is negative or a confound demonstration, so nothing positive rests on the one dataset a
reader cannot obtain.

## 5. Where each number in the published paper comes from

Run any script from inside its own directory:

```bash
cd olfactory_e2t_pretrain/plan123_intensity_text && python t7hj2_table2_clean.py
cd olfactory_e2t_pretrain/plan123_intensity_text/rebuttal && python r1_concentration.py
```

`rebuttal/r2_random_axis_infold.py` reads `ALPHA` (default 100) and `NNULL` (default 200) from the
environment; for example, `ALPHA=10 python r2_random_axis_infold.py` writes
`r2_random_axis_infold_alpha10.json`. Paths in the tables below are relative to
`olfactory_e2t_pretrain/plan123_intensity_text/`.

### Headline and replication (Results)

| Paper | Script | Reference output |
|---|---|---|
| **Table 3**, `Int-A` rows. The abstract's ρ = 0.064 is the `zs-detrend` composite | `t7hj2_table2_clean.py` | `t7hj2_table2_clean_WHOLE-EPOCH.json`; `run_logs/table2_N200.log`, intensity `zs_detrend`: raw `+0.0786`, composite `+0.0644`, p `0.0006` |
| **Table 3**, `Int-B1` and `Int-B2` rows (replication; pleasantness and familiarity) | `fqw2m_multitarget.py`; loader, per-trial rating recipe and alignment gate in `fqw2m_loader.py` | `fqw2m_multitarget_exp1.json`, `fqw2m_multitarget_exp2.json`; `run_logs/fqw2m_FINAL_exp{1,2}.log`, `run_logs/fqw2m_N200_exp{1,2}.log` |
| `Int-B1` vs `Int-B2` spread and tests, pooled `Int-B`, null-corrected bootstrap CIs (the abstract's [0.030, 0.096]) | `rebuttal/r8_participants.py` | `rebuttal/r8_participants.json`, `.log` |
| **Figure 2**, every participant | `paper_figures/make_figures_7pp.py` | reads `rebuttal/r8_participants.json`, plus the per-participant null spreads in `rebuttal/r11_conc_stratified.json` (`Int-A`) and `rebuttal/r12_intb_null_spread.json` (`Int-B`) |
| the released `Int-B` epochs (Method, "Features"); the replication on post-stimulus samples only, 0–1.3 s: `Int-B2` raw ρ = 0.087 and composite 0.045 (*p* = .11; against the whole epoch, paired *p* = .68), `Int-B1` composite 0.025 (*p* = .47) (Results; Limitations) | `rebuttal/r21_intb_epochs.py`; the window option of `fqw2m_loader.py` (below) | `rebuttal/r21_intb_epochs.json`, `.log` |

**Epochs and windows in `Int-B`.** The two experiments were released with different epochs.
`Int-B2` runs from −1.2 to +1.3 s on every trial, so about half of each epoch is pre-stimulus;
`Int-B1` runs from about −1.3 s to a trial-dependent end (median 6.4 s, 3.7 to 15.5 s), which may
include the rating period. The paper's features average over the whole released epoch, which is
the default. `fqw2m_loader.py` also takes a window, `WIN_LO <= t < WIN_HI` in seconds, applied to
each trial's own time axis; `POSTONLY=1` is shorthand for `t >= 0`. Before 2026-12-14, `POSTONLY`
applied the first trial's time axis to every trial. In `Int-B2`, where every trial has the same
axis, that gave the right samples (`run_logs/fqw2m_postonly.log` and `fqw2m_postonly2.log`, with
20 null draws, have the same post-stimulus means as r21). In `Int-B1` it dropped every
participant but one, so `run_logs/fqw2m_exp1_postonly.log` is void. `r21` also checks that its
whole-epoch runs reproduce `fqw2m_multitarget_exp{1,2}.json` exactly.

### Confound controls ("Concentration, Sniffing, and Timing", Table 4)

| Claim | Script | Reference output |
|---|---|---|
| concentration partialled out; scoring inside odorant × concentration cells (ρ = 0.023); the within-cell null; a model trained with cell means removed | `rebuttal/r1_concentration.py` | `rebuttal/r1_concentration.json`, `.log` |
| the within-cell CI and its paired comparisons (the "Concentration." paragraph) | `rebuttal/r1b_within_cell_ci.py` | `rebuttal/r1b_within_cell_ci.log` |
| concentration-stratified rows | `rebuttal/r11_conc_stratified.py` | `rebuttal/r11_conc_stratified.json`, `.log` |
| sniff covariates; the sniff area is zero on 85% of trials | `rebuttal/r5_sniff.py` | `rebuttal/r5_sniff.json`, `.log` |
| every covariate of the source study plus the pleasantness rating (the abstract's ρ = 0.046) | `rebuttal/r5b_valence.py` | `rebuttal/r5b_valence.json`, `.log` |
| rating-prompt timing: features restricted to the odor-on window | `rebuttal/r6_window.py` | `rebuttal/r6_window.json`, `.log` |
| the same control in `Int-B`: post-stimulus samples only (Limitations) | `rebuttal/r21_intb_epochs.py` | `rebuttal/r21_intb_epochs.json`, `.log` |

### Where the effect lives ("Gamma Carries the Effect, with a Personal Sign")

| Claim | Script | Reference output |
|---|---|---|
| band and ROI subsets; weight consistency within and between participants | `rebuttal/r9_roi_band.py` | `rebuttal/r9_roi_band.json`, `.log` |
| shared versus person-specific sign | `rebuttal/r9b_sign.py` | `rebuttal/r9b_sign.json`, `.log` |

The "full band-by-ROI table" that this section of the paper refers to is `rebuttal/r9_roi_band.log`:
each band and each ROI alone, each ROI pair, and the full model with each band or ROI left out.

### The language question ("No Detectable Benefit from the Language Embedding", Table 5)

| Claim | Script | Reference output |
|---|---|---|
| text ladder vs 20 random codes vs integer scale, in-fold; CIs of the text-minus-random gap | `rebuttal/r2_random_axis_infold.py` | `rebuttal/r2_random_axis_infold.json`, `.log` |
| the geometry in the Table 5 caption: adjacent cosine 0.789 for the phrase ladder and 0.006 for the random codes (the mean over the 20 codes); on its own end-to-end axis, a random code's ends sit at ±0.71 (mean 0.709) and every middle rung within ±0.15 (at most 0.144). No EEG is used | `rebuttal/r22_code_geometry.py` | `rebuttal/r22_code_geometry.json`, `.log`. `run_logs/randaxis_persub.log` prints a random adjacent cosine of `+0.035`: that is the first random code alone (`rand00`, seed 1000), not the mean over the 20 codes |
| the same verdict at every α from 10 to 10⁴ (Method, Implementation) | `rebuttal/r2_random_axis_infold.py` with `ALPHA` set | `rebuttal/r2_random_axis_infold_alpha{10,1000,10000}.json`, `rebuttal/r2_alpha_sweep.log` |
| the middle five rungs, with both endpoint rungs removed | `rebuttal/r7_rungs.py` | `rebuttal/r7_rungs.json`, `.log` |
| about 155 participants to detect a benefit of 0.012 (also Limitations) | `rebuttal/r13_power.py` | `rebuttal/r13_power.json`, `.log` |

The six variants in this section (semantic respacing, unseen paraphrases, hubness correction,
Sinkhorn retrieval, a contrastive head, ladder size), trial averaging and the scrambled ladder use
the earlier detrending convention, as the paper states; their scripts are listed under
"Analyses carried over from the submitted version" below.

### Negative controls ("Negative Controls Behave")

| Claim | Script | Reference output |
|---|---|---|
| the noise-input battery, in-fold: all 640 seed-by-cell values bounded by \|ρ\| ≤ 0.011 | `rebuttal/r4_noise_infold.py` | `rebuttal/r4_noise_infold.json`, `.log` |

### Time resolution (paragraph "Time resolution does not help.")

| Claim | Script | Reference output |
|---|---|---|
| post-stimulus, binned, ERP and pre-stimulus features, in-fold; each at its own best α from 1 to 10⁶ (Method, Implementation) | `rebuttal/r3_timefreq_infold.py` | `rebuttal/r3_timefreq_infold.json`, `.log` |
| EEGNet and ShallowConvNet; the positive control (ρ = 0.64 and 0.73) | `rebuttal/r10_time_resolved.py` | `rebuttal/r10_time_resolved.json`, `.log` |
| their small training grid | `rebuttal/r10b_grid.py` | `rebuttal/r10b_grid.json`, `rebuttal/r10b_parts.json`, `rebuttal/r10b_grid.log`, `rebuttal/r10b_grid_report.log` |

`r10b_grid.log` ends in a traceback: the first run crashed while saving its results. The bug was
fixed, and the results were written by rerunning the script with `--report`; that run's output is
`r10b_grid_report.log`.

### The Wilcoxon check (Method, Implementation)

The paper's significance test across participants is a paired *t*-test of each participant's ρ
against their own null mean, and it states that the Wilcoxon signed-rank test agrees at the .05
level except where both are reported. These scripts add the Wilcoxon test wherever a reported *p*
lacked one. Each recomputes the *t*-test and checks that it reproduces the stored value exactly;
all do.

| Claim | Script | Reference output |
|---|---|---|
| Table 3, `Int-A` rows (rerun with 200 matched nulls) | `rebuttal/r17_inta_wilcoxon.py` | `rebuttal/r17_inta_wilcoxon.json`, `.log` |
| Table 3, `Int-B1` and `Int-B2` rows (rerun with 200 matched nulls) | `rebuttal/r18_intb_wilcoxon.py` | `rebuttal/r18_intb_wilcoxon.json`, `.log` |
| trial averaging: text beats random codes in 2 of 18 cells under either test | `rebuttal/r19_averaging_wilcoxon.py` | `rebuttal/r19_averaging_wilcoxon.json`, `.log` |
| Table 5; the band, ROI and sign analyses; the time-resolution features; the middle rungs; the timing windows against the ordinary matched null; the high-versus-low concentration difference. All from the shipped per-participant values (no refitting) | `rebuttal/r20_wilcoxon_from_saved.py` | `rebuttal/r20_wilcoxon_from_saved.json`, `.log` |
| the `Int-B` replication on post-stimulus samples only, and its paired comparison with the whole epoch (Results). These values are new, so there is no stored value to reproduce; the script's whole-epoch reruns reproduce `fqw2m_multitarget_exp{1,2}.json` exactly | `rebuttal/r21_intb_epochs.py` | `rebuttal/r21_intb_epochs.json`, `.log` |

Among the reported results, the two tests fall on opposite sides of .05 in two places, and the
paper prints both values there: the odor-on window, with and without concentration partialled
(Table 4), and a new participant in the cross-participant test (Limitations); see
`rebuttal/r6_window.py` and `rebuttal/r14_cross_participant.py`. They also differ in eleven
comparisons that the paper does not report:

* three `Int-B` cells whose *p* the paper does not give (r18): one raw-column value of Table 3,
  which carries no significance mark, and two cells that Table 3 does not print;
* one unseen-paraphrase cell of the averaging analysis (r19);
* the two bulb-ROI-versus-full-model contrasts (r20);
* five cells of the windowed `Int-B` reruns (r21), none of which the paper prints: `Int-B1`
  post-stimulus raw ρ in `zs-detrend` (*t* .066, Wilcoxon .040), `Int-B2` post-stimulus
  familiarity raw ρ in `zs`, and three `Int-B2` pre-stimulus cells.

At the stricter star levels the two tests differ more often, which is why the paper's statement is
about .05. Among the reported results, the Wilcoxon *p* would take one star off two Table 3
composites (`Int-A` intensity `zs-det`: .0011 against the *t*-test's .0006; pleasantness `zs`: .013
against .007; both in r17). It is also above .01 in two of the three regimes where the Table 5
caption says the integer code beats the text ladder at *p* < .01 (`cv`: .011 against .008;
`detrend`: .026 against .009; both in r20), though still below .05. Unless a Wilcoxon value is
printed beside it, every star and *p* that the paper gives for these paired comparisons comes from
the *t*-test.

Two kinds of test were not rerun:

* The noise battery's tally of significant cells uses a one-sample *t*-test against zero, and the
  paper reports it only as an unstable count.
* The MAE and scrambled-ladder comparisons have *p* < 10⁻⁴, .51, .64 and .92, far from the
  threshold.

### Analyses carried over from the submitted version

**Detrending conventions.** In the submitted version, the text-vs-random and time-resolution tables
detrended before the train/test split and read `+0.084` where the headline table read `+0.079`. In
the published version both analyses (now Table 5 and the time-resolution paragraph) are rerun
in-fold by `rebuttal/r2_random_axis_infold.py` and `rebuttal/r3_timefreq_infold.py`, so every table
detrends in-fold. A few ancillary comparisons still use the earlier convention, and the paper labels
each one.
`t7hj2_infold_detrend_check.py` and `fqw2m_infold_detrend_check.py` isolate the difference.

| Claim | Script | Reference output |
|---|---|---|
| the submitted version's 48-cell sweep over α, detrend order and segmentation, which showed the two-bin variant to be an unstable improvement (not in the published version) | `t7hj2_T2_robustness.py`: 3 α × 2 detrend orders × 4 segmentations × 2 ladders | `t7hj2_T2_robustness.json`, `verdict = FRAGILE` |
| in-fold vs pre-split detrending | `t7hj2_infold_detrend_check.py`, `fqw2m_infold_detrend_check.py` | matching `.json`; `run_logs/infold.log`, `run_logs/fqw2m_infold.log` |
| ridge α = 100 is fixed in advance, not tuned (Method, Implementation). Supporting check, not reported in the paper: choosing α by nested cross-validation inside each training fold does no better (within-participant ρ +0.026 against +0.080 at α = 100; zero-shot +0.121 against +0.126, and +0.079 against +0.084 with drift removed before the split) | `t7hj2_tuned_rerun.py` | `t7hj2_tuned_rerun.log` |
| alternative estimators and losses (supporting check, not reported in the paper) | `t7hj2_model_loss_test.py` | `t7hj2_model_loss_test.log` |
| within-participant alignment and the phrase ladder | `t7hj2_intensity_text.py` | `t7hj2_intensity_text_{cv,timeblock,detrend}.json` |
| zero-shot to an unseen odorant | `t7hj2_plan2_loodor.py` | `t7hj2_plan2_loodor.json` |
| sensor-space check on raw scalp EEG, *n* = 16 (Datasets): ρ = +0.108, *p* = .006 against a 200-draw matched null | `t7hj2_sensor_plan23.py` (loader and estimator); `rebuttal/r15_sensor_null.py` (matched null) | `rebuttal/r15_sensor_null.json`, `.log`. The submitted version's *p* = .019 was computed against one null draw of a different read-out and is superseded |
| cross-participant transfer (Limitations): new participant ρ = −0.029, *p* = .067 (Wilcoxon *p* = .034); new participant and new odorant ρ = −0.052, *p* = 3 × 10⁻⁴, below its null | `t7hj2_cross_subject.py` (estimator); `rebuttal/r14_cross_participant.py` (200 matched nulls) | `rebuttal/r14_cross_participant.json`, `.log`. The submitted version's run with 20 nulls (`run_logs/cross_subject.log`, `t7hj2_cross_subject.json`, *p* = .047) is superseded |
| the submitted version's variance decomposition ("Only Intensity Survives on Both Datasets"): a dimension is recoverable only if its variance is within-odorant (η²). The published version drops it; its paragraph "Only intensity replicates." reports the specificity rows of Table 3 instead | `rating_variance_decomposition.py`, `fqw2m_between_odorant.py` | matching `.json` |
| power for the text-vs-random gap in the **submitted** version ("about 115 participants"): superseded, because this script does not print that figure; the published figure, about 155, comes from `rebuttal/r13_power.py` | `t7hj2_close_two_gaps.py` | `t7hj2_close_two_gaps.json`, `run_logs/close_two_gaps.log` |

**Five Evaluation Pitfalls**

| Pitfall | Script | Reference output |
|---|---|---|
| top-1 accuracy is calibration, not information | `t7hj2_top1_sig.py`, `t7hj2_ladder_size.py` | matching `.json`; `run_logs/top1_sig.log` |
| mean absolute error rewards timidity (constant-predictor and rank-calibrated baselines) | `t7hj2_metric_and_spacing.py` | `t7hj2_metric_and_spacing.json`; `run_logs/mae_rerun.log` |
| partialling out a model is not a separability test | `t7hj2_pleasantness_specificity.py`, `t7hj2_is_it_just_total_power.py` | matching `.json`; `run_logs/spec_withnull.log` |
| pseudo-trial averaging cannot be attributed | `t7hj2_averaging_curve.py`, `t7hj2_averaging_is_it_real.py`, `t7hj2_multitarget_averaging.py` | matching `.json` |
| permutation floors and correlated families: a *k*-rung permutation null floors *p* at 1/*k*!; the eight panel scales have a mean absolute correlation of 0.495 (0.50 in the paper) and an effective test count of 5.0 (Li and Ji 2005), so a max-statistic test replaces Bonferroni | `t7hj2_scrambled_order_dose.py`; `perfume_arousal_adjudicate.py` | `t7hj2_scrambled_order_dose.json`, `run_logs/scrambled_fixed.log`; `perfume_arousal_adjudicate.json`, `perfume_arousal_adjudicate.log` |

The submitted version's noise-input battery, which detrended before the split, is
`t7hj2_noise_input_control.py` and `t7hj2_noise_multiseed.py` (`run_logs/noise_multiseed.log`);
the published numbers come from its in-fold rerun, `rebuttal/r4_noise_infold.py`.

**What Does Not Align**

| Claim | Script | Reference output |
|---|---|---|
| odor identity: within-participant decoding of the delivered odorant. No dataset is above its matched null at *p* < .05; `Kato` is borderline (see **Odor identity** below this table) | `rebuttal/r23_identity.py` | `rebuttal/r23_identity.json`, `.log` |
| `Perf` EEG predicts acquisition position at ρ = `+0.773` | `perfume_confound_check.py` | `perfume_confound_check.log` |
| the 733 genuine human free-text descriptions: Hit@1 `0.160` against an **exact** shuffled-pairing floor of `0.164` (all 5! = 120 pairings per run; exact *p* = .32 and .68) and a random-embedding gallery at `0.157` | `perfume_real_text_retrieval.py` (estimator, random gallery); `rebuttal/r16_realtext_exact.py` (exact floor) | `perfume_real_text_retrieval.json`; `rebuttal/r16_realtext_exact.json`, `.log`. The floor of `0.177` in `perfume_real_text_retrieval.json`, estimated from 20 random pairings, is superseded |
| physicochemical (RDKit) descriptor targets, and which of them are position-confounded | `perfume_molecular_targets.py` | `perfume_molecular_targets.json`, `perfume_molecular_desc.json` |
| the eight panel scales, and the max-statistic family-wise test over correlated scales (arousal ρ = +0.235, uncorrected *p* = .041, family-wise *p* = .17) | `perfume_all_text_targets.py`, `perfume_arousal_adjudicate.py` | matching `.json`; `perfume_arousal_adjudicate.log` (added 2026-12-15; the rerun reproduces the shipped `.json` byte for byte) |
| `Kato`: the 44 odor-quality descriptors (see the note below this table) | `kato_multitarget_averaging.py` | `kato_multitarget_averaging.json`, key `QUALITY` |
| `Kato`: the valence-text alignment is an intensity / single-outlier artifact, and no per-odorant rating clears Bonferroni correction once the outlier odorant, Cyc, is dropped (supporting analyses, not reported in the paper) | `kato_plan1_valence.py`, `kato_plan1_diag.py`, `kato_detrend_intensity.py`, `kato_intensity_window_profile.py`, `kato_multitarget_averaging.py` | `kato_plan1_valence.json`, `kato_multitarget_averaging.json` |
| unseen paraphrases, hubness/Sinkhorn correction, contrastive objective | `t7hj2_unseen_paraphrase.py`, `t7hj2_hubness_and_contrastive.py`, `t7hj2_sinkhorn_verify.py`, `t7hj2_sinkhorn_verify2.py` | matching `.json` |

**Reading `kato_multitarget_averaging.json`.** The script fixes its criterion in advance: a target
counts as aligned only if it clears Bonferroni correction, survives dropping Cyc (the intense,
unpleasant outlier odorant) and holds at more than one averaging level. For odor quality, no single
descriptor survives BH-FDR correction at any of the averaging levels 1, 2, 4 and 8. The multivariate
profile test is significant with all ten odorants (0.208, *p* = .005, in the pre-declared window)
but rests largely on Cyc: without it, it falls to 0.060 (*p* = .025 for single trials, .08–.15 with
averaging), which fails the criterion. Two parts of the file are not evidence either way. The `k0`
entries (one averaged prototype per odorant) come from a run that started before `k = 0` was removed
from the script, as the note at its top explains: every fold is skipped, so ρ is NaN and the printed
*p* is the permutation floor. Because that run drew extra permutations for them, a rerun of the
shipped script will not match this file bit for bit. The `RETRIEVAL` entries use a
leave-one-odorant-out response matrix with a zero diagonal, so the held-out odorant's own
description gets no weight in its prediction and Hit@1 sits below chance (0.000–0.010 against about
0.1); this is the defect for which the paper withdraws its `Perf` lexicon null.

**Odor identity (`rebuttal/r23_identity.py`).** The paper's statement that odor identity does not
align rests on exploratory runs from July 2026 (`Int-B2` six-way 0.165 against chance 0.167;
`Kato` ten-way 0.10) whose scripts were not kept. `r23`, written after publication, re-implements
the test with the paper's features and controls: within each participant, the delivered odorant is
decoded by ridge (α = 100) with 5-fold stratified cross-validation, standardization and in-fold
detrending, against 200 matched nulls that permute the labels and refit. Every odorant is seen in
training, so this is more lenient than alignment to unseen odorants. Balanced accuracy minus the
participant's own null mean, detrended in-fold: `Int-A` (3 odorants) +0.011 (*p* = .21), `Int-B2`
(6) −0.014 (*p* = .13), `Int-B1` (4) +0.018 (*p* = .16), and `Kato` (10, on the ERP-amplitude
features of the `Kato` analyses) +0.015, a balanced accuracy of 0.114 against a null of 0.100
(bootstrap 95% CI [+0.002, +0.029]; paired *t* *p* = .050, Wilcoxon *p* = .079). `Kato` is
therefore borderline, in the direction of the above-chance scalp decoding that Kato et al. (2022)
report with time-resolved ERPs, and no dataset survives correction for the four tested. Without
detrending, `Int-B2` falls *below* its null (−0.023, *p* = .003). Its sequences almost never
repeat an odorant on adjacent trials (0.018 against 0.168 under random order), which is consistent
with slow drift making a trial's temporal neighbours in the training folds mostly other odorants;
in-fold detrending removes most of the deficit. Because `r23` is a re-implementation, its numbers
differ from the July runs.

### Figures

| Figure | Script | Shipped rendering in `paper_figures/published/` |
|---|---|---|
| 1, the system | `make_figures_7pp.py` | `fig_concept_col.png` |
| 2, every participant | `make_figures_7pp.py` | `fig_forest_col.png` |

```bash
cd paper_figures && python make_figures_7pp.py   # rewrites published/fig_concept_col.png and published/fig_forest_col.png
```

`make_figures_7pp.py` reads the three `rebuttal/` JSONs listed for Figure 2 above and takes its
colours and style from `make_figures.py`. On the reference platform the two PNGs it writes are
byte-identical to the shipped ones.

Two older programs draw the figures of earlier versions and are kept for provenance:

```bash
cd paper_figures && python make_figures.py               # submitted version: rewrites fig0_concept.png, fig1_main.png, fig2_random_axis.png
cd paper_figures && python make_figures_camera_ready.py  # longer draft: rewrites camera_ready/fig2_random_axis.png, camera_ready/fig3_forest.png
```

`make_figures.py` reads no data file: every value it plots is a literal in its source, copied from
the JSONs shipped here (`fig1_main` from `t7hj2_averaging_is_it_real.json`). Its
`fig2_random_axis.png` is drawn from the earlier detrending convention; the longer draft redrew it
from the in-fold rerun (`camera_ready/fig2_random_axis.png`), and the published version drops the
figure because Table 5 gives the same comparison. `make_figures_camera_ready.py` reads the
`rebuttal/` JSONs directly.

## 6. Determinism

Every permutation, split and random code is drawn from an explicitly seeded
`numpy.random.default_rng(...)` or a `random_state=` argument. The seeds are literals in the
scripts, so a rerun of the CPU analyses reproduces the shipped JSON bit for bit on the reference
platform. The one exception we know of is `kato_multitarget_averaging.json` (see §5, "What Does
Not Align"). Matched nulls use 200 draws per cell in the main tables. At the 20 draws used in earlier
revisions, the null mean was itself noisy enough to move a borderline cell across *p* = .05 between
identical reruns, which is one of the pitfalls the paper reports. `t7hj2_noise_multiseed.py` and
`rebuttal/r4_noise_infold.py` rerun the noise battery across seeds for exactly this reason.

Three analyses carried over from the submitted version had used fewer draws: the cross-participant
test 20, the sensor-space check a single draw (of a different read-out), and the floor of the
733-phrase test 20 random pairings. `rebuttal/r14_cross_participant.py`,
`rebuttal/r15_sensor_null.py` and `rebuttal/r16_realtext_exact.py` rerun them with 200 draws or, for
the 733-phrase floor, with all 120 possible pairings. The cross-participant *p* (paired *t*-test)
moved from .047 to .067, across .05: the same pitfall, in the submitted version's own numbers.

The two deep baselines seed PyTorch but do not force deterministic GPU kernels, so a rerun can
differ from the shipped values in the last digits. `sentence_transformers` is used only for
inference with a frozen checkpoint, so its output is deterministic given the version pinned in
`requirements.txt`.

## 7. Not included, and why

* **Raw EEG**: see §4.
* **Derived feature caches**: the scripts regenerate them. A cached `.npz` for the side dataset was
  omitted because it is derived from a third-party release whose redistribution terms we did not
  verify.
* **Earlier internal figures**: the project's working figures are not shipped. They plot the same
  JSONs that are shipped here, so they add nothing a reader cannot regenerate, and their titles
  state the project's earlier framing rather than the paper's conclusions. One of them headlines the
  raw mean-absolute-error advantage of the phrase ladder over a random code, which is precisely the
  artifact the paper's second pitfall identifies and refutes once the predictors are rank-calibrated.
  All the scripts that computed those numbers are included; only the stale renderings are left out.
* **Internal progress notes**: working documents superseded by the paper. The per-experiment
  `README.md` inside `plan123_intensity_text/` is included, with a banner, because it records the
  design decisions behind individual scripts.

## License

The code is released under the MIT License (see `LICENSE`). The datasets are not part of this
repository and remain under the terms of their own releases.
