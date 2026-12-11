# Confound-Controlled Audit of Brain-to-Text Alignment for Perceived Odor Intensity from Single-Trial Olfactory EEG

Code and reference outputs for the AAAI-27 paper by **Chia-Chin Hsieh**\*, **Yen-Ting Chen**\*
and **Po-Chih Kuo**, National Tsing Hua University (\*equal contribution).

**What the paper finds.** Across four olfactory EEG datasets (five experiments, 122 participants),
single-trial EEG band power is mapped into a frozen sentence-embedding space and read out against a
seven-phrase intensity ladder. On the largest interleaved dataset, the read-out predicts each
participant's own intensity rating for odorants never seen in training (Spearman ρ = 0.064 under
magnitude and cross-model controls), and the result replicates on a second dataset with different
participants and odorants (ρ = 0.060). What survives the audit is an ordinal intensity scale, not
language: random seven-point codes and a plain integer scale do as well as the sentence embedding,
and the 95% CI of the text-minus-random gap excludes a language benefit above 0.012.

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
    make_figures.py                        draws Figures 1 and 2 (and the submitted version's Figure 3)
    make_figures_camera_ready.py           draws Figures 3 and 4 of the published version
    fig0_concept.png  fig1_main.png        renderings from the submitted version
    fig2_random_axis.png
    camera_ready/                          the four figures exactly as they appear in the published paper
run_logs/                                  console transcripts of the runs that wrote the JSONs
olfactory_e2t_pretrain/
    eegdot_retrieval_gate.py               band-power extraction shared with the side dataset
    plan123_intensity_text/
        *.py                               analysis scripts of the submitted version
        *.json  *.log                      their reference outputs
        README.md                          per-experiment notes written while the work was done
        rebuttal/                          analyses added after peer review, for the published version
            r1_*.py ... r20_*.py           one script per analysis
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

The published version added three tables and one figure, so some numbers moved. Scripts written
before then, and their console output, use the submitted version's numbers (for example "the
Table-2 estimator" or "must equal Table 2").

| Submitted version | Published version |
|---|---|
| Table 1, datasets | Table 1 |
| — | Table 2, analysis map (new) |
| Table 2, headline results | **Table 3** |
| — | Table 4, confound controls (new) |
| — | Table 5, where the effect lives (new) |
| Table 3, text vs random codes vs integer | **Table 6** |
| Table 4, temporal-resolution variants | **Table 7** |
| Figures 1 and 2 | Figures 1 and 2 (unchanged) |
| — | Figure 3, every participant (new) |
| Figure 3, random axis | **Figure 4** (redrawn from the in-fold rerun) |

## 3. Environment

```bash
conda env create -f environment.yml && conda activate olfactory-e2t   # or: pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

Everything runs on the CPU except the two deep baselines. Single-threaded BLAS with `joblib`
parallelism across participants is why the environment variables above matter for both speed and
determinism. Reference platform: Ubuntu 24.04.3 LTS, Python 3.10.19, 20 cores. The complete set of
CPU experiments takes about four hours on a 16-core desktop; a single table takes minutes.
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
| `Kato` (11) | public release accompanying Kato et al. (2022), *PNAS*; Zenodo record `6387085` | `raw_data/external_olfactory/kato/` |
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
| **Figure 2**, trial averaging | `paper_figures/make_figures.py` | values from `t7hj2_averaging_is_it_real.json` |
| `Int-B1` vs `Int-B2` spread and tests, pooled `Int-B`, null-corrected bootstrap CIs (the abstract's [0.030, 0.096]) | `rebuttal/r8_participants.py` | `rebuttal/r8_participants.json`, `.log` |
| **Figure 3**, every participant | `paper_figures/make_figures_camera_ready.py` | reads `rebuttal/r8_participants.json`, plus the per-participant null spreads in `rebuttal/r11_conc_stratified.json` (`Int-A`) and `rebuttal/r12_intb_null_spread.json` (`Int-B`) |

### Confound controls ("Concentration, Sniffing, and Timing", Table 4)

| Claim | Script | Reference output |
|---|---|---|
| concentration partialled out; scoring inside odorant × concentration cells (ρ = 0.023); the within-cell null; a model trained with cell means removed | `rebuttal/r1_concentration.py` | `rebuttal/r1_concentration.json`, `.log` |
| the within-cell CI and its paired comparisons ("The strictest test, and its power limitation") | `rebuttal/r1b_within_cell_ci.py` | `rebuttal/r1b_within_cell_ci.log` |
| concentration-stratified rows | `rebuttal/r11_conc_stratified.py` | `rebuttal/r11_conc_stratified.json`, `.log` |
| sniff covariates; the sniff area is zero on 85% of trials | `rebuttal/r5_sniff.py` | `rebuttal/r5_sniff.json`, `.log` |
| every covariate of the source study plus the pleasantness rating (the abstract's ρ = 0.046) | `rebuttal/r5b_valence.py` | `rebuttal/r5b_valence.json`, `.log` |
| rating-prompt timing: features restricted to the odor-on window | `rebuttal/r6_window.py` | `rebuttal/r6_window.json`, `.log` |

### Where the effect lives ("Gamma Carries the Effect, with a Personal Sign", Table 5)

| Claim | Script | Reference output |
|---|---|---|
| band and ROI subsets; weight consistency within and between participants | `rebuttal/r9_roi_band.py` | `rebuttal/r9_roi_band.json`, `.log` |
| shared versus person-specific sign | `rebuttal/r9b_sign.py` | `rebuttal/r9b_sign.json`, `.log` |

### The language question ("No Detectable Benefit from the Language Embedding", Table 6, Figure 4)

| Claim | Script | Reference output |
|---|---|---|
| text ladder vs 20 random codes vs integer scale, in-fold; CIs of the text-minus-random gap | `rebuttal/r2_random_axis_infold.py` | `rebuttal/r2_random_axis_infold.json`, `.log` |
| the same verdict at every α from 10 to 10⁴ (Method, Implementation) | `rebuttal/r2_random_axis_infold.py` with `ALPHA` set | `rebuttal/r2_random_axis_infold_alpha{10,1000,10000}.json`, `rebuttal/r2_alpha_sweep.log` |
| the middle five rungs, with both endpoint rungs removed | `rebuttal/r7_rungs.py` | `rebuttal/r7_rungs.json`, `.log` |
| about 155 participants to detect a benefit of 0.012 (also Limitations) | `rebuttal/r13_power.py` | `rebuttal/r13_power.json`, `.log` |
| **Figure 4** | `paper_figures/make_figures_camera_ready.py` | reads `rebuttal/r2_random_axis_infold.json` |

The six variants in this section (semantic respacing, unseen paraphrases, hubness correction,
Sinkhorn retrieval, a contrastive head, ladder size), trial averaging and the scrambled ladder use
the earlier detrending convention, as the paper states; their scripts are listed under
"Analyses carried over from the submitted version" below.

### Negative controls ("Negative Controls Behave")

| Claim | Script | Reference output |
|---|---|---|
| the noise-input battery, in-fold: all 640 seed-by-cell values bounded by \|ρ\| ≤ 0.011 | `rebuttal/r4_noise_infold.py` | `rebuttal/r4_noise_infold.json`, `.log` |

### Time resolution ("Time Resolution Does Not Help", Table 7)

| Claim | Script | Reference output |
|---|---|---|
| binned, post-stimulus, ERP and pre-stimulus rows, in-fold; each row at its own best α from 1 to 10⁶ (Method, Implementation) | `rebuttal/r3_timefreq_infold.py` | `rebuttal/r3_timefreq_infold.json`, `.log` |
| EEGNet and ShallowConvNet rows; the positive control (ρ = 0.64 and 0.73) | `rebuttal/r10_time_resolved.py` | `rebuttal/r10_time_resolved.json`, `.log` |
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
| Tables 4–7, the middle rungs, the personal sign, the timing windows and the concentration strata, from the shipped per-participant values (no refitting) | `rebuttal/r20_wilcoxon_from_saved.py` | `rebuttal/r20_wilcoxon_from_saved.json`, `.log` |

The two tests fall on opposite sides of .05 in the two places the paper reports both: the odor-on
window and a new participant in the cross-participant test (`rebuttal/r6_window.py`,
`rebuttal/r14_cross_participant.py`). They also differ in six comparisons that the paper does not
report:

* three `Int-B` cells whose *p* the paper does not give (r18): one raw-column value of Table 3,
  which carries no significance mark, and two cells from regimes that Table 3 does not print;
* one unseen-paraphrase cell of the averaging analysis (r19);
* the two bulb-ROI-versus-full-model contrasts (r20).

At the stricter star levels the two tests differ more often, which is why the paper's statement is
about .05. Among the reported results, the Wilcoxon *p* would take one star off two Table 3
composites (`Int-A` intensity `zs-det`: .0011 against the *t*-test's .0006; pleasantness `zs`: .013
against .007; both in r17). It is also above .01 in two of the three regimes where the Table 6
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
the published version those tables (now Tables 6 and 7) are rerun in-fold by
`rebuttal/r2_random_axis_infold.py` and `rebuttal/r3_timefreq_infold.py`, so every table detrends
in-fold. A few ancillary comparisons still use the earlier convention, and the paper labels each one.
`t7hj2_infold_detrend_check.py` and `fqw2m_infold_detrend_check.py` isolate the difference.

| Claim | Script | Reference output |
|---|---|---|
| the 48-cell sweep over α, detrend order and segmentation that showed the two-bin variant to be an unstable improvement | `t7hj2_T2_robustness.py`: 3 α × 2 detrend orders × 4 segmentations × 2 ladders | `t7hj2_T2_robustness.json`, `verdict = FRAGILE` |
| in-fold vs pre-split detrending | `t7hj2_infold_detrend_check.py`, `fqw2m_infold_detrend_check.py` | matching `.json`; `run_logs/infold.log`, `run_logs/fqw2m_infold.log` |
| ridge α selected once on `Int-A`/`cv`; nested-CV alternative | `t7hj2_tuned_rerun.py` | `t7hj2_tuned_rerun.log` |
| alternative estimators and losses | `t7hj2_model_loss_test.py` | `t7hj2_model_loss_test.log` |
| within-participant alignment and the phrase ladder | `t7hj2_intensity_text.py` | `t7hj2_intensity_text_{cv,timeblock,detrend}.json` |
| zero-shot to an unseen odorant | `t7hj2_plan2_loodor.py` | `t7hj2_plan2_loodor.json` |
| sensor-space check on raw scalp EEG, *n* = 16 (Datasets): ρ = +0.108, *p* = .006 against a 200-draw matched null | `t7hj2_sensor_plan23.py` (loader and estimator); `rebuttal/r15_sensor_null.py` (matched null) | `rebuttal/r15_sensor_null.json`, `.log`. The submitted version's *p* = .019 was computed against one null draw of a different read-out and is superseded |
| cross-participant transfer (Limitations): new participant ρ = −0.029, *p* = .067 (Wilcoxon *p* = .034); new participant and new odorant ρ = −0.053, *p* = 3 × 10⁻⁴, below its null | `t7hj2_cross_subject.py` (estimator); `rebuttal/r14_cross_participant.py` (200 matched nulls) | `rebuttal/r14_cross_participant.json`, `.log`. The submitted version's run with 20 nulls (`run_logs/cross_subject.log`, `t7hj2_cross_subject.json`, *p* = .047) is superseded |
| a dimension is recoverable only if its variance is within-odorant (η²), "Only Intensity Survives on Both Datasets" | `rating_variance_decomposition.py`, `fqw2m_between_odorant.py` | matching `.json` |
| power for the text-vs-random gap in the **submitted** version ("about 115 participants"): superseded, because this script does not print that figure; the published figure, about 155, comes from `rebuttal/r13_power.py` | `t7hj2_close_two_gaps.py` | `t7hj2_close_two_gaps.json`, `run_logs/close_two_gaps.log` |

**Five Evaluation Pitfalls**

| Pitfall | Script | Reference output |
|---|---|---|
| top-1 accuracy is calibration, not information | `t7hj2_top1_sig.py`, `t7hj2_ladder_size.py` | matching `.json`; `run_logs/top1_sig.log` |
| mean absolute error rewards timidity (constant-predictor and rank-calibrated baselines) | `t7hj2_metric_and_spacing.py` | `t7hj2_metric_and_spacing.json`; `run_logs/mae_rerun.log` |
| partialling out a model is not a separability test | `t7hj2_pleasantness_specificity.py`, `t7hj2_is_it_just_total_power.py` | matching `.json`; `run_logs/spec_withnull.log` |
| pseudo-trial averaging cannot be attributed | `t7hj2_averaging_curve.py`, `t7hj2_averaging_is_it_real.py`, `t7hj2_multitarget_averaging.py` | matching `.json` |
| permutation floors and correlated families: a *k*-rung permutation null floors *p* at 1/*k*!; a max-statistic test over correlated scales | `t7hj2_scrambled_order_dose.py`; `perfume_arousal_adjudicate.py` | `t7hj2_scrambled_order_dose.json`, `run_logs/scrambled_fixed.log`; matching `.json` |

The submitted version's noise-input battery, which detrended before the split, is
`t7hj2_noise_input_control.py` and `t7hj2_noise_multiseed.py` (`run_logs/noise_multiseed.log`);
the published numbers come from its in-fold rerun, `rebuttal/r4_noise_infold.py`.

**What Does Not Align**

| Claim | Script | Reference output |
|---|---|---|
| `Perf` EEG predicts acquisition position at ρ = `+0.773` | `perfume_confound_check.py` | `perfume_confound_check.log` |
| the 733 genuine human free-text descriptions: Hit@1 `0.160` against an **exact** shuffled-pairing floor of `0.164` (all 5! = 120 pairings per run; exact *p* = .32 and .68) and a random-embedding gallery at `0.157` | `perfume_real_text_retrieval.py` (estimator, random gallery); `rebuttal/r16_realtext_exact.py` (exact floor) | `perfume_real_text_retrieval.json`; `rebuttal/r16_realtext_exact.json`, `.log`. The floor of `0.177` in `perfume_real_text_retrieval.json`, estimated from 20 random pairings, is superseded |
| physicochemical (RDKit) descriptor targets, and which of them are position-confounded | `perfume_molecular_targets.py` | `perfume_molecular_targets.json`, `perfume_molecular_desc.json` |
| the eight panel scales, and the max-statistic family-wise test over correlated scales | `perfume_all_text_targets.py`, `perfume_arousal_adjudicate.py` | matching `.json` |
| `Kato`: the valence-text alignment is an intensity / single-outlier artifact | `kato_plan1_valence.py`, `kato_plan1_diag.py`, `kato_detrend_intensity.py`, `kato_intensity_window_profile.py` | `kato_plan1_valence.json`, `kato_multitarget_averaging.json` |
| unseen paraphrases, hubness/Sinkhorn correction, contrastive objective | `t7hj2_unseen_paraphrase.py`, `t7hj2_hubness_and_contrastive.py`, `t7hj2_sinkhorn_verify.py`, `t7hj2_sinkhorn_verify2.py` | matching `.json` |

### Figures

| Figure | Script | Shipped rendering in `paper_figures/camera_ready/` |
|---|---|---|
| 1, the system | `make_figures.py` | `fig0_concept.png` (identical to the submitted version) |
| 2, trial averaging | `make_figures.py` | `fig1_main.png` (identical to the submitted version) |
| 3, every participant | `make_figures_camera_ready.py` | `fig3_forest.png` |
| 4, random axis, in-fold | `make_figures_camera_ready.py` | `fig2_random_axis.png` |

```bash
cd paper_figures && python make_figures.py               # rewrites fig0_concept.png, fig1_main.png, fig2_random_axis.png here
cd paper_figures && python make_figures_camera_ready.py  # rewrites camera_ready/fig2_random_axis.png and camera_ready/fig3_forest.png
```

`make_figures.py` reads no data file: every value it plots is a literal in its source, copied from
the JSONs shipped here (`fig1_main` from `t7hj2_averaging_is_it_real.json`). Its
`fig2_random_axis.png` is the submitted version's figure, drawn from the earlier detrending
convention; the published Figure 4 is the one in `camera_ready/`. `make_figures_camera_ready.py`
reads the `rebuttal/` JSONs directly.

## 6. Determinism

Every permutation, split and random code is drawn from an explicitly seeded
`numpy.random.default_rng(...)` or a `random_state=` argument. The seeds are literals in the
scripts, so a rerun of the CPU analyses reproduces the shipped JSON bit for bit on the reference
platform. Matched nulls use 200 draws per cell in the main tables. At the 20 draws used in earlier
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
