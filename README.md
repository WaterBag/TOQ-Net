# TOQ-Net

**TOQ-Net: Trajectory-Aware Organ Query Network for Dynamic Multi-Organ Deterioration Prediction in ICU Patients With Sepsis.** This repository contains the research code for the IEEE JBHI manuscript. Given 38 hourly measurements and their observation masks, TOQ-Net predicts a separate risk for each of six SOFA components. Organ order throughout is respiration, coagulation, liver, cardiovascular, central nervous system and renal.

## Prediction task

Query hour 1 is the end of the first ICU hour. At query hour `t`, model input ends at that hour. The binary event for organ `o` is `SOFA[o,t+h] > SOFA[o,t]`. Each eligible stay has up to 72 hourly bins. For horizons of 4, 8, 16 and 24 hours, the last query is hour 68, 64, 56 and 48, respectively. A query enters the loss and evaluation only if the target hour is complete by the recorded end of follow-up. The observed-only analysis additionally requires an original organ-related measurement at the target hour.

## Architecture and Supplementary Table S3

A shared MLP maps each value–mask pair to a 64-dimensional token. Time and variable embeddings identify its position. A shared, single-layer unidirectional GRU processes each variable trajectory. At each query time, two four-head Transformer layers (feed-forward dimension 256) contextualize the 38 variable states. Six learned organ queries attend across variables. A shared LayerNorm and linear layer produce six logits. Apply the sigmoid to obtain probabilities.

| CLI model | Configuration | Reported | Registered | Connected |
|---|---|---:|---:|---:|
| `sofa_lr` | Six SOFA-trend logistic regressions with seven predictors and one intercept each | 48 | --- | --- |
| `gru` | Hourly MLP, GRU(64) and six-output head | 34,631 | 34,631 | 34,566 |
| `matched_gru` | Hourly MLP, GRU(187) and six-output head | 262,181 | 262,181 | 261,993 |
| `iocmt` | GRU(64), six organ projections, gated inter-organ attention and shared head | 67,587 | 67,587 | 67,522 |
| `concare` | Variable-specific GRUs, temporal attention, one four-head context layer and pooled readout | 598,189 | 598,189 | 598,124 |
| `no_feature_transformer` | Shared trajectory GRU and six organ queries with feature attention bypassed | 162,437 | 262,405 | 37,057 |
| `no_query` | Shared trajectory GRU, feature Transformer, attention pooling and six-output head | 262,218 | 262,218 | 141,063 |
| `toq` | TOQ-Net with two feature-axis layers, six organ queries and a shared head | 262,405 | 262,405 | 137,025 |

**Reported** follows the manuscript convention. **Registered** counts all trainable parameters created by the neural model, including auxiliary modules. **Connected** counts parameters that receive gradients from the six deterioration logits. The last two columns do not apply to the fitted logistic regressions.

The `no_feature_transformer` encoder instantiates the same two Transformer layers as TOQ-Net in the same order. A forward-pass switch skips them. This preserves seeded initialization and checkpoint structure. The reported count excludes their 99,968 parameters. IOC-MT follows the official gated inter-organ attention architecture. The study uses a shared two-layer MLP to embed each hourly vector of 38 values and 38 observation indicators before the GRU.

## Repository

| Directory | Contents |
|---|---|
| `data_preparation/` | Cohorts, feature and unit mappings, hourly SOFA reconstruction, packet construction and endpoint censoring |
| `data_preparation/sql/` | Twenty prerequisite MIMIC Code concepts, suspected infection and Sepsis-3 |
| `data_preparation/amsterdam_reference/` | Amsterdam Sepsis-3 admission-reason and episode derivation |
| `models/` | TOQ-Net, neural comparisons, ablations and the SOFA-trend regression |
| `training/` | Masked objective, validation selection and fixed-run training |
| `evaluation/` | Prediction, patient resampling, clinical metrics, baseline characteristics and attention |
| `tests/` | Endpoint, censoring, data-cleaning regression tests and a synthetic CPU model test |

## Access to the data

Each researcher must independently obtain authorization under the applicable data-use agreement. Do not redistribute clinical records, identifiers, extracted tables, patient-level tensors, predictions or checkpoints through this repository. Keep all inputs and generated files in a private research workspace. The software license covers code.

- MIMIC-IV is available through the credentialed PhysioNet access process. Use the ICU and hospital tables and the corresponding MIMIC Code derived concepts. [MIMIC-IV](https://physionet.org/content/mimiciv/) · [MIMIC Code](https://github.com/MIT-LCP/mimic-code/tree/main/mimic-iv)
- eICU-CRD uses the credentialed PhysioNet access process. The extractor expects the original compressed CSV layout, including case-sensitive table names. [eICU-CRD](https://physionet.org/content/eicu-crd/2.0/)
- Request AmsterdamUMCdb access through the database custodians. The scripts use the legacy CSV table layout. The Amsterdam Sepsis-3 reference source is adapted from the epidemiology implementation at commit `9005bc96961809ee0c309c244b611139ba81df9d`. The unused dictionary read was removed. [AmsterdamUMCdb](https://github.com/AmsterdamUMC/AmsterdamUMCdb) · [Sepsis-3 reference implementation](https://github.com/tedinburgh/sepsis3-amsterdamumcdb/tree/9005bc96961809ee0c309c244b611139ba81df9d/sepsis3_epidemiology)

## Installation and synthetic checks

The archived fixed evaluation used NumPy 2.0.2, pandas 2.3.3, PyTorch 2.5.1 with CUDA 12.1, Numba 0.60.0 and scikit-learn 1.6.1. Use Python 3.11 or 3.12 in an isolated environment. The extraction tests were checked with DuckDB 1.4.4. Run commands from the repository root. Select a PyTorch build suitable for your hardware. The synthetic CPU test checks Table S3, trains TOQ-Net and SOFA-trend LR, predicts on both splits and runs fixed evaluation. It keeps checkpoints and predictions in memory.

```sh
python -m venv .venv
# Activate .venv in your shell before running the following commands.
python -m pip install -r requirements.txt
python tests/logic_test.py
python tests/smoke_test.py
```

## Reproduction

**1. Prepare private inputs.** The examples use paths relative to the repository root. Create the output directories first.

```sh
python -c "from pathlib import Path; [Path(p).mkdir(parents=True, exist_ok=True) for p in ('private/mimic','private/eicu','private/amsterdam','private/amsterdam/episodes','private/models','private/pred')]"
```

For MIMIC-IV, put the raw ICU and hospital tables under `data/mimic/icu` and `data/mimic/hosp`. The DuckDB entry point builds the required derived concepts and writes `sepsis3.csv`, `ventilation.csv` and `icustay_times.csv` together. The cohort command retains the first eligible Sepsis-3 stay per patient with anchor age 18 through 89 and recorded ICU stay of at least 48 hours. When using existing exports, supply the Sepsis-3 file to the cohort command and place the other two tables in the work directory or under `data/mimic/mimic_derived`.

```sh
python -m data_preparation.mimic_sepsis --db-root data/mimic --output private/mimic/sepsis3.csv
python -m data_preparation.mimic_cohort --base-path data/mimic --sepsis-file private/mimic/sepsis3.csv --output private/mimic/cohort.csv
python -m data_preparation.prepare mimic --db-root data/mimic --cohort private/mimic/cohort.csv --work private/mimic --output private/mimic.npz
```

Supply the original compressed eICU tables directly under `data/eicu`. Select one eligible adult ICU stay of at least 48 hours per patient before screening for infection by diagnosis, treatment keywords or microbiology records. Among those candidates, require a maximum hourly SOFA of at least 2 during follow-up through hour 72. This enrollment step uses the renal grade before persistence and includes a partial last bin. Prediction and scaling require completed hours.

For AmsterdamUMCdb, place the legacy CSV files under `data/amsterdam/data`. The two reference scripts use directory arguments with trailing slashes. The first writes `combined_diagnoses.csv` and the second produces `sepsis3.csv`. Select each adult patient's first eligible ICU stay with recorded integer duration of at least 48 hours and at least one Sepsis-3 episode.

```sh
python -m data_preparation.prepare eicu --db-root data/eicu --work private/eicu --stats private/mimic/mimic_stats.npz --output private/eicu.npz
python data_preparation/amsterdam_reference/reason_for_admission.py --data_file_path data/amsterdam/data/ --output_file_path private/amsterdam/episodes/
python data_preparation/amsterdam_reference/sepsis3_amsterdamumcdb.py --data_file_path data/amsterdam/data/ --additional_file_path private/amsterdam/episodes/ --output_file_path private/amsterdam/episodes/
python -m data_preparation.prepare amsterdam --db-root data/amsterdam --work private/amsterdam --sepsis3 private/amsterdam/episodes/sepsis3.csv --stats private/mimic/mimic_stats.npz --output private/amsterdam.npz
```

The study cohorts comprised 21,414 MIMIC-IV stays, 27,160 eICU stays, and 3,716 AmsterdamUMCdb stays. The fixed MIMIC split (seed 11) has 14,989 training, 2,141 tuning and 4,284 held-out evaluation patients. Each patient contributes one selected stay. The packet keys `val` and `test` designate the tuning and held-out evaluation groups respectively. Check local counts before comparing outcome tables.

### Hourly reconstruction and packet contents

Hourly bins are half-open intervals starting at admission. Array index 0 corresponds to study hour 1. `sofa` contains measurement-time scores for the endpoints. The input stream reflects the hours when results became available, with one retrospective exception for platelets. A platelet measurement can precede result release, so the reported performance is retrospective.

| Source | Ordinary laboratory inputs | Platelet input | Oxygenation and invasive support |
|---|---|---|---|
| MIMIC-IV | Later of `charttime` and `storetime`. An unsigned result stays unavailable. Laboratory PaO2 and PaCO2 also require arterial classification. | `charttime` | Prefer same-specimen FiO2, then chart FiO2 at or before the arterial draw within four hours. Use the derived InvasiveVent interval at sampling for scoring and observed device or mode for inputs. |
| eICU-CRD | Later of `labresultoffset` and `labresultrevisedoffset` when present, otherwise the result offset. | `labresultoffset` | Pair with FiO2 from the preceding four hours. In hours without a paired PaO2, use `(SpO2 / FiO2 - 64) / 0.84` for SpO2 of 50 to 100% and fractional FiO2, clipped to 0 to 500 mmHg. An artificial airway and positive-pressure support must each have evidence less than six hours old. |
| AmsterdamUMCdb | Later of `measuredat` and `registeredat`, substituting `updatedat` for missing registration. | `measuredat` | Use arterial or unlabeled PaO2 of at least 50 mmHg. Use FiO2 at or before sampling within 60 minutes, with records starting 30 minutes before admission. Later settings are ineligible. Process 9328 identifies invasive support at sampling. |

- **Respiration and CNS.** Grade each eligible oxygenation pair with support at sampling. Keep the highest hourly grade and carry it until a new pair arrives. Grades 3 and 4 require invasive ventilation. For intubation, use verbal GCS 5 for scoring when the assessment can be resolved. MIMIC-IV inputs preserve the observed component sum.
- **Cardiovascular.** Reassess active drugs every hour with the latest hourly minimum MAP. MIMIC-IV uses the maximum active weight-based dose per agent at hour end and falls back to `(SBP + 2 * DBP) / 3` or 80 mmHg if MAP has never been recorded. Amsterdam uses binary exposure for valid category 65 infusions above 0.1 mL/h excluding flushes. Both use `start < hour end <= stop`. eICU extends a positive record until the next record for at most six hours, or one hour for an isolated or final record. A zero or conflicting entry ends the interval. Only observed eICU cells enter the model.
- **Coagulation, liver and renal.** Use the latest hourly platelet minimum and bilirubin maximum. Bilirubin thresholds are 1.2, 2, 6 and 12 mg/dL. Creatinine thresholds are 1.2, 2, 3.5 and 5 mg/dL. Equality qualifies for the higher grade in both sets.
- **Urine output.** Starting in hour 24, sum net volumes at collection times in the inclusive window `[t - 23 h, t]`. Coverage starts at the preceding record or the database origin, bounded by the first heart rate in MIMIC-IV. Require 22 to 30 hours and no negative net records. Multiply by `24 / coverage_hours` and take the largest qualifying estimate in each hour. Volumes below 200 and 500 mL give grades 4 and 3, respectively. On a new creatinine or eligible urine estimate take the worse of the latest creatinine grade and current urine grade. Otherwise retain the renal grade, initially zero. The input channel sums newly released net volumes once per release hour.
- **Scaling.** Use only observed values in complete follow-up hours of the split-11 MIMIC training patients to fit means and population standard deviations. Reuse `mimic_stats.npz` for both external cohorts. Clip standardized `value` to [-5, 5] and set missing values to zero with `mask` false.
- **Separate histories.** The MIMIC packet also contains `trend_sofa` for the SOFA-trend LR. It uses available evidence with the platelet exception and rebuilds current-bin urine estimates from rows already released. Each cohort's `first24.csv` contains the first nonmissing hourly aggregate per Table S7 variable in the first 24 hours, in original units by measurement time without carry-forward. It includes the eICU oxygen proxy where applicable.

**2. Fit each model and horizon independently.** The fixed neural run uses seed 101 and AdamW with learning rate 0.001, zero weight decay, a batch size of 32, up to 80 epochs and patience 7. Selection uses tuning macro AUPRC. The regression selects C from 0.01, 0.1, 1 and 10 independently by organ on the same tuning group. The study evaluated SOFA-trend LR only at four hours in MIMIC-IV. Use a `.joblib` extension for its checkpoint.

```sh
python -m training.train --model toq --horizon 4 --packet private/mimic.npz --output private/models/toq4.pt
python -m training.train --model concare --horizon 4 --packet private/mimic.npz --output private/models/concare4.pt
python -m training.train --model sofa_lr --horizon 4 --packet private/mimic.npz --output private/models/sofa4.joblib
```

Use the remaining neural model keys in the S3 table for the other comparisons. For the horizon analysis repeat the neural training command with `--horizon 8`, `16` or `24` and a distinct output filename. Use the matching checkpoint for all subsequent commands.

**3. Export fixed-model probabilities and evaluate.** Create tuning predictions once per checkpoint. Use `test` on MIMIC and `all` for neural models on each external cohort. The evaluation checks the tuning checkpoint digest and alignment of paired predictions.

```sh
python -m evaluation.predict --packet private/mimic.npz --checkpoint private/models/toq4.pt --split val --output private/pred/val-toq.npz
python -m evaluation.predict --packet private/mimic.npz --checkpoint private/models/toq4.pt --split test --output private/pred/mimic-toq.npz
python -m evaluation.predict --packet private/mimic.npz --checkpoint private/models/concare4.pt --split test --output private/pred/mimic-concare.npz
python -m evaluation.fixed --prediction private/pred/mimic-toq.npz --validation private/pred/val-toq.npz --reference private/pred/mimic-concare.npz --hourly --out-dir private/results/mimic/toq-vs-concare
python -m evaluation.predict --packet private/mimic.npz --checkpoint private/models/sofa4.joblib --split val --output private/pred/val-sofa.npz
python -m evaluation.predict --packet private/mimic.npz --checkpoint private/models/sofa4.joblib --split test --output private/pred/mimic-sofa.npz
python -m evaluation.fixed --prediction private/pred/mimic-sofa.npz --validation private/pred/val-sofa.npz --out-dir private/results/mimic/sofa
python -m evaluation.predict --packet private/eicu.npz --checkpoint private/models/toq4.pt --split all --output private/pred/eicu-toq.npz
python -m evaluation.fixed --prediction private/pred/eicu-toq.npz --validation private/pred/val-toq.npz --out-dir private/results/eicu/toq
```

Apply the external example to the Amsterdam packet as well. For a paired external comparison, export the comparator on that same external cohort and supply its file as `--reference`. Repeat with each model as the primary prediction for its individual metrics. Use distinct result directories for each cohort, horizon and comparison.

**4. Generate the supplementary analyses.**

```sh
python -m evaluation.attention --packet private/mimic.npz --checkpoint private/models/toq4.pt --out-dir private/results/attention
python -m evaluation.baseline --mimic private/mimic/first24.csv --eicu private/eicu/first24.csv --amsterdam private/amsterdam/first24.csv --output private/results/baseline.csv
```

| Table | Analysis and output |
|---|---|
| S1a–b | Hourly organ scoring and source-specific reconstruction in the three preparation pipelines |
| S2 | Study feature order, mappings, hourly aggregation and development-only scaling in `data_preparation/` |
| S3 | Model configurations and parameter-count checks |
| S4 | Whole-MIMIC attention contrasts, averaged within patient first. The two CSV files report 2,000 patient-bootstrap percentile intervals and paired Wilcoxon tests. The mean attention map averages valid queries. |
| S5 | `paired_auprc.csv` contains the full-cohort difference and a paired percentile interval |
| S6 | `discrimination.csv` contains full-cohort, organ, macro and micro estimates |
| S7 | `baseline.csv` reports first nonmissing hourly measurements in the first 24 hours, quartiles and Kruskal–Wallis tests |
| S8 | `thresholds.csv`, `operating_summary.csv` and `clinical_specificity_95.npz` contain tuning-derived cutoffs, summaries and fixed operating points. The metric order is sensitivity, specificity, PPV, NPV and F1. A false alert is a valid hour with any organ alarm and all six labels negative. The denominator is valid query hours divided by 1,000. |
| S9 | `reclassification.csv` contains cNRI and IDI with paired intervals. `dca_curves.csv` gives net benefit for model, treat-all and treat-none strategies. The paper plots thresholds 0.01–0.50. |
| S10 | `calibration_summary.csv` and `calibration.npy` contain Brier score and ECE by organ and pooled across organs. `calibration_bins.csv` gives counts and observed/predicted means for ten equal-width bins. |
| S11 | `observed_only.csv` uses the original target-hour measurement mask for each organ |

Each subsample draws 80% of patients (rounded down) without replacement, 1,000 times, using base seed 20261116. The standard deviation uses one degree-of-freedom correction. Paired bootstrap draws sample the original cohort size with replacement 5,000 times, using base seed 20261117. Each selected patient contributes all eligible queries. Model pairs share draws. Undefined discrimination metrics remain missing, and the macro average requires all six organ estimates. In calibration and operating-point arrays, row zero is the full cohort and subsequent rows are the 1,000 subsamples.

## Citation

If you use this codebase, please cite the accompanying manuscript:

```bibtex
@unpublished{zhou_toqnet,
  author = {Zhou, Zhanyue and Huang, Haofan and Li, Leyan and Lin, Shengying and Zeng, Junjie and Xie, Linyan and Liu, Yong and Yu, Xiaxia},
  title  = {{TOQ-Net}: Trajectory-Aware Organ Query Network for Dynamic Multi-Organ Deterioration Prediction in {ICU} Patients With Sepsis},
  note   = {Manuscript submitted to IEEE Journal of Biomedical and Health Informatics}
}
```

The source code is distributed under the [MIT License](LICENSE).
