# TOQ-Net

**TOQ-Net: Trajectory-Aware Organ Query Network for Dynamic Multi-Organ Deterioration Prediction in ICU Patients With Sepsis.** This repository contains the research code for the IEEE JBHI manuscript. Given 38 hourly measurements and their observation masks, TOQ-Net predicts a separate risk for each of six SOFA components. Organ order throughout is respiration, coagulation, liver, cardiovascular, central nervous system and renal.

## Prediction task

Query hour 1 is the end of the first ICU hour. At query hour `t`, model input ends at that hour. The binary event for organ `o` is `SOFA[o,t+h] > SOFA[o,t]`. Each eligible stay has up to 72 hourly bins. For horizons of 4, 8, 16 and 24 hours, the last query is hour 68, 64, 56 and 48, respectively. A query enters the loss and evaluation only if the target hour is complete by the recorded end of follow-up. The observed-only analysis additionally requires an original organ-related measurement at the target hour.

## Architecture and Supplementary Table S3

A shared MLP maps each value–mask pair to a 64-dimensional token. Time and variable embeddings identify its position. A shared, single-layer unidirectional GRU processes each variable trajectory. At each query time, two four-head Transformer layers (feed-forward dimension 256) contextualize the 38 variable states. Six learned organ queries attend across variables. A shared LayerNorm and linear layer produce six logits. Apply the sigmoid to obtain probabilities.

| Command-line model | Study configuration | Table S3 trainable parameters |
|---|---|---:|
| `toq` | TOQ-Net | 262,405 |
| `sofa_lr` | Six separate SOFA-trend logistic regressions, seven predictors and one intercept per organ | 48 |
| `gru` | Shared GRU, hidden size 64 | 34,631 |
| `matched_gru` | Parameter-matched GRU, hidden size 187 | 262,181 |
| `iocmt` | Study IOC-MT implementation with gated inter-organ attention | 67,587 |
| `concare` | Study ConCare implementation with feature-specific GRUs and one context layer | 598,189 |
| `no_feature_transformer` | TOQ-Net with the feature-axis Transformer omitted | 162,437 |
| `no_query` | Pooled feature trajectory readout and six-output linear head | 262,218 |

Counts follow the registered modules in the research implementations, including auxiliary parameters carried by the encoders. The historical feature-Transformer ablation used a forward-pass switch. This release omits the two bypassed layers, removing 99,968 registered parameters. The smoke test compares both paths after loading identical shared weights. The ablation's equivalence applies to a fixed set of shared weights. Independent training runs can differ through random initialization.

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

The archived fixed evaluation used NumPy 2.0.2, pandas 2.3.3, PyTorch 2.5.1 with CUDA 12.1, Numba 0.60.0 and scikit-learn 1.6.1. Use Python 3.11 or 3.12 in an isolated environment. Run commands from the repository root. Select a PyTorch build suitable for your hardware. The model smoke test runs on CPU.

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

For MIMIC-IV, put the raw ICU and hospital tables under `data/mimic/icu` and `data/mimic/hosp`. The DuckDB entry point builds the required derived concepts in dependency order and exports the Sepsis-3 result. An existing compatible Sepsis-3 export can be passed directly to the cohort command.

```sh
python -m data_preparation.mimic_sepsis --db-root data/mimic --output private/mimic/sepsis3.csv
python -m data_preparation.mimic_cohort --base-path data/mimic --sepsis-file private/mimic/sepsis3.csv --output private/mimic/cohort.csv
python -m data_preparation.mimic_hourly --base-path data/mimic --cohort private/mimic/cohort.csv --output private/mimic/hourly.csv
python -m data_preparation.mimic_sofa --input private/mimic/hourly.csv --output private/mimic/sofa.csv
python -m data_preparation.prepare mimic --db-root data/mimic --cohort private/mimic/cohort.csv --features private/mimic/hourly.csv --sofa private/mimic/sofa.csv --work private/mimic --output private/mimic.npz
```

Create the external packets using the MIMIC training means and standard deviations. Observed values are standardized and clipped to [−5, 5]. Missing values are set to zero alongside the observation mask. eICU uses the study infection proxy and rechecks maximum hourly SOFA after oxygenation correction. FiO₂ matching allows the same hour or a preceding value within four hours. Amsterdam matches measured events and rejects a subsequent FiO₂ at or beyond the end of the PaO₂ hour. Its reference scripts take directory arguments with a trailing slash.

```sh
python -m data_preparation.prepare eicu --db-root data/eicu --work private/eicu --stats private/mimic/mimic_stats.npz --output private/eicu.npz
python data_preparation/amsterdam_reference/reason_for_admission.py --data_file_path data/amsterdam/data/ --output_file_path private/amsterdam/episodes/
python data_preparation/amsterdam_reference/sepsis3_amsterdamumcdb.py --data_file_path data/amsterdam/data/ --additional_file_path private/amsterdam/episodes/ --output_file_path private/amsterdam/episodes/
python -m data_preparation.prepare amsterdam --db-root data/amsterdam --work private/amsterdam --sepsis3 private/amsterdam/episodes/sepsis3.csv --stats private/mimic/mimic_stats.npz --output private/amsterdam.npz
```

The study cohort sizes for comparison are 21,414 MIMIC stays, 26,998 eICU stays and 3,716 Amsterdam stays. The fixed MIMIC split (seed 11) has 14,989 training, 2,141 tuning and 4,284 held-out evaluation patients. Each patient contributes one selected stay. The packet keys `val` and `test` designate the tuning and held-out evaluation groups respectively. Check local counts before comparing outcome tables.

**2. Fit each model and horizon independently.** The fixed neural run uses seed 101 and AdamW with learning rate 0.001, zero weight decay, a batch size of 32, up to 80 epochs and patience 7. Selection uses tuning macro AUPRC. The regression selects regularization independently by organ on the same tuning group.

```sh
python -m training.train --model toq --horizon 4 --packet private/mimic.npz --output private/models/toq4.pt
python -m training.train --model concare --horizon 4 --packet private/mimic.npz --output private/models/concare4.pt
python -m training.train --model sofa_lr --horizon 4 --packet private/mimic.npz --output private/models/sofa4.joblib
```

Use each remaining model key in the S3 table for the other comparisons. For the horizon analysis repeat the training command with `--horizon 8`, `16` or `24` and a distinct output filename. Use the matching checkpoint for all subsequent commands.

**3. Export fixed-model probabilities and evaluate.** For each model, create the tuning predictions once, use `test` on MIMIC and `all` on each external cohort. The evaluation checks the tuning checkpoint digest and alignment of paired predictions.

```sh
python -m evaluation.predict --packet private/mimic.npz --checkpoint private/models/toq4.pt --split val --output private/pred/val-toq.npz
python -m evaluation.predict --packet private/mimic.npz --checkpoint private/models/toq4.pt --split test --output private/pred/mimic-toq.npz
python -m evaluation.predict --packet private/mimic.npz --checkpoint private/models/concare4.pt --split test --output private/pred/mimic-concare.npz
python -m evaluation.fixed --prediction private/pred/mimic-toq.npz --validation private/pred/val-toq.npz --reference private/pred/mimic-concare.npz --hourly --out-dir private/results/mimic/toq-vs-concare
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
| S7 | `baseline.csv` reports first available measurements in the first 24 hours, quartiles and Kruskal–Wallis tests |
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
