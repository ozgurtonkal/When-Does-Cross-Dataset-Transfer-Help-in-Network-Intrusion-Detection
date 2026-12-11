# When Does Cross-Dataset Transfer Help in Network Intrusion Detection?

Code, locked protocol and experimental results for the article

> Özgür Tonkal. *When Does Cross-Dataset Transfer Help in Network Intrusion Detection? Failure Anatomy, Negative Alignment Results, and the Minimal Target Label Budget.* Security and Privacy (Wiley).

The study evaluates zero-shot, label-agnostic and few-shot cross-dataset transfer over 14 public NIDS datasets: 10 development datasets (90 directed pairs) and 4 independent hold-out datasets (52 directed pairs), with LightGBM, Random Forest and MLP classifiers, five random seeds and target label budgets m in {10, 20, 50, 100, 200}.

## Repository layout

| Path | Content |
|---|---|
| `src/` | Experiment scripts, run in numerical order |
| `configs/experiment_protocol_v4.yaml` | Seeds, split sizes, label budgets, preprocessing and classifier hyperparameters |
| `protocol/` | Locked V4 protocol (`V4_protokol_kilitli.md`) and its SHA-256 record |
| `results/` | Seed-level and aggregated result tables (CSV) |
| `results/matrices/` | 14 x 4 hold-out matrices per classifier |
| `results/qap/` | Rectangular QAP results, 10,000 permutations |
| `figures/` | Article figures (PDF) and the editable pipeline diagram (SVG) |
| `dev/` | Exploratory development notebook, V3.1 coverage trial and the original Kaggle session log |
| `evidence/evidence_bundle_v2.zip` | Evidence bundle produced by `src/15_v4_master_reproducible_audit_and_fix.py`, with its internal SHA-256 manifest |
| `data/README.md` | How to obtain the datasets and where to place them |
| `SHA256SUMS` | Checksums of every file in this repository |

## Environment

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

or

```bash
conda env create -f environment.yml
conda activate cross-dataset-nids
```

## Data

The 14 datasets are third-party benchmarks and are not redistributed here. Download them from their providers and arrange them as described in [`data/README.md`](data/README.md).

## Reproducing the experiments

Run all commands from the repository root. Outputs are written to `outputs/`.

0. Development dataset preparation, canonical schema mapping and leakage audit (10 datasets):
   ```bash
   python src/10_prepare_dev_datasets.py
   ```
   Output: `data/dev_clean_parquet/*.parquet` (at most 100,000 flows per dataset), `outputs/dev_schema_and_leakage_audit.csv`

1. Development suite check and locked V3.1 coverage metric (90 pairs):
   ```bash
   python src/11_dev_health_and_v31_check.py
   ```
   Output: `outputs/dev_health_and_v31_check.csv`

2. Hold-out preparation, canonical schema mapping and leakage audit (4 datasets):
   ```bash
   python src/12_prepare_holdout_datasets.py
   ```
   Output: `data/holdout_clean_parquet/*.parquet`, `outputs/holdout_schema_and_leakage_audit.csv`

3. Confirmatory hold-out evaluation and rectangular QAP (52 pairs):
   ```bash
   python src/13_v4_confirmatory_experiment.py
   ```
   Output: `outputs/v4_holdout_52pairs_results.csv`

4. Seed-level audit, threshold calibration and equal-budget Target-Only(m) benchmark. This script reads the hold-out parquet files and the audit tables from `data/backup_all/`, so copy them there first:
   ```bash
   mkdir -p data/backup_all
   cp -r data/holdout_clean_parquet data/backup_all/
   cp outputs/dev_health_and_v31_check.csv outputs/holdout_schema_and_leakage_audit.csv outputs/v4_holdout_52pairs_results.csv data/backup_all/
   cp src/*.py data/backup_all/
   python src/15_v4_master_reproducible_audit_and_fix.py
   ```
   Output: `outputs/evidence_bundle_v2/` (seed-level CSVs, 14 x 4 matrices, feature inventory, figures and manifest)

`src/utils_canonical_features.py` holds the 25-feature canonical schema, the leakage column filter and the source-fitted preprocessing (signed log-modulus transform, RobustScaler, clipping to [-10, 10]). `src/16_finalize_figures_and_lock_doc.py` verifies files against a SHA-256 manifest.

## Results and the article

| Article item | File |
|---|---|
| Table 2, dataset inventory | `results/feature_inventory_14datasets.csv`, `results/holdout_schema_and_leakage_audit.csv` |
| Table 3, hold-out correlations and QAP | `results/v4_holdout_52pairs_results.csv`, `results/qap/` |
| Table 4, single-probe regret and equal-budget comparison | `results/master_single_probe_comparison.csv` |
| Table 5, per-target comparison at m = 100 | `results/seed_level_all_runs.csv`, `results/seed_level_target_only.csv` |
| Figure 2, probe accuracy vs. generalization loss | `results/v4_holdout_52pairs_results.csv` |
| Figure 3, zero-shot matrix (LightGBM) | `results/matrices/HO_14x4_Bal_ij_LGBM.csv` |
| Figure 4, Target-Only vs. transfer | `results/master_single_probe_comparison.csv`, `results/seed_level_target_only.csv` |
| Development suite (90 pairs) | `results/dev_health_and_v31_check.csv` |

## Protocol lock

The protocol was locked before the hold-out evaluation. Its SHA-256 digest is

```
188c9865347314a494041d504bf8f7f36271d66e7595ee2421870b824521ebbc
```

Check it with

```bash
sha256sum protocol/V4_protokol_kilitli.md
```

and check all files with

```bash
sha256sum -c SHA256SUMS
```

## License

Code is released under the MIT License. Results, figures, the protocol and documentation are released under CC BY 4.0. See [`LICENSE`](LICENSE). The datasets keep the licenses of their original providers.

## Citation

See [`CITATION.cff`](CITATION.cff).

## Contact

Özgür Tonkal, Department of Software Engineering, Samsun University, Türkiye. ORCID [0000-0001-7219-9053](https://orcid.org/0000-0001-7219-9053)
