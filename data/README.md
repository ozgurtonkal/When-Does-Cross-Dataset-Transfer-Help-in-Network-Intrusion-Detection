# Data

The datasets below are public benchmarks owned by their providers. They are not included in this repository. Download each one from the provider listed in its reference and follow the provider's license and terms of use.

| Dataset | Suite | Reference |
|---|---|---|
| BoT-IoT | Development | Koroniotis et al., 2019, https://doi.org/10.1016/j.future.2019.05.041 |
| CICIDS2017 | Development | Sharafaldin et al., 2018, https://doi.org/10.5220/0006639801080116 |
| CICIoT2023 | Development | Neto et al., 2023, https://doi.org/10.3390/s23135941 |
| CIDDS-001 | Development | Ring et al., 2017, ECCWS |
| CSE-CIC-IDS2018 | Development | Sharafaldin et al., 2018, https://doi.org/10.5220/0006639801080116 |
| CTU-13 | Development | García et al., 2014, https://doi.org/10.1016/j.cose.2014.05.011 |
| Edge-IIoTset | Development | Ferrag et al., 2022, https://doi.org/10.1109/ACCESS.2022.3165809 |
| HIKARI-2021 | Development | Ferriyan et al., 2021, https://doi.org/10.3390/app11177868 |
| TON_IoT | Development | Moustafa, 2021, https://doi.org/10.1016/j.scs.2021.102994 |
| UNSW-NB15 | Development | Moustafa and Slay, 2015, https://doi.org/10.1109/MilCIS.2015.7348942 |
| ISCX-IDS2012 | Hold-out | Shiravi et al., 2012, https://doi.org/10.1016/j.cose.2011.12.012 |
| WUSTL-IIoT-2021 | Hold-out | Zolanvari et al., 2019, https://doi.org/10.1109/JIOT.2019.2912022 |
| CIC-DDoS2019 | Hold-out | Sharafaldin et al., 2019, https://doi.org/10.1109/CCST.2019.8888419 |
| NSL-KDD | Hold-out | Tavallaee et al., 2009, https://doi.org/10.1109/CISDA.2009.5356528 |

## Expected layout

```
data/
  raw_dev/                  original files of the 10 development datasets, one subfolder per dataset
  <raw hold-out files>      original CSV/TXT files of the 4 hold-out datasets, any subfolder outside raw_dev/
```

`src/10_prepare_dev_datasets.py` finds the development files under `data/raw_dev/` by dataset name (for example `bot_iot`, `cicids2017`, `unsw_nb15` in the folder or file name), skips NetFlow-derived versions (NF-*), maps the columns to the canonical schema, removes leakage columns, draws at most 100,000 flows per dataset with seed 2026 and writes `data/dev_clean_parquet/`. Each parquet file holds the canonical features available for that dataset (see `results/feature_inventory_14datasets.csv`) and a binary label column `label_binary`.

`src/12_prepare_holdout_datasets.py` scans `data/` for the raw hold-out files, maps them to the canonical schema, removes leakage columns (addresses, ports, identifiers, timestamps, TTL and attack sub-labels) and writes `data/holdout_clean_parquet/`.
