# Internally Locked Protocol Specification (V3.1 & V4 Hold-Out Confirmatory Design)

- **Development Suite ($D_{dev}$):** 10 datasets (BoT-IoT, CICIDS2017, CICIoT2023, CIDDS-001, CSE-CIC-IDS2018, CTU-13, Edge-IIoTset, HIKARI-2021, TON-IoT, UNSW-NB15; 90 directed pairs).
- **Independent Hold-Out Suite ($D_{ho}$):** 4 datasets (ISCX-IDS2012, WUSTL-IIoT-2021, CIC-DDoS2019, deduplicated NSL-KDD; 52 target-hold-out directed pairs).
- **Locked V3.1 Metric:** Benign-only QuantileTransformer (normal) + 10-component PCA normalized by median std; target coverage within self-excluded 1-NN 95th-percentile radius $r_{95}$, normalized as $\min(1, \mathrm{Cov}/0.95)$. Locked criterion: $\rho \le -0.50$.
- **Locked V4 Primary Metric:** Label-agnostic kNN prediction consistency ($\mathrm{DCI}_{probe}$, $k=15$) on $m=100$ unlabeled target flows.
- **Pre-Specified Few-Shot Baselines:** `Direct_Probe_Bal(m)`, Polarity Inversion Rule ($\mathrm{Probe\_Bal}(100) < 0.35$), `Threshold_Calibrated(m)`, and `Target_Only_Supervised(m)` across $m \in \{10, 20, 50, 100, 200\}$ and seeds $\{42, 102, 202, 303, 404\}$.
- **Inference:** One-sided Rectangular Quadratic Assignment Procedure (QAP) with $10{,}000$ permutations (10 dev rows permuted independently; 4 hold-out row/column indices permuted jointly).
