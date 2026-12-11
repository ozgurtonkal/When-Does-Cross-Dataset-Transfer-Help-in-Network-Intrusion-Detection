import os, glob, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.preprocessing import RobustScaler, StandardScaler, QuantileTransformer
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import lightgbm as lgb

warnings.filterwarnings("ignore")
SEED = 2026

TARGET_NAMES = {
    'BoT_IoT', 'CICIDS2017', 'CICIoT2023', 'CIDDS_001', 'CSE_CIC_IDS2018',
    'CTU_13', 'Edge_IIoTset', 'HIKARI_2021', 'TON_IoT', 'UNSW_NB15'
}
parquet_paths = {}
for root_dir in ["./outputs", "./data"]:
    for p in glob.glob(os.path.join(root_dir, "**", "*.parquet"), recursive=True):
        name = os.path.basename(p).replace(".parquet", "")
        if name in TARGET_NAMES and name not in parquet_paths:
            parquet_paths[name] = p

datasets = {name: pd.read_parquet(p) for name, p in sorted(parquet_paths.items())}
ds_names = sorted(datasets.keys())
print(f"📦 D_dev Yüklendi: N={len(ds_names)} veri seti", flush=True)

# 1. SAĞLIK KONTROLÜ: Sınıf dağılımları ve özellik aralıkları
print("\n--- 1. VERİ SETİ SAĞLIK ÖZETİ ---")
for name, df in datasets.items():
    f_cols = [c for c in df.columns if c not in ["label_5class", "label_binary"]]
    pos_rate = df["label_binary"].mean()
    print(f"  {name:16s} | n={len(df):6d} | attack_rate={pos_rate:.3f} | n_features={len(f_cols):2d}")

# Her veri seti için sabit Train (80%) / Test (20%) ayrımı (Sonda SADECE Train'den çekilecek!)
splits = {}
for name, df in datasets.items():
    rng = np.random.default_rng(SEED)
    y = df["label_binary"].values
    idx0, idx1 = np.where(y == 0)[0], np.where(y == 1)[0]
    rng.shuffle(idx0); rng.shuffle(idx1)
    cut0, cut1 = int(0.8 * len(idx0)), int(0.8 * len(idx1))
    tr_idx = np.concatenate([idx0[:cut0], idx1[:cut1]])
    te_idx = np.concatenate([idx0[cut0:], idx1[cut1:]])
    splits[name] = (tr_idx, te_idx)

# V3.1 Confirmatory (Benign-only Quantile + PCA(10) + median-sigma + 1-NN 95. persentil)
# ve V4 Adayı (DCI_probe = BalCons) + Doğrudan Sonda Testi Baseline
rows = []
for src in ds_names:
    df_s = datasets[src]
    tr_s, te_s = splits[src]
    cols_s = set(df_s.columns) - {"label_5class", "label_binary"}

    for tgt in ds_names:
        if src == tgt:
            continue
        df_t = datasets[tgt]
        tr_t, te_t = splits[tgt]
        cols_t = set(df_t.columns) - {"label_5class", "label_binary"}
        shared = sorted(list(cols_s.intersection(cols_t)))

        Xs_raw = df_s[shared].values
        Xt_raw = df_t[shared].values
        ys = df_s["label_binary"].values
        yt = df_t["label_binary"].values

        # --- Ön İşleme (Sadece Kaynak Train ile Fit!) ---
        Xs_log = np.log1p(np.maximum(0.0, Xs_raw))
        Xt_log = np.log1p(np.maximum(0.0, Xt_raw))
        scaler = RobustScaler()
        Zs_tr = np.clip(scaler.fit_transform(Xs_log[tr_s]), -10.0, 10.0)
        Zt_tr = np.clip(scaler.transform(Xt_log[tr_t]), -10.0, 10.0)
        Zt_te = np.clip(scaler.transform(Xt_log[te_t]), -10.0, 10.0)

        # --- Sonda Seçimi: SADECE Hedef Train (tr_t) içinden (Sızıntısız!) ---
        rng = np.random.default_rng(SEED)
        yt_tr = yt[tr_t]
        p0 = rng.choice(np.where(yt_tr == 0)[0], size=min(50, np.sum(yt_tr == 0)), replace=False)
        p1 = rng.choice(np.where(yt_tr == 1)[0], size=min(50, np.sum(yt_tr == 1)), replace=False)
        probe_idx = np.concatenate([p0, p1])
        Z_probe = Zt_tr[probe_idx]
        y_probe = yt_tr[probe_idx]

        # --- V4 Adayı: DCI_probe = BalCons (k=15, kaynak sınıf-dengeli havuz) ---
        ys_tr = ys[tr_s]
        s0 = rng.choice(np.where(ys_tr == 0)[0], size=min(3000, np.sum(ys_tr == 0)), replace=False)
        s1 = rng.choice(np.where(ys_tr == 1)[0], size=min(3000, np.sum(ys_tr == 1)), replace=False)
        s_pool = np.concatenate([s0, s1])
        nn = NearestNeighbors(n_neighbors=15, metric="euclidean", n_jobs=-1).fit(Zs_tr[s_pool])
        _, nbr = nn.kneighbors(Z_probe)
        p_hat = np.mean(ys_tr[s_pool][nbr], axis=1)
        dci_probe = 0.5 * (np.mean(p_hat[y_probe == 0] < 0.5) + np.mean(p_hat[y_probe == 1] >= 0.5))

        # --- V3.1 Confirmatory: Benign-only Quantile + PCA(min(10, d)) + 1-NN 95. persentil ---
        Zs_ben = Xs_raw[tr_s][ys_tr == 0]
        Zt_ben = Xt_raw[tr_t][yt_tr == 0]
        qt = QuantileTransformer(n_quantiles=min(1000, len(Zs_ben)), output_distribution="normal", random_state=SEED)
        Qs = qt.fit_transform(Zs_ben)
        Qt = qt.transform(Zt_ben[:min(5000, len(Zt_ben))])
        n_comp = min(10, len(shared))
        pca = PCA(n_components=n_comp, random_state=SEED)
        Ps = pca.fit_transform(Qs)
        Pt = pca.transform(Qt)
        nn1 = NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(Ps[:min(10000, len(Ps))])
        dists, _ = nn1.kneighbors(Pt)
        v31_d95 = float(np.percentile(dists, 95))

        # --- Modeller (LightGBM & LR) + Hedef Oracle (BalAcc_jj) ---
        sub_s = rng.choice(len(Zs_tr), size=min(30000, len(Zs_tr)), replace=False)
        clf_lgb = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.07, num_leaves=31,
                                     class_weight="balanced", random_state=SEED, n_jobs=-1, verbose=-1)
        clf_lgb.fit(Zs_tr[sub_s], ys_tr[sub_s])

        # Hedef Oracle (BalAcc_jj)
        sub_t = rng.choice(len(Zt_tr), size=min(30000, len(Zt_tr)), replace=False)
        clf_oracle = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.07, num_leaves=31,
                                        class_weight="balanced", random_state=SEED, n_jobs=-1, verbose=-1)
        clf_oracle.fit(Zt_tr[sub_t], yt_tr[sub_t])
        bal_jj = balanced_accuracy_score(yt[te_t], clf_oracle.predict(Zt_te))

        # Cross-Domain (BalAcc_ij) ve DOĞRUDAN SONDA TESTİ BASELINE'I
        pred_te = clf_lgb.predict(Zt_te)
        prob_te = clf_lgb.predict_proba(Zt_te)[:, 1]
        bal_ij = balanced_accuracy_score(yt[te_t], pred_te)
        auc_ij = roc_auc_score(yt[te_t], prob_te)
        delta_bal = bal_jj - bal_ij

        # Rakip-1: h_i'nin aynı m=100 sonda üzerindeki BalAcc'ı
        direct_probe_bal = balanced_accuracy_score(y_probe, clf_lgb.predict(Z_probe))

        rows.append({
            "Source": src, "Target": tgt, "Shared": len(shared),
            "V31_D95": v31_d95, "DCI_probe": dci_probe,
            "Direct_Probe_Bal": direct_probe_bal,
            "Bal_jj": bal_jj, "Bal_ij": bal_ij, "AUC_ij": auc_ij,
            "Delta_Bal": delta_bal, "Pos_Pred_Rate": float(np.mean(pred_te == 1))
        })

df_res = pd.DataFrame(rows)
df_res.to_csv("./outputs/dev_health_and_v31_check.csv", index=False)

# QAP Analizi
def qap(df_in, col_x, col_y, n_perm=10000):
    idx = {n: i for i, n in enumerate(ds_names)}
    mx, my = np.full((10, 10), np.nan), np.full((10, 10), np.nan)
    for _, r in df_in.iterrows():
        mx[idx[r["Source"]], idx[r["Target"]]] = r[col_x]
        my[idx[r["Source"]], idx[r["Target"]]] = r[col_y]
    mask = ~np.eye(10, dtype=bool)
    xv, yv = mx[mask], my[mask]
    obs_rho, _ = spearmanr(xv, yv)
    rng = np.random.default_rng(SEED)
    c = 0
    for _ in range(n_perm):
        p = rng.permutation(10)
        rp, _ = spearmanr(xv, my[np.ix_(p, p)][mask])
        if abs(rp) >= abs(obs_rho): c += 1
    return obs_rho, (c + 1) / (n_perm + 1)

print("\n=== QAP SONUÇLARI (D_dev, Sızıntısız Split, Delta_BalAcc = Bal_jj - Bal_ij) ===")
for m in ["V31_D95", "DCI_probe", "Direct_Probe_Bal", "Shared"]:
    rho, pq = qap(df_res, m, "Delta_Bal")
    print(f"  {m:18s} vs Delta_Bal | Spearman rho = {rho:+.4f} (p_QAP = {pq:.4f})")

# Sağlık Kontrolü: Tek sınıf tahmin oranı ve AUC vs BalAcc
single_class = np.mean((df_res["Pos_Pred_Rate"] < 0.01) | (df_res["Pos_Pred_Rate"] > 0.99))
print(f"\nTek-sınıf tahmin eden çift oranı: {single_class:.1%}")
print(f"Ortalama Bal_ij: {df_res['Bal_ij'].mean():.4f} | Ortalama AUC_ij: {df_res['AUC_ij'].mean():.4f}")
print("\nEn düşük Bal_ij (Olası ters tahmin kontrolü):")
print(df_res.sort_values("Bal_ij").head(5)[["Source", "Target", "Bal_ij", "AUC_ij", "Pos_Pred_Rate", "DCI_probe", "Direct_Probe_Bal"]].round(4))
