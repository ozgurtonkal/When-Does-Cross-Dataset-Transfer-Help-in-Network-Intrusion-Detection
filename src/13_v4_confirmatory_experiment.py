import os, glob, warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.preprocessing import RobustScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import lightgbm as lgb

warnings.filterwarnings("ignore")

SEEDS = [42, 102, 202, 303, 404]
N_TRAIN = 20_000
N_EVAL = 10_000
M_PROBE = 100   # 50 benign + 50 attack
K_NN = 15
N_PERM = 10_000

DEV_NAMES = [
    'BoT_IoT', 'CICIDS2017', 'CICIoT2023', 'CIDDS_001', 'CSE_CIC_IDS2018',
    'CTU_13', 'Edge_IIoTset', 'HIKARI_2021', 'TON_IoT', 'UNSW_NB15'
]
HO_NAMES = ['ISCX_IDS2012', 'WUSTL_IIoT_2021', 'CIC_DDoS2019', 'NSL_KDD']

# Veri setlerini yükle
datasets = {}
for p in glob.glob("./data/dev_clean_parquet/*.parquet", recursive=True):
    name = os.path.basename(p).replace(".parquet", "")
    if name in DEV_NAMES:
        datasets[name] = pd.read_parquet(p)

for p in glob.glob("./data/holdout_clean_parquet/*.parquet"):
    name = os.path.basename(p).replace(".parquet", "")
    if name in HO_NAMES:
        datasets[name] = pd.read_parquet(p)

print(f"📦 Yüklü veri setleri: D_dev={sum(k in datasets for k in DEV_NAMES)}/10, D_ho={sum(k in datasets for k in HO_NAMES)}/4")
assert all(k in datasets for k in DEV_NAMES + HO_NAMES), "Eksik veri seti var!"

def sample_stratified_splits(df, seed):
    """Ayrık (sızıntısız) Train (20k), Eval (10k) ve Probe (m=100: 50+50) ayırır."""
    rng = np.random.default_rng(seed)
    y = df["label_binary"].values
    idx0 = rng.permutation(np.where(y == 0)[0])
    idx1 = rng.permutation(np.where(y == 1)[0])

    # Probe için 50 + 50 ayır (en baştan tamamen ayrı)
    p0, p1 = idx0[:50], idx1[:50]
    rem0, rem1 = idx0[50:], idx1[50:]

    # Train ve Eval oranlı ayır
    r0 = len(rem0) / (len(rem0) + len(rem1))
    tr0 = max(100, min(len(rem0)//2, int(round(N_TRAIN * r0))))
    tr1 = max(100, min(len(rem1)//2, N_TRAIN - tr0))
    ev0 = max(100, min(len(rem0) - tr0, int(round(N_EVAL * r0))))
    ev1 = max(100, min(len(rem1) - tr1, N_EVAL - ev0))

    idx_tr = np.concatenate([rem0[:tr0], rem1[:tr1]])
    idx_ev = np.concatenate([rem0[tr0:tr0+ev0], rem1[tr1:tr1+ev1]])
    idx_pr = np.concatenate([p0, p1])
    return idx_tr, idx_ev, idx_pr

def transform_pair(X_tr, X_ev, X_pr):
    X_tr_t = np.sign(X_tr) * np.log1p(np.abs(X_tr))
    X_ev_t = np.sign(X_ev) * np.log1p(np.abs(X_ev))
    X_pr_t = np.sign(X_pr) * np.log1p(np.abs(X_pr))
    scaler = RobustScaler()
    X_tr_s = np.clip(scaler.fit_transform(X_tr_t), -10, 10)
    X_ev_s = np.clip(scaler.transform(X_ev_t), -10, 10)
    X_pr_s = np.clip(scaler.transform(X_pr_t), -10, 10)
    return X_tr_s, X_ev_s, X_pr_s

def build_model(family, seed):
    if family == "LGBM":
        return lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.05, num_leaves=31,
            class_weight="balanced", random_state=seed, n_jobs=-1, verbose=-1
        )
    elif family == "RF":
        return RandomForestClassifier(
            n_estimators=100, max_depth=12, class_weight="balanced",
            random_state=seed, n_jobs=-1
        )
    elif family == "MLP":
        return MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=30, early_stopping=True,
            random_state=seed
        )

def compute_dci_probe(X_tr_s, y_tr, X_pr_s, y_pr, k=15):
    nn = NearestNeighbors(n_neighbors=min(k, len(X_tr_s)), metric="euclidean", n_jobs=-1)
    nn.fit(X_tr_s)
    _, idxs = nn.kneighbors(X_pr_s)
    neighbor_labels = y_tr[idxs]
    agree = (neighbor_labels == y_pr[:, None]).mean(axis=1)
    c0 = agree[y_pr == 0].mean() if np.any(y_pr == 0) else 0.5
    c1 = agree[y_pr == 1].mean() if np.any(y_pr == 1) else 0.5
    return float(0.5 * (c0 + c1))

def compute_v31_d95(X_tr_s, y_tr, X_ev_s):
    X_b = X_tr_s[y_tr == 0]
    if len(X_b) < 30:
        return np.nan
    nn = NearestNeighbors(n_neighbors=min(15, len(X_b)), metric="euclidean", n_jobs=-1)
    nn.fit(X_b)
    d_in, _ = nn.kneighbors(X_b)
    d_in_mean = d_in[:, 1:].mean(axis=1)
    scale = max(float(np.percentile(d_in_mean, 95)), 1e-6)
    d_out, _ = nn.kneighbors(X_ev_s)
    return float(np.median(d_out.mean(axis=1)) / scale)

# Tüm veri setleri için ayrık split'leri önbelleğe al
splits_cache = {
    name: {s: sample_stratified_splits(datasets[name], s) for s in SEEDS}
    for name in DEV_NAMES + HO_NAMES
}

# 1. Hedef içi (Within-dataset) tavan performans Bal_jj (HO veri setleri için)
within_bal = {fam: {} for fam in ["LGBM", "RF", "MLP"]}
for fam in ["LGBM", "RF", "MLP"]:
    for j in HO_NAMES:
        df_j = datasets[j]
        fcols = [c for c in df_j.columns if c != "label_binary"]
        bals = []
        for s in SEEDS:
            tr_idx, ev_idx, _ = splits_cache[j][s]
            X_tr, y_tr = df_j[fcols].values[tr_idx], df_j["label_binary"].values[tr_idx]
            X_ev, y_ev = df_j[fcols].values[ev_idx], df_j["label_binary"].values[ev_idx]
            X_tr_s, X_ev_s, _ = transform_pair(X_tr, X_ev, X_ev[:100])
            clf = build_model(fam, s)
            clf.fit(X_tr_s, y_tr)
            bals.append(balanced_accuracy_score(y_ev, clf.predict(X_ev_s)))
        within_bal[fam][j] = float(np.mean(bals))
    print(f"🎯 {fam} Within-Dataset BalAcc (HO): { {k: round(v, 4) for k, v in within_bal[fam].items()} }")

# 2. 52 Bağımsız Yönlü Çift (40 dev->ho + 12 ho->ho) Üzerinde V4 Confirmatory Değerlendirme
ALL_SOURCES = DEV_NAMES + HO_NAMES
rows = []

for i in ALL_SOURCES:
    df_i = datasets[i]
    cols_i = set(df_i.columns) - {"label_binary"}
    for j in HO_NAMES:
        if i == j:
            continue
        df_j = datasets[j]
        cols_j = set(df_j.columns) - {"label_binary"}
        shared = sorted(list(cols_i.intersection(cols_j)))
        regime = "dev_to_ho" if i in DEV_NAMES else "ho_to_ho"

        for fam in ["LGBM", "RF", "MLP"]:
            bal_ij_list, auc_ij_list = [], []
            bal_inv_list = []
            dir_probe_list, dci_probe_list, v31_list = [], [], []
            single_class_cnt = 0

            for s in SEEDS:
                tr_i, _, _ = splits_cache[i][s]
                _, ev_j, pr_j = splits_cache[j][s]

                X_tr = df_i[shared].values[tr_i]
                y_tr = df_i["label_binary"].values[tr_i]
                X_ev = df_j[shared].values[ev_j]
                y_ev = df_j["label_binary"].values[ev_j]
                X_pr = df_j[shared].values[pr_j]
                y_pr = df_j["label_binary"].values[pr_j]

                X_tr_s, X_ev_s, X_pr_s = transform_pair(X_tr, X_ev, X_pr)

                clf = build_model(fam, s)
                clf.fit(X_tr_s, y_tr)

                # Sonda (m=100) üzerinde tahminler
                p_pr = clf.predict_proba(X_pr_s)[:, 1]
                yhat_pr = (p_pr >= 0.5).astype(int)
                dp_bal = balanced_accuracy_score(y_pr, yhat_pr)
                dir_probe_list.append(dp_bal)

                # Hedef test (n=10.000) üzerinde sıfır-atış tahmin
                p_ev = clf.predict_proba(X_ev_s)[:, 1]
                yhat_ev = (p_ev >= 0.5).astype(int)
                if len(np.unique(yhat_ev)) < 2:
                    single_class_cnt += 1
                bal_raw = balanced_accuracy_score(y_ev, yhat_ev)
                auc_raw = roc_auc_score(y_ev, p_ev)
                bal_ij_list.append(bal_raw)
                auc_ij_list.append(auc_raw)

                # V4 Polarity Inversion Düzeltmesi (sadece sonda < 0.35 ise ters çevir)
                if dp_bal < 0.35:
                    bal_inv_list.append(balanced_accuracy_score(y_ev, 1 - yhat_ev))
                else:
                    bal_inv_list.append(bal_raw)

                if fam == "LGBM":
                    dci_probe_list.append(compute_dci_probe(X_tr_s, y_tr, X_pr_s, y_pr, k=K_NN))
                    v31_list.append(compute_v31_d95(X_tr_s, y_tr, X_ev_s))

            bal_jj = within_bal[fam][j]
            bal_ij = float(np.mean(bal_ij_list))
            rows.append({
                "Source": i,
                "Target": j,
                "Regime": regime,
                "Model": fam,
                "Shared": len(shared),
                "Bal_jj": bal_jj,
                "Bal_ij": bal_ij,
                "Bal_inv_corrected": float(np.mean(bal_inv_list)),
                "AUC_ij": float(np.mean(auc_ij_list)),
                "Delta_Bal": bal_jj - bal_ij,
                "Direct_Probe_Bal": float(np.mean(dir_probe_list)),
                "DCI_probe": float(np.mean(dci_probe_list)) if dci_probe_list else np.nan,
                "V31_D95": float(np.nanmean(v31_list)) if v31_list else np.nan,
                "Single_Class_Rate": single_class_cnt / len(SEEDS)
            })

df_res = pd.DataFrame(rows)
df_res.to_csv("./outputs/v4_holdout_52pairs_results.csv", index=False)

# 3. Kilitli V4 QAP Permütasyon Testi (Satır & Sütun Permütasyonlu Dikdörtgen Matris QAP)
def rectangular_qap_test(sub_df, metric_col, target_col="Delta_Bal", alternative="less", n_perm=N_PERM):
    valid = sub_df.dropna(subset=[metric_col, target_col]).copy()
    r_obs, _ = spearmanr(valid[metric_col], valid[target_col])
    srcs = sorted(valid["Source"].unique())
    tgts = sorted(valid["Target"].unique())
    s_map = {s: idx for idx, s in enumerate(srcs)}
    t_map = {t: idx for idx, t in enumerate(tgts)}

    M = np.full((len(srcs), len(tgts)), np.nan)
    Y = np.full((len(srcs), len(tgts)), np.nan)
    for _, row in valid.iterrows():
        M[s_map[row["Source"]], t_map[row["Target"]]] = row[metric_col]
        Y[s_map[row["Source"]], t_map[row["Target"]]] = row[target_col]

    rng = np.random.default_rng(2026)
    extreme = 0
    for _ in range(n_perm):
        ps = rng.permutation(len(srcs))
        pt = rng.permutation(len(tgts))
        Mp = M[np.ix_(ps, pt)]
        mask = ~np.isnan(Mp) & ~np.isnan(Y)
        rp, _ = spearmanr(Mp[mask], Y[mask])
        if alternative == "less" and rp <= r_obs:
            extreme += 1
        elif alternative == "greater" and rp >= r_obs:
            extreme += 1
    p_qap = (extreme + 1) / (n_perm + 1)
    return float(r_obs), float(p_qap)

print("\n" + "="*95)
print("🏆 KİLİTLİ V4 CONFIRMATORY HOLD-OUT SONUÇLARI (52 BAĞIMSIZ ÇİFT)")
print("="*95)
for fam in ["LGBM", "RF", "MLP"]:
    sub = df_res[df_res["Model"] == fam]
    rho_dp, p_dp = rectangular_qap_test(sub, "Direct_Probe_Bal", "Delta_Bal", alternative="less")
    print(f"[{fam:4s}] Direct_Probe_Bal vs Delta_Bal -> Spearman rho = {rho_dp:+.4f} (p_QAP = {p_dp:.4f})")

sub_lgb = df_res[df_res["Model"] == "LGBM"]
rho_dci, p_dci = rectangular_qap_test(sub_lgb, "DCI_probe", "Delta_Bal", alternative="less")
rho_v31, p_v31 = rectangular_qap_test(sub_lgb, "V31_D95", "Delta_Bal", alternative="greater")
print(f"[LGBM] DCI_probe        vs Delta_Bal -> Spearman rho = {rho_dci:+.4f} (p_QAP = {p_dci:.4f})")
print(f"[LGBM] V31_D95 (Ref)    vs Delta_Bal -> Spearman rho = {rho_v31:+.4f} (p_QAP = {p_v31:.4f})")

# Top-1 Kaynak Seçimi Pişmanlığı (Regret) Analizi
regrets_dp, regrets_dci, regrets_rand = [], [], []
for j in HO_NAMES:
    sj = sub_lgb[sub_lgb["Target"] == j]
    oracle_bal = sj["Bal_ij"].max()
    best_dp = sj.loc[sj["Direct_Probe_Bal"].idxmax(), "Bal_ij"]
    best_dci = sj.loc[sj["DCI_probe"].idxmax(), "Bal_ij"]
    mean_rand = sj["Bal_ij"].mean()
    regrets_dp.append(oracle_bal - best_dp)
    regrets_dci.append(oracle_bal - best_dci)
    regrets_rand.append(oracle_bal - mean_rand)

print("\n📊 TOP-1 KAYNAK SEÇİMİ PİŞMANLIĞI (REGRET - LGBM, 4 HOLD-OUT HEDEF):")
print(f"  Direct_Probe_Bal (m=100) Ortalama Regret : {np.mean(regrets_dp):.4f}")
print(f"  DCI_probe (Model-Free)   Ortalama Regret : {np.mean(regrets_dci):.4f}")
print(f"  Rastgele Seçim (Mean)    Ortalama Regret : {np.mean(regrets_rand):.4f}")
print(f"  Polarity Inversion Düzeltme Kazancı      : +{(sub_lgb['Bal_inv_corrected'] - sub_lgb['Bal_ij']).mean():.4f} (Inversion tespit edilen çiftlerde: +{(sub_lgb[sub_lgb['Direct_Probe_Bal']<0.35]['Bal_inv_corrected'] - sub_lgb[sub_lgb['Direct_Probe_Bal']<0.35]['Bal_ij']).mean():.4f})")
