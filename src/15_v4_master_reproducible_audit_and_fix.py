import os, glob, json, shutil, hashlib, zipfile, warnings
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.preprocessing import RobustScaler, QuantileTransformer
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import balanced_accuracy_score
import lightgbm as lgb

warnings.filterwarnings("ignore")

SEEDS = [42, 102, 202, 303, 404]
M_GRID = [10, 20, 50, 100, 200]
N_TRAIN = 20_000
N_EVAL = 10_000
N_PERM = 10_000

BACKUP_DIR = "./data/backup_all"
OUT_DIR = "./outputs/evidence_bundle_v2"
FIG_DIR = os.path.join(OUT_DIR, "figures")
MAT_DIR = os.path.join(OUT_DIR, "matrices")
CODE_DIR = os.path.join(OUT_DIR, "code")
DEV_DIR = os.path.join(OUT_DIR, "dev_and_audit")
for d in [OUT_DIR, FIG_DIR, MAT_DIR, CODE_DIR, DEV_DIR]:
    os.makedirs(d, exist_ok=True)

DEV_NAMES = [
    'BoT_IoT', 'CICIDS2017', 'CICIoT2023', 'CIDDS_001', 'CSE_CIC_IDS2018',
    'CTU_13', 'Edge_IIoTset', 'HIKARI_2021', 'TON_IoT', 'UNSW_NB15'
]
HO_NAMES = ['ISCX_IDS2012', 'WUSTL_IIoT_2021', 'CIC_DDoS2019', 'NSL_KDD']
ALL_SOURCES = DEV_NAMES + HO_NAMES

# 1. 10 Dev + 4 Hold-Out Veri Setlerini Yükle
datasets = {}
for p in glob.glob("./data/dev_clean_parquet/*.parquet", recursive=True):
    name = os.path.basename(p).replace(".parquet", "")
    if name in DEV_NAMES:
        datasets[name] = pd.read_parquet(p)

for p in glob.glob(os.path.join(BACKUP_DIR, "holdout_clean_parquet", "*.parquet")):
    name = os.path.basename(p).replace(".parquet", "")
    if name in HO_NAMES:
        datasets[name] = pd.read_parquet(p)

assert len(datasets) == 14, f"Eksik veri seti ({len(datasets)}/14): {sorted(list(datasets.keys()))}"

# Yedekteki dev_health_and_v31_check.csv, holdout_schema_and_leakage_audit.csv ve .py kodlarını pakete ekle
for fn in ["dev_health_and_v31_check.csv", "holdout_schema_and_leakage_audit.csv", "v4_holdout_52pairs_results.csv"]:
    src_f = os.path.join(BACKUP_DIR, fn)
    if os.path.exists(src_f):
        shutil.copy2(src_f, os.path.join(DEV_DIR, fn))

for pyf in glob.glob(os.path.join(BACKUP_DIR, "*.py")) + glob.glob("./outputs/*.py"):
    shutil.copy2(pyf, os.path.join(CODE_DIR, os.path.basename(pyf)))

# 14 Veri Seti Özellik Envanteri & Sızıntı Kontrolü
feat_inventory = []
for name, df in sorted(datasets.items()):
    fcols = sorted([c for c in df.columns if c != "label_binary"])
    feat_inventory.append({
        "dataset": name,
        "split": "HoldOut" if name in HO_NAMES else "Dev",
        "n_rows": len(df),
        "attack_rate": round(float(df["label_binary"].mean()), 4),
        "n_features": len(fcols),
        "features": ";".join(fcols)
    })
pd.DataFrame(feat_inventory).to_csv(os.path.join(DEV_DIR, "feature_inventory_14datasets.csv"), index=False)

def sample_splits_max_probe(df, seed, max_m=200):
    rng = np.random.default_rng(seed)
    y = df["label_binary"].values
    idx0 = rng.permutation(np.where(y == 0)[0])
    idx1 = rng.permutation(np.where(y == 1)[0])
    half_m = max_m // 2
    p0_pool, p1_pool = idx0[:half_m], idx1[:half_m]
    rem0, rem1 = idx0[half_m:], idx1[half_m:]

    r0 = len(rem0) / (len(rem0) + len(rem1))
    tr0 = max(100, min(len(rem0)//2, int(round(N_TRAIN * r0))))
    tr1 = max(100, min(len(rem1)//2, N_TRAIN - tr0))
    ev0 = max(100, min(len(rem0) - tr0, int(round(N_EVAL * r0))))
    ev1 = max(100, min(len(rem1) - tr1, N_EVAL - ev0))

    idx_tr = np.concatenate([rem0[:tr0], rem1[:tr1]])
    idx_ev = np.concatenate([rem0[tr0:tr0+ev0], rem1[tr1:tr1+ev1]])
    return idx_tr, idx_ev, (p0_pool, p1_pool)

def transform_pair(X_tr, X_ev, X_pr):
    X_tr_t = np.sign(X_tr) * np.log1p(np.abs(X_tr))
    X_ev_t = np.sign(X_ev) * np.log1p(np.abs(X_ev))
    X_pr_t = np.sign(X_pr) * np.log1p(np.abs(X_pr))
    scaler = RobustScaler()
    X_tr_s = np.clip(scaler.fit_transform(X_tr_t), -10, 10)
    X_ev_s = np.clip(scaler.transform(X_ev_t), -10, 10)
    X_pr_s = np.clip(scaler.transform(X_pr_t), -10, 10)
    return X_tr_s, X_ev_s, X_pr_s

def build_model(family, seed, is_fewshot=False):
    if family == "LGBM":
        return lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.05, num_leaves=31,
            min_child_samples=2 if is_fewshot else 20,
            class_weight="balanced", random_state=seed, n_jobs=-1, verbose=-1
        )
    elif family == "RF":
        return RandomForestClassifier(
            n_estimators=100, max_depth=12, class_weight="balanced",
            random_state=seed, n_jobs=-1
        )
    elif family == "MLP":
        return MLPClassifier(
            hidden_layer_sizes=(32,) if is_fewshot else (64, 32),
            max_iter=50 if is_fewshot else 30,
            early_stopping=not is_fewshot,
            random_state=seed
        )

def compute_exact_v31_coverage(X_tr_s, y_tr, X_ev_s):
    X_b = X_tr_s[y_tr == 0]
    if len(X_b) < 50:
        return np.nan
    qt = QuantileTransformer(n_quantiles=min(1000, len(X_b)), output_distribution="normal", random_state=2026)
    Xb_q = qt.fit_transform(X_b)
    Xe_q = qt.transform(X_ev_s)
    n_comp = min(10, Xb_q.shape[1])
    pca = PCA(n_components=n_comp, random_state=2026)
    Xb_p = pca.fit_transform(Xb_q)
    Xe_p = pca.transform(Xe_q)
    med_std = np.maximum(np.median(np.std(Xb_p, axis=0)), 1e-6)
    Xb_n = Xb_p / med_std
    Xe_n = Xe_p / med_std

    nn = NearestNeighbors(n_neighbors=2, metric="euclidean", n_jobs=-1)
    nn.fit(Xb_n)
    d_in, _ = nn.kneighbors(Xb_n)
    r95 = float(np.percentile(d_in[:, 1], 95))
    d_out, _ = nn.kneighbors(Xe_n)
    cov = float(np.mean(d_out[:, 0] <= r95))
    return min(1.0, cov / 0.95)

def calibrate_threshold_and_polarity(p_pr, y_pr):
    best_score = -1.0
    best_sign = 1
    best_tau = 0.5
    for sign in [1, -1]:
        scores = p_pr if sign == 1 else (1.0 - p_pr)
        cand_taus = np.unique(np.quantile(scores, np.linspace(0.05, 0.95, 37)))
        for tau in cand_taus:
            sc = balanced_accuracy_score(y_pr, (scores >= tau).astype(int))
            if sc > best_score:
                best_score = sc
                best_sign = sign
                best_tau = float(tau)
    return best_sign, best_tau, float(best_score)

def rectangular_qap(M_pred, M_loss, n_perm=10000, seed=2026):
    """14x4 matriste ilk 10 dev satırını bağımsız, son 4 hold-out satırını ve 4 sütununu ortak permüte eder."""
    rng = np.random.default_rng(seed)
    mask = ~np.isnan(M_pred) & ~np.isnan(M_loss)
    obs_rho, _ = spearmanr(M_pred[mask], M_loss[mask])
    count_ext = 0
    for _ in range(n_perm):
        p_dev = rng.permutation(10)
        p_ho = rng.permutation(4)
        row_perm = np.concatenate([p_dev, 10 + p_ho])
        P_perm = M_pred[row_perm][:, p_ho]
        m_p = ~np.isnan(P_perm) & ~np.isnan(M_loss)
        r_p, _ = spearmanr(P_perm[m_p], M_loss[m_p])
        if r_p <= obs_rho:
            count_ext += 1
    return float(obs_rho), float((count_ext + 1) / (n_perm + 1))

splits_cache = {
    name: {s: sample_splits_max_probe(datasets[name], s, max_m=200) for s in SEEDS}
    for name in ALL_SOURCES
}

# 2. Target-Only Few-Shot Supervised Baseline (Seed Bazında Tam Kayıt)
target_only_seed_rows = []
for j in HO_NAMES:
    df_j = datasets[j]
    fcols = [c for c in df_j.columns if c != "label_binary"]
    for m in M_GRID:
        for fam in ["LGBM", "RF", "MLP"]:
            for s in SEEDS:
                _, ev_j, p_pools = splits_cache[j][s]
                rng_m = np.random.default_rng(s * 1000 + m)
                h = m // 2
                pr_idx = np.concatenate([rng_m.choice(p_pools[0], h, replace=False), rng_m.choice(p_pools[1], h, replace=False)])
                X_pr, y_pr = df_j[fcols].values[pr_idx], df_j["label_binary"].values[pr_idx]
                X_ev, y_ev = df_j[fcols].values[ev_j], df_j["label_binary"].values[ev_j]
                X_pr_s, X_ev_s, _ = transform_pair(X_pr, X_ev, X_pr)
                clf = build_model(fam, s, is_fewshot=True)
                clf.fit(X_pr_s, y_pr)
                bal = balanced_accuracy_score(y_ev, clf.predict(X_ev_s))
                target_only_seed_rows.append({"Target": j, "m": m, "Model": fam, "Seed": s, "Target_Only_BalAcc": float(bal)})

df_to_seed = pd.DataFrame(target_only_seed_rows)
df_to_seed.to_csv(os.path.join(OUT_DIR, "seed_level_target_only.csv"), index=False)

# 3. Within-Domain Üst Sınır (Seed Bazında)
within_seed = {}
for fam in ["LGBM", "RF", "MLP"]:
    for j in HO_NAMES:
        df_j = datasets[j]
        fcols = [c for c in df_j.columns if c != "label_binary"]
        for s in SEEDS:
            tr_j, ev_j, _ = splits_cache[j][s]
            X_tr_s, X_ev_s, _ = transform_pair(df_j[fcols].values[tr_j], df_j[fcols].values[ev_j], df_j[fcols].values[ev_j][:50])
            clf = build_model(fam, s, is_fewshot=False)
            clf.fit(X_tr_s, df_j["label_binary"].values[tr_j])
            within_seed[(fam, j, s)] = float(balanced_accuracy_score(df_j["label_binary"].values[ev_j], clf.predict(X_ev_s)))

# 4. 52 Hold-Out Çifti Üzerinde Seed Bazında Tam Koşu
seed_run_rows = []
for i in ALL_SOURCES:
    df_i = datasets[i]
    cols_i = set(df_i.columns) - {"label_binary"}
    for j in HO_NAMES:
        if i == j:
            continue
        df_j = datasets[j]
        cols_j = set(df_j.columns) - {"label_binary"}
        shared = sorted(list(cols_i.intersection(cols_j)))

        for fam in ["LGBM", "RF", "MLP"]:
            for s in SEEDS:
                tr_i, _, _ = splits_cache[i][s]
                _, ev_j, p_pools_j = splits_cache[j][s]
                X_tr, y_tr = df_i[shared].values[tr_i], df_i["label_binary"].values[tr_i]
                X_ev, y_ev = df_j[shared].values[ev_j], df_j["label_binary"].values[ev_j]
                full_pr_idx = np.concatenate([p_pools_j[0], p_pools_j[1]])
                X_pr_full, y_pr_full = df_j[shared].values[full_pr_idx], df_j["label_binary"].values[full_pr_idx]

                X_tr_s, X_ev_s, X_pr_full_s = transform_pair(X_tr, X_ev, X_pr_full)
                clf = build_model(fam, s, is_fewshot=False)
                clf.fit(X_tr_s, y_tr)

                p_ev = clf.predict_proba(X_ev_s)[:, 1]
                yhat_ev = (p_ev >= 0.5).astype(int)
                bal_raw = float(balanced_accuracy_score(y_ev, yhat_ev))
                bal_jj = within_seed[(fam, j, s)]
                v31_cov = compute_exact_v31_coverage(X_tr_s, y_tr, X_ev_s) if fam == "LGBM" else np.nan

                p_pr_full = clf.predict_proba(X_pr_full_s)[:, 1]
                for m in M_GRID:
                    rng_m = np.random.default_rng(s * 1000 + m)
                    h = m // 2
                    sel_m = np.concatenate([rng_m.choice(100, h, replace=False), 100 + rng_m.choice(100, h, replace=False)])
                    p_m, y_m = p_pr_full[sel_m], y_pr_full[sel_m]
                    probe_raw = float(balanced_accuracy_score(y_m, (p_m >= 0.5).astype(int)))
                    inv_trig = int(probe_raw < 0.35)
                    bal_inv = float(balanced_accuracy_score(y_ev, 1 - yhat_ev)) if inv_trig else bal_raw

                    sign_opt, tau_opt, probe_cal = calibrate_threshold_and_polarity(p_m, y_m)
                    scores_ev = p_ev if sign_opt == 1 else (1.0 - p_ev)
                    bal_cal = float(balanced_accuracy_score(y_ev, (scores_ev >= tau_opt).astype(int)))

                    seed_run_rows.append({
                        "Source": i, "Target": j, "Model": fam, "Seed": s, "m": m,
                        "Shared": len(shared), "Bal_jj": bal_jj,
                        "Bal_ij_Raw": bal_raw, "Bal_ij_InvOnly": bal_inv, "Bal_ij_ThreshCal": bal_cal,
                        "Delta_Bal": bal_jj - bal_raw,
                        "Probe_Bal_Raw": probe_raw, "Probe_Bal_Calib": probe_cal,
                        "Inv_Triggered": inv_trig, "V31_Exact_Cov": v31_cov
                    })

df_runs = pd.DataFrame(seed_run_rows)
df_runs.to_csv(os.path.join(OUT_DIR, "seed_level_all_runs.csv"), index=False)

# 5. Tek Doğruluk Kaynağı Özet Raporlama
print("="*105)
print("1) MODEL AİLESİ BAZINDA HOLD-OUT KORELASYON & QAP (m=100, 52 ÇİFT ORTALAMASI)")
print("="*105)
df_m100_pair = df_runs[df_runs["m"] == 100].groupby(["Model", "Source", "Target"], as_index=False).mean(numeric_only=True)
row_order = DEV_NAMES + HO_NAMES  # 10 Dev + 4 HoldOut = 14 satır
for fam in ["LGBM", "RF", "MLP"]:
    sub = df_m100_pair[df_m100_pair["Model"] == fam]
    P_mat = sub.pivot(index="Source", columns="Target", values="Probe_Bal_Raw").reindex(index=row_order, columns=HO_NAMES).values
    D_mat = sub.pivot(index="Source", columns="Target", values="Delta_Bal").reindex(index=row_order, columns=HO_NAMES).values
    rho_val, p_qap = rectangular_qap(P_mat, D_mat, n_perm=N_PERM, seed=2026)
    print(f"{fam:4s} | Spearman rho = {rho_val:+.4f} | Rectangular QAP p (one-sided, 10k perm) = {p_qap:.4f}")

print("\n" + "="*105)
print("2) GERÇEK TEK-PROBE (SEED BAZINDA) REGRET VE TRANSFER vs. TARGET-ONLY KARŞILAŞTIRMASI")
print("="*105)
comp_rows = []
for fam in ["LGBM", "RF", "MLP"]:
    for m in M_GRID:
        sub = df_runs[(df_runs["Model"] == fam) & (df_runs["m"] == m)]
        regrets_raw_sel, regrets_cal_sel = [], []
        sel_raw_bals, sel_cal_bals_from_raw, sel_cal_bals_from_cal, oracle_raw_bals, rand_bals = [], [], [], [], []
        for (j, s), grp in sub.groupby(["Target", "Seed"]):
            oracle_raw = grp["Bal_ij_Raw"].max()
            oracle_cal = grp["Bal_ij_ThreshCal"].max()
            idx_r = grp["Probe_Bal_Raw"].idxmax()
            chosen_raw = grp.loc[idx_r, "Bal_ij_Raw"]
            chosen_cal_from_raw = grp.loc[idx_r, "Bal_ij_ThreshCal"]
            idx_c = grp["Probe_Bal_Calib"].idxmax()
            chosen_cal_from_cal = grp.loc[idx_c, "Bal_ij_ThreshCal"]

            regrets_raw_sel.append(oracle_raw - chosen_raw)
            regrets_cal_sel.append(oracle_cal - chosen_cal_from_cal)
            oracle_raw_bals.append(oracle_raw)
            sel_raw_bals.append(chosen_raw)
            sel_cal_bals_from_raw.append(chosen_cal_from_raw)
            sel_cal_bals_from_cal.append(chosen_cal_from_cal)
            rand_bals.append(grp["Bal_ij_Raw"].mean())

        to_mean = df_to_seed[(df_to_seed["Model"] == fam) & (df_to_seed["m"] == m)]["Target_Only_BalAcc"].mean()
        comp_rows.append({
            "Model": fam, "m": m,
            "Rand_Src_Bal": round(float(np.mean(rand_bals)), 4),
            "Oracle_Raw_Bal": round(float(np.mean(oracle_raw_bals)), 4),
            "SelRaw_Bal": round(float(np.mean(sel_raw_bals)), 4),
            "SingleProbe_Regret_Raw": round(float(np.mean(regrets_raw_sel)), 4),
            "SingleProbe_Regret_Std": round(float(np.std(regrets_raw_sel)), 4),
            "SelRaw_ThreshCal_Bal": round(float(np.mean(sel_cal_bals_from_raw)), 4),
            "SelCalib_ThreshCal_Bal": round(float(np.mean(sel_cal_bals_from_cal)), 4),
            "TargetOnly_Bal": round(float(to_mean), 4)
        })
df_comp = pd.DataFrame(comp_rows)
df_comp.to_csv(os.path.join(OUT_DIR, "master_single_probe_comparison.csv"), index=False)
print(df_comp.to_string(index=False))

print("\n" + "="*105)
print("3) POLARİTE TERSİNMESİ & DEJENERE V3.1 DENETİM ÖZETİ")
print("="*105)
lgb_m100 = df_m100_pair[df_m100_pair["Model"] == "LGBM"]
n_zero_v31 = int((lgb_m100["V31_Exact_Cov"] == 0.0).sum())
max_v31 = float(lgb_m100["V31_Exact_Cov"].max())
rho_v31, p_v31 = spearmanr(lgb_m100["V31_Exact_Cov"], lgb_m100["Delta_Bal"])
print(f"V3.1 Exact Coverage: {n_zero_v31}/52 çiftte tam 0.0000 | Max = {max_v31:.4f} | rho = {rho_v31:+.4f} (p = {p_v31:.4f})")

for fam in ["LGBM", "RF", "MLP"]:
    sub_f = df_m100_pair[df_m100_pair["Model"] == fam]
    always_inv = sub_f[sub_f["Inv_Triggered"] == 1.0]
    any_inv = sub_f[sub_f["Inv_Triggered"] > 0.0]
    gain_any = float((any_inv["Bal_ij_InvOnly"] - any_inv["Bal_ij_Raw"]).mean()) if len(any_inv) else 0.0
    gain_all52 = float((sub_f["Bal_ij_InvOnly"] - sub_f["Bal_ij_Raw"]).mean())
    pairs_str = ", ".join([f"{r.Source}->{r.Target}" for _, r in always_inv.iterrows()])
    print(f"{fam:4s} | 5/5 seed tetiklenen: {len(always_inv)} çift [{pairs_str}] | >=1 seed tetiklenen: {len(any_inv)} çift (ort. kazanç {gain_any:+.4f}) | 52 çift katkısı: {gain_all52:+.4f}")

# 6. 14x4 Ham Matrisleri Kaydet ve Şekilleri Üret
for fam in ["LGBM", "RF", "MLP"]:
    sub = df_m100_pair[df_m100_pair["Model"] == fam]
    sub.pivot(index="Source", columns="Target", values="Bal_ij_Raw").reindex(index=row_order, columns=HO_NAMES).to_csv(os.path.join(MAT_DIR, f"HO_14x4_Bal_ij_{fam}.csv"))
    sub.pivot(index="Source", columns="Target", values="Probe_Bal_Raw").reindex(index=row_order, columns=HO_NAMES).to_csv(os.path.join(MAT_DIR, f"HO_14x4_Probe100_{fam}.csv"))

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), dpi=300, sharey=True)
for idx, fam in enumerate(["LGBM", "RF", "MLP"]):
    sc = df_comp[df_comp["Model"] == fam]
    ax = axes[idx]
    ax.plot(sc["m"], sc["TargetOnly_Bal"], marker="^", lw=2.2, color="#d62728", label="Target-Only Supervised ($m$)")
    ax.plot(sc["m"], sc["SelCalib_ThreshCal_Bal"], marker="s", lw=2.0, color="#2ca02c", label="Calib-Selected Source + ThreshCal")
    ax.plot(sc["m"], sc["SelRaw_Bal"], marker="o", lw=1.8, color="#1f77b4", label="Probe-Selected Source (Zero-Shot)")
    ax.set_title(f"{fam}")
    ax.set_xlabel("Labeled Target Samples ($m$)")
    if idx == 0:
        ax.set_ylabel("Mean Balanced Accuracy (4 Hold-Outs)")
    ax.set_ylim(0.45, 1.0)
    if idx == 2:
        ax.legend(loc="lower right", fontsize=8.5)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig2_honest_transfer_vs_target_only.png"))
plt.close()

manifest = {"generated_utc": datetime.now(timezone.utc).isoformat(), "files_sha256": {}}
for root, _, files in os.walk(OUT_DIR):
    for fn in sorted(files):
        fp = os.path.join(root, fn)
        with open(fp, "rb") as fh:
            manifest["files_sha256"][os.path.relpath(fp, OUT_DIR)] = hashlib.sha256(fh.read()).hexdigest()

with open(os.path.join(OUT_DIR, "EVIDENCE_MANIFEST_SHA256.json"), "w") as f:
    json.dump(manifest, f, indent=2)

zip_v2 = "./outputs/evidence_bundle_v2.zip"
with zipfile.ZipFile(zip_v2, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, _, files in os.walk(OUT_DIR):
        for fn in files:
            fp = os.path.join(root, fn)
            zf.write(fp, os.path.relpath(fp, OUT_DIR))

print(f"\n✅ Tam ve Dürüst Kanıt Paketi v2 Hazır: {zip_v2}")
