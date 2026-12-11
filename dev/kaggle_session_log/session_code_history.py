   1:
%%writefile /kaggle/working/11_dev_health_and_v31_check.py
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
for root_dir in ["/kaggle/working", "/kaggle/input"]:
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
df_res.to_csv("/kaggle/working/dev_health_and_v31_check.csv", index=False)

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
   2:
!python -u /kaggle/working/11_dev_health_and_v31_check.py
from IPython.display import FileLink
FileLink(r"dev_health_and_v31_check.csv")
   3:
%%writefile /kaggle/working/12_prepare_holdout_datasets.py
import os, glob, re, hashlib, shutil, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
SEED = 2026
MAX_ROWS = 100_000
OUT_DIR = "/kaggle/working/holdout_clean_parquet"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. D_dev içindeki referans şema ve yasaklı türev listesi (V4 Protokolü Bölüm 3)
DEV_NAMES = {
    'BoT_IoT', 'CICIDS2017', 'CICIoT2023', 'CIDDS_001', 'CSE_CIC_IDS2018',
    'CTU_13', 'Edge_IIoTset', 'HIKARI_2021', 'TON_IoT', 'UNSW_NB15'
}
FORBIDDEN_DERIVATIVES = ["nf-bot", "nf-ton", "nf-unsw", "nf-cse", "nf-uq", "nf-v2", "nf_v2"]

# D_dev ortak kanonik özellik isimleri (mevcut parquet dosyalarından otomatik okunur)
canonical_features = set()
for root_dir in ["/kaggle/working", "/kaggle/input"]:
    for p in glob.glob(os.path.join(root_dir, "**", "*.parquet"), recursive=True):
        bname = os.path.basename(p).replace(".parquet", "")
        if bname in DEV_NAMES:
            cols = set(pd.read_parquet(p, columns=None).columns) - {"label_binary", "label_5class"}
            canonical_features.update(cols)

print(f"📚 D_dev Kanonik Özellik Havuzu ({len(canonical_features)} özellik): {sorted(list(canonical_features))}\n")

# 2. Sızıntı / Kısayol (Shortcut) Özellik Kara Listesi (V4 Protokolü Bölüm 3 & 8)
LEAKAGE_PATTERNS = [
    r"(^|_)(src|dst|source|dest|destination)?_?(ip|addr|address|mac|host|port)($|_)",
    r"(^|_)(flow_?id|id|index|unnamed|uid|session_?id)($|_)",
    r"(^|_)(time|timestamp|date|start_?time|end_?time|stime|ltime)($|_)",
    r"(^|_)(ttl|sttl|dttl|hop)($|_)",
    r"(^|_)(attack_?cat|subcategory|sub_?label|family|type)($|_)"
]

def is_leakage_col(col_name: str) -> bool:
    c = col_name.strip().lower()
    return any(re.search(pat, c) for pat in LEAKAGE_PATTERNS)

# 3. Çoklu Akış Çıkarıcı (CICFlowMeter, Argus, Zeek, KDD, MQTT) -> Kanonik Şema Eşleme Sözlüğü
FEATURE_SYNONYMS = {
    # Süre ve Protokol
    "duration": ["flow duration", "dur", "duration", "flow_duration", "conn_duration"],
    "protocol": ["protocol", "proto", "protocol_type", "ip_proto"],
    # Paket Sayıları
    "tot_fwd_pkts": ["total fwd packets", "tot fwd pkts", "spkts", "fwd_pkts", "src_pkts", "orig_pkts", "fwd_packets"],
    "tot_bwd_pkts": ["total backward packets", "tot bwd pkts", "dpkts", "bwd_pkts", "dst_pkts", "resp_pkts", "bwd_packets"],
    # Bayt Hacimleri
    "totlen_fwd_pkts": ["total length of fwd packets", "totlen fwd pkts", "sbytes", "src_bytes", "orig_bytes", "orig_ip_bytes", "fwd_bytes"],
    "totlen_bwd_pkts": ["total length of bwd packets", "totlen bwd pkts", "dbytes", "dst_bytes", "resp_bytes", "resp_ip_bytes", "bwd_bytes"],
    # Paket Boyutu İstatistikleri
    "fwd_pkt_len_max": ["fwd packet length max", "fwd pkt len max", "smaxsz", "fwd_pkt_max"],
    "fwd_pkt_len_min": ["fwd packet length min", "fwd pkt len min", "sminsz", "fwd_pkt_min"],
    "fwd_pkt_len_mean": ["fwd packet length mean", "fwd pkt len mean", "smean", "smeansz", "fwd_pkt_mean"],
    "fwd_pkt_len_std": ["fwd packet length std", "fwd pkt len std", "fwd_pkt_std"],
    "bwd_pkt_len_max": ["bwd packet length max", "bwd pkt len max", "dmaxsz", "bwd_pkt_max"],
    "bwd_pkt_len_min": ["bwd packet length min", "bwd pkt len min", "dminsz", "bwd_pkt_min"],
    "bwd_pkt_len_mean": ["bwd packet length mean", "bwd pkt len mean", "dmean", "dmeansz", "bwd_pkt_mean"],
    "bwd_pkt_len_std": ["bwd packet length std", "bwd pkt len std", "bwd_pkt_std"],
    "pkt_len_mean": ["packet length mean", "pkt len mean", "avg_pkt_size", "average packet size", "mean_pkt_len"],
    "pkt_len_std": ["packet length std", "pkt len std", "std_pkt_len"],
    "pkt_len_max": ["max packet length", "pkt len max", "max_pkt_len"],
    "pkt_len_min": ["min packet length", "pkt len min", "min_pkt_len"],
    # Akış Hızları (Bytes/s & Packets/s)
    "flow_byts_s": ["flow bytes/s", "flow byts/s", "rate_bytes", "bytes_per_sec", "byts_s"],
    "flow_pkts_s": ["flow packets/s", "flow pkts/s", "rate", "pkts_per_sec", "pkts_s"],
    "fwd_pkts_s": ["fwd packets/s", "fwd pkts/s", "sload", "src_pkts_s"],
    "bwd_pkts_s": ["bwd packets/s", "bwd pkts/s", "dload", "dst_pkts_s"],
    # Paketler Arası Süre (IAT)
    "flow_iat_mean": ["flow iat mean", "iat_mean", "mean_iat"],
    "flow_iat_std": ["flow iat std", "iat_std", "std_iat"],
    "flow_iat_max": ["flow iat max", "iat_max", "max_iat"],
    "flow_iat_min": ["flow iat min", "iat_min", "min_iat"],
    "fwd_iat_mean": ["fwd iat mean", "sinpkt", "sintpkt", "fwd_iat_mean"],
    "bwd_iat_mean": ["bwd iat mean", "dinpkt", "dintpkt", "bwd_iat_mean"],
    # TCP Bayrakları
    "syn_flag_cnt": ["syn flag count", "syn flag cnt", "syn_count", "tcp_syn"],
    "ack_flag_cnt": ["ack flag count", "ack flag cnt", "ack_count", "tcp_ack"],
    "fin_flag_cnt": ["fin flag count", "fin flag cnt", "fin_count", "tcp_fin"],
    "rst_flag_cnt": ["rst flag count", "rst flag cnt", "rst_count", "tcp_rst"],
    "psh_flag_cnt": ["psh flag count", "psh flag cnt", "psh_count", "tcp_psh"],
    "urg_flag_cnt": ["urg flag count", "urg flag cnt", "urg_count", "tcp_urg"],
    # Pencere Boyutu & Başlık
    "init_fwd_win_byts": ["init_win_bytes_forward", "init fwd win byts", "swin", "fwd_win"],
    "init_bwd_win_byts": ["init_win_bytes_backward", "init bwd win byts", "dwin", "bwd_win"],
    "fwd_header_len": ["fwd header length", "fwd header len", "fwd_hdr_len"],
    "bwd_header_len": ["bwd header length", "bwd header len", "bwd_hdr_len"],
    "down_up_ratio": ["down/up ratio", "down up ratio", "ratio"]
}

# Ters arama haritası (normalize ham kolon adı -> kanonik ad)
REVERSE_SYNONYM = {}
for canon, aliases in FEATURE_SYNONYMS.items():
    REVERSE_SYNONYM[canon.lower()] = canon
    for a in aliases:
        REVERSE_SYNONYM[re.sub(r"[^a-z0-9]+", "_", a.strip().lower()).strip("_")] = canon

# NSL-KDD başlıkları yoksa standart 43 sütun adı
NSL_KDD_COLS = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment",
    "urgent","hot","num_failed_logins","logged_in","num_compromised","root_shell","su_attempted",
    "num_root","num_file_creations","num_shells","num_access_files","num_outbound_cmds",
    "is_host_login","is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
    "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate","srv_diff_host_rate",
    "dst_host_count","dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate",
    "dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"
]

# 4. Hedef 4 Bağımsız Hold-Out Veri Seti Desenleri
HOLDOUT_CANDIDATES = {
    "NSL_KDD": ["nsl-kdd", "nslkdd", "kddtrain", "kddtest"],
    "WUSTL_IIoT_2021": ["wustl", "iiot-2021", "iiot_2021"],
    "MQTT_IoT_IDS2020": ["mqtt", "mqtt-iot", "mqtt_iot"],
    "ISCX_IDS2012": ["iscx", "ids2012", "ids-2012", "litnet", "ugr16"]
}

# /kaggle/input altındaki tüm CSV/TXT dosyalarını tara
all_input_files = []
for f in glob.glob("/kaggle/input/**/*", recursive=True):
    if os.path.isfile(f) and f.lower().endswith((".csv", ".txt", ".arff")):
        low = f.lower()
        if any(bad in low for bad in FORBIDDEN_DERIVATIVES):
            print(f"⛔ Türev veri seti atlandı (V4 Kuralı): {f}")
            continue
        all_input_files.append(f)

print(f"🔍 /kaggle/input altında taranan uygun dosya sayısı: {len(all_input_files)}")

def infer_binary_label(df: pd.DataFrame) -> np.ndarray:
    label_candidates = [c for c in df.columns if c.strip().lower() in ["label", "labels", "class", "attack", "target", "is_attack", "traffic_type", "category"]]
    if not label_candidates:
        label_candidates = [df.columns[-1]]
    lcol = label_candidates[0]
    s = df[lcol]
    if pd.api.types.is_numeric_dtype(s):
        vals = pd.to_numeric(s, errors="coerce").fillna(0).values
        return (vals > 0).astype(int)
    str_vals = s.astype(str).str.strip().str.lower()
    benign_tokens = {"0", "benign", "normal", "legitimate", "background", "clean", "false", "no"}
    return (~str_vals.isin(benign_tokens)).astype(int)

def map_to_canonical(df: pd.DataFrame) -> pd.DataFrame:
    mapped = {}
    used_canon = set()
    for col in df.columns:
        if is_leakage_col(col):
            continue
        norm = re.sub(r"[^a-z0-9]+", "_", col.strip().lower()).strip("_")
        # Hem doğrudan canonical_features içinde ara hem REVERSE_SYNONYM içinde ara
        canon = None
        if norm in canonical_features:
            canon = norm
        elif norm in REVERSE_SYNONYM:
            canon = REVERSE_SYNONYM[norm]
        if canon and canon not in used_canon:
            # Protokol metin ise sayısal koda çevir
            if canon == "protocol" and not pd.api.types.is_numeric_dtype(df[col]):
                pmap = {"tcp": 6.0, "udp": 17.0, "icmp": 1.0}
                vals = df[col].astype(str).str.lower().str.strip().map(pmap).fillna(0.0).values
            else:
                vals = pd.to_numeric(df[col], errors="coerce").values
            mapped[canon] = vals
            used_canon.add(canon)
    return pd.DataFrame(mapped)

audit_rows = []
for ho_name, keywords in HOLDOUT_CANDIDATES.items():
    matched_files = [f for f in all_input_files if any(kw in f.lower() for kw in keywords)]
    if not matched_files:
        print(f"⚠️ {ho_name} için /kaggle/input altında dosya bulunamadı! (Lütfen veri setini Notebook'a ekleyin)")
        continue

    print(f"\n⚙️ İşleniyor: {ho_name} ({len(matched_files)} dosya bulundu)")
    dfs = []
    for fp in sorted(matched_files)[:6]:
        try:
            tmp = pd.read_csv(fp, low_memory=False)
            if ho_name == "NSL_KDD" and tmp.shape[1] in [42, 43] and "duration" not in [c.lower() for c in tmp.columns]:
                tmp = pd.read_csv(fp, header=None, names=NSL_KDD_COLS[:tmp.shape[1]], low_memory=False)
            dfs.append(tmp)
        except Exception as e:
            print(f"   Atlanan dosya ({os.path.basename(fp)}): {e}")

    if not dfs:
        continue
    raw_df = pd.concat(dfs, ignore_index=True)
    y_bin = infer_binary_label(raw_df)

    # Birim uyumluluğu kontrolü: NSL-KDD süresi saniye cinsindendir, CICFlowMeter mikrosaniyedir -> ortak ölçek RobustScaler ile normalize edilir
    X_canon = map_to_canonical(raw_df)
    X_canon["label_binary"] = y_bin

    # Sonsuz / NaN temizliği
    X_canon = X_canon.replace([np.inf, -np.inf], np.nan).dropna()
    feat_cols = [c for c in X_canon.columns if c != "label_binary"]

    # En az 5 kanonik özellik şartı
    if len(feat_cols) < 5:
        print(f"   ❌ Yetersiz ortak özellik ({len(feat_cols)} < 5), {ho_name} elendi.")
        continue

    # Tabakalı (Stratified) 100.000 Örnekleme (V4 Protokolü)
    rng = np.random.default_rng(SEED)
    if len(X_canon) > MAX_ROWS:
        idx0 = np.where(X_canon["label_binary"].values == 0)[0]
        idx1 = np.where(X_canon["label_binary"].values == 1)[0]
        r0 = len(idx0) / len(X_canon)
        n0 = max(500, min(len(idx0), int(round(MAX_ROWS * r0))))
        n1 = max(500, min(len(idx1), MAX_ROWS - n0))
        sel = np.concatenate([rng.choice(idx0, size=n0, replace=False), rng.choice(idx1, size=n1, replace=False)])
        rng.shuffle(sel)
        X_canon = X_canon.iloc[sel].reset_index(drop=True)

    # Sızıntı Denetimi (PASS/FAIL)
    leak_found = [c for c in feat_cols if is_leakage_col(c)]
    overlap_with_dev = len(set(feat_cols).intersection(canonical_features))
    status = "PASS" if (len(leak_found) == 0 and overlap_with_dev >= 5 and X_canon["label_binary"].nunique() == 2) else "FAIL"

    out_pq = os.path.join(OUT_DIR, f"{ho_name}.parquet")
    X_canon.to_parquet(out_pq, index=False)

    audit_rows.append({
        "Dataset": ho_name,
        "Raw_Rows": len(raw_df),
        "Clean_Rows": len(X_canon),
        "Attack_Rate": round(float(X_canon["label_binary"].mean()), 4),
        "Canonical_Features": len(feat_cols),
        "Dev_Overlap": overlap_with_dev,
        "Leakage_Cols": len(leak_found),
        "Status": status,
        "Feature_List": ", ".join(sorted(feat_cols))
    })
    print(f"   ✅ Kaydedildi: {out_pq} | n={len(X_canon)} | attack_rate={X_canon['label_binary'].mean():.3f} | ortak_ozellik={overlap_with_dev} | Sızıntı={status}")

df_audit = pd.DataFrame(audit_rows)
df_audit.to_csv("/kaggle/working/holdout_schema_and_leakage_audit.csv", index=False)
shutil.make_archive("/kaggle/working/holdout_clean_parquet", "zip", OUT_DIR)

print("\n" + "="*85)
print("📋 V4 HOLD-OUT SIZINTI VE ŞEMA DENETİM RAPORU")
print("="*85)
if len(df_audit) > 0:
    print(df_audit[["Dataset", "Clean_Rows", "Attack_Rate", "Canonical_Features", "Dev_Overlap", "Leakage_Cols", "Status"]].to_string(index=False))
   4:
!python -u /kaggle/working/12_prepare_holdout_datasets.py
from IPython.display import FileLink, display
display(FileLink(r"holdout_schema_and_leakage_audit.csv"))
display(FileLink(r"holdout_clean_parquet.zip"))
   5:
import os, glob

print("📂 /kaggle/input altındaki ana veri seti klasörleri:")
for d in sorted(os.listdir("/kaggle/input")):
    full_d = os.path.join("/kaggle/input", d)
    if os.path.isdir(full_d):
        files = [os.path.basename(f) for f in glob.glob(os.path.join(full_d, "**", "*"), recursive=True) if os.path.isfile(f)]
        print(f"  - {d:35s} ({len(files):3d} dosya) -> Örnek: {files[:3]}")
   6:
import os, glob

base = "/kaggle/input/datasets"
print("📂 /kaggle/input/datasets altındaki alt klasörler:")
for root, dirs, files in os.walk(base):
    depth = root[len(base):].count(os.sep)
    if depth in [1, 2] and files:
        rel = os.path.relpath(root, base)
        data_files = [f for f in files if f.lower().endswith((".csv", ".parquet", ".txt", ".arff"))]
        if data_files:
            print(f"  - {rel:45s} ({len(data_files):3d} dosya) -> Örnek: {data_files[:2]}")
   7:
import os, glob, re
import numpy as np
import pandas as pd

OUT_DIR = "/kaggle/working/holdout_clean_parquet"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. ozgurcglr/cleanparquet içindeki 11 dosyayı kontrol et
clean_pqs = sorted(glob.glob("/kaggle/input/**/cleanparquet/*.parquet", recursive=True))
print("📦 cleanparquet içindeki dosyalar:", [os.path.basename(p) for p in clean_pqs])

# 2. D_dev'in 25 kanonik isimlerine BİREBİR eşleme sözlüğü
EXACT_CANON_MAP = {
    "flow duration": "flow_duration", "duration": "flow_duration", "dur": "flow_duration",
    "protocol": "proto", "proto": "proto",
    "total fwd packets": "fwd_pkts", "tot fwd pkts": "fwd_pkts", "spkts": "fwd_pkts", "fwd_pkts": "fwd_pkts",
    "total backward packets": "bwd_pkts", "tot bwd pkts": "bwd_pkts", "dpkts": "bwd_pkts", "bwd_pkts": "bwd_pkts",
    "total length of fwd packets": "fwd_bytes", "totlen fwd pkts": "fwd_bytes", "sbytes": "fwd_bytes", "fwd_bytes": "fwd_bytes",
    "total length of bwd packets": "bwd_bytes", "totlen bwd pkts": "bwd_bytes", "dbytes": "bwd_bytes", "bwd_bytes": "bwd_bytes",
    "flow bytes/s": "flow_bytes_s", "flow byts/s": "flow_bytes_s", "flow_bytes_s": "flow_bytes_s",
    "flow packets/s": "flow_pkts_s", "flow pkts/s": "flow_pkts_s", "flow_pkts_s": "flow_pkts_s",
    "packet length min": "pkt_len_min", "min packet length": "pkt_len_min", "pkt len min": "pkt_len_min", "pkt_len_min": "pkt_len_min",
    "packet length max": "pkt_len_max", "max packet length": "pkt_len_max", "pkt len max": "pkt_len_max", "pkt_len_max": "pkt_len_max",
    "packet length mean": "pkt_len_mean", "average packet size": "pkt_len_mean", "pkt len mean": "pkt_len_mean", "pkt_len_mean": "pkt_len_mean",
    "packet length std": "pkt_len_std", "pkt len std": "pkt_len_std", "pkt_len_std": "pkt_len_std",
    "flow iat mean": "iat_mean", "iat_mean": "iat_mean",
    "flow iat std": "iat_std", "iat_std": "iat_std",
    "flow iat max": "iat_max", "iat_max": "iat_max",
    "flow iat min": "iat_min", "iat_min": "iat_min",
    "syn flag count": "syn_cnt", "syn flag cnt": "syn_cnt", "syn_cnt": "syn_cnt",
    "ack flag count": "ack_cnt", "ack flag cnt": "ack_cnt", "ack_cnt": "ack_cnt",
    "fin flag count": "fin_cnt", "fin flag cnt": "fin_cnt", "fin_cnt": "fin_cnt",
    "rst flag count": "rst_cnt", "rst flag cnt": "rst_cnt", "rst_cnt": "rst_cnt",
    "psh flag count": "psh_cnt", "psh flag cnt": "psh_cnt", "psh_cnt": "psh_cnt",
    "urg flag count": "urg_cnt", "urg flag cnt": "urg_cnt", "urg_cnt": "urg_cnt",
}

iscx_files = [f for f in glob.glob("/kaggle/input/**/*", recursive=True) if os.path.isfile(f) and "iscx" in f.lower() and f.endswith(".csv")]
print(f"🔍 Ham ISCX_IDS2012 CSV dosyaları: {[os.path.basename(f) for f in iscx_files]}")

if iscx_files:
    dfs = [pd.read_csv(f, low_memory=False) for f in sorted(iscx_files)]
    raw = pd.concat(dfs, ignore_index=True)
    lcol = [c for c in raw.columns if c.strip().lower() in ["label", "class", "attack", "target"]][0]
    y = (~raw[lcol].astype(str).str.strip().str.lower().isin({"0", "benign", "normal"})).astype(int)

    mapped = {}
    for col in raw.columns:
        key = col.strip().lower()
        if key in EXACT_CANON_MAP and EXACT_CANON_MAP[key] not in mapped:
            mapped[EXACT_CANON_MAP[key]] = pd.to_numeric(raw[col], errors="coerce")

    df_iscx = pd.DataFrame(mapped)
    # Türetilmiş toplam paket/bayt (eğer ham tabloda yoksa)
    if "tot_pkts" not in df_iscx and {"fwd_pkts", "bwd_pkts"}.issubset(df_iscx.columns):
        df_iscx["tot_pkts"] = df_iscx["fwd_pkts"] + df_iscx["bwd_pkts"]
    if "tot_bytes" not in df_iscx and {"fwd_bytes", "bwd_bytes"}.issubset(df_iscx.columns):
        df_iscx["tot_bytes"] = df_iscx["fwd_bytes"] + df_iscx["bwd_bytes"]

    df_iscx["label_binary"] = y.values
    df_iscx = df_iscx.replace([np.inf, -np.inf], np.nan).dropna()

    # Tabakalı 100.000 örnekleme
    rng = np.random.default_rng(2026)
    if len(df_iscx) > 100_000:
        idx0 = np.where(df_iscx["label_binary"].values == 0)[0]
        idx1 = np.where(df_iscx["label_binary"].values == 1)[0]
        n0 = int(round(100_000 * len(idx0) / len(df_iscx)))
        sel = np.concatenate([rng.choice(idx0, n0, replace=False), rng.choice(idx1, 100_000 - n0, replace=False)])
        rng.shuffle(sel)
        df_iscx = df_iscx.iloc[sel].reset_index(drop=True)

    df_iscx.to_parquet(os.path.join(OUT_DIR, "ISCX_IDS2012.parquet"), index=False)
    print(f"✅ ISCX_IDS2012 hazırlandı: n={len(df_iscx)}, attack_rate={df_iscx['label_binary'].mean():.3f}, ortak_ozellik={df_iscx.shape[1]-1} -> {sorted([c for c in df_iscx.columns if c!='label_binary'])}")
   8:
%%writefile /kaggle/working/12_prepare_holdout_datasets.py
import os, glob, re, shutil, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
SEED = 2026
MAX_ROWS = 100_000
OUT_DIR = "/kaggle/working/holdout_clean_parquet"
os.makedirs(OUT_DIR, exist_ok=True)

DEV_NAMES = {
    'BoT_IoT', 'CICIDS2017', 'CICIoT2023', 'CIDDS_001', 'CSE_CIC_IDS2018',
    'CTU_13', 'Edge_IIoTset', 'HIKARI_2021', 'TON_IoT', 'UNSW_NB15'
}
FORBIDDEN_DERIVATIVES = ["nf-bot", "nf-ton", "nf-unsw", "nf-cse", "nf-uq", "nf-v2", "nf_v2"]

# D_dev'in 25 kanonik özelliği
CANONICAL_25 = {
    'ack_cnt', 'bwd_bytes', 'bwd_pkts', 'dst_port_iana', 'fin_cnt',
    'flow_bytes_s', 'flow_duration', 'flow_pkts_s', 'fwd_bytes', 'fwd_pkts',
    'iat_max', 'iat_mean', 'iat_min', 'iat_std', 'pkt_len_max',
    'pkt_len_mean', 'pkt_len_min', 'pkt_len_std', 'proto', 'psh_cnt',
    'rst_cnt', 'syn_cnt', 'tot_bytes', 'tot_pkts', 'urg_cnt'
}

# Sızıntı / Kısayol Kara Listesi (V4 Protokolü)
LEAKAGE_PATTERNS = [
    r"(^|_)(src|dst|source|dest|destination)?_?(ip|addr|address|mac|host|port|sport|dport)($|_)",
    r"(^|_)(flow_?id|id|index|unnamed|uid|session_?id)($|_)",
    r"(^|_)(time|timestamp|date|start_?time|end_?time|stime|ltime)($|_)",
    r"(^|_)(ttl|sttl|dttl|hop)($|_)",
    r"(^|_)(attack_?cat|subcategory|sub_?label|family|type)($|_)"
]

def is_leakage_col(col_name: str) -> bool:
    c = col_name.strip().lower()
    if c == "dst_port_iana":
        return False
    return any(re.search(pat, c) for pat in LEAKAGE_PATTERNS)

# D_dev'in 25 kanonik ismine BİREBİR eşleme sözlüğü (CICFlowMeter, Argus/WUSTL, NSL-KDD)
EXACT_CANON_MAP = {
    # Süre
    "flow_duration": "flow_duration", "flow duration": "flow_duration",
    "duration": "flow_duration", "dur": "flow_duration",
    # Protokol
    "proto": "proto", "protocol": "proto", "protocol_type": "proto",
    # İleri / Geri ve Toplam Paketler
    "fwd_pkts": "fwd_pkts", "total fwd packets": "fwd_pkts", "tot fwd pkts": "fwd_pkts",
    "spkts": "fwd_pkts", "srcpkts": "fwd_pkts",
    "bwd_pkts": "bwd_pkts", "total backward packets": "bwd_pkts", "tot bwd pkts": "bwd_pkts",
    "dpkts": "bwd_pkts", "dstpkts": "bwd_pkts",
    "tot_pkts": "tot_pkts", "totpkts": "tot_pkts", "total packets": "tot_pkts",
    # İleri / Geri ve Toplam Baytlar
    "fwd_bytes": "fwd_bytes", "total length of fwd packets": "fwd_bytes",
    "totlen fwd pkts": "fwd_bytes", "sbytes": "fwd_bytes", "srcbytes": "fwd_bytes", "src_bytes": "fwd_bytes",
    "bwd_bytes": "bwd_bytes", "total length of bwd packets": "bwd_bytes",
    "totlen bwd pkts": "bwd_bytes", "dbytes": "bwd_bytes", "dstbytes": "bwd_bytes", "dst_bytes": "bwd_bytes",
    "tot_bytes": "tot_bytes", "totbytes": "tot_bytes", "total bytes": "tot_bytes",
    # Akış Hızları
    "flow_bytes_s": "flow_bytes_s", "flow bytes/s": "flow_bytes_s", "flow byts/s": "flow_bytes_s", "rate": "flow_bytes_s",
    "flow_pkts_s": "flow_pkts_s", "flow packets/s": "flow_pkts_s", "flow pkts/s": "flow_pkts_s",
    # Paket Boyutu İstatistikleri
    "pkt_len_min": "pkt_len_min", "packet length min": "pkt_len_min", "min packet length": "pkt_len_min", "pkt len min": "pkt_len_min",
    "pkt_len_max": "pkt_len_max", "packet length max": "pkt_len_max", "max packet length": "pkt_len_max", "pkt len max": "pkt_len_max",
    "pkt_len_mean": "pkt_len_mean", "packet length mean": "pkt_len_mean", "average packet size": "pkt_len_mean", "pkt len mean": "pkt_len_mean", "mean": "pkt_len_mean",
    "pkt_len_std": "pkt_len_std", "packet length std": "pkt_len_std", "pkt len std": "pkt_len_std", "stddev": "pkt_len_std",
    # IAT İstatistikleri
    "iat_mean": "iat_mean", "flow iat mean": "iat_mean",
    "iat_std": "iat_std", "flow iat std": "iat_std",
    "iat_max": "iat_max", "flow iat max": "iat_max",
    "iat_min": "iat_min", "flow iat min": "iat_min",
    # TCP Bayrakları
    "syn_cnt": "syn_cnt", "syn flag count": "syn_cnt", "syn flag cnt": "syn_cnt",
    "ack_cnt": "ack_cnt", "ack flag count": "ack_cnt", "ack flag cnt": "ack_cnt",
    "fin_cnt": "fin_cnt", "fin flag count": "fin_cnt", "fin flag cnt": "fin_cnt",
    "rst_cnt": "rst_cnt", "rst flag count": "rst_cnt", "rst flag cnt": "rst_cnt",
    "psh_cnt": "psh_cnt", "psh flag count": "psh_cnt", "psh flag cnt": "psh_cnt",
    "urg_cnt": "urg_cnt", "urg flag count": "urg_cnt", "urg flag cnt": "urg_cnt",
}

NSL_KDD_COLS = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment",
    "urgent","hot","num_failed_logins","logged_in","num_compromised","root_shell","su_attempted",
    "num_root","num_file_creations","num_shells","num_access_files","num_outbound_cmds",
    "is_host_login","is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
    "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate","srv_diff_host_rate",
    "dst_host_count","dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate",
    "dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"
]

HOLDOUT_CANDIDATES = {
    "ISCX_IDS2012": ["iscx", "ids2012", "ids-2012"],
    "WUSTL_IIoT_2021": ["wustl"],
    "CIC_DDoS2019": ["ddos2019", "ddos-2019", "cic-ddos", "cicddos"],
    "NSL_KDD": ["nsl-kdd", "nslkdd", "kddtrain", "kddtest", "nsl_kdd"]
}

all_input_files = []
for f in glob.glob("/kaggle/input/**/*", recursive=True):
    if os.path.isfile(f) and f.lower().endswith((".csv", ".txt", ".parquet", ".arff")):
        low = f.lower()
        if any(bad in low for bad in FORBIDDEN_DERIVATIVES):
            continue
        # D_dev orijinal klasörlerini hariç tut
        if any(dev in low for dev in ["cleanparquet", "chethuhn", "solarmainframe", "dhoogla", "vignesh", "mrwellsdavid", "kk0105", "arnobbhowmik", "edgeiiotset"]):
            continue
        all_input_files.append(f)

def infer_binary_label(df: pd.DataFrame) -> np.ndarray:
    label_candidates = [c for c in df.columns if c.strip().lower() in ["label", "labels", "class", "attack", "target", "is_attack", "traffic_type", "category"]]
    if not label_candidates:
        label_candidates = [df.columns[-1]]
    lcol = label_candidates[0]
    s = df[lcol]
    if pd.api.types.is_numeric_dtype(s):
        vals = pd.to_numeric(s, errors="coerce").fillna(0).values
        return (vals > 0).astype(int)
    str_vals = s.astype(str).str.strip().str.lower()
    benign_tokens = {"0", "benign", "normal", "legitimate", "background", "clean", "false", "no"}
    return (~str_vals.isin(benign_tokens)).astype(int)

def map_to_canonical_25(df: pd.DataFrame) -> pd.DataFrame:
    mapped = {}
    for col in df.columns:
        if is_leakage_col(col):
            continue
        key = col.strip().lower()
        canon = EXACT_CANON_MAP.get(key, None)
        if canon and canon not in mapped:
            if canon == "proto" and not pd.api.types.is_numeric_dtype(df[col]):
                pmap = {"tcp": 6.0, "udp": 17.0, "icmp": 1.0}
                vals = df[col].astype(str).str.lower().str.strip().map(pmap).fillna(0.0).values
            else:
                vals = pd.to_numeric(df[col], errors="coerce").values
            mapped[canon] = vals
    res = pd.DataFrame(mapped)
    # Türetilmiş toplam / hız / paket özellikleri (eksikse ve bileşenleri varsa hesapla)
    if "tot_pkts" not in res and {"fwd_pkts", "bwd_pkts"}.issubset(res.columns):
        res["tot_pkts"] = res["fwd_pkts"] + res["bwd_pkts"]
    if "tot_bytes" not in res and {"fwd_bytes", "bwd_bytes"}.issubset(res.columns):
        res["tot_bytes"] = res["fwd_bytes"] + res["bwd_bytes"]
    if "flow_bytes_s" not in res and {"tot_bytes", "flow_duration"}.issubset(res.columns):
        res["flow_bytes_s"] = res["tot_bytes"] / np.maximum(res["flow_duration"], 1e-6)
    if "flow_pkts_s" not in res and {"tot_pkts", "flow_duration"}.issubset(res.columns):
        res["flow_pkts_s"] = res["tot_pkts"] / np.maximum(res["flow_duration"], 1e-6)
    return res

audit_rows = []
for ho_name, keywords in HOLDOUT_CANDIDATES.items():
    matched_files = [f for f in all_input_files if any(kw in f.lower() for kw in keywords)]
    if not matched_files:
        print(f"⚠️ {ho_name} için dosya bulunamadı!")
        continue

    print(f"\n⚙️ İşleniyor: {ho_name} ({len(matched_files)} dosya bulundu)")
    dfs = []
    # Büyük veri setlerinde (örn. CIC-DDoS2019 çok parçalı olabilir) dengeli örnek almak için her dosyadan parça oku
    per_file_cap = max(25_000, int(300_000 / max(1, len(matched_files))))
    for fp in sorted(matched_files)[:12]:
        try:
            if fp.endswith(".parquet"):
                tmp = pd.read_parquet(fp)
            else:
                tmp = pd.read_csv(fp, low_memory=False, nrows=per_file_cap)
                if ho_name == "NSL_KDD" and tmp.shape[1] in [42, 43] and "duration" not in [c.lower() for c in tmp.columns]:
                    tmp = pd.read_csv(fp, header=None, names=NSL_KDD_COLS[:tmp.shape[1]], low_memory=False)
            dfs.append(tmp)
        except Exception as e:
            print(f"   Atlanan dosya ({os.path.basename(fp)}): {e}")

    raw_df = pd.concat(dfs, ignore_index=True)
    y_bin = infer_binary_label(raw_df)
    X_canon = map_to_canonical_25(raw_df)
    X_canon["label_binary"] = y_bin
    X_canon = X_canon.replace([np.inf, -np.inf], np.nan).dropna()

    feat_cols = [c for c in X_canon.columns if c != "label_binary"]
    rng = np.random.default_rng(SEED)
    if len(X_canon) > MAX_ROWS:
        idx0 = np.where(X_canon["label_binary"].values == 0)[0]
        idx1 = np.where(X_canon["label_binary"].values == 1)[0]
        r0 = len(idx0) / len(X_canon)
        n0 = max(500, min(len(idx0), int(round(MAX_ROWS * r0))))
        n1 = max(500, min(len(idx1), MAX_ROWS - n0))
        sel = np.concatenate([rng.choice(idx0, size=n0, replace=False), rng.choice(idx1, size=n1, replace=False)])
        rng.shuffle(sel)
        X_canon = X_canon.iloc[sel].reset_index(drop=True)

    leak_found = [c for c in feat_cols if is_leakage_col(c)]
    overlap_with_dev = len(set(feat_cols).intersection(CANONICAL_25))
    status = "PASS" if (len(leak_found) == 0 and overlap_with_dev >= 5 and X_canon["label_binary"].nunique() == 2) else "FAIL"

    out_pq = os.path.join(OUT_DIR, f"{ho_name}.parquet")
    X_canon.to_parquet(out_pq, index=False)

    audit_rows.append({
        "Dataset": ho_name,
        "Clean_Rows": len(X_canon),
        "Attack_Rate": round(float(X_canon["label_binary"].mean()), 4),
        "Dev_Overlap": overlap_with_dev,
        "Leakage_Cols": len(leak_found),
        "Status": status,
        "Features": ", ".join(sorted(feat_cols))
    })
    print(f"   ✅ Kaydedildi: {ho_name}.parquet | n={len(X_canon)} | attack_rate={X_canon['label_binary'].mean():.3f} | Dev_Overlap={overlap_with_dev}/25 | Sızıntı={status}")

df_audit = pd.DataFrame(audit_rows)
df_audit.to_csv("/kaggle/working/holdout_schema_and_leakage_audit.csv", index=False)
shutil.make_archive("/kaggle/working/holdout_clean_parquet", "zip", OUT_DIR)

print("\n" + "="*90)
print("📋 V4 HOLD-OUT SIZINTI VE ŞEMA DENETİM RAPORU (4/4 BAĞIMSIZ VERİ SETİ)")
print("="*90)
print(df_audit[["Dataset", "Clean_Rows", "Attack_Rate", "Dev_Overlap", "Leakage_Cols", "Status"]].to_string(index=False))
   9:
%%writefile /kaggle/working/13_v4_confirmatory_experiment.py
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
for p in glob.glob("/kaggle/input/**/cleanparquet/*.parquet", recursive=True):
    name = os.path.basename(p).replace(".parquet", "")
    if name in DEV_NAMES:
        datasets[name] = pd.read_parquet(p)

for p in glob.glob("/kaggle/working/holdout_clean_parquet/*.parquet"):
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
df_res.to_csv("/kaggle/working/v4_holdout_52pairs_results.csv", index=False)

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
  10:
!python -u /kaggle/working/12_prepare_holdout_datasets.py
!python -u /kaggle/working/13_v4_confirmatory_experiment.py

from IPython.display import FileLink, display
display(FileLink(r"holdout_schema_and_leakage_audit.csv"))
display(FileLink(r"v4_holdout_52pairs_results.csv"))
  11:
import os, glob, re, shutil, subprocess
import numpy as np
import pandas as pd

OUT_DIR = "/kaggle/working/holdout_clean_parquet"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Mevcut D_dev klasörlerini hariç tutarak yeni eklenen hold-out dosyalarını listele
DEV_PATH_TOKENS = [
    "cleanparquet", "chethuhn", "solarmainframe", "dhoogla",
    "vignesh", "mrwellsdavid", "kk0105", "arnobbhowmik", "edgeiiotset", "notebooks"
]

new_files = []
for f in glob.glob("/kaggle/input/**/*", recursive=True):
    if os.path.isfile(f):
        low = f.lower()
        if not any(tok in low for tok in DEV_PATH_TOKENS):
            new_files.append(f)

print(f"🔍 Yeni eklenen veri setlerinde bulunan toplam dosya: {len(new_files)}")
for f in sorted(new_files)[:25]:
    print("  ->", f)

# 2. Kanonik 25 özellik eşleme sözlüğü
CANONICAL_25 = {
    'ack_cnt', 'bwd_bytes', 'bwd_pkts', 'dst_port_iana', 'fin_cnt',
    'flow_bytes_s', 'flow_duration', 'flow_pkts_s', 'fwd_bytes', 'fwd_pkts',
    'iat_max', 'iat_mean', 'iat_min', 'iat_std', 'pkt_len_max',
    'pkt_len_mean', 'pkt_len_min', 'pkt_len_std', 'proto', 'psh_cnt',
    'rst_cnt', 'syn_cnt', 'tot_bytes', 'tot_pkts', 'urg_cnt'
}

EXACT_CANON_MAP = {
    "flow_duration": "flow_duration", "flow duration": "flow_duration",
    "duration": "flow_duration", "dur": "flow_duration",
    "proto": "proto", "protocol": "proto", "protocol_type": "proto",
    "fwd_pkts": "fwd_pkts", "total fwd packets": "fwd_pkts", "tot fwd pkts": "fwd_pkts",
    "spkts": "fwd_pkts", "srcpkts": "fwd_pkts",
    "bwd_pkts": "bwd_pkts", "total backward packets": "bwd_pkts", "tot bwd pkts": "bwd_pkts",
    "dpkts": "bwd_pkts", "dstpkts": "bwd_pkts",
    "tot_pkts": "tot_pkts", "totpkts": "tot_pkts", "total packets": "tot_pkts",
    "fwd_bytes": "fwd_bytes", "total length of fwd packets": "fwd_bytes",
    "totlen fwd pkts": "fwd_bytes", "sbytes": "fwd_bytes", "srcbytes": "fwd_bytes", "src_bytes": "fwd_bytes",
    "bwd_bytes": "bwd_bytes", "total length of bwd packets": "bwd_bytes",
    "totlen bwd pkts": "bwd_bytes", "dbytes": "bwd_bytes", "dstbytes": "bwd_bytes", "dst_bytes": "bwd_bytes",
    "tot_bytes": "tot_bytes", "totbytes": "tot_bytes", "total bytes": "tot_bytes",
    "flow_bytes_s": "flow_bytes_s", "flow bytes/s": "flow_bytes_s", "flow byts/s": "flow_bytes_s", "rate": "flow_bytes_s",
    "flow_pkts_s": "flow_pkts_s", "flow packets/s": "flow_pkts_s", "flow pkts/s": "flow_pkts_s",
    "pkt_len_min": "pkt_len_min", "packet length min": "pkt_len_min", "min packet length": "pkt_len_min", "pkt len min": "pkt_len_min",
    "pkt_len_max": "pkt_len_max", "packet length max": "pkt_len_max", "max packet length": "pkt_len_max", "pkt len max": "pkt_len_max",
    "pkt_len_mean": "pkt_len_mean", "packet length mean": "pkt_len_mean", "average packet size": "pkt_len_mean", "pkt len mean": "pkt_len_mean", "mean": "pkt_len_mean",
    "pkt_len_std": "pkt_len_std", "packet length std": "pkt_len_std", "pkt len std": "pkt_len_std", "stddev": "pkt_len_std",
    "iat_mean": "iat_mean", "flow iat mean": "iat_mean",
    "iat_std": "iat_std", "flow iat std": "iat_std",
    "iat_max": "iat_max", "flow iat max": "iat_max",
    "iat_min": "iat_min", "flow iat min": "iat_min",
    "syn_cnt": "syn_cnt", "syn flag count": "syn_cnt", "syn flag cnt": "syn_cnt",
    "ack_cnt": "ack_cnt", "ack flag count": "ack_cnt", "ack flag cnt": "ack_cnt",
    "fin_cnt": "fin_cnt", "fin flag count": "fin_cnt", "fin flag cnt": "fin_cnt",
    "rst_cnt": "rst_cnt", "rst flag count": "rst_cnt", "rst flag cnt": "rst_cnt",
    "psh_cnt": "psh_cnt", "psh flag count": "psh_cnt", "psh flag cnt": "psh_cnt",
    "urg_cnt": "urg_cnt", "urg flag count": "urg_cnt", "urg flag cnt": "urg_cnt",
}

NSL_KDD_COLS = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment",
    "urgent","hot","num_failed_logins","logged_in","num_compromised","root_shell","su_attempted",
    "num_root","num_file_creations","num_shells","num_access_files","num_outbound_cmds",
    "is_host_login","is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
    "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate","srv_diff_host_rate",
    "dst_host_count","dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate",
    "dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"
]

LEAKAGE_PATTERNS = [
    r"(^|_)(src|dst|source|dest|destination)?_?(ip|addr|address|mac|host|port|sport|dport)($|_)",
    r"(^|_)(flow_?id|id|index|unnamed|uid|session_?id)($|_)",
    r"(^|_)(time|timestamp|date|start_?time|end_?time|stime|ltime)($|_)",
    r"(^|_)(ttl|sttl|dttl|hop)($|_)",
    r"(^|_)(attack_?cat|subcategory|sub_?label|family|type)($|_)"
]

def is_leakage_col(col_name: str) -> bool:
    c = col_name.strip().lower()
    if c == "dst_port_iana":
        return False
    return any(re.search(pat, c) for pat in LEAKAGE_PATTERNS)

def process_holdout_group(ho_name, file_list):
    if not file_list:
        print(f"⚠️ {ho_name}: Dosya bulunamadı.")
        return
    dfs = []
    cap = max(25_000, int(300_000 / len(file_list)))
    for fp in sorted(file_list)[:12]:
        try:
            if fp.endswith(".parquet"):
                tmp = pd.read_parquet(fp)
            else:
                tmp = pd.read_csv(fp, low_memory=False, nrows=cap)
                if ho_name == "NSL_KDD" and tmp.shape[1] in [42, 43] and "duration" not in [c.lower() for c in tmp.columns]:
                    tmp = pd.read_csv(fp, header=None, names=NSL_KDD_COLS[:tmp.shape[1]], low_memory=False)
            dfs.append(tmp)
        except Exception as e:
            print(f"   Atlandı ({os.path.basename(fp)}): {e}")

    raw_df = pd.concat(dfs, ignore_index=True)
    lcols = [c for c in raw_df.columns if c.strip().lower() in ["label", "labels", "class", "attack", "target", "is_attack", "traffic_type", "category"]]
    lcol = lcols[0] if lcols else raw_df.columns[-1]
    s = raw_df[lcol]
    if pd.api.types.is_numeric_dtype(s):
        y_bin = (pd.to_numeric(s, errors="coerce").fillna(0).values > 0).astype(int)
    else:
        y_bin = (~s.astype(str).str.strip().str.lower().isin({"0", "benign", "normal", "legitimate", "background", "clean", "false", "no"})).astype(int)

    mapped = {}
    for col in raw_df.columns:
        if is_leakage_col(col):
            continue
        key = col.strip().lower()
        canon = EXACT_CANON_MAP.get(key, None)
        if canon and canon not in mapped:
            if canon == "proto" and not pd.api.types.is_numeric_dtype(raw_df[col]):
                pmap = {"tcp": 6.0, "udp": 17.0, "icmp": 1.0}
                vals = raw_df[col].astype(str).str.lower().str.strip().map(pmap).fillna(0.0).values
            else:
                vals = pd.to_numeric(raw_df[col], errors="coerce").values
            mapped[canon] = vals

    res = pd.DataFrame(mapped)
    if "tot_pkts" not in res and {"fwd_pkts", "bwd_pkts"}.issubset(res.columns):
        res["tot_pkts"] = res["fwd_pkts"] + res["bwd_pkts"]
    if "tot_bytes" not in res and {"fwd_bytes", "bwd_bytes"}.issubset(res.columns):
        res["tot_bytes"] = res["fwd_bytes"] + res["bwd_bytes"]
    if "flow_bytes_s" not in res and {"tot_bytes", "flow_duration"}.issubset(res.columns):
        res["flow_bytes_s"] = res["tot_bytes"] / np.maximum(res["flow_duration"], 1e-6)
    if "flow_pkts_s" not in res and {"tot_pkts", "flow_duration"}.issubset(res.columns):
        res["flow_pkts_s"] = res["tot_pkts"] / np.maximum(res["flow_duration"], 1e-6)

    res["label_binary"] = y_bin
    res = res.replace([np.inf, -np.inf], np.nan).dropna()

    rng = np.random.default_rng(2026)
    if len(res) > 100_000:
        idx0 = np.where(res["label_binary"].values == 0)[0]
        idx1 = np.where(res["label_binary"].values == 1)[0]
        n0 = max(500, min(len(idx0), int(round(100_000 * len(idx0) / len(res)))))
        n1 = max(500, min(len(idx1), 100_000 - n0))
        sel = np.concatenate([rng.choice(idx0, n0, replace=False), rng.choice(idx1, n1, replace=False)])
        rng.shuffle(sel)
        res = res.iloc[sel].reset_index(drop=True)

    out_pq = os.path.join(OUT_DIR, f"{ho_name}.parquet")
    res.to_parquet(out_pq, index=False)
    overlap = len(set(res.columns).intersection(CANONICAL_25))
    print(f"✅ Kaydedildi: {ho_name}.parquet | n={len(res)} | attack_rate={res['label_binary'].mean():.3f} | Dev_Overlap={overlap}/25")

# 3. Eksik olan CIC_DDoS2019 ve NSL_KDD dosyalarını otomatik yakala
ddos_files = [f for f in new_files if any(k in f.lower() for k in ["drdos", "ddos", "udplag", "tftp", "mssql", "netbios", "portmap", "ldap", "ntp", "snmp", "ssdp"]) and f.lower().endswith((".csv", ".parquet"))]
nsl_files  = [f for f in new_files if any(k in f.lower() for k in ["kdd", "nsl", "20percent", "corrected"]) and f.lower().endswith((".csv", ".txt", ".arff", ".parquet"))]

if not os.path.exists(os.path.join(OUT_DIR, "CIC_DDoS2019.parquet")):
    process_holdout_group("CIC_DDoS2019", ddos_files)
if not os.path.exists(os.path.join(OUT_DIR, "NSL_KDD.parquet")):
    process_holdout_group("NSL_KDD", nsl_files)

# 4. Hazır olan tüm hold-out dosyalarını kontrol et ve 4/4 ise V4 deneyini başlat
ready_hos = sorted([os.path.basename(p).replace(".parquet", "") for p in glob.glob(os.path.join(OUT_DIR, "*.parquet"))])
print("\n📦 Hazır Hold-Out Veri Setleri:", ready_hos)

if len(ready_hos) == 4:
    print("\n🚀 4/4 Hold-Out hazır! Kilitli V4 Confirmatory Deneyi başlatılıyor...\n")
    subprocess.run(["python", "-u", "/kaggle/working/13_v4_confirmatory_experiment.py"], check=True)
  12:
import os, glob, re, subprocess
import numpy as np
import pandas as pd

OUT_DIR = "/kaggle/working/holdout_clean_parquet"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. /kaggle/input/notebooks altındaki tüm veri dosyalarını listele
nb_files = [
    f for f in glob.glob("/kaggle/input/notebooks/**/*", recursive=True)
    if os.path.isfile(f) and f.lower().endswith((".csv", ".txt", ".parquet", ".arff"))
]
print(f"📂 /kaggle/input/notebooks altında bulunan veri dosyaları ({len(nb_files)} adet):")
for f in sorted(nb_files):
    print("  ->", f)

CANONICAL_25 = {
    'ack_cnt', 'bwd_bytes', 'bwd_pkts', 'dst_port_iana', 'fin_cnt',
    'flow_bytes_s', 'flow_duration', 'flow_pkts_s', 'fwd_bytes', 'fwd_pkts',
    'iat_max', 'iat_mean', 'iat_min', 'iat_std', 'pkt_len_max',
    'pkt_len_mean', 'pkt_len_min', 'pkt_len_std', 'proto', 'psh_cnt',
    'rst_cnt', 'syn_cnt', 'tot_bytes', 'tot_pkts', 'urg_cnt'
}

EXACT_CANON_MAP = {
    "flow_duration": "flow_duration", "flow duration": "flow_duration",
    "duration": "flow_duration", "dur": "flow_duration",
    "proto": "proto", "protocol": "proto", "protocol_type": "proto",
    "fwd_pkts": "fwd_pkts", "total fwd packets": "fwd_pkts", "tot fwd pkts": "fwd_pkts",
    "spkts": "fwd_pkts", "srcpkts": "fwd_pkts",
    "bwd_pkts": "bwd_pkts", "total backward packets": "bwd_pkts", "tot bwd pkts": "bwd_pkts",
    "dpkts": "bwd_pkts", "dstpkts": "bwd_pkts",
    "tot_pkts": "tot_pkts", "totpkts": "tot_pkts", "total packets": "tot_pkts",
    "fwd_bytes": "fwd_bytes", "total length of fwd packets": "fwd_bytes",
    "totlen fwd pkts": "fwd_bytes", "sbytes": "fwd_bytes", "srcbytes": "fwd_bytes", "src_bytes": "fwd_bytes",
    "bwd_bytes": "bwd_bytes", "total length of bwd packets": "bwd_bytes",
    "totlen bwd pkts": "bwd_bytes", "dbytes": "bwd_bytes", "dstbytes": "bwd_bytes", "dst_bytes": "bwd_bytes",
    "tot_bytes": "tot_bytes", "totbytes": "tot_bytes", "total bytes": "tot_bytes",
    "flow_bytes_s": "flow_bytes_s", "flow bytes/s": "flow_bytes_s", "flow byts/s": "flow_bytes_s", "rate": "flow_bytes_s",
    "flow_pkts_s": "flow_pkts_s", "flow packets/s": "flow_pkts_s", "flow pkts/s": "flow_pkts_s",
    "pkt_len_min": "pkt_len_min", "packet length min": "pkt_len_min", "min packet length": "pkt_len_min", "pkt len min": "pkt_len_min",
    "pkt_len_max": "pkt_len_max", "packet length max": "pkt_len_max", "max packet length": "pkt_len_max", "pkt len max": "pkt_len_max",
    "pkt_len_mean": "pkt_len_mean", "packet length mean": "pkt_len_mean", "average packet size": "pkt_len_mean", "pkt len mean": "pkt_len_mean", "mean": "pkt_len_mean",
    "pkt_len_std": "pkt_len_std", "packet length std": "pkt_len_std", "pkt len std": "pkt_len_std", "stddev": "pkt_len_std",
    "iat_mean": "iat_mean", "flow iat mean": "iat_mean",
    "iat_std": "iat_std", "flow iat std": "iat_std",
    "iat_max": "iat_max", "flow iat max": "iat_max",
    "iat_min": "iat_min", "flow iat min": "iat_min",
    "syn_cnt": "syn_cnt", "syn flag count": "syn_cnt", "syn flag cnt": "syn_cnt",
    "ack_cnt": "ack_cnt", "ack flag count": "ack_cnt", "ack flag cnt": "ack_cnt",
    "fin_cnt": "fin_cnt", "fin flag count": "fin_cnt", "fin flag cnt": "fin_cnt",
    "rst_cnt": "rst_cnt", "rst flag count": "rst_cnt", "rst flag cnt": "rst_cnt",
    "psh_cnt": "psh_cnt", "psh flag count": "psh_cnt", "psh flag cnt": "psh_cnt",
    "urg_cnt": "urg_cnt", "urg flag count": "urg_cnt", "urg flag cnt": "urg_cnt",
}

NSL_KDD_COLS = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment",
    "urgent","hot","num_failed_logins","logged_in","num_compromised","root_shell","su_attempted",
    "num_root","num_file_creations","num_shells","num_access_files","num_outbound_cmds",
    "is_host_login","is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
    "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate","srv_diff_host_rate",
    "dst_host_count","dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate",
    "dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"
]

LEAKAGE_PATTERNS = [
    r"(^|_)(src|dst|source|dest|destination)?_?(ip|addr|address|mac|host|port|sport|dport)($|_)",
    r"(^|_)(flow_?id|id|index|unnamed|uid|session_?id)($|_)",
    r"(^|_)(time|timestamp|date|start_?time|end_?time|stime|ltime)($|_)",
    r"(^|_)(ttl|sttl|dttl|hop)($|_)",
    r"(^|_)(attack_?cat|subcategory|sub_?label|family|type)($|_)"
]

def is_leakage_col(col_name: str) -> bool:
    c = col_name.strip().lower()
    if c == "dst_port_iana":
        return False
    return any(re.search(pat, c) for pat in LEAKAGE_PATTERNS)

# 2. Dosyaları sütun yapısına bakarak otomatik CIC_DDoS2019 vs NSL_KDD olarak sınıflandır
ddos_files, nsl_files = [], []
for fp in sorted(nb_files):
    try:
        if fp.endswith(".parquet"):
            cols = [c.strip().lower() for c in pd.read_parquet(fp).columns]
        else:
            sample = pd.read_csv(fp, nrows=5, low_memory=False)
            cols = [str(c).strip().lower() for c in sample.columns]
            if sample.shape[1] in [42, 43] and "duration" not in cols:
                nsl_files.append(fp)
                continue
        if "protocol_type" in cols or "src_bytes" in cols or "serror_rate" in cols:
            nsl_files.append(fp)
        elif any(k in cols for k in ["flow duration", "total fwd packets", "tot fwd pkts", "flow_duration", "fwd_pkts", "syn flag count"]):
            ddos_files.append(fp)
    except Exception as e:
        print(f"   Okuma hatası ({os.path.basename(fp)}): {e}")

print(f"🔎 Otomatik eşleşen: CIC_DDoS2019={len(ddos_files)} dosya, NSL_KDD={len(nsl_files)} dosya")

def save_clean_holdout(ho_name, file_list):
    if not file_list:
        print(f"⚠️ {ho_name} için uygun dosya bulunamadı!")
        return
    dfs = []
    cap = max(25_000, int(300_000 / len(file_list)))
    for fp in file_list[:12]:
        if fp.endswith(".parquet"):
            tmp = pd.read_parquet(fp)
        else:
            tmp = pd.read_csv(fp, low_memory=False, nrows=cap)
            if ho_name == "NSL_KDD" and tmp.shape[1] in [42, 43] and "duration" not in [c.lower() for c in tmp.columns]:
                tmp = pd.read_csv(fp, header=None, names=NSL_KDD_COLS[:tmp.shape[1]], low_memory=False)
        dfs.append(tmp)

    raw_df = pd.concat(dfs, ignore_index=True)
    lcols = [c for c in raw_df.columns if c.strip().lower() in ["label", "labels", "class", "attack", "target", "is_attack", "traffic_type", "category"]]
    lcol = lcols[0] if lcols else raw_df.columns[-1]
    s = raw_df[lcol]
    if pd.api.types.is_numeric_dtype(s):
        y_bin = (pd.to_numeric(s, errors="coerce").fillna(0).values > 0).astype(int)
    else:
        y_bin = (~s.astype(str).str.strip().str.lower().isin({"0", "benign", "normal", "legitimate", "background", "clean", "false", "no"})).astype(int)

    mapped = {}
    for col in raw_df.columns:
        if is_leakage_col(col):
            continue
        key = col.strip().lower()
        canon = EXACT_CANON_MAP.get(key, None)
        if canon and canon not in mapped:
            if canon == "proto" and not pd.api.types.is_numeric_dtype(raw_df[col]):
                pmap = {"tcp": 6.0, "udp": 17.0, "icmp": 1.0}
                vals = raw_df[col].astype(str).str.lower().str.strip().map(pmap).fillna(0.0).values
            else:
                vals = pd.to_numeric(raw_df[col], errors="coerce").values
            mapped[canon] = vals

    res = pd.DataFrame(mapped)
    if "tot_pkts" not in res and {"fwd_pkts", "bwd_pkts"}.issubset(res.columns):
        res["tot_pkts"] = res["fwd_pkts"] + res["bwd_pkts"]
    if "tot_bytes" not in res and {"fwd_bytes", "bwd_bytes"}.issubset(res.columns):
        res["tot_bytes"] = res["fwd_bytes"] + res["bwd_bytes"]
    if "flow_bytes_s" not in res and {"tot_bytes", "flow_duration"}.issubset(res.columns):
        res["flow_bytes_s"] = res["tot_bytes"] / np.maximum(res["flow_duration"], 1e-6)
    if "flow_pkts_s" not in res and {"tot_pkts", "flow_duration"}.issubset(res.columns):
        res["flow_pkts_s"] = res["tot_pkts"] / np.maximum(res["flow_duration"], 1e-6)

    res["label_binary"] = y_bin
    res = res.replace([np.inf, -np.inf], np.nan).dropna()

    rng = np.random.default_rng(2026)
    if len(res) > 100_000:
        idx0 = np.where(res["label_binary"].values == 0)[0]
        idx1 = np.where(res["label_binary"].values == 1)[0]
        n0 = max(500, min(len(idx0), int(round(100_000 * len(idx0) / len(res)))))
        n1 = max(500, min(len(idx1), 100_000 - n0))
        sel = np.concatenate([rng.choice(idx0, n0, replace=False), rng.choice(idx1, n1, replace=False)])
        rng.shuffle(sel)
        res = res.iloc[sel].reset_index(drop=True)

    out_pq = os.path.join(OUT_DIR, f"{ho_name}.parquet")
    res.to_parquet(out_pq, index=False)
    overlap = len(set(res.columns).intersection(CANONICAL_25))
    print(f"✅ Kaydedildi: {ho_name}.parquet | n={len(res)} | attack_rate={res['label_binary'].mean():.3f} | Dev_Overlap={overlap}/25")

save_clean_holdout("CIC_DDoS2019", ddos_files)
save_clean_holdout("NSL_KDD", nsl_files)

ready_hos = sorted([os.path.basename(p).replace(".parquet", "") for p in glob.glob(os.path.join(OUT_DIR, "*.parquet"))])
print("\n📦 Hazır Hold-Out Veri Setleri:", ready_hos)

if len(ready_hos) == 4:
    print("\n🚀 4/4 Hold-Out hazır! Kilitli V4 Confirmatory Deneyi başlatılıyor...\n")
    subprocess.run(["python", "-u", "/kaggle/working/13_v4_confirmatory_experiment.py"], check=True)
  13:
import os, glob, re, subprocess
import numpy as np
import pandas as pd

OUT_DIR = "/kaggle/working/holdout_clean_parquet"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Uzantılı veya uzantısız tüm NSL-KDD dosyalarını /kaggle/input altında ara
nsl_files = [
    f for f in glob.glob("/kaggle/input/**/*", recursive=True)
    if os.path.isfile(f) and any(k in os.path.basename(f).lower() for k in ["kddtrain", "kddtest", "nsl", "20percent"])
]
print("🔍 Bulunan NSL-KDD dosyaları:", nsl_files)

NSL_KDD_COLS = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment",
    "urgent","hot","num_failed_logins","logged_in","num_compromised","root_shell","su_attempted",
    "num_root","num_file_creations","num_shells","num_access_files","num_outbound_cmds",
    "is_host_login","is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
    "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate","srv_diff_host_rate",
    "dst_host_count","dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate",
    "dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"
]

EXACT_CANON_MAP = {
    "duration": "flow_duration",
    "protocol_type": "proto",
    "src_bytes": "fwd_bytes",
    "dst_bytes": "bwd_bytes",
    "count": "fwd_pkts",
    "srv_count": "bwd_pkts",
}

if nsl_files:
    dfs = []
    for fp in sorted(nsl_files):
        tmp = pd.read_csv(fp, low_memory=False)
        if tmp.shape[1] in [42, 43] and "duration" not in [str(c).lower() for c in tmp.columns]:
            tmp = pd.read_csv(fp, header=None, names=NSL_KDD_COLS[:tmp.shape[1]], low_memory=False)
        dfs.append(tmp)

    raw_df = pd.concat(dfs, ignore_index=True)
    lcol = "label" if "label" in raw_df.columns else raw_df.columns[-2]
    y_bin = (~raw_df[lcol].astype(str).str.strip().str.lower().isin({"0", "benign", "normal"})).astype(int)

    mapped = {}
    for col in raw_df.columns:
        key = str(col).strip().lower()
        if key in EXACT_CANON_MAP:
            canon = EXACT_CANON_MAP[key]
            if canon == "proto":
                pmap = {"tcp": 6.0, "udp": 17.0, "icmp": 1.0}
                mapped[canon] = raw_df[col].astype(str).str.lower().str.strip().map(pmap).fillna(0.0).values
            else:
                mapped[canon] = pd.to_numeric(raw_df[col], errors="coerce").values

    res = pd.DataFrame(mapped)
    res["tot_pkts"] = res["fwd_pkts"] + res["bwd_pkts"]
    res["tot_bytes"] = res["fwd_bytes"] + res["bwd_bytes"]
    res["flow_bytes_s"] = res["tot_bytes"] / np.maximum(res["flow_duration"], 1e-6)
    res["flow_pkts_s"] = res["tot_pkts"] / np.maximum(res["flow_duration"], 1e-6)
    res["label_binary"] = y_bin.values
    res = res.replace([np.inf, -np.inf], np.nan).dropna()

    rng = np.random.default_rng(2026)
    if len(res) > 100_000:
        idx0 = np.where(res["label_binary"].values == 0)[0]
        idx1 = np.where(res["label_binary"].values == 1)[0]
        n0 = int(round(100_000 * len(idx0) / len(res)))
        sel = np.concatenate([rng.choice(idx0, n0, replace=False), rng.choice(idx1, 100_000 - n0, replace=False)])
        rng.shuffle(sel)
        res = res.iloc[sel].reset_index(drop=True)

    res.to_parquet(os.path.join(OUT_DIR, "NSL_KDD.parquet"), index=False)
    print(f"✅ Kaydedildi: NSL_KDD.parquet | n={len(res)} | attack_rate={res['label_binary'].mean():.3f} | Dev_Overlap={res.shape[1]-1}/25")
else:
    print("⚠️ /kaggle/input altında kdd/nsl dosyası görünmüyor; 'Add Input' panelinden eklenip eklenmediğini kontrol edin.")

ready_hos = sorted([os.path.basename(p).replace(".parquet", "") for p in glob.glob(os.path.join(OUT_DIR, "*.parquet"))])
print("\n📦 Hazır Hold-Out Veri Setleri:", ready_hos)

if len(ready_hos) == 4:
    print("\n🚀 4/4 Hold-Out hazır! Kilitli V4 Confirmatory Deneyi başlatılıyor...\n")
    subprocess.run(["python", "-u", "/kaggle/working/13_v4_confirmatory_experiment.py"], check=True)
  14:
import os, glob, subprocess
import numpy as np
import pandas as pd

OUT_DIR = "/kaggle/working/holdout_clean_parquet"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Yeni eklenen NSL-KDD dosyalarını /kaggle/input altında bul
nsl_files = [
    f for f in glob.glob("/kaggle/input/**/*", recursive=True)
    if os.path.isfile(f) and any(k in f.lower() for k in ["kdd", "nsl", "20percent"])
]
print("🔍 Bulunan NSL-KDD dosyaları:", nsl_files)

NSL_KDD_COLS = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment",
    "urgent","hot","num_failed_logins","logged_in","num_compromised","root_shell","su_attempted",
    "num_root","num_file_creations","num_shells","num_access_files","num_outbound_cmds",
    "is_host_login","is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
    "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate","srv_diff_host_rate",
    "dst_host_count","dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate",
    "dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"
]

EXACT_CANON_MAP = {
    "duration": "flow_duration",
    "protocol_type": "proto",
    "src_bytes": "fwd_bytes",
    "dst_bytes": "bwd_bytes",
    "count": "fwd_pkts",
    "srv_count": "bwd_pkts",
}

if nsl_files:
    dfs = []
    for fp in sorted(nsl_files):
        if fp.endswith(".arff"):
            continue
        tmp = pd.read_csv(fp, low_memory=False)
        if tmp.shape[1] in [42, 43] and "duration" not in [str(c).lower() for c in tmp.columns]:
            tmp = pd.read_csv(fp, header=None, names=NSL_KDD_COLS[:tmp.shape[1]], low_memory=False)
        dfs.append(tmp)

    raw_df = pd.concat(dfs, ignore_index=True)
    lcol = "label" if "label" in raw_df.columns else raw_df.columns[-2]
    y_bin = (~raw_df[lcol].astype(str).str.strip().str.lower().isin({"0", "benign", "normal"})).astype(int)

    mapped = {}
    for col in raw_df.columns:
        key = str(col).strip().lower()
        if key in EXACT_CANON_MAP:
            canon = EXACT_CANON_MAP[key]
            if canon == "proto":
                pmap = {"tcp": 6.0, "udp": 17.0, "icmp": 1.0}
                mapped[canon] = raw_df[col].astype(str).str.lower().str.strip().map(pmap).fillna(0.0).values
            else:
                mapped[canon] = pd.to_numeric(raw_df[col], errors="coerce").values

    res = pd.DataFrame(mapped)
    res["tot_pkts"] = res["fwd_pkts"] + res["bwd_pkts"]
    res["tot_bytes"] = res["fwd_bytes"] + res["bwd_bytes"]
    res["flow_bytes_s"] = res["tot_bytes"] / np.maximum(res["flow_duration"], 1e-6)
    res["flow_pkts_s"] = res["tot_pkts"] / np.maximum(res["flow_duration"], 1e-6)
    res["label_binary"] = y_bin.values
    res = res.replace([np.inf, -np.inf], np.nan).dropna()

    rng = np.random.default_rng(2026)
    if len(res) > 100_000:
        idx0 = np.where(res["label_binary"].values == 0)[0]
        idx1 = np.where(res["label_binary"].values == 1)[0]
        n0 = int(round(100_000 * len(idx0) / len(res)))
        sel = np.concatenate([rng.choice(idx0, n0, replace=False), rng.choice(idx1, 100_000 - n0, replace=False)])
        rng.shuffle(sel)
        res = res.iloc[sel].reset_index(drop=True)

    res.to_parquet(os.path.join(OUT_DIR, "NSL_KDD.parquet"), index=False)
    print(f"✅ Kaydedildi: NSL_KDD.parquet | n={len(res)} | attack_rate={res['label_binary'].mean():.3f} | Dev_Overlap={res.shape[1]-1}/25")

ready_hos = sorted([os.path.basename(p).replace(".parquet", "") for p in glob.glob(os.path.join(OUT_DIR, "*.parquet"))])
print("\n📦 Hazır Hold-Out Veri Setleri:", ready_hos)

if len(ready_hos) == 4:
    print("\n🚀 4/4 Hold-Out hazır! Kilitli V4 Confirmatory Deneyi başlatılıyor...\n")
    subprocess.run(["python", "-u", "/kaggle/working/13_v4_confirmatory_experiment.py"], check=True)
    from IPython.display import FileLink, display
    display(FileLink(r"v4_holdout_52pairs_results.csv"))
  15:
import os, glob, subprocess
import numpy as np
import pandas as pd

OUT_DIR = "/kaggle/working/holdout_clean_parquet"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Yalnızca .txt ve .csv uzantılı gerçek NSL-KDD dosyalarını filtrele
nsl_files = [
    f for f in glob.glob("/kaggle/input/**/*", recursive=True)
    if os.path.isfile(f)
    and f.lower().endswith((".txt", ".csv"))
    and any(k in os.path.basename(f).lower() for k in ["kddtrain", "kddtest", "nsl", "20percent"])
]
print("🔍 Filtrelenen NSL-KDD veri dosyaları:", nsl_files)

NSL_KDD_COLS = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment",
    "urgent","hot","num_failed_logins","logged_in","num_compromised","root_shell","su_attempted",
    "num_root","num_file_creations","num_shells","num_access_files","num_outbound_cmds",
    "is_host_login","is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
    "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate","srv_diff_host_rate",
    "dst_host_count","dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate",
    "dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"
]

EXACT_CANON_MAP = {
    "duration": "flow_duration",
    "protocol_type": "proto",
    "src_bytes": "fwd_bytes",
    "dst_bytes": "bwd_bytes",
    "count": "fwd_pkts",
    "srv_count": "bwd_pkts",
}

def safe_read_kdd(fp):
    with open(fp, "rb") as fh:
        head = fh.read(4)
    if head.startswith(b"PK") or head.startswith(b"Rar!"):
        return None
    enc = "utf-16" if head[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8"
    try:
        tmp = pd.read_csv(fp, encoding=enc, low_memory=False)
    except UnicodeDecodeError:
        tmp = pd.read_csv(fp, encoding="latin1", low_memory=False)
    if tmp.shape[1] in [42, 43] and "duration" not in [str(c).lower() for c in tmp.columns]:
        tmp = pd.read_csv(fp, header=None, names=NSL_KDD_COLS[:tmp.shape[1]], encoding=enc, low_memory=False)
    return tmp

if nsl_files:
    dfs = []
    for fp in sorted(nsl_files):
        try:
            df_part = safe_read_kdd(fp)
            if df_part is not None and df_part.shape[1] >= 41:
                dfs.append(df_part)
                print(f"   ✅ Okundu: {os.path.basename(fp)} | shape={df_part.shape}")
        except Exception as e:
            print(f"   ⚠️ Atlandı ({os.path.basename(fp)}): {e}")

    raw_df = pd.concat(dfs, ignore_index=True)
    lcol = "label" if "label" in raw_df.columns else raw_df.columns[-2]
    y_bin = (~raw_df[lcol].astype(str).str.strip().str.lower().isin({"0", "benign", "normal"})).astype(int)

    mapped = {}
    for col in raw_df.columns:
        key = str(col).strip().lower()
        if key in EXACT_CANON_MAP:
            canon = EXACT_CANON_MAP[key]
            if canon == "proto":
                pmap = {"tcp": 6.0, "udp": 17.0, "icmp": 1.0}
                mapped[canon] = raw_df[col].astype(str).str.lower().str.strip().map(pmap).fillna(0.0).values
            else:
                mapped[canon] = pd.to_numeric(raw_df[col], errors="coerce").values

    res = pd.DataFrame(mapped)
    res["tot_pkts"] = res["fwd_pkts"] + res["bwd_pkts"]
    res["tot_bytes"] = res["fwd_bytes"] + res["bwd_bytes"]
    res["flow_bytes_s"] = res["tot_bytes"] / np.maximum(res["flow_duration"], 1e-6)
    res["flow_pkts_s"] = res["tot_pkts"] / np.maximum(res["flow_duration"], 1e-6)
    res["label_binary"] = y_bin.values
    res = res.replace([np.inf, -np.inf], np.nan).dropna()

    rng = np.random.default_rng(2026)
    if len(res) > 100_000:
        idx0 = np.where(res["label_binary"].values == 0)[0]
        idx1 = np.where(res["label_binary"].values == 1)[0]
        n0 = int(round(100_000 * len(idx0) / len(res)))
        sel = np.concatenate([rng.choice(idx0, n0, replace=False), rng.choice(idx1, 100_000 - n0, replace=False)])
        rng.shuffle(sel)
        res = res.iloc[sel].reset_index(drop=True)

    res.to_parquet(os.path.join(OUT_DIR, "NSL_KDD.parquet"), index=False)
    print(f"✅ Kaydedildi: NSL_KDD.parquet | n={len(res)} | attack_rate={res['label_binary'].mean():.3f} | Dev_Overlap={res.shape[1]-1}/25")

ready_hos = sorted([os.path.basename(p).replace(".parquet", "") for p in glob.glob(os.path.join(OUT_DIR, "*.parquet"))])
print("\n📦 Hazır Hold-Out Veri Setleri:", ready_hos)

if len(ready_hos) == 4:
    print("\n🚀 4/4 Hold-Out hazır! Kilitli V4 Confirmatory Deneyi başlatılıyor...\n")
    subprocess.run(["python", "-u", "/kaggle/working/13_v4_confirmatory_experiment.py"], check=True)
    from IPython.display import FileLink, display
    display(FileLink(r"v4_holdout_52pairs_results.csv"))
  16:
import os, glob, subprocess
import numpy as np
import pandas as pd

OUT_DIR = "/kaggle/working/holdout_clean_parquet"
NSL_KDD_COLS = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment",
    "urgent","hot","num_failed_logins","logged_in","num_compromised","root_shell","su_attempted",
    "num_root","num_file_creations","num_shells","num_access_files","num_outbound_cmds",
    "is_host_login","is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
    "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate","srv_diff_host_rate",
    "dst_host_count","dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate",
    "dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"
]
EXACT_CANON_MAP = {
    "duration": "flow_duration", "protocol_type": "proto",
    "src_bytes": "fwd_bytes", "dst_bytes": "bwd_bytes",
    "count": "fwd_pkts", "srv_count": "bwd_pkts",
}

# Yalnızca kök dizindeki benzersiz dosyaları al (nsl-kdd/ alt kopyasını dışla) ve satır bazında tekilleştir
nsl_files = [
    f for f in sorted(glob.glob("/kaggle/input/**/nslkdd/*.txt", recursive=True))
    if os.path.basename(f).lower() in {"kddtrain+.txt", "kddtest+.txt"}
]
raw_df = pd.concat([pd.read_csv(fp, header=None, names=NSL_KDD_COLS, low_memory=False) for fp in nsl_files], ignore_index=True)
before_dedup = len(raw_df)
raw_df = raw_df.drop_duplicates().reset_index(drop=True)
print(f"🧹 NSL-KDD Tekilleştirme: {before_dedup} -> {len(raw_df)} benzersiz kayıt")

y_bin = (~raw_df["label"].astype(str).str.strip().str.lower().isin({"0", "benign", "normal"})).astype(int)
mapped = {
    canon: (raw_df[col].astype(str).str.lower().str.strip().map({"tcp": 6.0, "udp": 17.0, "icmp": 1.0}).fillna(0.0).values
            if canon == "proto" else pd.to_numeric(raw_df[col], errors="coerce").values)
    for col, canon in EXACT_CANON_MAP.items()
}
res = pd.DataFrame(mapped)
res["tot_pkts"] = res["fwd_pkts"] + res["bwd_pkts"]
res["tot_bytes"] = res["fwd_bytes"] + res["bwd_bytes"]
res["flow_bytes_s"] = res["tot_bytes"] / np.maximum(res["flow_duration"], 1e-6)
res["flow_pkts_s"] = res["tot_pkts"] / np.maximum(res["flow_duration"], 1e-6)
res["label_binary"] = y_bin.values
res = res.replace([np.inf, -np.inf], np.nan).dropna()

rng = np.random.default_rng(2026)
idx0, idx1 = np.where(res["label_binary"].values == 0)[0], np.where(res["label_binary"].values == 1)[0]
n0 = int(round(100_000 * len(idx0) / len(res)))
sel = np.concatenate([rng.choice(idx0, n0, replace=False), rng.choice(idx1, 100_000 - n0, replace=False)])
rng.shuffle(sel)
res = res.iloc[sel].reset_index(drop=True)
res.to_parquet(os.path.join(OUT_DIR, "NSL_KDD.parquet"), index=False)
print(f"✅ Tekilleştirilmiş NSL_KDD.parquet kaydedildi | n={len(res)} | attack_rate={res['label_binary'].mean():.3f}\n")

subprocess.run(["python", "-u", "/kaggle/working/13_v4_confirmatory_experiment.py"], check=True)
  17:
import os, zipfile
from IPython.display import FileLink, display

zip_path = "/kaggle/working/nids_v4_full_backup.zip"

with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, dirs, files in os.walk("/kaggle/working"):
        for f in files:
            full_path = os.path.join(root, f)
            # Kendisini ve çok büyük geçici arşivleri hariç tut
            if full_path == zip_path or f.endswith(".zip"):
                continue
            rel_path = os.path.relpath(full_path, "/kaggle/working")
            zf.write(full_path, rel_path)

size_mb = os.path.getsize(zip_path) / (1024 * 1024)
print(f"✅ Yedek arşivi hazır: {zip_path} ({size_mb:.2f} MB)")
display(FileLink("nids_v4_full_backup.zip"))
  18:
import os, json, zipfile
from IPython.display import FileLink, display

# 1. Mevcut oturumdaki tüm hücre çıktılarını (Out sözlüğü) düz metin olarak kaydet
out_txt_path = "/kaggle/working/session_outputs_log.txt"
with open(out_txt_path, "w", encoding="utf-8") as f:
    for cell_num, val in sorted(Out.items()):
        f.write(f"=== CELL [{cell_num}] OUTPUT ===\n{repr(val)}\n\n")

# 2. Kod geçmişini kaydet
%history -g -f /kaggle/working/session_code_history.py

# 3. Tüm çalışma dosyalarını (CSV, PY, TXT, MD) tek ZIP dosyasında topla
zip_path = "/kaggle/working/kaggle_full_output_backup.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, dirs, files in os.walk("/kaggle/working"):
        for fname in files:
            fpath = os.path.join(root, fname)
            if fpath == zip_path or fname.endswith(".zip"):
                continue
            zf.write(fpath, os.path.relpath(fpath, "/kaggle/working"))

print(f"✅ Yedek paketi hazır ({os.path.getsize(zip_path)/1024:.1f} KB):")
display(FileLink("kaggle_full_output_backup.zip"))
