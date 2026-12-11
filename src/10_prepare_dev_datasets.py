import os
import re
import glob
import shutil
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SEED = 2026
MAX_ROWS = 100_000
RAW_ROOT = "./data/raw_dev"
OUT_DIR = "./data/dev_clean_parquet"
AUDIT_CSV = "./outputs/dev_schema_and_leakage_audit.csv"

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(AUDIT_CSV), exist_ok=True)

DEV_CANDIDATES = {
    "BoT_IoT": ["bot_iot", "bot-iot", "botiot"],
    "CICIDS2017": ["cicids2017", "ids2017", "ids-2017"],
    "CICIoT2023": ["ciciot2023", "iot2023", "iot-2023"],
    "CIDDS_001": ["cidds_001", "cidds-001", "cidds001"],
    "CSE_CIC_IDS2018": ["cse_cic_ids2018", "ids2018", "ids-2018"],
    "CTU_13": ["ctu_13", "ctu-13", "ctu13"],
    "Edge_IIoTset": ["edge_iiot", "edge-iiot", "edgeiiot"],
    "HIKARI_2021": ["hikari"],
    "TON_IoT": ["ton_iot", "ton-iot", "toniot"],
    "UNSW_NB15": ["unsw_nb15", "unsw-nb15", "unswnb15"],
}

FORBIDDEN_DERIVATIVES = ["nf-bot", "nf-ton", "nf-unsw", "nf-cse", "nf-uq", "nf-v2", "nf_v2"]

CANONICAL_25 = {
    "ack_cnt", "bwd_bytes", "bwd_pkts", "dst_port_iana", "fin_cnt",
    "flow_bytes_s", "flow_duration", "flow_pkts_s", "fwd_bytes", "fwd_pkts",
    "iat_max", "iat_mean", "iat_min", "iat_std", "pkt_len_max",
    "pkt_len_mean", "pkt_len_min", "pkt_len_std", "proto", "psh_cnt",
    "rst_cnt", "syn_cnt", "tot_bytes", "tot_pkts", "urg_cnt",
}

LEAKAGE_PATTERNS = [
    r"(^|_)(src|dst|source|dest|destination)?_?(ip|addr|address|mac|host|port|sport|dport)($|_)",
    r"(^|_)(flow_?id|id|index|unnamed|uid|session_?id)($|_)",
    r"(^|_)(time|timestamp|date|start_?time|end_?time|stime|ltime)($|_)",
    r"(^|_)(ttl|sttl|dttl|hop)($|_)",
    r"(^|_)(attack_?cat|subcategory|sub_?label|family|type)($|_)",
]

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


def is_leakage_col(col_name: str) -> bool:
    c = col_name.strip().lower()
    if c == "dst_port_iana":
        return False
    return any(re.search(pat, c) for pat in LEAKAGE_PATTERNS)


def infer_binary_label(df: pd.DataFrame) -> np.ndarray:
    label_candidates = [
        c for c in df.columns
        if c.strip().lower() in {"label", "labels", "class", "attack", "target", "is_attack", "traffic_type", "category"}
    ]
    if not label_candidates:
        label_candidates = [df.columns[-1]]
    s = df[label_candidates[0]]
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
        canon = EXACT_CANON_MAP.get(key)
        if canon and canon not in mapped:
            if canon == "proto" and not pd.api.types.is_numeric_dtype(df[col]):
                pmap = {"tcp": 6.0, "udp": 17.0, "icmp": 1.0}
                vals = df[col].astype(str).str.lower().str.strip().map(pmap).fillna(0.0).values
            else:
                vals = pd.to_numeric(df[col], errors="coerce").values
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
    return res


def main():
    all_input_files = []
    for f in glob.glob(os.path.join(RAW_ROOT, "**", "*"), recursive=True):
        if os.path.isfile(f) and f.lower().endswith((".csv", ".txt", ".parquet", ".arff")):
            low = f.lower()
            if any(bad in low for bad in FORBIDDEN_DERIVATIVES):
                continue
            if "holdout_clean_parquet" in low or "dev_clean_parquet" in low:
                continue
            all_input_files.append(f)

    audit_rows = []
    for dev_name, keywords in DEV_CANDIDATES.items():
        matched_files = [f for f in all_input_files if any(kw in f.lower() for kw in keywords)]
        if not matched_files:
            print(f"[SKIP] No raw files found for {dev_name} under {RAW_ROOT}")
            continue

        dfs = []
        per_file_cap = max(25_000, int(300_000 / max(1, len(matched_files))))
        for fp in sorted(matched_files)[:12]:
            try:
                if fp.lower().endswith(".parquet"):
                    tmp = pd.read_parquet(fp)
                else:
                    tmp = pd.read_csv(fp, low_memory=False, nrows=per_file_cap)
                dfs.append(tmp)
            except Exception as exc:
                print(f"  [WARN] Skipped {os.path.basename(fp)}: {exc}")

        if not dfs:
            continue

        raw_df = pd.concat(dfs, ignore_index=True)
        y_bin = infer_binary_label(raw_df)
        X_canon = map_to_canonical_25(raw_df)
        X_canon["label_binary"] = y_bin
        X_canon = X_canon.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

        rng = np.random.default_rng(SEED)
        if len(X_canon) > MAX_ROWS:
            idx0 = np.where(X_canon["label_binary"].values == 0)[0]
            idx1 = np.where(X_canon["label_binary"].values == 1)[0]
            r0 = len(idx0) / len(X_canon)
            n0 = max(500, min(len(idx0), int(round(MAX_ROWS * r0))))
            n1 = max(500, min(len(idx1), MAX_ROWS - n0))
            sel = np.concatenate([
                rng.choice(idx0, size=n0, replace=False),
                rng.choice(idx1, size=n1, replace=False),
            ])
            rng.shuffle(sel)
            X_canon = X_canon.iloc[sel].reset_index(drop=True)

        feat_cols = sorted([c for c in X_canon.columns if c != "label_binary"])
        leak_found = [c for c in feat_cols if is_leakage_col(c)]
        overlap = len(set(feat_cols).intersection(CANONICAL_25))
        status = "PASS" if (len(leak_found) == 0 and overlap >= 6 and X_canon["label_binary"].nunique() == 2) else "FAIL"

        out_pq = os.path.join(OUT_DIR, f"{dev_name}.parquet")
        X_canon.to_parquet(out_pq, index=False)

        audit_rows.append({
            "Dataset": dev_name,
            "Clean_Rows": len(X_canon),
            "Attack_Rate": round(float(X_canon["label_binary"].mean()), 4),
            "Canonical_Overlap": overlap,
            "Leakage_Cols": len(leak_found),
            "Status": status,
            "Features": ", ".join(feat_cols),
        })
        print(f"[OK] {dev_name}.parquet | rows={len(X_canon)} | attack_rate={X_canon['label_binary'].mean():.3f} | features={overlap}/25 | {status}")

    df_audit = pd.DataFrame(audit_rows)
    df_audit.to_csv(AUDIT_CSV, index=False)
    shutil.make_archive("./data/dev_clean_parquet", "zip", OUT_DIR)
    print(f"\nSaved audit report to {AUDIT_CSV}")


if __name__ == "__main__":
    main()
