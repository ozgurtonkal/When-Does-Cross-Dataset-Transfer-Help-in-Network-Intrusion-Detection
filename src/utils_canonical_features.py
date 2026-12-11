import re
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

CANONICAL_25 = [
    'ack_cnt', 'bwd_bytes', 'bwd_pkts', 'dst_port_iana', 'fin_cnt',
    'flow_bytes_s', 'flow_duration', 'flow_pkts_s', 'fwd_bytes', 'fwd_pkts',
    'iat_max', 'iat_mean', 'iat_min', 'iat_std', 'pkt_len_max',
    'pkt_len_mean', 'pkt_len_min', 'pkt_len_std', 'proto', 'psh_cnt',
    'rst_cnt', 'syn_cnt', 'tot_bytes', 'tot_pkts', 'urg_cnt'
]

LEAKAGE_PATTERNS = [
    r"(^|_)(src|dst|source|dest|destination)?_?(ip|addr|address|mac|host|port|sport|dport)($|_)",
    r"(^|_)(flow_?id|id|index|unnamed|uid|session_?id)($|_)",
    r"(^|_)(time|timestamp|date|start_?time|end_?time|stime|ltime)($|_)",
    r"(^|_)(ttl|sttl|dttl|hop)($|_)",
    r"(^|_)(attack_?cat|subcategory|sub_?label|family|type)($|_)"
]

def filter_leakage_columns(columns):
    clean = []
    for col in columns:
        c_low = col.lower()
        if any(re.search(pat, c_low) for pat in LEAKAGE_PATTERNS):
            continue
        if col in CANONICAL_25:
            clean.append(col)
    return sorted(clean)

def signed_log_modulus(X: np.ndarray) -> np.ndarray:
    return np.sign(X) * np.log1p(np.abs(X))

def fit_transform_source_target(X_src: np.ndarray, X_tgt: np.ndarray):
    X_src_t = signed_log_modulus(X_src)
    X_tgt_t = signed_log_modulus(X_tgt)
    scaler = RobustScaler()
    X_src_s = np.clip(scaler.fit_transform(X_src_t), -10.0, 10.0)
    X_tgt_s = np.clip(scaler.transform(X_tgt_t), -10.0, 10.0)
    return X_src_s, X_tgt_s, scaler
