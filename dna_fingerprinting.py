import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN, KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics.pairwise import cosine_similarity

ACCOUNT_TYPE_MAP = {"Savings": 0, "Current": 1, "OD": 2, "NRE": 3}

def _branch_to_num(branch_id: str) -> float:
    try: return int("".join(filter(str.isdigit, str(branch_id)))) / 50.0
    except Exception: return 0.5

def _transfer_velocity(df: pd.DataFrame) -> pd.Series:
    df = df.sort_values(["sender_account", "timestamp"])
    df["prev_ts"] = df.groupby("sender_account")["timestamp"].shift(1)
    df["velocity_hours"] = (df["timestamp"] - df["prev_ts"]).dt.total_seconds() / 3600
    df["velocity_hours"] = df["velocity_hours"].fillna(999.0).clip(0, 999)
    return 1.0 / (1.0 + np.log1p(df["velocity_hours"]))

def _route_repetition(df: pd.DataFrame) -> pd.Series:
    return np.log1p(df.groupby(["sender_account", "receiver_account"]).cumcount() + 1) / np.log1p(50)

def _amount_deviation(df: pd.DataFrame) -> pd.Series:
    sender_means = df.groupby("sender_account")["amount"].transform("mean")
    sender_stds = df.groupby("sender_account")["amount"].transform("std").fillna(1.0) + 1.0
    return ((df["amount"] - sender_means) / sender_stds).clip(-3, 3) / 6.0 + 0.5

def _frequency_signature(df: pd.DataFrame) -> pd.Series:
    df["week"] = pd.to_datetime(df["timestamp"]).dt.isocalendar().week
    weekly = df.groupby(["sender_account", "week"]).size().reset_index(name="wcount")
    freq = df["sender_account"].map(weekly.groupby("sender_account")["wcount"].mean().to_dict()).fillna(1.0)
    return np.log1p(freq) / np.log1p(50)

def build_dna_matrix(txn_df: pd.DataFrame) -> tuple:
    df = txn_df.copy().sort_values("timestamp").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["f_log_amount"] = np.log1p(df["amount"]) / np.log1p(2_000_000)
    df["f_amount_bucket"] = pd.qcut(df["amount"], q=10, labels=False, duplicates="drop").fillna(0) / 10.0
    hour = df["timestamp"].dt.hour
    df["f_hour_sin"], df["f_hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    dow = df["timestamp"].dt.dayofweek
    df["f_dow_sin"], df["f_dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    df["f_is_round"] = (df["amount"] % 1000 < 1).astype(float)
    df["f_near_threshold"] = ((df["amount"] >= 47000) & (df["amount"] <= 49999)).astype(float)
    df["f_branch"] = df["branch_id"].apply(_branch_to_num)
    df["f_acct_type"] = df["account_type"].map(ACCOUNT_TYPE_MAP).fillna(0) / 4.0
    df["f_velocity"] = _transfer_velocity(df).values
    df["f_route_rep"] = _route_repetition(df).values
    df["f_amount_dev"] = _amount_deviation(df).values
    df["f_freq_sig"] = _frequency_signature(df).values

    DNA_COLS = ["f_log_amount", "f_amount_bucket", "f_hour_sin", "f_hour_cos", "f_dow_sin", "f_dow_cos", "f_is_round", "f_near_threshold", "f_branch", "f_acct_type", "f_velocity", "f_route_rep", "f_amount_dev", "f_freq_sig"]
    return df[["txn_id", "sender_account", "receiver_account", "amount", "timestamp", "is_fraud", "fraud_type"] + DNA_COLS].copy(), DNA_COLS

def cluster_dna(dna_df: pd.DataFrame, dna_cols: list) -> tuple:
    X = dna_df[dna_cols].values.astype(np.float32)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    dna_df = dna_df.copy()
    dna_df["kmeans_cluster"] = KMeans(n_clusters=6, random_state=42, n_init=10).fit_predict(X_scaled)
    dna_df["dbscan_cluster"] = DBSCAN(eps=1.2, min_samples=3, n_jobs=-1).fit_predict(X_scaled)

    iso = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
    iso_pred = iso.fit_predict(X_scaled)
    inv_scores = -iso.decision_function(X_scaled)
    dna_df["dna_anomaly"] = (iso_pred == -1).astype(int)
    dna_df["dna_anomaly_score"] = np.round((inv_scores - inv_scores.min()) / (inv_scores.max() - inv_scores.min() + 1e-9), 4)
    return dna_df, scaler

def detect_dna_pattern_sharing(dna_df: pd.DataFrame) -> pd.DataFrame:
    clustered = dna_df[dna_df["dbscan_cluster"] >= 0].copy()
    rows = []
    for cluster_id, group in clustered.groupby("dbscan_cluster"):
        all_accounts = list(set(group["sender_account"].unique().tolist() + group["receiver_account"].unique().tolist()))
        if len(all_accounts) < 2: continue
        fraud_ratio = group["is_fraud"].mean()
        avg_score = group["dna_anomaly_score"].mean()
        label = "MULE_RING" if fraud_ratio > 0.3 else "SUSPICIOUS" if avg_score > 0.5 else "PATTERN"
        rows.append({"cluster_id": int(cluster_id), "accounts": all_accounts, "account_count": len(all_accounts), "txn_count": len(group), "avg_dna_score": round(float(avg_score), 4), "fraud_txn_ratio": round(float(fraud_ratio), 4), "cluster_label": label})
    return pd.DataFrame(rows).sort_values("avg_dna_score", ascending=False) if rows else pd.DataFrame()

def compute_dna_account_scores(dna_df: pd.DataFrame, pattern_clusters: pd.DataFrame) -> pd.DataFrame:
    all_accounts = list(set(dna_df["sender_account"].tolist() + dna_df["receiver_account"].tolist()))
    cluster_map = {}
    if len(pattern_clusters) > 0:
        for _, row in pattern_clusters.iterrows():
            for acc in row["accounts"]:
                if acc not in cluster_map: cluster_map[acc] = []
                cluster_map[acc].append({"cluster_id": row["cluster_id"], "label": row["cluster_label"], "avg_score": row["avg_dna_score"]})

    rows = []
    for acc in all_accounts:
        acc_txns = dna_df[(dna_df["sender_account"] == acc) | (dna_df["receiver_account"] == acc)]
        if len(acc_txns) == 0: continue

        anomaly_rate = float(acc_txns["dna_anomaly"].mean())
        avg_dna_score = float(acc_txns["dna_anomaly_score"].mean())
        near_thresh = float(acc_txns["f_near_threshold"].mean()) if "f_near_threshold" in acc_txns else 0.0
        round_ratio = float(acc_txns["f_is_round"].mean()) if "f_is_round" in acc_txns else 0.0
        clusters = cluster_map.get(acc, [])
        cluster_score = min(sum(c["avg_score"] for c in clusters) / max(len(clusters), 1) * len(clusters) * 0.2, 0.4)

        dna_score = round(float(np.clip(0.3*avg_dna_score + 0.2*anomaly_rate + 0.4*near_thresh + 0.1*round_ratio + 0.2*cluster_score, 0.0, 1.0)), 4)
        parts = []
        if anomaly_rate > 0.1: parts.append(f"{anomaly_rate*100:.0f}% anomalous DNA")
        if near_thresh > 0.1: parts.append(f"{near_thresh*100:.0f}% near-threshold txns")
        if clusters: parts.append(f"DNA cluster: {', '.join(set([c['label'] for c in clusters]))}")

        rows.append({"account_id": acc, "dna_fraud_score": dna_score, "anomaly_rate": round(anomaly_rate, 4), "avg_dna_anomaly_score": round(avg_dna_score, 4), "near_threshold_ratio": round(near_thresh, 4), "round_amount_ratio": round(round_ratio, 4), "dna_cluster_membership": len(clusters), "dna_explanation": " | ".join(parts) if parts else "No signals"})

    return pd.DataFrame(rows).sort_values("dna_fraud_score", ascending=False).reset_index(drop=True)

def compute_dna_similarity_matrix(dna_df: pd.DataFrame, dna_cols: list, top_n: int = 30) -> pd.DataFrame:
    top_accounts = dna_df.groupby("sender_account")["dna_anomaly_score"].mean().nlargest(top_n).index.tolist()
    vectors, valid = [], []
    for acc in top_accounts:
        acc_dna = dna_df[dna_df["sender_account"] == acc][dna_cols]
        if len(acc_dna) > 0:
            vectors.append(acc_dna.mean().values)
            valid.append(acc)
    if len(vectors) < 2: return pd.DataFrame()
    return pd.DataFrame(cosine_similarity(np.array(vectors)), index=valid, columns=valid)

def run_dna_engine(txn_df: pd.DataFrame) -> tuple:
    dna_df, dna_cols = build_dna_matrix(txn_df)
    dna_df, scaler = cluster_dna(dna_df, dna_cols)
    pattern_clusters = detect_dna_pattern_sharing(dna_df)
    account_scores = compute_dna_account_scores(dna_df, pattern_clusters)
    sim_matrix = compute_dna_similarity_matrix(dna_df, dna_cols, top_n=20)
    return account_scores, dna_df, pattern_clusters, sim_matrix