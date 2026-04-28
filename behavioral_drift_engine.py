import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

IDENTITY_FEATURES = ["mean_sent", "std_sent", "mean_recv", "std_recv", "avg_amount", "max_amount", "night_ratio", "weekend_ratio", "unique_cp", "branch_div", "near_thresh_ratio", "round_ratio", "recv_sent_ratio", "velocity"]

def _build_profile(acc_df: pd.DataFrame, all_accounts: list, account_id: str) -> np.ndarray:
    if len(acc_df) == 0: return np.zeros(len(IDENTITY_FEATURES))
    sent, recv = acc_df[acc_df["sender_account"] == account_id], acc_df[acc_df["receiver_account"] == account_id]
    all_amounts = acc_df["amount"].values

    mean_sent = float(sent["amount"].mean()) if len(sent) > 0 else 0.0
    std_sent = float(sent["amount"].std()) if len(sent) > 1 else 0.0
    mean_recv = float(recv["amount"].mean()) if len(recv) > 0 else 0.0
    std_recv = float(recv["amount"].std()) if len(recv) > 1 else 0.0
    avg_amount = float(np.mean(all_amounts)) if len(all_amounts) > 0 else 0.0
    max_amount = float(np.max(all_amounts)) if len(all_amounts) > 0 else 0.0

    ts = pd.to_datetime(acc_df["timestamp"])
    hours = ts.dt.hour.values
    night_ratio = float(np.mean((hours >= 0) & (hours < 6)))
    weekend_ratio = float(np.mean(ts.dt.dayofweek.values >= 5))

    sent_cp = set(sent["receiver_account"].tolist()) if len(sent) > 0 else set()
    recv_cp = set(recv["sender_account"].tolist()) if len(recv) > 0 else set()
    unique_cp = float(len(sent_cp | recv_cp))

    branch_div = float(len(acc_df["branch_id"].dropna().unique()) / max(len(acc_df), 1))
    near_thresh_ratio = float(((acc_df["amount"] >= 47000) & (acc_df["amount"] <= 49999)).mean())
    round_ratio = float((acc_df["amount"] % 1000 < 1).mean())
    recv_sent_ratio = float(np.log1p((recv["amount"].sum() if len(recv) > 0 else 0.0) / max((sent["amount"].sum() if len(sent) > 0 else 1.0), 1.0)))

    velocity = 999.0
    if len(ts) > 1:
        sorted_ts = sorted(ts)
        velocity = float(np.mean([(sorted_ts[i+1] - sorted_ts[i]).total_seconds() / 3600 for i in range(len(sorted_ts)-1)]))

    return np.array([np.log1p(mean_sent), np.log1p(std_sent), np.log1p(mean_recv), np.log1p(std_recv), np.log1p(avg_amount), np.log1p(max_amount), night_ratio, weekend_ratio, np.log1p(unique_cp), branch_div, near_thresh_ratio, round_ratio, recv_sent_ratio, np.log1p(velocity)], dtype=np.float32)

def compute_identity_drift(txn_df: pd.DataFrame) -> pd.DataFrame:
    df = txn_df.copy().sort_values("timestamp")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    all_accounts = list(set(df["sender_account"].tolist() + df["receiver_account"].tolist()))
    rows, historical_vecs, recent_vecs, account_list = [], [], [], []

    for acc in all_accounts:
        acc_df = df[(df["sender_account"] == acc) | (df["receiver_account"] == acc)].sort_values("timestamp").reset_index(drop=True)
        if len(acc_df) < 4: continue
        split = int(len(acc_df) * 0.6)
        historical_vecs.append(_build_profile(acc_df.iloc[:split], all_accounts, acc))
        recent_vecs.append(_build_profile(acc_df.iloc[split:], all_accounts, acc))
        account_list.append(acc)

    if not account_list: return pd.DataFrame()
    hist_matrix, rec_matrix = np.array(historical_vecs), np.array(recent_vecs)
    drift_scores = []

    for i in range(len(account_list)):
        h, r = hist_matrix[i].reshape(1, -1), rec_matrix[i].reshape(1, -1)
        if np.linalg.norm(h) < 1e-9 or np.linalg.norm(r) < 1e-9: drift_scores.append(0.0)
        else: drift_scores.append(round(1.0 - max(0.0, min(1.0, float(cosine_similarity(h, r)[0][0]))), 4))

    drift_arr = np.array(drift_scores)
    z_scores = (drift_arr - drift_arr.mean()) / (drift_arr.std() + 1e-9)

    for i, acc in enumerate(account_list):
        delta = rec_matrix[i] - hist_matrix[i]
        drift = drift_scores[i]
        drift_level = "CRITICAL" if drift > 0.6 else "HIGH" if drift > 0.4 else "MEDIUM" if drift > 0.2 else "LOW"
        feature_deltas = {IDENTITY_FEATURES[j]: float(delta[j]) for j in range(len(IDENTITY_FEATURES))}
        top_driver = max(feature_deltas, key=lambda k: abs(feature_deltas[k]))

        behavior_change = []
        if delta[12] > 0.5: behavior_change.append("MULE_PATTERN: Inflow >> Outflow")
        if delta[6] > 0.2: behavior_change.append("NIGHT_ACTIVITY_SPIKE")
        if delta[10] > 0.1: behavior_change.append("STRUCTURING_BEHAVIOR")
        if delta[13] < -1.0: behavior_change.append("VELOCITY_SPIKE")
        if delta[8] > 0.5: behavior_change.append("COUNTERPARTY_EXPLOSION")

        rows.append({"account_id": acc, "drift_score": drift, "drift_z_score": round(float(z_scores[i]), 3), "drift_level": drift_level, "primary_driver": top_driver, "behavior_flags": "; ".join(behavior_change) if behavior_change else "None", "drift_explanation": f"Drift: {drift:.3f} | Primary: {top_driver}" + (" | Flags: " + ", ".join(behavior_change) if behavior_change else "")})

    return pd.DataFrame(rows).sort_values("drift_score", ascending=False).reset_index(drop=True)

def classify_behavior_archetype(txn_df: pd.DataFrame, drift_df: pd.DataFrame, customers_df: pd.DataFrame) -> pd.DataFrame:
    if len(drift_df) == 0: return drift_df
    result = drift_df.copy()
    result["archetype"] = "NORMAL"
    cust_map = customers_df.set_index("account_id")["profession"].to_dict() if customers_df is not None and len(customers_df) > 0 else {}
    df = txn_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    for idx, row in result.iterrows():
        acc, flags = row["account_id"], row["behavior_flags"]
        profession = cust_map.get(acc, "Unknown")
        if "MULE_PATTERN" in flags and profession == "Salaried": result.at[idx, "archetype"] = "SALARY_TO_MULE"
        elif "VELOCITY_SPIKE" in flags or "COUNTERPARTY_EXPLOSION" in flags:
            acc_df = df[(df["sender_account"] == acc) | (df["receiver_account"] == acc)].sort_values("timestamp")
            if len(acc_df) > 2:
                ts_list = acc_df["timestamp"].tolist()
                gaps = [(ts_list[i+1]-ts_list[i]).days for i in range(len(ts_list)-1)]
                result.at[idx, "archetype"] = "DORMANT_ACTIVATED" if max(gaps) > 180 else "HYPERACTIVE"
        elif "STRUCTURING_BEHAVIOR" in flags: result.at[idx, "archetype"] = "STRUCTURING_SHIFT"
        elif row["drift_score"] > 0.4: result.at[idx, "archetype"] = "IDENTITY_SHIFTED"
    return result

def run_drift_engine(txn_df: pd.DataFrame, customers_df: pd.DataFrame = None) -> pd.DataFrame:
    drift_df = compute_identity_drift(txn_df)
    if len(drift_df) > 0: drift_df = classify_behavior_archetype(txn_df, drift_df, customers_df)
    return drift_df