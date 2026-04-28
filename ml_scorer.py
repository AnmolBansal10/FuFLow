import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def engineer_features(txn_df: pd.DataFrame) -> pd.DataFrame:
    df = txn_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    df["is_night"] = ((df["hour"] >= 0) & (df["hour"] < 6)).astype(int)
    df["is_near50k"] = ((df["amount"] >= 47_000) & (df["amount"] <= 49_999)).astype(int)

    all_accounts = list(set(df["sender_account"].tolist() + df["receiver_account"].tolist()))
    sent = df.groupby("sender_account")
    recv = df.groupby("receiver_account")

    feat = pd.DataFrame(index=all_accounts)
    feat.index.name = "account_id"

    series_list = [
        sent.size().rename("sent_count"), sent["amount"].sum().rename("sent_total"),
        sent["amount"].mean().rename("sent_avg"), sent["amount"].max().rename("sent_max"),
        sent["amount"].std().fillna(0).rename("sent_std"), sent["receiver_account"].nunique().rename("sent_unique_recv"),
        sent["is_night"].sum().rename("sent_night"), sent["is_near50k"].sum().rename("sent_near50k"),
        recv.size().rename("recv_count"), recv["amount"].sum().rename("recv_total"),
        recv["amount"].mean().rename("recv_avg"), recv["amount"].max().rename("recv_max"),
        recv["sender_account"].nunique().rename("recv_unique_senders")
    ]
    for s in series_list: feat = feat.join(s, how="left")

    results = {}
    for acc in all_accounts:
        acc_df = df[(df["sender_account"] == acc) | (df["receiver_account"] == acc)].sort_values("timestamp")
        if len(acc_df) < 2: results[acc] = 0; continue
        timestamps = acc_df["timestamp"].tolist()
        gaps = [(timestamps[i+1] - timestamps[i]).days for i in range(len(timestamps)-1)]
        results[acc] = max(gaps) if gaps else 0
    feat = feat.join(pd.Series(results, name="max_inactive_days"), how="left").fillna(0)

    feat["sent_recv_ratio"] = feat["sent_total"] / (feat["recv_total"] + 1)
    feat["network_spread"] = feat["sent_unique_recv"] + feat["recv_unique_senders"]
    feat["structuring_score"] = feat["sent_near50k"] / (feat["sent_count"] + 1)
    return feat.reset_index()

def train_isolation_forest(feat_df: pd.DataFrame) -> tuple:
    df = feat_df.copy()
    X = df[[c for c in df.columns if c not in ["account_id"]]].values
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("iso", IsolationForest(n_estimators=200, contamination=0.05, random_state=42, max_features=0.8, bootstrap=True))
    ])
    model.fit(X)
    raw_scores = model.decision_function(X)
    inverted = -raw_scores
    min_s, max_s = inverted.min(), inverted.max()
    ml_scores = (inverted - min_s) / (max_s - min_s) * 100 if max_s > min_s else np.zeros(len(inverted))
    df["ml_score"] = np.round(ml_scores, 2)
    df["ml_anomaly"] = (model.predict(X) == -1).astype(int)
    return df, model

def compute_risk_scores(feat_df: pd.DataFrame, flags_df: pd.DataFrame) -> pd.DataFrame:
    df = feat_df[["account_id", "ml_score", "ml_anomaly"]].copy()
    rule_map = flags_df.groupby("account_id")["fraud_type"].apply(list).to_dict() if len(flags_df) > 0 else {}
    weights = {"Circular Transaction": 30, "Dormant Activation": 25, "Layering": 20, "Structuring": 15}

    risk_scores, risk_levels, explanations, rule_flags_list = [], [], [], []
    for _, row in df.iterrows():
        acc, ml_s, ml_flag = row["account_id"], float(row["ml_score"]), int(row["ml_anomaly"])
        ml_contrib = min(ml_s * 0.5, 50)
        matched_rules = rule_map.get(acc, [])
        unique_rules = set(matched_rules)
        rule_contrib = sum(weights.get(r, 0) for r in matched_rules)
        bonus = 10 if len(unique_rules) >= 2 else 0

        final_score = round(min(ml_contrib + rule_contrib + bonus, 100), 1)
        level = "CRITICAL" if final_score >= 70 else "HIGH" if final_score >= 50 else "MEDIUM" if final_score >= 30 else "LOW"

        parts = []
        if ml_flag: parts.append(f"ML anomaly score {ml_s:.1f}/100")
        elif ml_s >= 40: parts.append(f"ML elevated score {ml_s:.1f}/100")
        for rule in unique_rules: parts.append(f"Rule: {rule}")

        risk_scores.append(final_score)
        risk_levels.append(level)
        explanations.append(" | ".join(parts) if parts else "No signals")
        rule_flags_list.append(", ".join(unique_rules) if unique_rules else "None")

    df["risk_score"] = risk_scores
    df["risk_level"] = risk_levels
    df["explanation"] = explanations
    df["rule_flags"] = rule_flags_list
    return df.sort_values("risk_score", ascending=False).reset_index(drop=True)

def run_ml_pipeline(txn_df: pd.DataFrame, flags_df: pd.DataFrame) -> tuple:
    feat_df = engineer_features(txn_df)
    feat_df, model = train_isolation_forest(feat_df)
    risk_df = compute_risk_scores(feat_df, flags_df)
    return risk_df, feat_df, model