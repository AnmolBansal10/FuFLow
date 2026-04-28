import numpy as np
import pandas as pd
from typing import Optional

DEFAULT_WEIGHTS = {"temporal": 0.20, "dna": 0.20, "drift": 0.20, "causal": 0.20, "multilayer": 0.20}

def merge_advanced_scores(temporal_df: pd.DataFrame, dna_df: pd.DataFrame, drift_df: pd.DataFrame, causal_df: pd.DataFrame, multilayer_df: pd.DataFrame, base_risk_df: pd.DataFrame, weights: dict = None) -> pd.DataFrame:
    w = {k: v / sum((weights or DEFAULT_WEIGHTS).values()) for k, v in (weights or DEFAULT_WEIGHTS).items()}
    all_accounts = list(base_risk_df["account_id"].unique())

    def _map(df, col): return dict(zip(df["account_id"], ((df[col] - df[col].min()) / (df[col].max() - df[col].min() + 1e-9)).round(4))) if df is not None and len(df) > 0 and col in df.columns else {}

    temporal_map, dna_map, drift_map, causal_map, ml_map = _map(temporal_df, "temporal_fraud_score"), _map(dna_df, "dna_fraud_score"), _map(drift_df, "drift_score"), _map(causal_df, "causal_influence_score"), _map(multilayer_df, "multilayer_anomaly_score")
    base_map = dict(zip(base_risk_df["account_id"], (base_risk_df["risk_score"] / 100.0).round(4)))
    expl_maps = {name: dict(zip(df["account_id"], df[col])) for name, df, col in [("drift", drift_df, "drift_explanation"), ("causal", causal_df, "causal_explanation"), ("multilayer", multilayer_df, "multilayer_explanation"), ("dna", dna_df, "dna_explanation")] if df is not None and len(df) > 0 and col in df.columns}

    rows = []
    for acc in all_accounts:
        base, temp, dna, drift, causal, ml = float(base_map.get(acc, 0.0)), float(temporal_map.get(acc, 0.0)), float(dna_map.get(acc, 0.0)), float(drift_map.get(acc, 0.0)), float(causal_map.get(acc, 0.0)), float(ml_map.get(acc, 0.0))
        final_score_100 = round(float(0.4 * base + 0.6 * (w["temporal"]*temp + w["dna"]*dna + w["drift"]*drift + w["causal"]*causal + w["multilayer"]*ml)) * 100, 1)
        level = "CRITICAL" if final_score_100 >= 70 else "HIGH" if final_score_100 >= 50 else "MEDIUM" if final_score_100 >= 30 else "LOW"

        contribs = {"Base Risk": round(0.4*base*100, 2), "Temporal": round(0.6*w["temporal"]*temp*100, 2), "DNA": round(0.6*w["dna"]*dna*100, 2), "Drift": round(0.6*w["drift"]*drift*100, 2), "Causal": round(0.6*w["causal"]*causal*100, 2), "MultiLayer": round(0.6*w["multilayer"]*ml*100, 2)}
        top_contrib = max(contribs, key=contribs.get)

        parts = [f"Final: {final_score_100:.1f}/100 [{level}]", f"Top driver: {top_contrib}"]
        for k in ["drift", "causal", "multilayer"]:
            if expl_maps.get(k, {}).get(acc): parts.append(f"{k.title()}: {expl_maps[k][acc][:60]}")

        rows.append({"account_id": acc, "base_risk_score": round(base*100, 1), "temporal_score": round(temp*100, 1), "dna_score": round(dna*100, 1), "drift_score": round(drift*100, 1), "causal_score": round(causal*100, 1), "multilayer_score": round(ml*100, 1), "final_advanced_score": final_score_100, "final_risk_level": level, "top_contributor": top_contrib, "explanation_summary": " || ".join(parts), "_contrib_base": contribs["Base Risk"], "_contrib_temporal": contribs["Temporal"], "_contrib_dna": contribs["DNA"], "_contrib_drift": contribs["Drift"], "_contrib_causal": contribs["Causal"], "_contrib_multilayer": contribs["MultiLayer"]})

    return pd.DataFrame(rows).sort_values("final_advanced_score", ascending=False).reset_index(drop=True)

class AdaptiveThresholdTuner:
    def __init__(self, initial_threshold: float = 60.0, learning_rate: float = 0.05, epsilon: float = 0.1):
        self.threshold, self.lr, self.epsilon, self.history, self.best_threshold, self.best_reward = initial_threshold, learning_rate, epsilon, [], initial_threshold, 0.0

    def compute_reward(self, unified_df: pd.DataFrame, txn_df: pd.DataFrame) -> float:
        fraud_accounts = set(txn_df[txn_df.get("is_fraud", pd.Series(0)) == 1]["sender_account"].tolist() + txn_df[txn_df.get("is_fraud", pd.Series(0)) == 1]["receiver_account"].tolist())
        flagged = unified_df[unified_df["final_advanced_score"] >= self.threshold]
        if len(flagged) == 0: return 0.0
        tp = sum(1 for acc in flagged["account_id"] if acc in fraud_accounts)
        return float((tp / len(flagged)) - max(0, 0.3 - tp / max(len(fraud_accounts), 1)))

    def step(self, unified_df: pd.DataFrame, txn_df: pd.DataFrame) -> float:
        import random
        reward = self.compute_reward(unified_df, txn_df)
        self.history.append({"threshold": self.threshold, "reward": reward})
        if reward > self.best_reward: self.best_reward, self.best_threshold = reward, self.threshold
        delta = random.choice([-5.0, -2.0, 0.0, 2.0, 5.0]) if random.random() < self.epsilon else np.sign(self.best_threshold - self.threshold) * 2.0
        self.threshold = float(np.clip(self.threshold + delta, 20.0, 90.0))
        return self.threshold

    def train(self, unified_df: pd.DataFrame, txn_df: pd.DataFrame, n_steps: int = 20) -> float:
        for _ in range(n_steps): self.step(unified_df, txn_df)
        return self.best_threshold

    def get_history_df(self) -> pd.DataFrame: return pd.DataFrame(self.history)

def compute_shap_approximation(unified_df: pd.DataFrame) -> pd.DataFrame:
    contrib_cols = {"Base Risk": "_contrib_base", "Temporal": "_contrib_temporal", "DNA": "_contrib_dna", "Drift": "_contrib_drift", "Causal": "_contrib_causal", "MultiLayer": "_contrib_multilayer"}
    rows = [{"account_id": row["account_id"], "feature": feature, "contribution": round(float(row[col]), 2), "contribution_pct": round(float(row[col]) / (row["final_advanced_score"] + 1e-9) * 100, 1)} for _, row in unified_df.iterrows() for feature, col in contrib_cols.items() if col in unified_df.columns]
    return pd.DataFrame(rows)

def simulate_streaming(txn_df: pd.DataFrame, unified_df: pd.DataFrame, threshold: float = 60.0, window_minutes: int = 60) -> pd.DataFrame:
    df = txn_df.copy().sort_values("timestamp").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    score_map, level_map = dict(zip(unified_df["account_id"], unified_df["final_advanced_score"])), dict(zip(unified_df["account_id"], unified_df["final_risk_level"]))

    alerts = [{"alert_time": row["timestamp"], "txn_id": row["txn_id"], "sender_account": row["sender_account"], "receiver_account": row["receiver_account"], "amount": row["amount"], "risk_score": sender_score, "risk_level": level_map.get(row["sender_account"], "UNKNOWN"), "is_fraud": row.get("is_fraud", 0), "fraud_type": row.get("fraud_type", None), "alert_type": "STREAM_FLAG"} for _, row in df.iterrows() if (sender_score := score_map.get(row["sender_account"], 0.0)) >= threshold]
    return pd.DataFrame(alerts)

def run_advanced_scorer(temporal_df: pd.DataFrame, dna_df: pd.DataFrame, drift_df: pd.DataFrame, causal_df: pd.DataFrame, multilayer_df: pd.DataFrame, base_risk_df: pd.DataFrame, txn_df: pd.DataFrame, weights: dict = None, run_rl: bool = True) -> tuple:
    unified_df = merge_advanced_scores(temporal_df, dna_df, drift_df, causal_df, multilayer_df, base_risk_df, weights)
    shap_df = compute_shap_approximation(unified_df)
    tuner = AdaptiveThresholdTuner(initial_threshold=60.0)
    optimal_threshold = tuner.train(unified_df, txn_df, n_steps=20) if run_rl else 60.0
    stream_alerts = simulate_streaming(txn_df, unified_df, threshold=optimal_threshold)
    return unified_df, shap_df, tuner, stream_alerts