import json
import os
import pandas as pd
from datetime import datetime

ACTIONS = {
    "CRITICAL": "IMMEDIATE — File STR with FIU-IND. Freeze account pending investigation.",
    "HIGH":     "URGENT — Enhanced due diligence. Request source of funds documentation.",
    "MEDIUM":   "FLAG — Review in next compliance cycle. Monitor for 30 days.",
    "LOW":      "MONITOR — Standard AML monitoring. No immediate action required.",
}

def _transaction_summary(account_id: str, txn_df: pd.DataFrame) -> dict:
    sent = txn_df[txn_df["sender_account"] == account_id]
    recv = txn_df[txn_df["receiver_account"] == account_id]
    all_acc = pd.concat([sent, recv], ignore_index=True)
    if all_acc.empty: return {}
    ts = pd.to_datetime(all_acc["timestamp"])
    return {
        "total_transactions": len(all_acc),
        "total_sent": float(sent["amount"].sum()) if len(sent) > 0 else 0.0,
        "total_received": float(recv["amount"].sum()) if len(recv) > 0 else 0.0,
        "unique_counterparties": int(pd.concat([sent["receiver_account"], recv["sender_account"]]).nunique()),
        "date_first": ts.min().strftime("%Y-%m-%d") if not ts.empty else "N/A",
        "date_last": ts.max().strftime("%Y-%m-%d") if not ts.empty else "N/A",
    }

def generate_report(txn_df, customers_df, flags_df, risk_df, output_dir=".", min_risk_level="MEDIUM"):
    os.makedirs(output_dir, exist_ok=True)

    include_levels = ["MEDIUM", "HIGH", "CRITICAL"]
    if min_risk_level == "HIGH": include_levels = ["HIGH", "CRITICAL"]
    if min_risk_level == "CRITICAL": include_levels = ["CRITICAL"]

    flagged = risk_df[risk_df["risk_level"].isin(include_levels)].copy()

    cust_map = {}
    if customers_df is not None and len(customers_df) > 0:
        for _, row in customers_df.iterrows():
            cust_map[row["account_id"]] = row.to_dict()

    flagged_entries = []
    for _, row in flagged.iterrows():
        acc = row["account_id"]
        level = row["risk_level"]
        cust = cust_map.get(acc, {})
        txn_summary = _transaction_summary(acc, txn_df)

        flagged_entries.append({
            "account_id": acc,
            "risk_score": float(row["risk_score"]),
            "risk_level": level,
            "rule_flags": row["rule_flags"],
            "explanation": row["explanation"],
            "recommended_action": ACTIONS.get(level, ""),
            "ml_anomaly_score": float(row.get("ml_score", 0)),
            "customer_profile": cust,
            "transaction_summary": txn_summary,
        })

    flagged_entries.sort(key=lambda x: x["risk_score"], reverse=True)

    pattern_counts = {}
    if len(flags_df) > 0:
        for pt, cnt in flags_df["fraud_type"].value_counts().items():
            pattern_counts[pt] = int(cnt)

    ts_range = {}
    if len(txn_df) > 0:
        txn_df_ts = pd.to_datetime(txn_df["timestamp"])
        ts_range = {
            "from": txn_df_ts.min().strftime("%Y-%m-%d"),
            "to": txn_df_ts.max().strftime("%Y-%m-%d"),
        }

    report = {
        "report_metadata": {
            "generated_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
            "system": "Fund Flow Tracking System",
            "version": "1.0.0",
            "total_txns_analyzed": int(len(txn_df)),
            "total_accounts_analyzed": int(risk_df["account_id"].nunique()),
            "date_range": ts_range,
        },
        "summary": {
            "critical_accounts": int((risk_df["risk_level"] == "CRITICAL").sum()),
            "high_accounts": int((risk_df["risk_level"] == "HIGH").sum()),
            "medium_accounts": int((risk_df["risk_level"] == "MEDIUM").sum()),
            "low_accounts": int((risk_df["risk_level"] == "LOW").sum()),
            "total_flagged_accounts": int(len(flagged_entries)),
            "total_rule_flags": int(len(flags_df)),
            "fraud_patterns": pattern_counts,
        },
        "flagged_accounts": flagged_entries,
    }

    json_path = os.path.join(output_dir, "fraud_report_fiu.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    csv_path = os.path.join(output_dir, "fraud_report.csv")
    pd.DataFrame([{
        "account_id": e["account_id"],
        "risk_score": e["risk_score"],
        "risk_level": e["risk_level"],
        "explanation": e["explanation"]
    } for e in flagged_entries]).to_csv(csv_path, index=False)

    return report