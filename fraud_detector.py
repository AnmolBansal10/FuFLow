import pandas as pd
import numpy as np
import networkx as nx
from datetime import timedelta

def detect_circular(G: nx.MultiDiGraph, min_cycle_length: int = 3) -> list:
    flags = []
    DG = nx.DiGraph(G)
    try:
        cycles = []
        for c in nx.simple_cycles(DG):
            if len(c) >= min_cycle_length: cycles.append(c)
            if len(cycles) >= 500: break
    except Exception: cycles = []
    flagged_accounts = set()
    cycle_map = {}
    for cycle in cycles:
        for acc in cycle:
            if acc not in cycle_map: cycle_map[acc] = []
            cycle_map[acc].append(cycle)
    for acc, acc_cycles in cycle_map.items():
        if acc in flagged_accounts: continue
        flagged_accounts.add(acc)
        longest = max(acc_cycles, key=len)
        flags.append({
            "account_id": acc, "fraud_type": "Circular Transaction", "severity": "HIGH",
            "detail": f"Account participates in {len(acc_cycles)} circular loop(s). Longest ring: {len(longest)} accounts.",
            "rule": f"Cycle length >= {min_cycle_length}",
        })
    return flags

def detect_layering(txn_df: pd.DataFrame, hop_threshold: int = 3, window_hours: int = 24) -> list:
    flags = []
    df = txn_df.copy().sort_values("timestamp")
    for sender, group in df.groupby("sender_account"):
        group = group.sort_values("timestamp").reset_index(drop=True)
        n = len(group)
        if n < hop_threshold: continue
        for i in range(n - hop_threshold + 1):
            window = group.iloc[i: i + hop_threshold]
            time_diff = (window["timestamp"].iloc[-1] - window["timestamp"].iloc[0]).total_seconds() / 3600
            unique_receivers = window["receiver_account"].nunique()
            if time_diff <= window_hours and unique_receivers >= (hop_threshold - 1):
                flags.append({
                    "account_id": sender, "fraud_type": "Layering", "severity": "HIGH",
                    "detail": f"{hop_threshold} txns in {time_diff:.1f}h to {unique_receivers} unique accounts",
                    "rule": f">= {hop_threshold} hops to >= {hop_threshold - 1} unique receivers within {window_hours}h",
                })
                break
    seen, deduped = set(), []
    for f in flags:
        if f["account_id"] not in seen:
            seen.add(f["account_id"])
            deduped.append(f)
    return deduped

def detect_structuring(txn_df: pd.DataFrame, threshold: float = 50_000, tolerance: float = 0.06, min_count: int = 3) -> list:
    lower, upper = threshold * (1 - tolerance), threshold - 1
    near_threshold = txn_df[(txn_df["amount"] >= lower) & (txn_df["amount"] <= upper)].copy()
    flags = []
    for sender, group in near_threshold.groupby("sender_account"):
        count = len(group)
        if count >= min_count:
            flags.append({
                "account_id": sender, "fraud_type": "Structuring",
                "severity": "HIGH" if count >= 6 else "MEDIUM",
                "detail": f"{count} transactions between ₹{lower:,.0f}–₹{upper:,.0f}",
                "rule": f">= {min_count} txns within {tolerance*100:.0f}% of ₹{threshold:,.0f} threshold",
            })
    return flags

def detect_dormant(txn_df: pd.DataFrame, dormant_months: int = 6, high_value_threshold: float = 100_000) -> list:
    flags = []
    min_gap_days = dormant_months * 30
    df = txn_df.copy()
    all_accounts = set(df["sender_account"].tolist() + df["receiver_account"].tolist())
    for acc in all_accounts:
        acc_txns = df[(df["sender_account"] == acc) | (df["receiver_account"] == acc)].sort_values("timestamp").reset_index(drop=True)
        if len(acc_txns) < 2: continue
        timestamps, amounts = acc_txns["timestamp"].tolist(), acc_txns["amount"].tolist()
        for i in range(1, len(timestamps)):
            gap_days = (timestamps[i] - timestamps[i - 1]).days
            if gap_days >= min_gap_days and amounts[i] >= high_value_threshold:
                flags.append({
                    "account_id": acc, "fraud_type": "Dormant Activation", "severity": "HIGH",
                    "detail": f"Account inactive for {gap_days} days, then transacted ₹{amounts[i]:,.0f}",
                    "rule": f"Inactivity >= {dormant_months} months AND activating txn >= ₹{high_value_threshold:,.0f}",
                })
                break
    seen, deduped = set(), []
    for f in flags:
        if f["account_id"] not in seen:
            seen.add(f["account_id"])
            deduped.append(f)
    return deduped

def run_all_detectors(G: nx.MultiDiGraph, txn_df: pd.DataFrame) -> pd.DataFrame:
    all_flags = detect_circular(G) + detect_layering(txn_df) + detect_structuring(txn_df) + detect_dormant(txn_df)
    if not all_flags: return pd.DataFrame(columns=["account_id", "fraud_type", "severity", "detail", "rule"])
    flags_df = pd.DataFrame(all_flags).drop_duplicates(subset=["account_id", "fraud_type"]).reset_index(drop=True)
    return flags_df