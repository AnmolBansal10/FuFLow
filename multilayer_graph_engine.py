import numpy as np
import pandas as pd
import networkx as nx
import random, string
from collections import defaultdict

CHANNELS = ["NEFT", "IMPS", "UPI", "RTGS"]

def assign_devices(accounts: list, n_devices: int = None, sharing_rate: float = 0.15) -> dict:
    random.seed(99)
    n = len(accounts)
    if n_devices is None: n_devices = max(int(n * 0.85), n // 2)
    device_ids = list(set(["DEV" + "".join(random.choices(string.digits, k=6)) for _ in range(n_devices)]))
    while len(device_ids) < n_devices: device_ids.append("DEV" + "".join(random.choices(string.digits, k=6)))
    device_ids = device_ids[:n_devices]

    account_device_map = {acc: [device_ids[i % n_devices]] for i, acc in enumerate(accounts)}
    shared_candidates = random.sample(accounts, min(int(n * sharing_rate) * 2, n))
    shared_device = "DEV_SHARED_" + "".join(random.choices(string.digits, k=4))

    for i in range(0, min(int(n * sharing_rate) * 2, len(shared_candidates)), 2):
        if i + 1 < len(shared_candidates):
            account_device_map[shared_candidates[i]].append(shared_device)
            account_device_map[shared_candidates[i + 1]].append(shared_device)
    return account_device_map

def assign_channels(txn_df: pd.DataFrame) -> pd.DataFrame:
    random.seed(42)
    df = txn_df.copy()
    df["channel"] = [random.choices(CHANNELS, weights=[0.1, 0.5, 0.3, 0.1], k=1)[0] if row.get("is_fraud", 0) == 1 else random.choices(CHANNELS, weights=[0.3, 0.3, 0.3, 0.1], k=1)[0] for _, row in df.iterrows()]
    return df

def build_multilayer_graph(txn_df: pd.DataFrame, customers_df: pd.DataFrame, account_device_map: dict) -> dict:
    df = txn_df.copy()
    G_acct = nx.DiGraph()
    for _, row in df.iterrows(): G_acct.add_edge(row["sender_account"], row["receiver_account"], weight=float(row["amount"]), is_fraud=int(row.get("is_fraud", 0)))

    G_device = nx.Graph()
    for acc, devices in account_device_map.items():
        for dev in devices: G_device.add_edge(acc, dev, layer="device")

    G_branch = nx.Graph()
    if "branch_id" in df.columns:
        for _, row in df.iterrows(): G_branch.add_edge(row["sender_account"], row["branch_id"], layer="branch")
    if customers_df is not None and "branch_id" in customers_df.columns:
        for _, row in customers_df.iterrows(): G_branch.add_edge(row["account_id"], row["branch_id"], layer="branch")

    G_channel = nx.Graph()
    if "channel" in df.columns:
        for _, row in df.iterrows(): G_channel.add_edge(row["sender_account"], row["channel"], layer="channel")

    return {"account": G_acct, "device": G_device, "branch": G_branch, "channel": G_channel}

def detect_device_collusion(layers: dict, account_device_map: dict) -> pd.DataFrame:
    device_account_map = defaultdict(list)
    for acc, devices in account_device_map.items():
        for dev in devices: device_account_map[dev].append(acc)
    rows = [{"device_id": dev, "shared_accounts": accs, "account_count": len(accs), "collusion_severity": "HIGH" if len(accs) >= 4 else "MEDIUM"} for dev, accs in device_account_map.items() if len(accs) >= 2]
    return pd.DataFrame(rows).sort_values("account_count", ascending=False) if rows else pd.DataFrame()

def detect_branch_clusters(layers: dict, risk_df: pd.DataFrame) -> pd.DataFrame:
    G_branch, risk_map = layers["branch"], dict(zip(risk_df["account_id"], risk_df["risk_score"] / 100.0))
    rows = []
    for node in G_branch.nodes():
        if not str(node).startswith("BR"): continue
        connected_accounts = list(G_branch.neighbors(node))
        if len(connected_accounts) < 2: continue
        risk_scores = [risk_map.get(acc, 0.0) for acc in connected_accounts]
        avg_risk = float(np.mean(risk_scores))
        high_risk_count = sum(1 for r in risk_scores if r > 0.5)
        if high_risk_count >= 2 or avg_risk > 0.4: rows.append({"branch_id": node, "account_count": len(connected_accounts), "avg_risk": round(avg_risk, 4), "high_risk_accounts": high_risk_count, "flag": "BRANCH_CLUSTER" if avg_risk > 0.5 else "ELEVATED_BRANCH"})
    return pd.DataFrame(rows).sort_values("avg_risk", ascending=False) if rows else pd.DataFrame()

def detect_channel_switching(txn_df: pd.DataFrame) -> pd.DataFrame:
    if "channel" not in txn_df.columns: return pd.DataFrame()
    df = txn_df.copy().sort_values(["sender_account", "timestamp"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    rows = []

    for acc, group in df.groupby("sender_account"):
        if len(group) < 3: continue
        channels, ts = group["channel"].tolist(), group["timestamp"].tolist()
        channel_counts = pd.Series(channels).value_counts(normalize=True)
        normalized_entropy = float(-sum(p * np.log2(p + 1e-9) for p in channel_counts.values)) / np.log2(len(CHANNELS))
        rapid_switches = sum(1 for i in range(1, len(channels)) if channels[i] != channels[i - 1] and (ts[i] - ts[i - 1]).total_seconds() / 3600 < 24)
        if normalized_entropy > 0.7 or rapid_switches >= 3: rows.append({"account_id": acc, "channels_used": list(set(channels)), "channel_entropy": round(normalized_entropy, 4), "rapid_switches": rapid_switches, "channel_flag": "CHANNEL_SWITCHING"})

    return pd.DataFrame(rows).sort_values("channel_entropy", ascending=False) if rows else pd.DataFrame()

def compute_multilayer_scores(layers: dict, txn_df: pd.DataFrame, device_collusion: pd.DataFrame, branch_clusters: pd.DataFrame, channel_switching: pd.DataFrame) -> pd.DataFrame:
    all_accounts = list(set(txn_df["sender_account"].tolist() + txn_df["receiver_account"].tolist()))
    collusion_accounts = set([acc for _, row in device_collusion.iterrows() for acc in row["shared_accounts"]]) if len(device_collusion) > 0 else set()
    branch_cluster_accounts = set([acc for _, row in branch_clusters.iterrows() if row["branch_id"] in layers["branch"] for acc in layers["branch"].neighbors(row["branch_id"]) if str(acc).startswith("ACC")]) if len(branch_clusters) > 0 else set()
    channel_switch_accounts = set(channel_switching["account_id"].tolist()) if len(channel_switching) > 0 else set()
    try: centrality = nx.degree_centrality(layers["account"])
    except Exception: centrality = {n: 0.0 for n in layers["account"].nodes()}

    rows = []
    for acc in all_accounts:
        sc = {"device_collusion": 1.0 if acc in collusion_accounts else 0.0, "branch_cluster": 1.0 if acc in branch_cluster_accounts else 0.0, "channel_switching": 1.0 if acc in channel_switch_accounts else 0.0, "degree_centrality": float(min(centrality.get(acc, 0.0) * 5, 1.0))}
        bridge_score = float(sum(1 for k, v in sc.items() if k != "degree_centrality" and v > 0)) / 3.0
        ml_score = round(float(np.clip(0.3*sc["device_collusion"] + 0.25*sc["branch_cluster"] + 0.25*sc["channel_switching"] + 0.2*sc["degree_centrality"], 0.0, 1.0)), 4)
        flags = [f for f, cond in [("Device shared", sc["device_collusion"] > 0), ("Branch risk", sc["branch_cluster"] > 0), ("Channel switch", sc["channel_switching"] > 0), ("High centrality", sc["degree_centrality"] > 0.5)] if cond]
        rows.append({"account_id": acc, "multilayer_anomaly_score": ml_score, "cross_layer_bridge_score": round(bridge_score, 4), "device_collusion_flag": int(acc in collusion_accounts), "branch_cluster_flag": int(acc in branch_cluster_accounts), "channel_switch_flag": int(acc in channel_switch_accounts), "multilayer_explanation": " | ".join(flags) if flags else "No cross-layer anomalies"})

    return pd.DataFrame(rows).sort_values("multilayer_anomaly_score", ascending=False).reset_index(drop=True)

def run_multilayer_engine(txn_df: pd.DataFrame, customers_df: pd.DataFrame, risk_df: pd.DataFrame) -> tuple:
    device_map = assign_devices(list(set(txn_df["sender_account"].tolist() + txn_df["receiver_account"].tolist())))
    txn_with_channels = assign_channels(txn_df)
    layers = build_multilayer_graph(txn_with_channels, customers_df, device_map)
    device_collusion = detect_device_collusion(layers, device_map)
    branch_clusters = detect_branch_clusters(layers, risk_df)
    channel_switching = detect_channel_switching(txn_with_channels)
    ml_scores = compute_multilayer_scores(layers, txn_df, device_collusion, branch_clusters, channel_switching)
    return ml_scores, device_collusion, branch_clusters, channel_switching, layers