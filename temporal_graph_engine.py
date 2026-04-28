import numpy as np
import pandas as pd
import networkx as nx
from collections import defaultdict
from datetime import datetime, timedelta
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

def slice_graphs(txn_df: pd.DataFrame, granularity: str = "weekly") -> dict:
    df = txn_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    if granularity == "daily": df["period"] = df["timestamp"].dt.strftime("%Y-%m-%d")
    elif granularity == "weekly": df["period"] = df["timestamp"].dt.to_period("W").astype(str)
    elif granularity == "monthly": df["period"] = df["timestamp"].dt.to_period("M").astype(str)
    else: raise ValueError("granularity must be daily/weekly/monthly")

    slices = {}
    for period, group in df.groupby("period"):
        G = nx.DiGraph()
        for _, row in group.iterrows():
            G.add_edge(row["sender_account"], row["receiver_account"], weight=float(row["amount"]), is_fraud=int(row.get("is_fraud", 0)))
        slices[period] = G
    return slices

def compute_evolution_metrics(slices: dict) -> pd.DataFrame:
    periods = sorted(slices.keys())
    rows, prev_edges = [], set()
    for period in periods:
        G = slices[period]
        UG = G.to_undirected()
        n_nodes, n_edges = G.number_of_nodes(), G.number_of_edges()
        try: avg_clust = nx.average_clustering(UG) if n_nodes > 2 else 0.0
        except Exception: avg_clust = 0.0
        density = nx.density(G) if n_nodes > 1 else 0.0
        current_edges = set(G.edges())
        new_edges = current_edges - prev_edges
        edge_velocity = len(new_edges) / max(len(current_edges), 1)
        prev_edges = current_edges
        rows.append({"period": period, "node_count": n_nodes, "edge_count": n_edges, "avg_clustering": round(avg_clust, 4), "density": round(density, 6), "edge_velocity": round(edge_velocity, 4), "new_edges": len(new_edges)})

    df = pd.DataFrame(rows).set_index("period")
    df["edge_count_zscore"] = (df["edge_count"] - df["edge_count"].mean()) / (df["edge_count"].std() + 1e-9)
    df["velocity_zscore"] = (df["edge_velocity"] - df["edge_velocity"].mean()) / (df["edge_velocity"].std() + 1e-9)
    return df

def _random_walk(G: nx.DiGraph, start: str, walk_length: int = 10, p: float = 1.0, q: float = 1.0) -> list:
    walk = [start]
    for _ in range(walk_length - 1):
        current = walk[-1]
        neighbors = list(G.successors(current))
        if not neighbors: break
        walk.append(np.random.choice(neighbors))
    return walk

def compute_graph_embeddings(G: nx.DiGraph, dim: int = 16, walks_per_node: int = 5, walk_length: int = 8) -> dict:
    nodes = list(G.nodes())
    if len(nodes) == 0: return {}
    node_index = {n: i for i, n in enumerate(nodes)}
    N = len(nodes)
    cooc = np.zeros((N, N), dtype=np.float32)
    for node in nodes:
        for _ in range(walks_per_node):
            walk = _random_walk(G, node, walk_length)
            for i, u in enumerate(walk):
                window = walk[max(0, i-2): i] + walk[i+1: i+3]
                ui = node_index[u]
                for v in window:
                    vi = node_index[v]
                    cooc[ui][vi] += 1.0
    cooc += 1e-9
    try:
        U, S, Vt = np.linalg.svd(cooc, full_matrices=False)
        emb_matrix = U[:, :dim] * S[:dim]
    except Exception:
        emb_matrix = np.random.randn(N, dim).astype(np.float32)
    norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True) + 1e-9
    emb_matrix = emb_matrix / norms
    return {node: emb_matrix[node_index[node]] for node in nodes}

def detect_embedding_drift(slices: dict, top_k_periods: int = 6, dim: int = 16) -> dict:
    periods = sorted(slices.keys())[-top_k_periods:]
    all_embeddings = {}
    for period in periods:
        G = slices[period]
        if G.number_of_nodes() < 2:
            all_embeddings[period] = {}
            continue
        all_embeddings[period] = compute_graph_embeddings(G, dim=dim)

    drift_scores = defaultdict(list)
    for i in range(1, len(periods)):
        prev_emb = all_embeddings[periods[i - 1]]
        curr_emb = all_embeddings[periods[i]]
        shared = set(prev_emb.keys()) & set(curr_emb.keys())
        for acc in shared:
            v1, v2 = prev_emb[acc].reshape(1, -1), curr_emb[acc].reshape(1, -1)
            sim = float(cosine_similarity(v1, v2)[0][0])
            drift_scores[acc].append(1.0 - max(0.0, min(1.0, sim)))

    return {acc: float(np.mean(scores)) for acc, scores in drift_scores.items()}

def compute_fraud_evolution_scores(txn_df: pd.DataFrame, slices: dict, drift_scores: dict, evolution_metrics: pd.DataFrame) -> pd.DataFrame:
    df = txn_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["period"] = df["timestamp"].dt.to_period("W").astype(str)
    sent = df.groupby(["sender_account", "period"]).size().reset_index(name="sent_count")
    recv = df.groupby(["receiver_account", "period"]).size().reset_index(name="recv_count")
    spike_periods = set(evolution_metrics[evolution_metrics["edge_count_zscore"] > 1.5].index.tolist())
    all_accounts = list(set(df["sender_account"].tolist() + df["receiver_account"].tolist()))
    rows = []

    for acc in all_accounts:
        drift = drift_scores.get(acc, 0.0)
        acc_sent_periods = set(sent[sent["sender_account"] == acc]["period"].tolist())
        acc_recv_periods = set(recv[recv["receiver_account"] == acc]["period"].tolist())
        active_in_spikes = len((acc_sent_periods | acc_recv_periods) & spike_periods)
        spike_factor = min(active_in_spikes / max(len(spike_periods), 1), 1.0)

        acc_activity = pd.concat([
            sent[sent["sender_account"] == acc][["period", "sent_count"]].rename(columns={"sent_count": "cnt"}),
            recv[recv["receiver_account"] == acc][["period", "recv_count"]].rename(columns={"recv_count": "cnt"}),
        ], ignore_index=True)

        if len(acc_activity) > 1:
            weekly_counts = acc_activity.groupby("period")["cnt"].sum().values
            growth_factor = min((weekly_counts.std() / (weekly_counts.mean() + 1e-9)) / 3.0, 1.0)
        else: growth_factor = 0.0

        score = round(float(np.clip(0.4 * drift + 0.35 * spike_factor + 0.25 * growth_factor, 0.0, 1.0)), 4)
        rows.append({"account_id": acc, "embedding_drift": round(drift, 4), "spike_activity": round(spike_factor, 4), "growth_volatility": round(growth_factor, 4), "temporal_fraud_score": score})

    return pd.DataFrame(rows).sort_values("temporal_fraud_score", ascending=False).reset_index(drop=True)

def run_temporal_engine(txn_df: pd.DataFrame) -> tuple:
    slices = slice_graphs(txn_df, granularity="weekly")
    metrics = compute_evolution_metrics(slices)
    drift = detect_embedding_drift(slices, top_k_periods=6, dim=12)
    scores = compute_fraud_evolution_scores(txn_df, slices, drift, metrics)
    return scores, metrics, slices