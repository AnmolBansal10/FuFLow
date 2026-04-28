import pandas as pd
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime
import random

def build_graph(txn_df: pd.DataFrame) -> nx.MultiDiGraph:
    G = nx.MultiDiGraph()
    for _, row in txn_df.iterrows():
        G.add_edge(
            row["sender_account"],
            row["receiver_account"],
            txn_id=row["txn_id"],
            amount=float(row["amount"]),
            timestamp=row["timestamp"],
            is_fraud=int(row["is_fraud"]),
            fraud_type=row["fraud_type"],
            account_type=row.get("account_type", ""),
            branch_id=row.get("branch_id", ""),
        )
    return G

def get_account_transactions(G: nx.MultiDiGraph, account_id: str) -> pd.DataFrame:
    rows = []
    for _, receiver, data in G.out_edges(account_id, data=True):
        rows.append({"direction": "SENT", "counterparty": receiver, **data})
    for sender, _, data in G.in_edges(account_id, data=True):
        rows.append({"direction": "RECEIVED", "counterparty": sender, **data})
    if not rows: return pd.DataFrame()
    df = pd.DataFrame(rows)
    if "timestamp" in df.columns:
        df = df.sort_values("timestamp").reset_index(drop=True)
    return df

def find_paths(G: nx.MultiDiGraph, source: str, target: str, cutoff: int = 5) -> list:
    DG = nx.DiGraph(G)
    try:
        paths = list(nx.all_simple_paths(DG, source=source, target=target, cutoff=cutoff))
        return paths
    except (nx.NodeNotFound, nx.NetworkXError):
        return []

def detect_cycles(G: nx.MultiDiGraph, min_length: int = 3) -> list:
    DG = nx.DiGraph(G)
    try:
        cycles = [c for c in nx.simple_cycles(DG) if len(c) >= min_length]
        return cycles
    except Exception:
        return []

def get_graph_stats(G: nx.MultiDiGraph) -> dict:
    DG = nx.DiGraph(G)
    in_degrees = dict(G.in_degree())
    out_degrees = dict(G.out_degree())
    edge_amounts = [d["amount"] for _, _, d in G.edges(data=True)]
    fraud_edges = sum(1 for _, _, d in G.edges(data=True) if d.get("is_fraud", 0) == 1)
    return {
        "total_nodes": G.number_of_nodes(),
        "total_edges": G.number_of_edges(),
        "fraud_edges": fraud_edges,
        "normal_edges": G.number_of_edges() - fraud_edges,
        "avg_in_degree": np.mean(list(in_degrees.values())) if in_degrees else 0,
        "avg_out_degree": np.mean(list(out_degrees.values())) if out_degrees else 0,
        "max_in_degree": max(in_degrees.values()) if in_degrees else 0,
        "max_out_degree": max(out_degrees.values()) if out_degrees else 0,
        "total_amount": sum(edge_amounts),
        "avg_amount": np.mean(edge_amounts) if edge_amounts else 0,
        "max_amount": max(edge_amounts) if edge_amounts else 0,
        "is_weakly_connected": nx.is_weakly_connected(G) if G.number_of_nodes() > 0 else False,
        "weakly_connected_components": nx.number_weakly_connected_components(G),
    }

def visualize_graph(G: nx.MultiDiGraph, txn_df: pd.DataFrame, sample_size: int = 80, figsize: tuple = (14, 10), save_path: str = None) -> plt.Figure:
    all_nodes = list(G.nodes())
    if len(all_nodes) > sample_size:
        sampled_nodes = random.sample(all_nodes, sample_size) if sample_size < len(all_nodes) else all_nodes
    else:
        sampled_nodes = all_nodes
    fraud_accounts = set(txn_df[txn_df["is_fraud"] == 1]["sender_account"].tolist() + txn_df[txn_df["is_fraud"] == 1]["receiver_account"].tolist())
    fraud_nodes = list(fraud_accounts)[:min(20, len(fraud_accounts))]
    sampled_nodes = list(set(sampled_nodes + fraud_nodes))[:sample_size]
    subG = G.subgraph(sampled_nodes).copy()

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")
    if subG.number_of_nodes() == 0: return fig

    pos = nx.spring_layout(subG, k=0.5, iterations=50, seed=42)
    normal_edges = [(u, v) for u, v, d in subG.edges(data=True) if d.get("is_fraud", 0) == 0]
    fraud_edges_list = [(u, v) for u, v, d in subG.edges(data=True) if d.get("is_fraud", 0) == 1]

    node_colors = ["#ff4444" if node in fraud_accounts else "#4a9eff" for node in subG.nodes()]

    nx.draw_networkx_nodes(subG, pos, node_color=node_colors, node_size=120, alpha=0.9, ax=ax)
    nx.draw_networkx_edges(subG, pos, edgelist=normal_edges, edge_color="#3a7bd5", arrows=True, arrowsize=10, width=0.8, alpha=0.5, connectionstyle="arc3,rad=0.1", ax=ax)
    if fraud_edges_list:
        nx.draw_networkx_edges(subG, pos, edgelist=fraud_edges_list, edge_color="#ff4444", arrows=True, arrowsize=15, width=2.0, alpha=0.9, connectionstyle="arc3,rad=0.1", ax=ax)

    legend_elements = [
        mpatches.Patch(color="#ff4444", label="Fraud Account/Transaction"),
        mpatches.Patch(color="#4a9eff", label="Normal Account"),
        mpatches.Patch(color="#3a7bd5", label="Normal Transaction"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", facecolor="#1a1f2e", edgecolor="#3a7bd5", labelcolor="white", fontsize=9)
    ax.set_title(f"Transaction Network Graph (Sample: {subG.number_of_nodes()} nodes, {subG.number_of_edges()} edges)", color="white", fontsize=12, pad=15)
    ax.axis("off")
    plt.tight_layout()
    if save_path: fig.savefig(save_path, dpi=120, bbox_inches="tight", facecolor="#0d1117")
    return fig

def get_account_subgraph(G: nx.MultiDiGraph, account_id: str, hops: int = 2) -> nx.MultiDiGraph:
    DG_simple = nx.DiGraph(G)
    nodes = {account_id}
    for _ in range(hops):
        new_nodes = set()
        for n in nodes:
            if n in DG_simple:
                new_nodes.update(DG_simple.successors(n))
                new_nodes.update(DG_simple.predecessors(n))
        nodes.update(new_nodes)
    return G.subgraph(nodes).copy()