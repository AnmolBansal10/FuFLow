import numpy as np
import pandas as pd
import networkx as nx
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings("ignore")

def extract_causal_variables(txn_df: pd.DataFrame, risk_df: pd.DataFrame, G: nx.MultiDiGraph) -> pd.DataFrame:
    df = txn_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    all_accounts = list(set(df["sender_account"].tolist() + df["receiver_account"].tolist()))
    risk_map = dict(zip(risk_df["account_id"], risk_df["risk_score"] / 100.0))

    df["week"] = df["timestamp"].dt.isocalendar().week
    sent_velocity, recv_velocity = df.groupby("sender_account").size() / 52.0, df.groupby("receiver_account").size() / 52.0

    DG = nx.DiGraph(G)
    try: centrality = nx.betweenness_centrality(DG, normalized=True, k=min(50, len(DG)))
    except Exception: centrality = {n: 0.0 for n in DG.nodes()}

    branch_map = {}
    if "branch_id" in df.columns:
        for _, row in df.iterrows(): branch_map.setdefault(row["sender_account"], set()).add(row.get("branch_id", ""))

    def avg_neighbor_risk(acc):
        neighbors = (list(DG.successors(acc)) + list(DG.predecessors(acc))) if acc in DG else []
        return float(np.mean([risk_map.get(n, 0.0) for n in neighbors])) if neighbors else risk_map.get(acc, 0.0)

    fraud_accounts = set(df[df.get("is_fraud", pd.Series(0, index=df.index)) == 1]["sender_account"].tolist() + df[df.get("is_fraud", pd.Series(0, index=df.index)) == 1]["receiver_account"].tolist())

    rows = []
    for acc in all_accounts:
        v1 = float(risk_map.get(acc, 0.0))
        v2 = float(min((sent_velocity.get(acc, 0) + recv_velocity.get(acc, 0)) / 2.0, 1.0))
        v3 = float(centrality.get(acc, 0.0))
        branch_counts = df[df["branch_id"].isin(branch_map.get(acc, set()))]["sender_account"].nunique()
        v4 = float(min(branch_counts / max(len(all_accounts), 1), 1.0))
        v5 = float(min(avg_neighbor_risk(acc), 1.0))
        rows.append({"account_id": acc, "v1_account_risk": round(v1, 4), "v2_txn_velocity": round(v2, 4), "v3_centrality": round(v3, 6), "v4_branch_overlap": round(v4, 4), "v5_counterparty_risk": round(v5, 4), "v6_fraud_label": int(acc in fraud_accounts)})

    return pd.DataFrame(rows)

def discover_causal_structure(causal_df: pd.DataFrame) -> nx.DiGraph:
    feature_cols = ["v1_account_risk", "v2_txn_velocity", "v3_centrality", "v4_branch_overlap", "v5_counterparty_risk"]
    dag = nx.DiGraph()
    dag.add_nodes_from(feature_cols + ["v6_fraud_label"])
    X_std = StandardScaler().fit_transform(causal_df[feature_cols].values)
    y = causal_df["v6_fraud_label"].values.astype(float)

    for i, col in enumerate(feature_cols):
        corr = abs(float(np.corrcoef(X_std[:, i], y)[0, 1]))
        if corr >= 0.02: dag.add_edge(col, "v6_fraud_label", weight=round(corr, 4))

    dag.add_edge("v2_txn_velocity", "v3_centrality", weight=0.3)
    dag.add_edge("v5_counterparty_risk", "v3_centrality", weight=0.25)
    dag.add_edge("v1_account_risk", "v5_counterparty_risk", weight=0.2)
    dag.add_edge("v4_branch_overlap", "v5_counterparty_risk", weight=0.15)
    return dag

def compute_causal_influence(causal_df: pd.DataFrame, dag: nx.DiGraph) -> pd.DataFrame:
    feature_cols = ["v1_account_risk", "v2_txn_velocity", "v3_centrality", "v4_branch_overlap", "v5_counterparty_risk"]
    X = causal_df[feature_cols].fillna(0).values

    feature_path_weights = {}
    for feat in feature_cols:
        direct = float(dag[feat]["v6_fraud_label"].get("weight", 0.1)) if dag.has_edge(feat, "v6_fraud_label") else 0.01
        indirect = float(dag[feat]["v3_centrality"].get("weight", 0.1)) * float(dag["v3_centrality"]["v6_fraud_label"].get("weight", 0.1)) if dag.has_edge(feat, "v3_centrality") and dag.has_edge("v3_centrality", "v6_fraud_label") else 0.0
        feature_path_weights[feat] = direct + indirect

    result, causal_scores, root_probs, explanations = causal_df.copy(), [], [], []
    for i, row in result.iterrows():
        influence = float(np.clip(sum(float(row[feat]) * feature_path_weights.get(feat, 0.0) for feat in feature_cols), 0.0, 2.0)) / 2.0
        root_prob = float(np.clip(0.4 * row["v3_centrality"] + 0.3 * row["v2_txn_velocity"] + 0.2 * row["v1_account_risk"] + 0.1 * row["v4_branch_overlap"], 0.0, 1.0))
        drivers = {feat: float(row[feat]) * feature_path_weights.get(feat, 0.0) for feat in feature_cols}

        causal_scores.append(round(influence, 4))
        root_probs.append(round(root_prob, 4))
        explanations.append(f"Causal influence: {influence:.3f} | Root initiator: {root_prob:.3f} | Primary causal path: {max(drivers, key=drivers.get)} → fraud")

    result["causal_influence_score"], result["root_initiator_prob"], result["causal_explanation"] = causal_scores, root_probs, explanations
    if result["causal_influence_score"].max() > 0: result["causal_influence_score"] = (result["causal_influence_score"] / result["causal_influence_score"].max()).round(4)
    return result.sort_values("causal_influence_score", ascending=False)

def counterfactual_analysis(causal_df: pd.DataFrame, G: nx.MultiDiGraph, top_n: int = 10) -> pd.DataFrame:
    DG = nx.DiGraph(G)
    risk_map = dict(zip(causal_df["account_id"], causal_df["v1_account_risk"]))
    rows = []

    for acc in causal_df.nlargest(top_n, "causal_influence_score")["account_id"].tolist():
        if acc not in DG: continue
        neighbors = list(DG.successors(acc)) + list(DG.predecessors(acc))
        if not neighbors: continue

        baseline_risk = float(np.mean([risk_map.get(n, 0.0) for n in neighbors]))
        DG_temp = DG.copy()
        DG_temp.remove_node(acc)

        reduced_risks = []
        for n in neighbors:
            if n not in DG_temp: continue
            n_neighbors = list(DG_temp.successors(n)) + list(DG_temp.predecessors(n))
            reduced_risks.append(np.mean([risk_map.get(nn, 0.0) for nn in n_neighbors]) if n_neighbors else 0.0)

        cf_risk = float(np.mean(reduced_risks)) if reduced_risks else baseline_risk
        impact = max(0.0, baseline_risk - cf_risk)
        rows.append({"account_id": acc, "baseline_neighbor_risk": round(baseline_risk, 4), "counterfactual_risk": round(cf_risk, 4), "counterfactual_impact": round(impact, 4), "counterfactual_narrative": f"Removing {acc} reduces connected avg risk from {baseline_risk:.3f} to {cf_risk:.3f} (impact: {impact:.3f})"})

    return pd.DataFrame(rows).sort_values("counterfactual_impact", ascending=False)

def run_causal_engine(txn_df: pd.DataFrame, risk_df: pd.DataFrame, G: nx.MultiDiGraph) -> tuple:
    causal_df = extract_causal_variables(txn_df, risk_df, G)
    dag = discover_causal_structure(causal_df)
    causal_df = compute_causal_influence(causal_df, dag)
    return causal_df, dag, counterfactual_analysis(causal_df, G, top_n=10)