import os
os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"

import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import random

st.set_page_config(
    page_title="Advanced FraudIQ | Fund Flow Engine",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background: #080c14;
    color: #e2e8f0;
}
.main { background: #080c14; }
.stSidebar { background: #0d1321 !important; border-right: 1px solid #1e2740 !important; }

.logo { font-family: 'Space Mono', monospace; font-size: 1.3rem; font-weight: 700; color: #7dd3fc; }
.sub-logo { color: #475569; font-size: 0.72rem; margin-bottom: 20px; }

.kpi-card {
    background: linear-gradient(145deg, #0d1321 0%, #111827 100%);
    border: 1px solid #1e2740;
    border-radius: 14px;
    padding: 18px 22px;
    text-align: center;
    transition: all 0.25s ease;
    position: relative;
    overflow: hidden;
}
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    border-radius: 14px 14px 0 0;
}
.kpi-critical::before { background: linear-gradient(90deg, #ef4444, #f97316); }
.kpi-high::before     { background: linear-gradient(90deg, #f97316, #eab308); }
.kpi-medium::before   { background: linear-gradient(90deg, #eab308, #22c55e); }
.kpi-blue::before     { background: linear-gradient(90deg, #3b82f6, #7dd3fc); }
.kpi-val { font-family: 'Space Mono', monospace; font-size: 2.2rem; font-weight: 700; }
.kpi-lbl { font-size: 0.72rem; color: #64748b; text-transform: uppercase; letter-spacing: 1.5px; margin-top: 4px; }

.sec-hdr { border-left: 3px solid #3b82f6; padding-left: 12px; color: #7dd3fc; font-size: 1.05rem; font-weight: 600; margin: 22px 0 14px; }
</style>""", unsafe_allow_html=True)

DARK = "#080c14"
CARD = "#0d1321"
BORDER = "#1e2740"
GRID = "#1a2035"
TEXT = "#e2e8f0"
MUTED = "#64748b"
ACCENT = "#3b82f6"

LEVEL_COLORS = {"CRITICAL": "#ef4444", "HIGH": "#f97316", "MEDIUM": "#eab308", "LOW": "#22c55e"}

def plotly_base(height=300):
    return dict(
        paper_bgcolor=CARD, plot_bgcolor=CARD,
        font=dict(color=TEXT, family="DM Sans"),
        margin=dict(l=20, r=20, t=30, b=20),
        height=height,
        xaxis=dict(showgrid=True, gridcolor=GRID, color=MUTED, zeroline=False),
        yaxis=dict(showgrid=True, gridcolor=GRID, color=MUTED, zeroline=False),
    )

# ─────────────────────────────────────────────
# DATA LOADER (With fixed dna_account_df import)
# ─────────────────────────────────────────────
@st.cache_data(show_spinner="🧠 Initializing Advanced Fraud Intelligence Engine...")
def load_advanced():
    try:
        from advanced_pipeline import (
            customers_df, txn_df, G, flags_df, base_risk_df,
            temporal_df, evolution_metrics, slices,
            dna_account_df, dna_txn_df, dna_clusters, sim_matrix,
            drift_df, causal_df, dag, cf_df,
            ml_scores, device_collusion, branch_clusters, channel_switching,
            unified_df, shap_df, tuner, stream_alerts
        )
    except ImportError:
        st.error("Please run `advanced_pipeline.py` first to generate the required model data.")
        st.stop()

    return {
        "customers": customers_df, "txn": txn_df, "G": G,
        "flags": flags_df, "base_risk": base_risk_df,
        "temporal": temporal_df, "evolution": evolution_metrics,
        "dna_scores": dna_account_df, "dna_txn": dna_txn_df,
        "dna_clusters": dna_clusters, "sim_matrix": sim_matrix,
        "drift": drift_df, "causal": causal_df, "dag": dag, "cf": cf_df,
        "ml_scores": ml_scores, "device_coll": device_collusion,
        "branch_clust": branch_clusters, "ch_switch": channel_switching,
        "unified": unified_df, "shap": shap_df,
        "tuner": tuner, "alerts": stream_alerts,
    }

d = load_advanced()

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="logo">⬡ FundFlow.ai</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-logo">FIU Analytics Platform v3.0</div>', unsafe_allow_html=True)
    st.divider()
    page = st.radio("", [
        "🏠 System Overview",
        "🕸️ Transaction Graph",
        "📈 Temporal Evolution",
        "🧬 DNA Fingerprinting",
        "🧠 Identity Drift",
        "⚖️ Causal Intelligence",
        "🕸️ Multi-Layer Graph",
        "🎯 Unified Scoring",
    ], label_visibility="collapsed")
    st.divider()

    st.markdown('<div style="font-size:0.75rem; color:#64748b; margin-bottom:10px;">SYSTEM STATUS</div>', unsafe_allow_html=True)
    unified = d["unified"]
    for lvl, color in LEVEL_COLORS.items():
        cnt = (unified["final_risk_level"] == lvl).sum()
        st.markdown(
            f'<div style="display:flex;justify-content:space-between;margin:3px 0">'
            f'<span style="color:{color};font-size:0.78rem">{lvl}</span>'
            f'<span style="font-family:Space Mono;color:{color};font-size:0.78rem">{cnt}</span></div>',
            unsafe_allow_html=True
        )

# ══════════════════════════════════════════════
# PAGE 1: SYSTEM OVERVIEW
# ══════════════════════════════════════════════
if page == "🏠 System Overview":
    st.markdown("# ⬡ Advanced Fraud Intelligence — System Overview")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    kpis = [
        (c1, (d["unified"]["final_risk_level"]=="CRITICAL").sum(), "CRITICAL", "kpi-critical", "#ef4444"),
        (c2, (d["unified"]["final_risk_level"]=="HIGH").sum(), "HIGH RISK", "kpi-high", "#f97316"),
        (c3, len(d["dna_clusters"]), "DNA Clusters", "kpi-blue", "#7dd3fc"),
        (c4, (d["drift"]["drift_level"]=="CRITICAL").sum() if len(d["drift"])>0 else 0, "Identity Drifts", "kpi-critical", "#ef4444"),
        (c5, len(d["device_coll"]), "Device Collusion", "kpi-high", "#f97316"),
        (c6, len(d["alerts"]), "Stream Alerts", "kpi-blue", "#3b82f6"),
    ]
    for col, val, lbl, cls, color in kpis:
        with col:
            st.markdown(f'<div class="kpi-card {cls}"><div class="kpi-val" style="color:{color}">{val:,}</div><div class="kpi-lbl">{lbl}</div></div>', unsafe_allow_html=True)

    st.markdown("")

    col_radar, col_risk = st.columns(2)
    with col_radar:
        st.markdown('<div class="sec-hdr">Module Score Summary (Top 10 Accounts)</div>', unsafe_allow_html=True)
        top10 = d["unified"].head(10)
        cats = ["Temporal", "DNA", "Drift", "Causal", "MultiLayer"]
        cols_map = ["temporal_score", "dna_score", "drift_score", "causal_score", "multilayer_score"]
        fig_radar = go.Figure()
        for _, row in top10.iterrows():
            vals = [float(row[c]) for c in cols_map]
            vals += [vals[0]]
            fig_radar.add_trace(go.Scatterpolar(r=vals, theta=cats + [cats[0]], fill="toself", opacity=0.35, name=row["account_id"][:10], line=dict(width=1)))
        fig_radar.update_layout(**{k: v for k, v in plotly_base(350).items() if k not in ['xaxis','yaxis']}, polar=dict(radialaxis=dict(visible=True, range=[0, 100], gridcolor=GRID, color=MUTED), angularaxis=dict(color=TEXT), bgcolor=CARD), showlegend=False)
        st.plotly_chart(fig_radar, use_container_width=True)

    with col_risk:
        st.markdown('<div class="sec-hdr">Final Risk Score Distribution</div>', unsafe_allow_html=True)
        fig_hist = go.Figure(go.Histogram(x=d["unified"]["final_advanced_score"], nbinsx=25, marker_color=ACCENT, marker_line_color=DARK, marker_line_width=1, opacity=0.85))
        for x, color, label in [(30, "#eab308","Medium"), (50, "#f97316","High"), (70, "#ef4444","Critical")]:
            fig_hist.add_vline(x=x, line_dash="dash", line_color=color, annotation_text=label, annotation_font_color=color, annotation_font_size=10)
        fig_hist.update_layout(**plotly_base(350), bargap=0.05, xaxis_title="Risk Score", yaxis_title="Accounts")
        st.plotly_chart(fig_hist, use_container_width=True)

# ══════════════════════════════════════════════
# PAGE 2: INTERACTIVE TRANSACTION GRAPH
# ══════════════════════════════════════════════
elif page == "🕸️ Transaction Graph":
    st.markdown("# 🕸️ Interactive Transaction Network")
    st.markdown("<p style='color:#64748b; font-size:0.9rem'>Red nodes/edges indicate fraud-linked accounts. Use slider to adjust sample size.</p>", unsafe_allow_html=True)

    G = d["G"]

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        sample_size = st.slider("Sample Size (nodes)", min_value=30, max_value=250, value=130)
    with c2:
        st.write("")
        focus_fraud = st.checkbox("Focus on Fraud Nodes", value=True)
    with c3:
        layout_type = st.selectbox("Layout", ["spring", "circular", "random"])

    fraud_nodes = [n for n, attr in G.nodes(data=True) if any(G[u][v][k].get('is_fraud', 0) == 1 for u, v, k in G.edges(n, keys=True))]

    if focus_fraud and len(fraud_nodes) > 0:
        sampled_nodes = list(set(fraud_nodes[:sample_size//2] + random.sample(list(G.nodes()), min(sample_size//2, len(G.nodes())))))
    else:
        sampled_nodes = random.sample(list(G.nodes()), min(sample_size, len(G.nodes())))

    subG = G.subgraph(sampled_nodes)

    if layout_type == "spring":
        pos = nx.spring_layout(subG, seed=42)
    elif layout_type == "circular":
        pos = nx.circular_layout(subG)
    else:
        pos = nx.random_layout(subG)

    edge_x_normal, edge_y_normal, edge_x_fraud, edge_y_fraud = [], [], [], []

    for u, v, data in subG.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        if data.get('is_fraud', 0) == 1:
            edge_x_fraud.extend([x0, x1, None])
            edge_y_fraud.extend([y0, y1, None])
        else:
            edge_x_normal.extend([x0, x1, None])
            edge_y_normal.extend([y0, y1, None])

    node_x, node_y, node_colors, node_text = [], [], [], []
    for node in subG.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        node_text.append(str(node))
        is_fraud = any(subG[u][v][k].get('is_fraud', 0) == 1 for u, v, k in subG.edges(node, keys=True))
        node_colors.append("#ef4444" if is_fraud else "#3b82f6")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=edge_x_normal, y=edge_y_normal, line=dict(width=0.5, color='#1e3a8a'), hoverinfo='none', mode='lines', name="Normal"))
    fig.add_trace(go.Scatter(x=edge_x_fraud, y=edge_y_fraud, line=dict(width=1.5, color='#ef4444'), hoverinfo='none', mode='lines', name="Fraud"))
    fig.add_trace(go.Scatter(
        x=node_x, y=node_y, mode='markers', hoverinfo='text', text=node_text, name="Accounts",
        marker=dict(showscale=False, color=node_colors, size=8, line_width=1, line_color=DARK)
    ))

    fig.update_layout(
        paper_bgcolor=CARD, plot_bgcolor=CARD, showlegend=True,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor="rgba(13, 19, 33, 0.8)"),
        margin=dict(b=0, l=0, r=0, t=0),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=600
    )
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════
# PAGE 3: TEMPORAL EVOLUTION (Plotly Color Bug FIXED)
# ══════════════════════════════════════════════
elif page == "📈 Temporal Evolution":
    st.markdown("# 📈 Temporal Graph Evolution Engine")

    evolution = d["evolution"]

    st.markdown('<div class="sec-hdr">Graph Evolution Timeline</div>', unsafe_allow_html=True)
    fig_evol = make_subplots(rows=2, cols=2, subplot_titles=["Edge Count", "Edge Velocity", "Avg Clustering", "Node Count"], vertical_spacing=0.15, horizontal_spacing=0.1)
    ev = evolution.reset_index()

    evol_charts = [("edge_count", "#3b82f6", 1, 1), ("edge_velocity", "#f97316", 1, 2), ("avg_clustering", "#a78bfa", 2, 1), ("node_count", "#34d399", 2, 2)]

    for col, color, row_i, col_i in evol_charts:
        # THE FIX: Safely convert hex to rgba for Plotly fillcolor
        if color.startswith("#"):
            r, g, b = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
            fill_rgba = f"rgba({r}, {g}, {b}, 0.15)"
        else:
            fill_rgba = color

        fig_evol.add_trace(go.Scatter(
            x=ev["period"], y=ev[col], fill="tozeroy",
            line=dict(color=color, width=2),
            fillcolor=fill_rgba,
            name=col
        ), row=row_i, col=col_i)

    fig_evol.update_layout(paper_bgcolor=CARD, plot_bgcolor=CARD, font=dict(color=TEXT), height=420, showlegend=False, margin=dict(l=20, r=20, t=50, b=30))
    st.plotly_chart(fig_evol, use_container_width=True)

# ══════════════════════════════════════════════
# PAGE 4: DNA FINGERPRINTING
# ══════════════════════════════════════════════
elif page == "🧬 DNA Fingerprinting":
    st.markdown("# 🧬 Fund DNA Fingerprinting Engine")

    sim_matrix = d["sim_matrix"]
    dna_scores = d["dna_scores"]

    col_sim, col_dna = st.columns(2)
    with col_sim:
        st.markdown('<div class="sec-hdr">DNA Similarity Heatmap</div>', unsafe_allow_html=True)
        if isinstance(sim_matrix, pd.DataFrame) and sim_matrix.shape[0] > 1:
            labels = [s[:10] for s in sim_matrix.index.tolist()]
            fig_heat = go.Figure(go.Heatmap(z=sim_matrix.values, x=labels, y=labels, colorscale=[[0, DARK], [0.4, "#1e3a5f"], [0.7, "#3b82f6"], [1.0, "#ef4444"]], showscale=True))
            fig_heat.update_layout(**{k: v for k, v in plotly_base(380).items() if 'axis' not in k}, xaxis=dict(tickfont=dict(size=7), color=MUTED), yaxis=dict(tickfont=dict(size=7), color=MUTED))
            st.plotly_chart(fig_heat, use_container_width=True)

    with col_dna:
        st.markdown('<div class="sec-hdr">Top DNA Fraud Scores</div>', unsafe_allow_html=True)
        top_dna = dna_scores.head(25)
        colors = [LEVEL_COLORS.get("CRITICAL" if s > 0.6 else "HIGH" if s > 0.4 else "MEDIUM" if s > 0.2 else "LOW", ACCENT) for s in top_dna["dna_fraud_score"]]
        fig_dna = go.Figure(go.Bar(y=top_dna["account_id"].str[:12], x=top_dna["dna_fraud_score"], orientation="h", marker_color=colors))
        fig_dna.update_layout(**plotly_base(380), xaxis_title="DNA Fraud Score")
        st.plotly_chart(fig_dna, use_container_width=True)

# ══════════════════════════════════════════════
# PAGE 5: IDENTITY DRIFT
# ══════════════════════════════════════════════
elif page == "🧠 Identity Drift":
    st.markdown("# 🧠 Behavioral Identity Drift Engine")

    drift_df = d["drift"]
    if len(drift_df) == 0:
        st.warning("Insufficient transaction history for drift analysis.")
        st.stop()

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown('<div class="sec-hdr">Identity Drift Distribution</div>', unsafe_allow_html=True)
        fig_drift_hist = go.Figure(go.Histogram(x=drift_df["drift_score"], nbinsx=25, marker_color="#a78bfa", opacity=0.85))
        fig_drift_hist.update_layout(**plotly_base(280), xaxis_title="Drift Score")
        st.plotly_chart(fig_drift_hist, use_container_width=True)

    with col_r:
        st.markdown('<div class="sec-hdr">Behavioral Archetype Breakdown</div>', unsafe_allow_html=True)
        arch_counts = drift_df["archetype"].value_counts()
        arch_colors = {"SALARY_TO_MULE": "#ef4444", "DORMANT_ACTIVATED": "#f97316", "STRUCTURING_SHIFT": "#eab308", "HYPERACTIVE": "#3b82f6", "IDENTITY_SHIFTED": "#a78bfa", "NORMAL": "#374151"}
        fig_arch = go.Figure(go.Bar(x=arch_counts.values, y=arch_counts.index, orientation="h", marker_color=[arch_colors.get(a, ACCENT) for a in arch_counts.index]))
        fig_arch.update_layout(**plotly_base(280))
        st.plotly_chart(fig_arch, use_container_width=True)

# ══════════════════════════════════════════════
# PAGE 6: CAUSAL INTELLIGENCE
# ══════════════════════════════════════════════
elif page == "⚖️ Causal Intelligence":
    st.markdown("# ⚖️ Causal Fraud Inference Engine")

    dag = d["dag"]
    causal_df = d["causal"]

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown('<div class="sec-hdr">Causal Structural Network (DAG)</div>', unsafe_allow_html=True)

        pos = {
            "v1_account_risk": (0, 2), "v2_txn_velocity": (1, 3),
            "v3_centrality": (2, 2), "v4_branch_overlap": (0, 0),
            "v5_counterparty_risk": (1, 1), "v6_fraud_label": (3, 1.5),
        }
        node_labels = {"v1_account_risk": "Account Risk", "v2_txn_velocity": "Velocity", "v3_centrality": "Centrality", "v4_branch_overlap": "Branch Overlap", "v5_counterparty_risk": "Peer Risk", "v6_fraud_label": "🎯 FRAUD"}

        edge_x, edge_y = [], []
        for u, v in dag.edges():
            if u in pos and v in pos:
                edge_x += [pos[u][0], pos[v][0], None]
                edge_y += [pos[u][1], pos[v][1], None]

        fig_dag = go.Figure()
        fig_dag.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(color="#3b82f6", width=2), hoverinfo="none"))

        for node, (x, y) in pos.items():
            color = "#ef4444" if node == "v6_fraud_label" else ACCENT
            fig_dag.add_trace(go.Scatter(x=[x], y=[y], mode="markers+text", marker=dict(size=35, color=color, line=dict(color=DARK, width=2)), text=[node_labels.get(node, node)], textposition="top center", textfont=dict(color=TEXT, size=10), hoverinfo="none"))

        fig_dag.update_layout(paper_bgcolor=CARD, plot_bgcolor=CARD, showlegend=False, height=350, margin=dict(l=20, r=20, t=20, b=20), xaxis=dict(showgrid=False, zeroline=False, showticklabels=False), yaxis=dict(showgrid=False, zeroline=False, showticklabels=False))
        st.plotly_chart(fig_dag, use_container_width=True)

    with col_r:
        st.markdown('<div class="sec-hdr">Causal Influence vs Root Initiator Probability</div>', unsafe_allow_html=True)
        fig_scatter = go.Figure(go.Scatter(x=causal_df["causal_influence_score"], y=causal_df["root_initiator_prob"], mode="markers", marker=dict(size=7, color=causal_df["v6_fraud_label"].map({1: "#ef4444", 0: "#3b82f6"}), line=dict(color=DARK, width=0.5), opacity=0.8), hovertext=causal_df["account_id"]))
        fig_scatter.update_layout(**plotly_base(350), xaxis_title="Causal Influence", yaxis_title="Root Initiator Prob")
        st.plotly_chart(fig_scatter, use_container_width=True)

# ══════════════════════════════════════════════
# PAGE 7: MULTI-LAYER GRAPH
# ══════════════════════════════════════════════
elif page == "🕸️ Multi-Layer Graph":
    st.markdown("# 🕸️ Multi-Layer Heterogeneous Graph Engine")

    dev_coll = d["device_coll"]

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown('<div class="sec-hdr">Bipartite Nodal Representation (Accounts ↔ Devices)</div>', unsafe_allow_html=True)

        if not dev_coll.empty:
            top_clusters = dev_coll.head(5)
            B = nx.Graph()

            for _, row in top_clusters.iterrows():
                dev = row["device_id"]
                B.add_node(dev, bipartite=0)
                for acc in row["shared_accounts"][:8]:
                    B.add_node(acc, bipartite=1)
                    B.add_edge(dev, acc)

            pos_B = nx.bipartite_layout(B, [n for n, d in B.nodes(data=True) if d["bipartite"]==0])

            edge_x_b, edge_y_b = [], []
            for u, v in B.edges():
                edge_x_b += [pos_B[u][0], pos_B[v][0], None]
                edge_y_b += [pos_B[u][1], pos_B[v][1], None]

            fig_bip = go.Figure()
            fig_bip.add_trace(go.Scatter(x=edge_x_b, y=edge_y_b, line=dict(width=1, color='#475569'), mode='lines'))

            dev_nodes = [n for n, d in B.nodes(data=True) if d["bipartite"]==0]
            acc_nodes = [n for n, d in B.nodes(data=True) if d["bipartite"]==1]

            fig_bip.add_trace(go.Scatter(x=[pos_B[n][0] for n in dev_nodes], y=[pos_B[n][1] for n in dev_nodes], mode='markers+text', marker=dict(size=20, color='#f97316'), text=dev_nodes, textposition="bottom center", name="Devices"))
            fig_bip.add_trace(go.Scatter(x=[pos_B[n][0] for n in acc_nodes], y=[pos_B[n][1] for n in acc_nodes], mode='markers', marker=dict(size=10, color='#3b82f6'), hovertext=acc_nodes, name="Accounts"))

            fig_bip.update_layout(paper_bgcolor=CARD, plot_bgcolor=CARD, showlegend=False, height=350, margin=dict(l=0, r=0, t=0, b=0), xaxis=dict(showgrid=False, zeroline=False, showticklabels=False), yaxis=dict(showgrid=False, zeroline=False, showticklabels=False))
            st.plotly_chart(fig_bip, use_container_width=True)
        else:
            st.info("No substantial device collusion clusters found to visualize.")

    with col_r:
        st.markdown('<div class="sec-hdr">Multi-Layer Anomaly Scores</div>', unsafe_allow_html=True)
        top_ml = d["ml_scores"].head(15)
        fig_stack = go.Figure()
        for col_name, color in zip(["device_collusion_flag", "branch_cluster_flag", "channel_switch_flag"], ["#ef4444", "#f97316", "#eab308"]):
            fig_stack.add_trace(go.Bar(name=col_name.replace("_flag", "").title(), y=top_ml["account_id"].str[:10], x=top_ml[col_name], orientation="h", marker_color=color))
        fig_stack.update_layout(**plotly_base(350), barmode="stack", legend=dict(bgcolor=CARD, bordercolor=BORDER))
        st.plotly_chart(fig_stack, use_container_width=True)

# ══════════════════════════════════════════════
# PAGE 8: UNIFIED SCORING
# ══════════════════════════════════════════════
elif page == "🎯 Unified Scoring":
    st.markdown("# 🎯 Advanced Unified Scoring Engine")

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown('<div class="sec-hdr">RL Threshold Tuning History</div>', unsafe_allow_html=True)
        history_df = d["tuner"].get_history_df()
        if len(history_df) > 0:
            fig_rl = make_subplots(specs=[[{"secondary_y": True}]])
            fig_rl.add_trace(go.Scatter(x=history_df.index, y=history_df["threshold"], name="Threshold", line=dict(color=ACCENT, width=2)), secondary_y=False)
            fig_rl.add_trace(go.Scatter(x=history_df.index, y=history_df["reward"], name="Reward", line=dict(color="#34d399", width=2, dash="dot")), secondary_y=True)
            fig_rl.update_layout(paper_bgcolor=CARD, plot_bgcolor=CARD, font=dict(color=TEXT), height=300, margin=dict(l=20, r=20, t=30, b=20), legend=dict(bgcolor=CARD, bordercolor=BORDER))
            st.plotly_chart(fig_rl, use_container_width=True)

    with col_r:
        st.markdown('<div class="sec-hdr">SHAP Feature Importance</div>', unsafe_allow_html=True)
        shap_df = d["shap"]
        if len(shap_df) > 0:
            avg_contrib = shap_df.groupby("feature")["contribution"].mean().sort_values(ascending=True)
            fig_shap = go.Figure(go.Bar(x=avg_contrib.values, y=avg_contrib.index, orientation="h", marker=dict(color=avg_contrib.values, colorscale=[[0, "#1e3a5f"], [0.5, ACCENT], [1.0, "#ef4444"]])))
            fig_shap.update_layout(**plotly_base(300), xaxis_title="Avg SHAP Contribution")
            st.plotly_chart(fig_shap, use_container_width=True)

    st.markdown('<div class="sec-hdr">Real-Time Streaming Alerts</div>', unsafe_allow_html=True)
    if len(d["alerts"]) > 0:
        st.dataframe(d["alerts"], use_container_width=True, height=250)