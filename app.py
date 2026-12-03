import streamlit as st
import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import plotly.graph_objects as go

# ---------------------------------------------------------
# 1. PAGE CONFIG & SEEDING
# ---------------------------------------------------------
st.set_page_config(
    page_title="MutualPath | Graph Theory & GNN Referral Finder",
    page_icon="🕸️",
    layout="wide",
)

torch.manual_seed(42)
np.random.seed(42)

# ---------------------------------------------------------
# 2. SAMPLE SOCIAL NETWORK DATASET
# ---------------------------------------------------------
FEATURE_NAMES = ["Algorithms", "Finance", "Leadership", "Design", "Research"]

NODES_DATA = {
    "Alya":   {"role": "Data Science Club",   "features": [1, 0, 1, 0, 1]},
    "Bima":   {"role": "Student Executive",   "features": [0, 1, 1, 0, 0]},
    "Citra":  {"role": "UI/UX Community",     "features": [0, 0, 0, 1, 1]},
    "Dimas":  {"role": "Algorithms Lab",      "features": [1, 0, 0, 0, 1]},
    "Elena":  {"role": "Finance Society",     "features": [0, 1, 1, 0, 1]},
    "Farhan": {"role": "Robotics Team",       "features": [1, 0, 0, 1, 0]},
    "Gita":   {"role": "Debate Union",        "features": [0, 1, 1, 0, 0]},
    "Hadi":   {"role": "Quant Research",      "features": [1, 1, 0, 0, 1]},
    "Indah":  {"role": "Creative Media",      "features": [0, 0, 1, 1, 0]},
    "Joko":   {"role": "Startup Incubator",   "features": [0, 1, 1, 1, 0]},
    "Keisha": {"role": "AI Study Group",      "features": [1, 0, 0, 0, 1]},
    "Liam":   {"role": "Actuarial Club",      "features": [1, 1, 0, 0, 1]},
    "Maya":   {"role": "Event Committee",     "features": [0, 0, 1, 1, 0]},
    "Naufal": {"role": "Cybersecurity Club",  "features": [1, 0, 0, 0, 0]},
    "Olivia": {"role": "Investment Fund",     "features": [0, 1, 0, 0, 1]},
    "Rafi":   {"role": "Math Olympiad Team",  "features": [1, 1, 0, 0, 1]},
}

# Tuple format: (Person A, Person B, Closeness Score in (0, 1])
EDGES_DATA = [
    ("Alya", "Bima", 0.85),
    ("Alya", "Dimas", 0.90),
    ("Alya", "Maya", 0.60),
    ("Bima", "Gita", 0.88),
    ("Bima", "Joko", 0.75),
    ("Citra", "Indah", 0.92),
    ("Citra", "Farhan", 0.65),
    ("Dimas", "Keisha", 0.86),
    ("Dimas", "Naufal", 0.78),
    ("Elena", "Gita", 0.82),
    ("Elena", "Olivia", 0.91),
    ("Farhan", "Naufal", 0.70),
    ("Gita", "Maya", 0.74),
    ("Hadi", "Liam", 0.93),
    ("Hadi", "Olivia", 0.80),
    ("Indah", "Maya", 0.89),
    ("Joko", "Indah", 0.72),
    ("Keisha", "Rafi", 0.87),
    ("Liam", "Rafi", 0.84),
    ("Olivia", "Liam", 0.77),
]


def build_base_graph() -> nx.Graph:
    G = nx.Graph()
    for name, attr in NODES_DATA.items():
        G.add_node(name, role=attr["role"], features=attr["features"])
    for u, v, closeness in EDGES_DATA:
        # Convert closeness [0,1] to routing cost (higher closeness = lower cost)
        cost = round(1.0 - closeness + 0.05, 3)
        G.add_edge(u, v, closeness=closeness, cost=cost, edge_type="Existing")
    return G


# ---------------------------------------------------------
# 3. PYTORCH 2-LAYER GCN FOR LINK PREDICTION
# ---------------------------------------------------------
class GCNLinkPredictor(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.w1 = nn.Linear(in_features, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, out_dim, bias=False)

    def encode(self, x: torch.Tensor, a_norm: torch.Tensor) -> torch.Tensor:
        # Layer 1: H^(1) = ReLU(A_norm * X * W_1)
        h = torch.matmul(a_norm, self.w1(x))
        h = F.relu(h)
        # Layer 2: Z = A_norm * H^(1) * W_2
        z = torch.matmul(a_norm, self.w2(h))
        return F.normalize(z, p=2, dim=1)

    def forward(self, x: torch.Tensor, a_norm: torch.Tensor):
        z = self.encode(x, a_norm)
        # Inner-product decoder scaled for crisp probability separation
        logits = torch.matmul(z, z.t()) * 4.0
        probs = torch.sigmoid(logits)
        return probs, z


@st.cache_resource
def train_gnn_link_predictor(_G: nx.Graph):
    nodes = list(_G.nodes())
    n = len(nodes)

    # Feature Matrix X (N x F)
    x = torch.tensor([_G.nodes[u]["features"] for u in nodes], dtype=torch.float32)

    # Adjacency Matrix A + Self-Loops I
    adj = nx.to_numpy_array(_G, nodelist=nodes, weight=None)
    adj_tilde = adj + np.eye(n)

    # Symmetric Normalization: D^(-1/2) * A_tilde * D^(-1/2)
    deg = np.sum(adj_tilde, axis=1)
    d_inv_sqrt = np.diag(np.power(deg, -0.5))
    a_norm = torch.tensor(d_inv_sqrt @ adj_tilde @ d_inv_sqrt, dtype=torch.float32)

    target = torch.tensor(adj, dtype=torch.float32)
    mask = torch.ones((n, n)) - torch.eye(n)  # Exclude self-loops from loss

    model = GCNLinkPredictor(in_features=x.shape[1], hidden_dim=12, out_dim=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.025, weight_decay=1e-4)

    loss_history = []
    for _ in range(250):
        optimizer.zero_grad()
        probs, _ = model(x, a_norm)
        loss = F.binary_cross_entropy(probs * mask, target * mask)
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.item()))

    with torch.no_grad():
        final_probs, embeddings = model(x, a_norm)

    prob_matrix = final_probs.numpy()
    predictions = []
    for i in range(n):
        for j in range(i + 1, n):
            u, v = nodes[i], nodes[j]
            if not _G.has_edge(u, v):
                predictions.append({
                    "Person A": u,
                    "Person B": v,
                    "GNN Probability": round(float(prob_matrix[i, j]), 3),
                    "Shared Neighbors": len(list(nx.common_neighbors(_G, u, v))),
                })

    pred_df = pd.DataFrame(predictions).sort_values(
        by="GNN Probability", ascending=False
    ).reset_index(drop=True)

    return pred_df, loss_history, nodes, embeddings.numpy()


# ---------------------------------------------------------
# 4. PLOTLY INTERACTIVE GRAPH VISUALIZATION
# ---------------------------------------------------------
def render_network_plot(G: nx.Graph, path_nodes: list, pos: dict) -> go.Figure:
    path_edges = set()
    if len(path_nodes) > 1:
        for i in range(len(path_nodes) - 1):
            u, v = path_nodes[i], path_nodes[i + 1]
            path_edges.add((u, v))
            path_edges.add((v, u))

    existing_x, existing_y = [], []
    gnn_x, gnn_y = [], []
    active_x, active_y = [], []

    for u, v, data in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        if (u, v) in path_edges:
            active_x.extend([x0, x1, None])
            active_y.extend([y0, y1, None])
        elif data.get("edge_type") == "GNN Predicted":
            gnn_x.extend([x0, x1, None])
            gnn_y.extend([y0, y1, None])
        else:
            existing_x.extend([x0, x1, None])
            existing_y.extend([y0, y1, None])

    traces = [
        go.Scatter(
            x=existing_x,
            y=existing_y,
            mode="lines",
            line=dict(width=1.8, color="#94A3B8"),
            hoverinfo="none",
            name="Existing Connection",
        ),
        go.Scatter(
            x=gnn_x,
            y=gnn_y,
            mode="lines",
            line=dict(width=2.0, color="#A855F7", dash="dash"),
            hoverinfo="none",
            name="GNN Predicted Bridge",
        ),
        go.Scatter(
            x=active_x,
            y=active_y,
            mode="lines",
            line=dict(width=5.0, color="#10B981"),
            hoverinfo="none",
            name="Selected Referral Path",
        ),
    ]

    deg_centrality = nx.degree_centrality(G)
    node_x, node_y, node_text, node_colors, node_sizes = [], [], [], [], []

    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)

        feats = [
            FEATURE_NAMES[idx]
            for idx, val in enumerate(G.nodes[node]["features"])
            if val == 1
        ]
        node_text.append(
            f"<b>{node}</b> ({G.nodes[node]['role']})<br>"
            f"Degree: {G.degree(node)}<br>"
            f"Interests: {', '.join(feats)}"
        )

        if path_nodes and node == path_nodes[0]:
            node_colors.append("#2563EB")  # Start Node (Blue)
            node_sizes.append(28)
        elif path_nodes and node == path_nodes[-1]:
            node_colors.append("#EF4444")  # Target Node (Red)
            node_sizes.append(28)
        elif node in path_nodes:
            node_colors.append("#10B981")  # Intermediary Hop (Green)
            node_sizes.append(24)
        else:
            node_colors.append("#475569")  # Regular Node (Slate)
            node_sizes.append(16 + int(deg_centrality[node] * 25))

    traces.append(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=list(G.nodes()),
            textposition="top center",
            hovertext=node_text,
            hoverinfo="text",
            marker=dict(
                size=node_sizes,
                color=node_colors,
                line=dict(width=2, color="#FFFFFF"),
            ),
            name="People (Vertices)",
        )
    )

    fig = go.Figure(data=traces)
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=540,
        plot_bgcolor="rgba(248, 250, 252, 0.6)",
    )
    return fig


# ---------------------------------------------------------
# 5. STREAMLIT UI & ROUTING LOGIC
# ---------------------------------------------------------
base_G = build_base_graph()
pred_df, loss_history, node_order, embeddings = train_gnn_link_predictor(base_G)

st.title("🕸️ MutualPath: Warm-Intro & Referral Path Finder")
st.caption(
    "Discrete Mathematics Final Project — Graph Traversal (BFS & Dijkstra) + PyTorch GCN Link Prediction"
)

# Sidebar Controls
st.sidebar.header("🧭 Path Routing Controls")
people = sorted(list(base_G.nodes()))
start_person = st.sidebar.selectbox("Start Person (You)", people, index=0)   # Alya
target_person = st.sidebar.selectbox("Target Person", people, index=15)   # Rafi

algorithm = st.sidebar.radio(
    "Traversal Algorithm",
    [
        "BFS (Minimum Hops / Unweighted)",
        "Dijkstra (Warmest Path / Weighted)",
        "Dijkstra + GNN Predicted Bridges",
    ],
    index=2,
)

gnn_threshold = st.sidebar.slider(
    "GNN Bridge Confidence Threshold",
    min_value=0.50,
    max_value=0.95,
    value=0.72,
    step=0.01,
    help="Unconnected pairs with GCN link probability above this threshold are added as virtual dashed edges.",
)

# Construct Active Graph (optionally injecting GNN edges)
active_G = base_G.copy()
injected_count = 0
if algorithm == "Dijkstra + GNN Predicted Bridges":
    high_conf_links = pred_df[pred_df["GNN Probability"] >= gnn_threshold]
    for _, row in high_conf_links.iterrows():
        u, v, prob = row["Person A"], row["Person B"], row["GNN Probability"]
        if not active_G.has_edge(u, v):
            cost = round(1.0 - prob + 0.05, 3)
            active_G.add_edge(
                u, v, closeness=prob, cost=cost, edge_type="GNN Predicted"
            )
            injected_count += 1

# Compute Shortest Path
path_nodes = []
total_cost = 0.0
error_msg = None

if start_person == target_person:
    error_msg = "Start Person and Target Person are the same. Select two different people."
else:
    try:
        if algorithm == "BFS (Minimum Hops / Unweighted)":
            path_nodes = nx.shortest_path(active_G, source=start_person, target=target_person)
            total_cost = float(len(path_nodes) - 1)
        else:
            path_nodes = nx.dijkstra_path(
                active_G, source=start_person, target=target_person, weight="cost"
            )
            total_cost = sum(
                active_G[path_nodes[i]][path_nodes[i + 1]]["cost"]
                for i in range(len(path_nodes) - 1)
            )
    except nx.NetworkXNoPath:
        error_msg = f"No path exists between {start_person} and {target_person}."

# Fixed layout seeded from base graph so nodes stay stable when toggling algorithms
layout_pos = nx.spring_layout(base_G, seed=42, k=0.85)

# Main Tabs
tab_graph, tab_math, tab_gnn = st.tabs(
    ["🗺️ Referral Path Explorer", "📐 Discrete Math Inspector", "🧠 GNN Link Predictor"]
)

with tab_graph:
    if error_msg:
        st.warning(error_msg)
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Degrees of Separation (Hops)", len(path_nodes) - 1)
        m2.metric("Total Path Cost", f"{total_cost:.3f}")
        m3.metric("Active Vertices |V|", active_G.number_of_nodes())
        m4.metric("Active Edges |E|", f"{active_G.number_of_edges()} (+{injected_count} GNN)")

        st.success(f"**Recommended Introduction Chain:** {'  ➔  '.join(path_nodes)}")

        fig = render_network_plot(active_G, path_nodes, layout_pos)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Step-by-Step Introduction Breakdown")
        step_rows = []
        for i in range(len(path_nodes) - 1):
            u, v = path_nodes[i], path_nodes[i + 1]
            edge = active_G[u][v]
            step_rows.append({
                "Step": i + 1,
                "From": f"{u} ({active_G.nodes[u]['role']})",
                "To": f"{v} ({active_G.nodes[v]['role']})",
                "Connection Type": edge["edge_type"],
                "Affinity / GNN Confidence": edge["closeness"],
                "Edge Weight (Cost)": edge["cost"],
            })
        st.dataframe(pd.DataFrame(step_rows), use_container_width=True, hide_index=True)

with tab_math:
    st.subheader("Graph Theory Invariants & Centrality")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Order |V|", base_G.number_of_nodes())
    c2.metric("Size |E|", base_G.number_of_edges())
    c3.metric("Graph Density", f"{nx.density(base_G):.3f}")
    c4.metric(
        "Diameter",
        nx.diameter(base_G) if nx.is_connected(base_G) else "Disconnected",
    )

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        st.markdown("**Adjacency Matrix $A$ (Base Graph)**")
        adj_df = pd.DataFrame(
            nx.to_numpy_array(base_G, nodelist=people, weight=None).astype(int),
            index=people,
            columns=people,
        )
        st.dataframe(adj_df, use_container_width=True)

    with col_right:
        st.markdown("**Vertex Centrality Metrics**")
        deg_dict = dict(base_G.degree())
        bet_dict = nx.betweenness_centrality(base_G)
        cent_df = pd.DataFrame({
            "Person": people,
            "Degree deg(v)": [deg_dict[p] for p in people],
            "Betweenness Centrality": [round(bet_dict[p], 3) for p in people],
        }).sort_values(by="Betweenness Centrality", ascending=False)
        st.dataframe(cent_df, use_container_width=True, hide_index=True)

with tab_gnn:
    st.subheader("2-Layer Graph Convolutional Network (GCN) Link Prediction")
    st.markdown(
        r"""
        The GCN aggregates each user's interest vector $X$ with their 1-hop and 2-hop neighbors via:
        $$H^{(l+1)} = \sigma\left(\tilde{D}^{-\frac{1}{2}}\tilde{A}\tilde{D}^{-\frac{1}{2}} H^{(l)} W^{(l)}\right)$$
        Link probability between unconnected vertices $(u, v)$ is predicted from their learned embeddings via $\hat{y}_{uv} = \sigma(4 \cdot z_u^\top z_v)$.
        """
    )

    g_col1, g_col2 = st.columns(2)
    with g_col1:
        st.markdown(f"**Top Predicted Bridges for {start_person}**")
        user_preds = pred_df[
            (pred_df["Person A"] == start_person) | (pred_df["Person B"] == start_person)
        ].head(8)
        st.dataframe(user_preds, use_container_width=True, hide_index=True)

    with g_col2:
        st.markdown("**GCN Training Loss (Binary Cross-Entropy)**")
        loss_fig = go.Figure(
            go.Scatter(y=loss_history, mode="lines", line=dict(color="#A855F7", width=2.5))
        )
        loss_fig.update_layout(
            xaxis_title="Epoch",
            yaxis_title="BCE Loss",
            height=300,
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(loss_fig, use_container_width=True)