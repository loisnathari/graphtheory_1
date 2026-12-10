import base64
import heapq
import itertools
import math
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# PAGE CONFIGURATION & VIBRANT CUSTOM STYLING
# ==============================================================================
st.set_page_config(
    page_title="Graph Theory Explorer",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Main Hero Banner */
    .hero-box {
        background: linear-gradient(135deg, #1e3a8a 0%, #0d9488 55%, #059669 100%);
        padding: 2rem 2.2rem;
        border-radius: 18px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px -5px rgba(15, 118, 110, 0.25);
    }
    .hero-box h1 {
        color: white;
        margin-bottom: 0.4rem;
        font-size: 2.1rem;
    }
    .hero-box p {
        color: #f0fdfa;
        font-size: 1.06rem;
        margin-bottom: 0;
    }

    /* Profile Card Styling */
    .student-id {
        color: #475569;
        font-size: 0.92rem;
        font-weight: 600;
        margin-top: -0.35rem;
        margin-bottom: 0.55rem;
    }
    .role-badge {
        display: inline-block;
        background: linear-gradient(90deg, #e0f2fe 0%, #ccfbf1 100%);
        color: #0f766e;
        padding: 0.28rem 0.8rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        margin-bottom: 0.7rem;
        border: 1px solid #99f6e4;
    }

    /* Fun & Colorful Sidebar Layout */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 55%, #134e4a 100%);
    }
    [data-testid="stSidebar"] * {
        color: #f8fafc;
    }
    .sidebar-brand {
        background: linear-gradient(135deg, #3b82f6 0%, #14b8a6 100%);
        padding: 1.1rem 1rem;
        border-radius: 14px;
        text-align: center;
        margin-bottom: 0.8rem;
        box-shadow: 0 6px 16px rgba(20, 184, 166, 0.3);
    }
    .sidebar-brand h2 {
        margin: 0;
        font-size: 1.35rem;
        font-weight: 800;
        color: #ffffff !important;
        letter-spacing: 0.3px;
    }
    .sidebar-brand p {
        margin: 0.25rem 0 0 0;
        font-size: 0.82rem;
        color: #ecfeff !important;
    }

    /* Style Sidebar Radio Buttons as Interactive Menu Pills */
    [data-testid="stSidebar"] .stRadio > div {
        gap: 0.42rem;
    }
    [data-testid="stSidebar"] .stRadio > div > label {
        background-color: rgba(255, 255, 255, 0.07);
        padding: 0.6rem 0.85rem;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.12);
        transition: all 0.2s ease;
        cursor: pointer;
    }
    [data-testid="stSidebar"] .stRadio > div > label:hover {
        background-color: rgba(45, 212, 191, 0.22);
        border-color: #2dd4bf;
        transform: translateX(4px);
    }
    [data-testid="stSidebar"] .stRadio > div > label p {
        font-size: 0.98rem !important;
        font-weight: 600 !important;
    }

    .sidebar-team-box {
        background-color: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 12px;
        padding: 0.85rem 0.95rem;
        font-size: 0.85rem;
        line-height: 1.55;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ASSETS_DIR = Path(__file__).resolve().parent / "assets"

MENU_OPTIONS = [
    "🏠 Home & Team Profile",
    "📊 Graph Visualization",
    "🗺️ Java Route Finder",
    "🌐 Social Network Lab",
    "🧠 Graph Neural Network Visualization",
    "🙏 Thank You",
]

if "selected_menu" not in st.session_state:
    st.session_state.selected_menu = MENU_OPTIONS[0]


def navigate_to(menu_name: str):
    st.session_state.selected_menu = menu_name


# ==============================================================================
# HELPER: LOAD TEAM MEMBER PHOTO FROM GITHUB assets/ FOLDER
# ==============================================================================
def get_member_image_data_uri(base_filename: str, initials: str, bg_color: str) -> tuple[str, bool]:
    """
    Searches for <base_filename>.(jpg|jpeg|png|webp) inside the assets/ folder.
    Returns (data_uri, found_real_photo). Falls back to a clean initials avatar if missing.
    """
    for ext in [".jpg", ".jpeg", ".png", ".webp"]:
        candidate = ASSETS_DIR / f"{base_filename}{ext}"
        if candidate.exists():
            mime = "image/jpeg" if ext in [".jpg", ".jpeg"] else f"image/{ext.lstrip('.')}"
            encoded = base64.b64encode(candidate.read_bytes()).decode("utf-8")
            return f"data:{mime};base64,{encoded}", True

    svg = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="300" height="300" viewBox="0 0 300 300">
        <rect width="300" height="300" rx="150" fill="{bg_color}"/>
        <text x="50%" y="53%" dominant-baseline="middle" text-anchor="middle"
              font-family="Arial, sans-serif" font-size="96" font-weight="bold" fill="#ffffff">
            {initials}
        </text>
    </svg>
    """
    encoded_svg = base64.b64encode(svg.encode("utf-8")).decode("utf-8")
    return f"data:image/svg+xml;base64,{encoded_svg}", False


def compute_pagerank(graph: nx.Graph, alpha: float = 0.85, max_iter: int = 100, tol: float = 1e-6) -> dict:
    """Pure-NumPy PageRank implementation (works without scipy)."""
    nodes = list(graph.nodes())
    n = len(nodes)
    if n == 0:
        return {}
    if graph.number_of_edges() == 0:
        return {node: 1.0 / n for node in nodes}

    adj = nx.to_numpy_array(graph, nodelist=nodes, dtype=float)
    out_degree = adj.sum(axis=1)

    transition = np.zeros((n, n), dtype=float)
    for i in range(n):
        if out_degree[i] > 0:
            transition[:, i] = adj[i] / out_degree[i]
        else:
            transition[:, i] = 1.0 / n

    rank = np.full(n, 1.0 / n, dtype=float)
    teleport = (1.0 - alpha) / n

    for _ in range(max_iter):
        next_rank = alpha * (transition @ rank) + teleport
        if np.abs(next_rank - rank).sum() < tol:
            rank = next_rank
            break
        rank = next_rank

    return {node: float(score) for node, score in zip(nodes, rank)}


# ==============================================================================
# MENU 1: MAIN PAGE (HOME & GROUP IDENTITY)
# ==============================================================================
def render_home():
    st.markdown(
        """
        <div class="hero-box">
            <h1>🕸️ Graph Theory Explorer</h1>
            <p>
                An interactive web application exploring how graphs <b>G = (V, E)</b> power
                matrix representations, Java Island route optimization, social networks, and Graph Neural Networks (GNNs).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.header("👥 Meet Our Team")
    st.write(
        "This web application was created collaboratively by our group of three members. "
        "Below are our profiles and key contributions to the project:"
    )

    team_members = [
        {
            "name": "Lois Nathania Aribowo",
            "student_id": "021202600041",
            "file_stem": "lois",
            "initials": "LN",
            "color": "#1d4ed8",
            "role": "Route Optimization & Geospatial Lead",
            "contributions": [
                "Modeled the 18-city Java Island inter-city highway graph with real GPS coordinates and distances.",
                "Implemented multi-route pathfinding engines (Dijkstra's, A* Search, and BFS) with route comparison.",
                "Built the interactive Java geographic map, road-closure simulator, and route confirmation flow.",
            ],
        },
        {
            "name": "Alqyla Shafina Jamalludin",
            "student_id": "021202600037",
            "file_stem": "alqyla",
            "initials": "AS",
            "color": "#0f766e",
            "role": "Graph Visualization & Social Network Lead",
            "contributions": [
                "Built the interactive Graph Visualization studio with Adjacency, Degree, Incidence, and Laplacian matrices.",
                "Developed the Social Network Lab with live node/edge editing, centrality metrics, and community detection.",
                "Designed the colorful sidebar navigation, profile cards, and unified single-file app architecture.",
            ],
        },
        {
            "name": "Medina Makkahi Karrin",
            "student_id": "021202600031",
            "file_stem": "madina",
            "initials": "MM",
            "color": "#7c3aed",
            "role": "Graph Neural Networks & Theory Lead",
            "contributions": [
                "Built the interactive Graph Neural Network (GNN) visualization with editable numerical node features.",
                "Implemented layer-by-layer neighborhood aggregation (1 to 3 features per node) and hop-hierarchy layouts.",
                "Authored the mathematical explanations, aggregation rules, and assumptions across learning modules.",
            ],
        },
    ]

    cols = st.columns(3, gap="large")
    for col, member in zip(cols, team_members):
        with col:
            with st.container(border=True):
                img_uri, is_real_photo = get_member_image_data_uri(
                    member["file_stem"], member["initials"], member["color"]
                )
                st.markdown(
                    f"""
                    <div style="text-align:center; margin-bottom: 0.75rem;">
                        <img src="{img_uri}" alt="{member['name']}"
                             style="width: 170px; height: 170px; object-fit: cover;
                                    border-radius: 50%; border: 4px solid {member['color']};" />
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if not is_real_photo:
                    st.caption(f"📁 Upload `assets/{member['file_stem']}.jpg` in GitHub to display photo")

                st.subheader(member["name"])
                st.markdown(
                    f"<div class='student-id'>Student ID: {member['student_id']}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(f"<span class='role-badge'>{member['role']}</span>", unsafe_allow_html=True)
                st.markdown("**Contributions:**")
                bullets_md = "\n".join([f"- {item}" for item in member["contributions"]])
                st.markdown(bullets_md)

    st.divider()

    st.header("🧭 Explore the Graph Theory Modules")
    row1 = st.columns(2, gap="medium")
    row2 = st.columns(2, gap="medium")

    with row1[0]:
        with st.container(border=True):
            st.subheader("📊 1. Graph Visualization")
            st.write(
                "Define vertices and edges, toggle directed/undirected and edge weights, inspect "
                "Adjacency, Degree, Incidence, and Laplacian matrices, and run Dijkstra's shortest path."
            )
            st.button(
                "Open Graph Visualization ➡️",
                key="btn_go_gv",
                on_click=navigate_to,
                args=("📊 Graph Visualization",),
                use_container_width=True,
            )

    with row1[1]:
        with st.container(border=True):
            st.subheader("🗺️ 2. Java Route Finder")
            st.write(
                "Compare multiple route options across 18 cities in Java Island, see which route "
                "suits your trip best, and confirm your chosen path."
            )
            st.button(
                "Open Java Route Finder ➡️",
                key="btn_go_java",
                on_click=navigate_to,
                args=("🗺️ Java Route Finder",),
                use_container_width=True,
            )

    with row2[0]:
        with st.container(border=True):
            st.subheader("🌐 3. Social Network Lab")
            st.write(
                "Test an interactive social graph first—friend recommendations, centrality, and "
                "communities—then read the Graph Theory explanation below."
            )
            st.button(
                "Open Social Network Lab ➡️",
                key="btn_go_social",
                on_click=navigate_to,
                args=("🌐 Social Network Lab",),
                use_container_width=True,
            )

    with row2[1]:
        with st.container(border=True):
            st.subheader("🧠 4. Graph Neural Network Visualization")
            st.write(
                "Edit numerical node features (1 to 3 features per node), visualize neighborhood "
                "message passing across layers, and review the aggregation rules."
            )
            st.button(
                "Open GNN Visualization ➡️",
                key="btn_go_gnn",
                on_click=navigate_to,
                args=("🧠 Graph Neural Network Visualization",),
                use_container_width=True,
            )


# ==============================================================================
# MENU 2: GRAPH VISUALIZATION (MATRICES & DIJKSTRA SHORTEST PATH)
# ==============================================================================
def render_graph_visualization():
    st.title("📊 Graph Visualization & Matrix Explorer")
    st.write(
        "Build custom directed or undirected graphs with nonnegative edge weights, inspect fundamental "
        "**Graph Theory Matrices** (Adjacency, Degree, Incidence, and Laplacian), and visualize "
        "**Dijkstra's Shortest-Path Algorithm**."
    )

    # Initialize default custom graph in session state
    if "gv_vertices" not in st.session_state:
        st.session_state.gv_vertices = ["A", "B", "C", "D", "E"]
        st.session_state.gv_edges = [
            ("A", "B", 4.0),
            ("A", "C", 2.0),
            ("B", "C", 1.0),
            ("B", "D", 5.0),
            ("C", "D", 8.0),
            ("C", "E", 10.0),
            ("D", "E", 2.0),
        ]

    # --------------------------------------------------------------------------
    # STEP 1: GRAPH SETTINGS & VERTEX/EDGE BUILDER
    # --------------------------------------------------------------------------
    with st.container(border=True):
        st.markdown("### 🛠️ 1. Define Graph Properties, Vertices & Edges")
        cfg1, cfg2, cfg3 = st.columns([1.1, 1.1, 1.3])
        with cfg1:
            graph_type = st.radio(
                "Graph Directionality:",
                ["Undirected Graph", "Directed Graph (Digraph)"],
                horizontal=False,
            )
            is_directed = graph_type.startswith("Directed")
        with cfg2:
            weight_mode = st.radio(
                "Edge Weights:",
                ["Weighted (Nonnegative Weights)", "Unweighted (All Weights = 1)"],
                horizontal=False,
            )
            is_weighted = weight_mode.startswith("Weighted")
        with cfg3:
            st.markdown("**Quick Graph Presets:**")
            p_col1, p_col2 = st.columns(2)
            with p_col1:
                if st.button("Load Sample Graph", use_container_width=True):
                    st.session_state.gv_vertices = ["A", "B", "C", "D", "E"]
                    st.session_state.gv_edges = [
                        ("A", "B", 4.0),
                        ("A", "C", 2.0),
                        ("B", "C", 1.0),
                        ("B", "D", 5.0),
                        ("C", "D", 8.0),
                        ("C", "E", 10.0),
                        ("D", "E", 2.0),
                    ]
                    st.rerun()
            with p_col2:
                if st.button("Load 4-Cycle K₄", use_container_width=True):
                    st.session_state.gv_vertices = ["V1", "V2", "V3", "V4"]
                    st.session_state.gv_edges = [
                        ("V1", "V2", 3.0),
                        ("V2", "V3", 2.0),
                        ("V3", "V4", 4.0),
                        ("V4", "V1", 1.0),
                        ("V1", "V3", 6.0),
                    ]
                    st.rerun()

        st.divider()
        v_col, e_col = st.columns([1, 1.6], gap="large")

        # Vertex Manager
        with v_col:
            st.markdown("**Vertices ($V$)**")
            new_v = st.text_input("New Vertex Label:", placeholder="e.g., F or V5", key="gv_new_v")
            vb1, vb2 = st.columns(2)
            with vb1:
                if st.button("➕ Add Vertex", use_container_width=True):
                    clean_v = new_v.strip()
                    if clean_v and clean_v not in st.session_state.gv_vertices:
                        st.session_state.gv_vertices.append(clean_v)
                        st.rerun()
            with vb2:
                if len(st.session_state.gv_vertices) > 1:
                    rem_v = st.selectbox(
                        "Vertex to remove",
                        st.session_state.gv_vertices,
                        label_visibility="collapsed",
                        key="gv_rem_v_sel",
                    )
                    if st.button("🗑️ Remove Vertex", use_container_width=True):
                        st.session_state.gv_vertices.remove(rem_v)
                        st.session_state.gv_edges = [
                            (u, v, w)
                            for u, v, w in st.session_state.gv_edges
                            if u != rem_v and v != rem_v
                        ]
                        st.rerun()

            st.caption(f"Current Vertices ({len(st.session_state.gv_vertices)}): {', '.join(st.session_state.gv_vertices)}")

        # Edge Manager
        with e_col:
            st.markdown("**Edges ($E$)**")
            verts = st.session_state.gv_vertices
            if len(verts) >= 2:
                ec1, ec2, ec3 = st.columns([1, 1, 1])
                with ec1:
                    eu = st.selectbox("From Vertex", verts, index=0, key="gv_eu")
                with ec2:
                    ev = st.selectbox("To Vertex", verts, index=min(1, len(verts) - 1), key="gv_ev")
                with ec3:
                    ew = st.number_input(
                        "Edge Weight (≥ 0)",
                        min_value=0.0,
                        value=1.0,
                        step=1.0,
                        disabled=not is_weighted,
                        key="gv_ew",
                    )

                eb1, eb2 = st.columns(2)
                with eb1:
                    if st.button("🔗 Add / Update Edge", use_container_width=True):
                        if eu == ev:
                            st.warning("Self-loops are excluded so simple-graph matrices remain well-defined.")
                        else:
                            weight_val = float(ew) if is_weighted else 1.0
                            updated = []
                            replaced = False
                            for u, v, w in st.session_state.gv_edges:
                                same_edge = (u == eu and v == ev) if is_directed else ({u, v} == {eu, ev})
                                if same_edge:
                                    updated.append((eu, ev, weight_val))
                                    replaced = True
                                else:
                                    updated.append((u, v, w))
                            if not replaced:
                                updated.append((eu, ev, weight_val))
                            st.session_state.gv_edges = updated
                            st.rerun()
                with eb2:
                    if st.button("✂️ Remove Edge", use_container_width=True):
                        st.session_state.gv_edges = [
                            (u, v, w)
                            for u, v, w in st.session_state.gv_edges
                            if not ((u == eu and v == ev) if is_directed else ({u, v} == {eu, ev}))
                        ]
                        st.rerun()

            if st.session_state.gv_edges:
                edge_summary = [
                    f"{u} {'➔' if is_directed else '—'} {v}" + (f" (w={w:g})" if is_weighted else "")
                    for u, v, w in st.session_state.gv_edges
                ]
                st.caption(f"Current Edges ({len(edge_summary)}): " + " | ".join(edge_summary))
            else:
                st.caption("No edges defined yet. Add an edge above.")

    # Build the active NetworkX graph
    verts = st.session_state.gv_vertices
    G_active = nx.DiGraph() if is_directed else nx.Graph()
    G_active.add_nodes_from(verts)
    for u, v, w in st.session_state.gv_edges:
        if u in verts and v in verts and u != v:
            G_active.add_edge(u, v, weight=float(w) if is_weighted else 1.0)

    # --------------------------------------------------------------------------
    # STEP 2: DIJKSTRA'S SHORTEST-PATH CONTROLS & INTERACTIVE GRAPH
    # --------------------------------------------------------------------------
    st.subheader("🚀 2. Interactive Graph & Dijkstra's Shortest-Path Finder")

    shortest_path_nodes: list[str] = []
    shortest_path_edges: set[tuple[str, str]] = set()
    shortest_dist: float | None = None

    if len(verts) >= 2:
        sp_c1, sp_c2, sp_c3 = st.columns([1, 1, 1.6])
        with sp_c1:
            src_v = st.selectbox("Source Vertex (Start):", verts, index=0, key="gv_src")
        with sp_c2:
            dst_v = st.selectbox("Destination Vertex (Target):", verts, index=len(verts) - 1, key="gv_dst")
        with sp_c3:
            if src_v == dst_v:
                st.info(f"Source and Destination are both **{src_v}** (Total Distance = **0**).")
            elif nx.has_path(G_active, src_v, dst_v):
                shortest_path_nodes = nx.dijkstra_path(G_active, src_v, dst_v, weight="weight")
                shortest_dist = nx.dijkstra_path_length(G_active, src_v, dst_v, weight="weight")
                for i in range(len(shortest_path_nodes) - 1):
                    u_p, v_p = shortest_path_nodes[i], shortest_path_nodes[i + 1]
                    if is_directed:
                        shortest_path_edges.add((u_p, v_p))
                    else:
                        shortest_path_edges.add(tuple(sorted((u_p, v_p))))
                st.success(
                    f"**Dijkstra Shortest Path:** {' ➔ '.join(shortest_path_nodes)}  |  "
                    f"**Total Distance:** `{shortest_dist:g}`"
                )
            else:
                st.warning(f"No valid path exists from **{src_v}** to **{dst_v}**.")

    # Circular / Spring structured layout for clean visibility
    pos = nx.circular_layout(G_active) if len(verts) <= 8 else nx.spring_layout(G_active, seed=42)
    fig_gv = go.Figure()

    # Draw edges
    for u, v, data in G_active.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_key = (u, v) if is_directed else tuple(sorted((u, v)))
        is_sp = edge_key in shortest_path_edges

        line_color = "#ef4444" if is_sp else "#64748b"
        line_width = 4.5 if is_sp else 2.2

        fig_gv.add_trace(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(width=line_width, color=line_color),
                hoverinfo="none",
                showlegend=False,
            )
        )

        # Add directional arrowhead annotation for directed graphs
        if is_directed:
            dx, dy = x1 - x0, y1 - y0
            dist_xy = math.hypot(dx, dy)
            if dist_xy > 1e-6:
                # Shorten endpoint slightly so arrowhead sits cleanly right outside the target node circle
                shrink = 0.11
                ax_end = x1 - (dx / dist_xy) * shrink
                ay_end = y1 - (dy / dist_xy) * shrink
                fig_gv.add_annotation(
                    x=ax_end,
                    y=ay_end,
                    ax=x0,
                    ay=y0,
                    xref="x",
                    yref="y",
                    axref="x",
                    ayref="y",
                    showarrow=True,
                    arrowhead=3,
                    arrowsize=1.6,
                    arrowwidth=2.2 if is_sp else 1.6,
                    arrowcolor=line_color,
                )

        # Edge weight label (offset slightly for directed graphs so opposite edges don't overlap)
        if is_weighted:
            mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            if is_directed:
                dx, dy = x1 - x0, y1 - y0
                length = math.hypot(dx, dy) or 1.0
                mx += -dy / length * 0.07
                my += dx / length * 0.07
            fig_gv.add_trace(
                go.Scatter(
                    x=[mx],
                    y=[my],
                    mode="text",
                    text=[f"<b>{data['weight']:g}</b>"],
                    textfont=dict(size=13, color="#dc2626" if is_sp else "#0f172a"),
                    hoverinfo="none",
                    showlegend=False,
                )
            )

    # Draw vertices
    node_colors = []
    for n in verts:
        if shortest_path_nodes and n == shortest_path_nodes[0]:
            node_colors.append("#16a34a")  # Source
        elif shortest_path_nodes and n == shortest_path_nodes[-1]:
            node_colors.append("#dc2626")  # Destination
        elif n in shortest_path_nodes:
            node_colors.append("#f59e0b")  # Intermediate shortest-path node
        else:
            node_colors.append("#2563eb")  # Standard vertex

    fig_gv.add_trace(
        go.Scatter(
            x=[pos[n][0] for n in verts],
            y=[pos[n][1] for n in verts],
            mode="markers+text",
            marker=dict(size=34, color=node_colors, line=dict(width=2.5, color="white")),
            text=verts,
            textposition="middle center",
            textfont=dict(color="white", size=13, family="Arial Black"),
            hovertext=[
                f"Vertex: <b>{n}</b><br>Degree: {G_active.degree(n)}"
                for n in verts
            ],
            hoverinfo="text",
            showlegend=False,
        )
    )

    fig_gv.update_layout(
        title=f"Interactive {graph_type} ({len(verts)} Vertices, {G_active.number_of_edges()} Edges)",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.35, 1.35]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.35, 1.35]),
        margin=dict(l=15, r=15, t=45, b=15),
        height=430,
        plot_bgcolor="rgba(248, 250, 252, 0.95)",
    )
    st.plotly_chart(fig_gv, use_container_width=True)
    st.caption(
        "🟢 Source Vertex | 🔴 Destination Vertex | 🟠 Shortest Path Intermediate | 🔵 Other Vertices | Red Edges = Dijkstra Shortest Path"
    )

    st.divider()

    # --------------------------------------------------------------------------
    # STEP 3: GRAPH MATRICES (FOR UNDIRECTED, UNWEIGHTED GRAPH)
    # --------------------------------------------------------------------------
    st.subheader("🧮 3. Graph Theory Matrices (Undirected, Unweighted Graph)")
    if is_directed or is_weighted:
        st.info(
            "Note: By standard definition, the **Degree**, **Incidence**, and **Laplacian** matrices below are "
            "computed on the underlying **undirected, unweighted** simple graph $G = (V, E)$."
        )

    # Construct underlying undirected, unweighted simple graph G_simple
    G_simple = nx.Graph()
    G_simple.add_nodes_from(verts)
    for u, v, _ in st.session_state.gv_edges:
        if u in verts and v in verts and u != v:
            G_simple.add_edge(u, v)

    n_v = len(verts)
    simple_edges = list(G_simple.edges())
    n_e = len(simple_edges)

    if n_v == 0:
        st.warning("Add at least one vertex to inspect graph matrices.")
        return

    # 1. Adjacency Matrix A (n x n)
    adj_mat = nx.to_numpy_array(G_simple, nodelist=verts, dtype=int)
    df_adj = pd.DataFrame(adj_mat, index=verts, columns=verts)

    # 2. Degree Matrix D (n x n)
    degrees = [G_simple.degree(v) for v in verts]
    deg_mat = np.diag(degrees)
    df_deg = pd.DataFrame(deg_mat, index=verts, columns=verts)

    # 3. Incidence Matrix M (n x m)
    if n_e > 0:
        inc_mat = np.zeros((n_v, n_e), dtype=int)
        v_idx_map = {v: i for i, v in enumerate(verts)}
        edge_cols = []
        for e_idx, (u, v) in enumerate(simple_edges):
            inc_mat[v_idx_map[u], e_idx] = 1
            inc_mat[v_idx_map[v], e_idx] = 1
            edge_cols.append(f"e{e_idx + 1} ({u}-{v})")
        df_inc = pd.DataFrame(inc_mat, index=verts, columns=edge_cols)
    else:
        df_inc = pd.DataFrame(index=verts)

    # 4. Laplacian Matrix L = D - A (n x n)
    lap_mat = deg_mat - adj_mat
    df_lap = pd.DataFrame(lap_mat, index=verts, columns=verts)

    m_row1_c1, m_row1_c2 = st.columns(2, gap="large")
    with m_row1_c1:
        with st.container(border=True):
            st.markdown("**1. Adjacency Matrix ($A$)**")
            st.caption("$A_{ij} = 1$ if vertex $i$ is adjacent to vertex $j$, otherwise $0$.")
            st.dataframe(df_adj, use_container_width=True)

    with m_row1_c2:
        with st.container(border=True):
            st.markdown("**2. Degree Matrix ($D$)**")
            st.caption("Diagonal matrix where $D_{ii} = \\deg(v_i)$ and off-diagonal entries are $0$.")
            st.dataframe(df_deg, use_container_width=True)

    m_row2_c1, m_row2_c2 = st.columns(2, gap="large")
    with m_row2_c1:
        with st.container(border=True):
            st.markdown("**3. Incidence Matrix ($M$)**")
            st.caption("Rows represent vertices ($|V|$) and columns represent edges ($|E|$); $M_{ie} = 1$ if vertex $i$ touches edge $e$.")
            if n_e > 0:
                st.dataframe(df_inc, use_container_width=True)
            else:
                st.info("Add at least one edge to display the Incidence Matrix.")

    with m_row2_c2:
        with st.container(border=True):
            st.markdown("**4. Laplacian Matrix ($L = D - A$)**")
            st.caption("Combines degree and adjacency information; used in spectral clustering and GNNs.")
            st.dataframe(df_lap, use_container_width=True)


# ==============================================================================
# MENU 3: JAVA ISLAND ROUTE FINDER (MULTIPLE ROUTE OPTIONS + USER CONFIRMATION)
# ==============================================================================
JAVA_CITIES = {
    "Merak": (-5.9333, 106.0000, "Banten"),
    "Serang": (-6.1149, 106.1502, "Banten"),
    "Jakarta": (-6.2088, 106.8456, "DKI Jakarta"),
    "Bogor": (-6.5971, 106.8060, "West Java"),
    "Bandung": (-6.9175, 107.6191, "West Java"),
    "Cirebon": (-6.7320, 108.5523, "West Java"),
    "Tasikmalaya": (-7.3274, 108.2207, "West Java"),
    "Tegal": (-6.8694, 109.1402, "Central Java"),
    "Purwokerto": (-7.4243, 109.2396, "Central Java"),
    "Semarang": (-6.9667, 110.4167, "Central Java"),
    "Yogyakarta": (-7.7956, 110.3695, "DI Yogyakarta"),
    "Surakarta": (-7.5755, 110.8243, "Central Java"),
    "Madiun": (-7.6298, 111.5239, "East Java"),
    "Kediri": (-7.8480, 112.0178, "East Java"),
    "Surabaya": (-7.2575, 112.7521, "East Java"),
    "Malang": (-7.9666, 112.6326, "East Java"),
    "Probolinggo": (-7.7543, 113.2159, "East Java"),
    "Banyuwangi": (-8.2192, 114.3691, "East Java"),
}

JAVA_ROADS = [
    ("Merak", "Serang", 32, "Northern Coast Corridor"),
    ("Serang", "Jakarta", 88, "Banten - Jakarta Corridor"),
    ("Jakarta", "Bogor", 56, "Jagorawi Highland Link"),
    ("Jakarta", "Bandung", 152, "Cipularang Highland Route"),
    ("Jakarta", "Cirebon", 218, "Pantura North Coast Highway"),
    ("Bogor", "Bandung", 122, "Puncak - Priangan Pass"),
    ("Bandung", "Cirebon", 132, "Cisumdawu Corridor"),
    ("Bandung", "Tasikmalaya", 114, "South Priangan Route"),
    ("Cirebon", "Tegal", 75, "Pantura North Coast Highway"),
    ("Cirebon", "Purwokerto", 145, "Central Mountain Cross-Link"),
    ("Tasikmalaya", "Purwokerto", 156, "Southern Java Artery"),
    ("Tegal", "Purwokerto", 98, "Slamet Foothills Link"),
    ("Tegal", "Semarang", 164, "Pantura North Coast Highway"),
    ("Purwokerto", "Yogyakarta", 168, "Southern Java Artery"),
    ("Semarang", "Yogyakarta", 128, "Joglosemar Central Link"),
    ("Semarang", "Surakarta", 104, "Trans-Java Central Toll"),
    ("Yogyakarta", "Surakarta", 65, "Jogja - Solo Corridor"),
    ("Surakarta", "Madiun", 108, "Trans-Java East Corridor"),
    ("Yogyakarta", "Madiun", 168, "Southern East-Java Link"),
    ("Madiun", "Kediri", 76, "Wilis Southern Corridor"),
    ("Madiun", "Surabaya", 165, "Trans-Java Main Toll"),
    ("Kediri", "Malang", 104, "Brantas Highland Route"),
    ("Kediri", "Surabaya", 124, "Kertosono - Surabaya Link"),
    ("Surabaya", "Malang", 92, "Pandaan - Malang Corridor"),
    ("Surabaya", "Probolinggo", 101, "Eastern Coastal Highway"),
    ("Malang", "Probolinggo", 96, "Bromo Southern Bypass"),
    ("Probolinggo", "Banyuwangi", 192, "Tapal Kuda Eastern Artery"),
]


def haversine_km(city_a: str, city_b: str) -> float:
    lat1, lon1, _ = JAVA_CITIES[city_a]
    lat2, lon2, _ = JAVA_CITIES[city_b]
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def find_candidate_routes(graph: nx.Graph, start: str, goal: str, max_options: int = 3) -> list[dict]:
    if not nx.has_path(graph, start, goal):
        return []

    candidate_paths: list[list[str]] = []
    for p in itertools.islice(nx.shortest_simple_paths(graph, start, goal, weight="weight"), max_options):
        if p not in candidate_paths:
            candidate_paths.append(p)

    bfs_path = nx.shortest_path(graph, start, goal)
    if bfs_path not in candidate_paths:
        if len(candidate_paths) < max_options:
            candidate_paths.append(bfs_path)
        else:
            candidate_paths[-1] = bfs_path

    enriched = []
    for p in candidate_paths:
        total_km = sum(graph[p[i]][p[i + 1]]["weight"] for i in range(len(p) - 1))
        stops = len(p)
        est_hours = total_km / 65.0
        hrs = int(est_hours)
        mins = int(round((est_hours - hrs) * 60))
        corridors = list(dict.fromkeys(graph[p[i]][p[i + 1]]["corridor"] for i in range(len(p) - 1)))
        enriched.append(
            {
                "path": p,
                "total_km": total_km,
                "stops": stops,
                "time_str": f"{hrs}h {mins}m",
                "corridors": corridors,
            }
        )

    min_km = min(r["total_km"] for r in enriched)
    min_stops = min(r["stops"] for r in enriched)

    for idx, r in enumerate(enriched):
        extra_km = r["total_km"] - min_km
        if idx == 0:
            r["title"] = "Option 1: 🏆 Shortest & Fastest Route"
            r["best_for"] = (
                "Best for saving fuel and reaching your destination in the minimum distance "
                f"({r['total_km']} km, {r['time_str']})."
            )
        elif r["stops"] == min_stops and r["stops"] < enriched[0]["stops"]:
            r["title"] = f"Option {idx + 1}: 🚏 Fewest City Stops Route (+{extra_km} km)"
            r["best_for"] = (
                f"Best for steady highway cruising with fewer city intersections ({r['stops']} cities total)."
            )
        elif idx == 1:
            r["title"] = f"Option {idx + 1}: 🛣️ Alternative Corridor Route (+{extra_km} km)"
            r["best_for"] = (
                f"Best backup route if the primary highway has congestion; travels via {', '.join(r['corridors'][:2])}."
            )
        else:
            r["title"] = f"Option {idx + 1}: 🌄 Scenic / Secondary Route (+{extra_km} km)"
            r["best_for"] = (
                f"Best for multi-city sightseeing or visiting intermediate hubs ({' ➔ '.join(r['path'][1:-1]) or 'Direct'})."
            )

    return enriched


def render_java_route():
    st.title("🗺️ Java Island Route Finder")
    st.write(
        "Model inter-city highways across **Java Island** as a weighted graph $G = (V, E, w)$. "
        "Compare **multiple candidate routes**, see which route suits your needs best, and **confirm your choice**."
    )

    city_names = list(JAVA_CITIES.keys())

    with st.container(border=True):
        c1, c2 = st.columns(2)
        with c1:
            origin = st.selectbox("Origin City", city_names, index=city_names.index("Jakarta"))
        with c2:
            destination = st.selectbox("Destination City", city_names, index=city_names.index("Surabaya"))

        road_labels = [f"{u} — {v} ({w} km)" for u, v, w, _ in JAVA_ROADS]
        blocked_labels = st.multiselect(
            "Simulate Closed Roads / Traffic Blockages (Optional):",
            options=road_labels,
            help="Block one or more roads to see how alternative route options dynamically adapt.",
        )

    route_query_key = f"{origin}|{destination}|{','.join(sorted(blocked_labels))}"
    if st.session_state.get("last_route_query") != route_query_key:
        st.session_state.last_route_query = route_query_key
        st.session_state.confirmed_route_idx = None
        st.session_state.selected_route_idx = 0

    g_java = nx.Graph()
    for city, (lat, lon, prov) in JAVA_CITIES.items():
        g_java.add_node(city, lat=lat, lon=lon, province=prov)

    blocked_pairs = set()
    for label in blocked_labels:
        pair_part = label.split(" (")[0]
        u, v = pair_part.split(" — ")
        blocked_pairs.add(tuple(sorted((u, v))))

    for u, v, w, corridor in JAVA_ROADS:
        if tuple(sorted((u, v))) not in blocked_pairs:
            g_java.add_edge(u, v, weight=w, corridor=corridor)

    if origin == destination:
        st.info("Origin and Destination are the same city! Please select two different cities.")
        return

    route_options = find_candidate_routes(g_java, origin, destination, max_options=3)

    if not route_options:
        st.error(
            f"No valid route exists between **{origin}** and **{destination}** with the current road closures! "
            "Try reopening a road above."
        )
        return

    st.subheader(f"🧭 Available Route Options ({len(route_options)} Routes Found)")

    opt_cols = st.columns(len(route_options), gap="medium")
    for idx, (col, opt) in enumerate(zip(opt_cols, route_options)):
        with col:
            with st.container(border=True):
                st.markdown(f"#### {opt['title']}")
                st.markdown(f"**Path:** {' ➔ '.join(opt['path'])}")
                st.markdown(
                    f"- **Distance:** {opt['total_km']} km\n"
                    f"- **Est. Time:** {opt['time_str']}\n"
                    f"- **Stops:** {opt['stops']} cities"
                )
                st.info(f"💡 {opt['best_for']}")

    with st.container(border=True):
        st.markdown("### ✅ Choose & Confirm Your Preferred Route")
        sel_col, btn_col = st.columns([2.2, 1])
        with sel_col:
            option_titles = [opt["title"] for opt in route_options]
            chosen_idx = st.radio(
                "Select which route option suits your trip best:",
                options=list(range(len(route_options))),
                format_func=lambda i: f"{option_titles[i]}  —  ({' ➔ '.join(route_options[i]['path'])})",
                index=min(st.session_state.selected_route_idx, len(route_options) - 1),
                key="route_option_radio",
            )
            st.session_state.selected_route_idx = chosen_idx
        with btn_col:
            st.write("")
            st.write("")
            if st.button("✅ Confirm Route Choice", type="primary", use_container_width=True):
                st.session_state.confirmed_route_idx = chosen_idx

        active_opt = route_options[chosen_idx]
        if st.session_state.confirmed_route_idx == chosen_idx:
            st.success(
                f"🎉 **Route Confirmed!** You selected **{active_opt['title']}**: "
                f"**{' ➔ '.join(active_opt['path'])}** ({active_opt['total_km']} km, ~{active_opt['time_str']})."
            )
        else:
            st.warning(
                f"Previewing **{active_opt['title']}**. Click **✅ Confirm Route Choice** to lock in this route."
            )

    path = active_opt["path"]
    total_km = active_opt["total_km"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Selected Route Distance", f"{int(total_km)} km")
    m2.metric("Est. Travel Time", active_opt["time_str"])
    m3.metric("Cities Along Route", f"{len(path)} cities")
    m4.metric("Direct Air Distance", f"{int(round(haversine_km(origin, destination)))} km")

    path_edges = {tuple(sorted((path[i], path[i + 1]))) for i in range(len(path) - 1)}

    alt_edges = set()
    for idx, opt in enumerate(route_options):
        if idx != chosen_idx:
            p = opt["path"]
            for i in range(len(p) - 1):
                edge_pair = tuple(sorted((p[i], p[i + 1])))
                if edge_pair not in path_edges:
                    alt_edges.add(edge_pair)

    tab_map, tab_graph, tab_table = st.tabs(
        ["🗺️ Java Geographic Map", "🕸️ Abstract Graph Topology", "📋 Segment-by-Segment Table"]
    )

    with tab_map:
        fig_map = go.Figure()

        for u, v, data in g_java.edges(data=True):
            pair = tuple(sorted((u, v)))
            if pair not in path_edges and pair not in alt_edges:
                lat_u, lon_u, _ = JAVA_CITIES[u]
                lat_v, lon_v, _ = JAVA_CITIES[v]
                fig_map.add_trace(
                    go.Scattermap(
                        lat=[lat_u, lat_v],
                        lon=[lon_u, lon_v],
                        mode="lines",
                        line=dict(width=1.8, color="#cbd5e1"),
                        hoverinfo="text",
                        text=f"{u} - {v}: {data['weight']} km",
                        showlegend=False,
                    )
                )

        first_alt = True
        for u, v in alt_edges:
            lat_u, lon_u, _ = JAVA_CITIES[u]
            lat_v, lon_v, _ = JAVA_CITIES[v]
            fig_map.add_trace(
                go.Scattermap(
                    lat=[lat_u, lat_v],
                    lon=[lon_u, lon_v],
                    mode="lines",
                    line=dict(width=3.5, color="#3b82f6"),
                    hoverinfo="text",
                    text=f"Alternative Corridor: {u} - {v} ({g_java[u][v]['weight']} km)",
                    name="Alternative Route Options",
                    showlegend=first_alt,
                )
            )
            first_alt = False

        fig_map.add_trace(
            go.Scattermap(
                lat=[JAVA_CITIES[c][0] for c in path],
                lon=[JAVA_CITIES[c][1] for c in path],
                mode="lines",
                line=dict(width=5.5, color="#ef4444"),
                name=f"Selected: {active_opt['title']}",
            )
        )

        colors = [
            "#16a34a"
            if c == origin
            else ("#dc2626" if c == destination else ("#f59e0b" if c in path else "#334155"))
            for c in city_names
        ]
        sizes = [15 if c in (origin, destination) else (12 if c in path else 9) for c in city_names]

        fig_map.add_trace(
            go.Scattermap(
                lat=[JAVA_CITIES[c][0] for c in city_names],
                lon=[JAVA_CITIES[c][1] for c in city_names],
                mode="markers+text",
                marker=dict(size=sizes, color=colors),
                text=city_names,
                textposition="top center",
                hovertext=[f"{c} ({JAVA_CITIES[c][2]})" for c in city_names],
                hoverinfo="text",
                name="Cities",
            )
        )

        fig_map.update_layout(
            map=dict(style="open-street-map", center=dict(lat=-7.15, lon=110.2), zoom=5.7),
            margin=dict(l=0, r=0, t=10, b=0),
            height=500,
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        )
        st.plotly_chart(fig_map, use_container_width=True)

    with tab_graph:
        pos = {c: (JAVA_CITIES[c][1], JAVA_CITIES[c][0]) for c in city_names}
        fig_net = go.Figure()

        for u, v, data in g_java.edges(data=True):
            pair = tuple(sorted((u, v)))
            is_opt = pair in path_edges
            is_alt = pair in alt_edges
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            fig_net.add_trace(
                go.Scatter(
                    x=[x0, x1, None],
                    y=[y0, y1, None],
                    mode="lines",
                    line=dict(
                        width=4.5 if is_opt else (3.0 if is_alt else 1.5),
                        color="#ef4444" if is_opt else ("#3b82f6" if is_alt else "#cbd5e1"),
                        dash="solid" if not is_alt else "dash",
                    ),
                    hoverinfo="none",
                    showlegend=False,
                )
            )
            fig_net.add_trace(
                go.Scatter(
                    x=[(x0 + x1) / 2],
                    y=[(y0 + y1) / 2],
                    mode="text",
                    text=[f"{data['weight']}"],
                    textfont=dict(size=10, color="#b91c1c" if is_opt else "#64748b"),
                    hoverinfo="none",
                    showlegend=False,
                )
            )

        node_colors = [
            "#16a34a"
            if c == origin
            else ("#dc2626" if c == destination else ("#f59e0b" if c in path else "#3b82f6"))
            for c in city_names
        ]
        fig_net.add_trace(
            go.Scatter(
                x=[pos[c][0] for c in city_names],
                y=[pos[c][1] for c in city_names],
                mode="markers+text",
                marker=dict(size=18, color=node_colors, line=dict(width=2, color="white")),
                text=city_names,
                textposition="top center",
                hovertext=[f"{c} — {JAVA_CITIES[c][2]}" for c in city_names],
                hoverinfo="text",
                showlegend=False,
            )
        )
        fig_net.update_layout(
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            margin=dict(l=10, r=10, t=10, b=10),
            height=460,
            plot_bgcolor="rgba(248, 250, 252, 0.8)",
        )
        st.plotly_chart(fig_net, use_container_width=True)
        st.caption("🔴 Red Solid = Selected Route | 🔵 Blue Dashed = Alternative Route Options | ⚪ Gray = Other Highways")

    with tab_table:
        rows = []
        cum_km = 0
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            seg_km = g_java[u][v]["weight"]
            cum_km += seg_km
            rows.append(
                {
                    "Step": i + 1,
                    "From City": u,
                    "To City": v,
                    "Highway Corridor": g_java[u][v]["corridor"],
                    "Segment Distance (km)": seg_km,
                    "Cumulative Distance (km)": cum_km,
                    "Est. Segment Time (min)": round((seg_km / 65.0) * 60),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ==============================================================================
# MENU 4: GRAPH THEORY IN SOCIAL NETWORKS (APPLICATION FIRST -> EXPLANATION AFTER)
# ==============================================================================
def render_social_network():
    st.title("🌐 Graph Theory in Social Networks")
    st.write(
        "Explore how social media platforms analyze friendships, influence, and communities—**try the "
        "interactive Social Network Lab first**, then read the **Graph Theory Explanation** below."
    )

    # PART 1: INTERACTIVE SOCIAL NETWORK APPLICATION (FIRST)
    st.header("1️⃣ Interactive Social Network Application")

    presets = {
        "University Student Club": [
            ("Lois", "Alqyla"),
            ("Lois", "Medina"),
            ("Alqyla", "Medina"),
            ("Lois", "Raka"),
            ("Alqyla", "Nadia"),
            ("Medina", "Dimas"),
            ("Raka", "Nadia"),
            ("Raka", "Tari"),
            ("Nadia", "Tari"),
            ("Dimas", "Bima"),
            ("Dimas", "Salsa"),
            ("Bima", "Salsa"),
            ("Salsa", "Tari"),
            ("Bima", "Fajar"),
        ],
        "Tech Influencer Ecosystem": [
            ("Alya", "Budi"),
            ("Alya", "Citra"),
            ("Alya", "Deni"),
            ("Alya", "Eka"),
            ("Budi", "Citra"),
            ("Citra", "Fani"),
            ("Deni", "Gita"),
            ("Eka", "Hendra"),
            ("Fani", "Gita"),
            ("Gita", "Hendra"),
            ("Hendra", "Indra"),
        ],
    }

    if "sn_edges" not in st.session_state:
        st.session_state.sn_edges = list(presets["University Student Club"])
        st.session_state.sn_nodes = sorted({u for e in st.session_state.sn_edges for u in e})

    with st.container(border=True):
        ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1.2, 1.4])

        with ctrl1:
            chosen_preset = st.selectbox("Load Network Preset:", list(presets.keys()))
            if st.button("Reset to Selected Preset", use_container_width=True):
                st.session_state.sn_edges = list(presets[chosen_preset])
                st.session_state.sn_nodes = sorted({u for e in st.session_state.sn_edges for u in e})
                st.rerun()

        with ctrl2:
            new_person = st.text_input("Add New Person (Node):", placeholder="e.g., Zahra")
            if st.button("Add Person", use_container_width=True):
                clean_name = new_person.strip()
                if clean_name and clean_name not in st.session_state.sn_nodes:
                    st.session_state.sn_nodes.append(clean_name)
                    st.rerun()

        with ctrl3:
            if len(st.session_state.sn_nodes) >= 2:
                p_a, p_b = st.columns(2)
                with p_a:
                    u_sel = st.selectbox("Person A", st.session_state.sn_nodes, key="u_edge")
                with p_b:
                    v_sel = st.selectbox(
                        "Person B",
                        st.session_state.sn_nodes,
                        index=min(1, len(st.session_state.sn_nodes) - 1),
                        key="v_edge",
                    )
                b_add, b_rem = st.columns(2)
                with b_add:
                    if st.button("Connect", use_container_width=True) and u_sel != v_sel:
                        pair = tuple(sorted((u_sel, v_sel)))
                        existing = {tuple(sorted(e)) for e in st.session_state.sn_edges}
                        if pair not in existing:
                            st.session_state.sn_edges.append(pair)
                            st.rerun()
                with b_rem:
                    if st.button("Disconnect", use_container_width=True) and u_sel != v_sel:
                        pair = tuple(sorted((u_sel, v_sel)))
                        st.session_state.sn_edges = [
                            e for e in st.session_state.sn_edges if tuple(sorted(e)) != pair
                        ]
                        st.rerun()

    g_sn = nx.Graph()
    g_sn.add_nodes_from(st.session_state.sn_nodes)
    g_sn.add_edges_from(st.session_state.sn_edges)

    degree_cent = nx.degree_centrality(g_sn)
    between_cent = nx.betweenness_centrality(g_sn)
    close_cent = nx.closeness_centrality(g_sn)
    pagerank_scores = compute_pagerank(g_sn)

    communities = (
        list(nx.community.greedy_modularity_communities(g_sn))
        if g_sn.number_of_edges() > 0
        else [{n} for n in g_sn]
    )
    node_comm = {}
    for idx, comm in enumerate(communities):
        for member in comm:
            node_comm[member] = idx

    palette = ["#2563eb", "#0d9488", "#d97706", "#7c3aed", "#db2777", "#059669"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Users (Vertices |V|)", g_sn.number_of_nodes())
    k2.metric("Connections (Edges |E|)", g_sn.number_of_edges())
    k3.metric("Detected Communities", len(communities))
    k4.metric("Network Density", f"{nx.density(g_sn):.2f}")

    pos = nx.spring_layout(g_sn, seed=42, k=0.85)
    fig_sn = go.Figure()

    for u, v in g_sn.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        fig_sn.add_trace(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(width=2, color="#94a3b8"),
                hoverinfo="none",
                showlegend=False,
            )
        )

    node_list = list(g_sn.nodes())
    fig_sn.add_trace(
        go.Scatter(
            x=[pos[n][0] for n in node_list],
            y=[pos[n][1] for n in node_list],
            mode="markers+text",
            marker=dict(
                size=[20 + degree_cent[n] * 35 for n in node_list],
                color=[palette[node_comm[n] % len(palette)] for n in node_list],
                line=dict(width=2, color="white"),
            ),
            text=node_list,
            textposition="top center",
            hovertext=[
                f"<b>{n}</b><br>Community #{node_comm[n] + 1}<br>"
                f"Connections: {g_sn.degree(n)}<br>PageRank: {pagerank_scores[n]:.3f}"
                for n in node_list
            ],
            hoverinfo="text",
            showlegend=False,
        )
    )

    fig_sn.update_layout(
        title="Live Social Network Graph (Node Size = Influence, Color = Detected Community)",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        margin=dict(l=10, r=10, t=40, b=10),
        height=440,
        plot_bgcolor="rgba(248, 250, 252, 0.9)",
    )
    st.plotly_chart(fig_sn, use_container_width=True)

    app_tab1, app_tab2, app_tab3 = st.tabs(
        [
            "🤝 Friend Recommendations (Link Prediction)",
            "🔗 Degrees of Separation",
            "🏆 Centrality & Influence Leaderboard",
        ]
    )

    with app_tab1:
        target_user = st.selectbox("Select a user to generate 'People You May Know' suggestions:", node_list)
        existing_friends = set(g_sn.neighbors(target_user))
        candidates = [n for n in node_list if n != target_user and n not in existing_friends]

        rec_rows = []
        for cand in candidates:
            common = sorted(list(nx.common_neighbors(g_sn, target_user, cand)))
            jaccard = next(nx.jaccard_coefficient(g_sn, [(target_user, cand)]))[2]
            if len(common) > 0:
                rec_rows.append(
                    {
                        "Recommended Friend": cand,
                        "Mutual Friends Count": len(common),
                        "Mutual Friends": ", ".join(common),
                        "Jaccard Similarity Score": round(jaccard, 3),
                    }
                )
        if rec_rows:
            rec_df = pd.DataFrame(rec_rows).sort_values(
                by=["Mutual Friends Count", "Jaccard Similarity Score"], ascending=False
            )
            st.dataframe(rec_df, use_container_width=True, hide_index=True)
        else:
            st.info(f"No new friend suggestions with mutual connections found for **{target_user}**.")

    with app_tab2:
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            person_1 = st.selectbox("From Person:", node_list, index=0, key="sep1")
        with col_s2:
            person_2 = st.selectbox("To Person:", node_list, index=len(node_list) - 1, key="sep2")

        if person_1 == person_2:
            st.info("Select two different people to measure their degrees of separation.")
        elif nx.has_path(g_sn, person_1, person_2):
            chain = nx.shortest_path(g_sn, person_1, person_2)
            st.success(f"**{len(chain) - 1} Degree(s) of Separation:** {' ➔ '.join(chain)}")
        else:
            st.warning(f"**{person_1}** and **{person_2}** are in disconnected components (no path).")

    with app_tab3:
        df_metrics = pd.DataFrame(
            {
                "User": node_list,
                "Community": [f"Cluster {node_comm[n] + 1}" for n in node_list],
                "Friends (Degree)": [g_sn.degree(n) for n in node_list],
                "Degree Centrality": [round(degree_cent[n], 3) for n in node_list],
                "Betweenness (Bridge Role)": [round(between_cent[n], 3) for n in node_list],
                "Closeness Centrality": [round(close_cent[n], 3) for n in node_list],
                "PageRank Influence": [round(pagerank_scores[n], 3) for n in node_list],
            }
        ).sort_values(by="PageRank Influence", ascending=False)
        st.dataframe(df_metrics, use_container_width=True, hide_index=True)

    st.divider()

    # PART 2: THEORETICAL EXPLANATION (AFTERWARD)
    st.header("2️⃣ Explanation: How Graph Theory Powers Social Networks")

    st.markdown(
        """
        Every social network—such as Instagram, LinkedIn, X, or WhatsApp—can be mathematically modeled
        as a graph $G = (V, E)$:
        * **Vertices ($V$):** Individual users, accounts, or pages.
        * **Edges ($E$):** Relationships or interactions between users.
          * **Undirected Graph:** Mutual friendships (e.g., Facebook friends, LinkedIn connections), where $(u, v) = (v, u)$.
          * **Directed Graph (Digraph):** Asymmetric relationships (e.g., following someone on Instagram or X), where $u \\to v$ does not automatically imply $v \\to u$.
          * **Weighted Graph:** Edges carry weights representing interaction strength (number of messages, likes, or shared group chats).
        """
    )

    exp_c1, exp_c2 = st.columns(2, gap="large")

    with exp_c1:
        with st.container(border=True):
            st.subheader("📊 Centrality Measures (Finding Key People)")
            st.markdown(
                """
                1. **Degree Centrality:** Counts direct connections:
                   $$C_D(v) = \\frac{\\deg(v)}{|V| - 1}$$
                   *Identifies popular hubs with many direct friends.*
                2. **Betweenness Centrality:** Measures how often a user lies on the shortest path between two other users.
                   *Identifies **bridges** connecting separate friend circles.*
                3. **Closeness Centrality:** Measures how quickly a user can reach everyone else in the network.
                   *Identifies fast information spreaders.*
                4. **PageRank:** Estimates influence by weighting connections from other highly connected users.
                """
            )

    with exp_c2:
        with st.container(border=True):
            st.subheader("🧩 Communities & Link Prediction")
            st.markdown(
                """
                1. **Community Detection (Modularity):**
                   Groups nodes into tightly knit clusters where internal edges are dense and cross-cluster edges are sparse (shown by the node colors above).
                2. **Triadic Closure & Friend Recommendations:**
                   If $A$ knows $B$ and $B$ knows $C$, $A$ and $C$ are likely to connect. Platforms rank suggestions using **Jaccard Similarity**:
                   $$J(A, C) = \\frac{|\\mathcal{N}(A) \\cap \\mathcal{N}(C)|}{|\\mathcal{N}(A) \\cup \\mathcal{N}(C)|}$$
                3. **Six Degrees of Separation (Small-World Phenomenon):**
                   Real-world social networks maintain remarkably short average path lengths even with millions of users.
                """
            )


# ==============================================================================
# MENU 5: GRAPH NEURAL NETWORK VISUALIZATION (INTERACTIVE FIRST -> EXPLANATION BELOW)
# ==============================================================================
def build_gnn_demo_graph(num_nodes: int = 6) -> tuple[dict[str, list[float]], list[tuple[str, str]]]:
    """Creates a clean, deterministic sample graph with 3 initial numerical features per node."""
    base_features = {
        "Node A": [0.90, 0.20, 0.40],
        "Node B": [0.60, 0.80, 0.50],
        "Node C": [0.30, 0.40, 0.90],
        "Node D": [0.70, 0.70, 0.30],
        "Node E": [0.20, 0.90, 0.80],
        "Node F": [0.50, 0.30, 0.60],
    }
    rng = np.random.default_rng(42)
    labels = [f"Node {chr(65 + i)}" if i < 26 else f"Node {i + 1}" for i in range(num_nodes)]
    features: dict[str, list[float]] = {}
    for lbl in labels:
        if lbl in base_features:
            features[lbl] = list(base_features[lbl])
        else:
            features[lbl] = [round(float(x), 2) for x in rng.uniform(0.15, 0.95, size=3)]

    edges: list[tuple[str, str]] = []
    if num_nodes >= 2:
        for i in range(num_nodes - 1):
            edges.append((labels[i], labels[i + 1]))
        for i in range(0, num_nodes - 2, 2):
            edges.append((labels[i], labels[i + 2]))
    return features, edges


def compute_structured_gnn_layout(
    graph: nx.Graph, shortest_hops: dict[str, int], layout_style: str
) -> dict[str, tuple[float, float]]:
    nodes = list(graph.nodes())
    n = len(nodes)
    if n == 0:
        return {}

    if layout_style == "Structured Hop Hierarchy (Left ➔ Right)":
        buckets: dict[int, list[str]] = {}
        for node in nodes:
            hop = shortest_hops.get(node, 99)
            buckets.setdefault(hop, []).append(node)

        pos = {}
        for col_idx, hop in enumerate(sorted(buckets.keys())):
            group = buckets[hop]
            count = len(group)
            for row_idx, node in enumerate(group):
                y = 0.0 if count == 1 else (0.5 - row_idx / (count - 1)) * 1.75
                pos[node] = (float(col_idx) * 1.35, y)
        return pos

    if layout_style == "Structured Circular Ring":
        raw = nx.circular_layout(graph)
        return {k: (float(v[0]), float(v[1])) for k, v in raw.items()}

    raw = nx.spring_layout(graph, seed=42, k=1.15 / math.sqrt(max(1, n * 0.4)))
    return {k: (float(v[0]), float(v[1])) for k, v in raw.items()}


def format_vec(vec: list[float] | np.ndarray) -> str:
    return "[" + ", ".join(f"{float(x):.3f}" for x in vec) + "]"


def render_gnn():
    st.title("🧠 Graph Neural Network Visualization")
    st.write(
        "Explore an introductory, interactive demonstration of how a **Graph Neural Network (GNN)** "
        "processes numerical node features through **neighborhood message passing and aggregation**. "
        "Interact with the graph and feature controls first, then read the explanation and assumptions below."
    )

    # Initialize session state (always stores 3 base feature slots per node so switching 1..3 preserves values)
    if "gnn_node_feats" not in st.session_state or "gnn_edges" not in st.session_state:
        init_feats, init_edges = build_gnn_demo_graph(6)
        st.session_state.gnn_node_feats = init_feats
        st.session_state.gnn_edges = init_edges

    gnn_nodes = list(st.session_state.gnn_node_feats.keys())

    # ==========================================================================
    # PART 1: INTERACTIVE GNN VISUALIZATION & FEATURE CONTROLS (FIRST)
    # ==========================================================================
    st.header("1️⃣ Interactive GNN Message Passing & Aggregation Lab")

    with st.container(border=True):
        st.markdown("**🎛️ Step A — Configure Graph Size, Feature Dimension (1–3), & Aggregation Rule**")
        c1, c2, c3, c4 = st.columns([1.15, 1.15, 1.25, 1.25])

        with c1:
            num_features = st.selectbox(
                "Features per Node (1 to 3):",
                options=[1, 2, 3],
                index=2,
                help="Change how many numerical features each node holds (1D, 2D, or 3D feature vector).",
            )
            num_layers = st.slider("Message Passing Layers (k):", min_value=1, max_value=3, value=2)

        with c2:
            target_node = st.selectbox("Select Target Node:", gnn_nodes, index=1 if len(gnn_nodes) > 1 else 0)
            agg_rule = st.selectbox(
                "Neighborhood Aggregation Rule:",
                ["Mean Aggregation (Default)", "Sum Aggregation", "Max Pooling"],
            )

        with c3:
            activation_fn = st.selectbox(
                "Activation Function:",
                ["None (Pure Linear Aggregation)", "ReLU: max(0, x)", "Tanh: tanh(x)"],
                help="Use 'None' to see exact arithmetic averages, or apply a neural activation function.",
            )
            layout_style = st.selectbox(
                "Visual Layout:",
                [
                    "Structured Hop Hierarchy (Left ➔ Right)",
                    "Structured Circular Ring",
                    "Force-Directed Spring",
                ],
            )

        with c4:
            st.markdown("**Graph Nodes ($|V|$) & Reset:**")
            desired_n = st.number_input(
                "Number of Graph Nodes:",
                min_value=3,
                max_value=12,
                value=len(gnn_nodes),
                step=1,
            )
            gb1, gb2 = st.columns(2)
            with gb1:
                if st.button("Apply Node Count", use_container_width=True):
                    new_f, new_e = build_gnn_demo_graph(int(desired_n))
                    st.session_state.gnn_node_feats = new_f
                    st.session_state.gnn_edges = new_e
                    st.rerun()
            with gb2:
                if st.button("Reset Defaults", use_container_width=True):
                    new_f, new_e = build_gnn_demo_graph(6)
                    st.session_state.gnn_node_feats = new_f
                    st.session_state.gnn_edges = new_e
                    st.rerun()

    # Interactive Target Node Initial Feature Editor + Edge Editor
    with st.container(border=True):
        edit_c1, edit_c2 = st.columns([1.35, 1.15], gap="large")

        with edit_c1:
            st.markdown(f"**✏️ Step B — Edit Initial Numerical Features of Target Node (`{target_node}`)**")
            st.caption(
                f"Adjust the {num_features} initial feature value(s) for **{target_node}** below to watch "
                "how changes propagate to its neighbors across GNN layers:"
            )
            f_cols = st.columns(num_features)
            current_vec = st.session_state.gnn_node_feats[target_node]
            updated_vec = list(current_vec)
            for f_idx in range(num_features):
                with f_cols[f_idx]:
                    new_val = st.number_input(
                        f"Feature x{f_idx + 1} (Initial)",
                        min_value=-10.0,
                        max_value=10.0,
                        value=float(current_vec[f_idx]),
                        step=0.10,
                        format="%.2f",
                        key=f"gnn_feat_{target_node}_{f_idx}",
                    )
                    updated_vec[f_idx] = round(float(new_val), 3)
            st.session_state.gnn_node_feats[target_node] = updated_vec

        with edit_c2:
            st.markdown("**🔗 Optional — Add or Remove Graph Edges**")
            if len(gnn_nodes) >= 2:
                ec1, ec2 = st.columns(2)
                with ec1:
                    eu = st.selectbox("Node U", gnn_nodes, index=0, key="gnn_eu")
                with ec2:
                    ev = st.selectbox("Node V", gnn_nodes, index=min(1, len(gnn_nodes) - 1), key="gnn_ev")
                eb1, eb2 = st.columns(2)
                with eb1:
                    if st.button("➕ Connect Edge", use_container_width=True) and eu != ev:
                        pair = tuple(sorted((eu, ev)))
                        existing = {tuple(sorted(e)) for e in st.session_state.gnn_edges}
                        if pair not in existing:
                            st.session_state.gnn_edges.append(pair)
                            st.rerun()
                with eb2:
                    if st.button("✂️ Remove Edge", use_container_width=True) and eu != ev:
                        pair = tuple(sorted((eu, ev)))
                        st.session_state.gnn_edges = [
                            e for e in st.session_state.gnn_edges if tuple(sorted(e)) != pair
                        ]
                        st.rerun()
            st.caption(f"Total Edges: {len(st.session_state.gnn_edges)} undirected links")

    # Build NetworkX graph
    g_gnn = nx.Graph()
    g_gnn.add_nodes_from(gnn_nodes)
    for u, v in st.session_state.gnn_edges:
        if u in g_gnn and v in g_gnn and u != v:
            g_gnn.add_edge(u, v)

    # Layer 0 initial feature dictionary sliced to `num_features` (1..3)
    layer_0 = {
        n: np.array(st.session_state.gnn_node_feats[n][:num_features], dtype=float)
        for n in gnn_nodes
    }
    layers_history = [layer_0]

    for _ in range(1, num_layers + 1):
        prev = layers_history[-1]
        curr = {}
        for n in gnn_nodes:
            # Self-loop + immediate neighbors: {n} U N(n)
            neighborhood = [n] + sorted(list(g_gnn.neighbors(n)))
            stacked = np.vstack([prev[nb] for nb in neighborhood])

            if agg_rule.startswith("Mean"):
                agg = np.mean(stacked, axis=0)
            elif agg_rule.startswith("Sum"):
                agg = np.sum(stacked, axis=0)
            else:
                agg = np.max(stacked, axis=0)

            if activation_fn.startswith("ReLU"):
                agg = np.maximum(0.0, agg)
            elif activation_fn.startswith("Tanh"):
                agg = np.tanh(agg)

            curr[n] = np.round(agg, 3)
        layers_history.append(curr)

    shortest_hops = nx.single_source_shortest_path_length(g_gnn, target_node)
    pos_gnn = compute_structured_gnn_layout(g_gnn, shortest_hops, layout_style)

    # Visualization + Step-by-Step Target Node Calculation
    vis_col, calc_col = st.columns([1.2, 1.1], gap="large")

    with vis_col:
        fig_gnn = go.Figure()

        for u, v in g_gnn.edges():
            x0, y0 = pos_gnn[u]
            x1, y1 = pos_gnn[v]
            hu = shortest_hops.get(u, 999)
            hv = shortest_hops.get(v, 999)
            is_active_edge = (
                (hu <= num_layers and hv <= num_layers)
                and (abs(hu - hv) <= 1)
                and (min(hu, hv) < num_layers)
            )
            fig_gnn.add_trace(
                go.Scatter(
                    x=[x0, x1, None],
                    y=[y0, y1, None],
                    mode="lines",
                    line=dict(
                        width=3.8 if is_active_edge else 1.8,
                        color="#f59e0b" if is_active_edge else "#cbd5e1",
                    ),
                    hoverinfo="none",
                    showlegend=False,
                )
            )

        colors = []
        for n in gnn_nodes:
            hop = shortest_hops.get(n, 999)
            if hop == 0:
                colors.append("#dc2626")  # Target
            elif hop == 1 and num_layers >= 1:
                colors.append("#f59e0b")  # 1-hop
            elif hop == 2 and num_layers >= 2:
                colors.append("#2563eb")  # 2-hop
            elif hop == 3 and num_layers >= 3:
                colors.append("#7c3aed")  # 3-hop
            else:
                colors.append("#94a3b8")

        fig_gnn.add_trace(
            go.Scatter(
                x=[pos_gnn[n][0] for n in gnn_nodes],
                y=[pos_gnn[n][1] for n in gnn_nodes],
                mode="markers+text",
                marker=dict(size=28, color=colors, line=dict(width=2.5, color="white")),
                text=[f"{n}<br>{format_vec(layers_history[num_layers][n])}" for n in gnn_nodes],
                textposition="top center",
                textfont=dict(size=10),
                hovertext=[
                    f"<b>{n}</b> (Hop: {shortest_hops[n] if n in shortest_hops else 'Disconnected'})<br>"
                    f"Initial (k=0): {format_vec(layers_history[0][n])}<br>"
                    f"Updated (k={num_layers}): {format_vec(layers_history[num_layers][n])}"
                    for n in gnn_nodes
                ],
                hoverinfo="text",
                showlegend=False,
            )
        )

        if layout_style == "Structured Hop Hierarchy (Left ➔ Right)":
            present_hops = sorted({shortest_hops.get(n, 99) for n in gnn_nodes})
            for col_idx, hop in enumerate(present_hops):
                col_title = (
                    "🎯 Target (Hop 0)"
                    if hop == 0
                    else ("Disconnected" if hop == 99 else f"Hop {hop} Neighbors")
                )
                fig_gnn.add_annotation(
                    x=float(col_idx) * 1.35,
                    y=1.18,
                    text=f"<b>{col_title}</b>",
                    showarrow=False,
                    font=dict(size=11, color="#334155"),
                )

        fig_gnn.update_layout(
            title=f"GNN Neighborhood Receptive Field — {target_node} (After Layer k = {num_layers})",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.25, 1.4]),
            margin=dict(l=15, r=15, t=45, b=15),
            height=410,
            plot_bgcolor="rgba(248, 250, 252, 0.95)",
        )
        st.plotly_chart(fig_gnn, use_container_width=True)
        st.caption(
            "🔴 Target Node | 🟠 1-Hop Neighbors (k≥1) | 🔵 2-Hop Neighbors (k≥2) | 🟣 3-Hop Neighbors (k=3) | ⚪ Unreached"
        )

    with calc_col:
        with st.container(border=True):
            st.markdown(f"### 🔍 Step-by-Step Aggregation for `{target_node}`")
            neighbors_of_target = sorted(list(g_gnn.neighbors(target_node)))
            agg_set = [target_node] + neighbors_of_target
            st.write(
                f"**Self + 1-Hop Neighborhood $\\tilde{{\\mathcal{{N}}}}({target_node})$:** "
                f"`{', '.join(agg_set)}` ({len(agg_set)} nodes total)"
            )

            # Show exact Layer 0 -> Layer 1 arithmetic for the target node
            st.markdown("**Layer 1 Calculation Breakdown:**")
            breakdown_lines = []
            for nb in agg_set:
                tag = "(Self)" if nb == target_node else "(Neighbor)"
                breakdown_lines.append(f"- `{nb}` {tag}: `h^(0) = {format_vec(layers_history[0][nb])}`")
            st.markdown("\n".join(breakdown_lines))

            st.success(
                f"**Result after Layer 1 ($h_{{{target_node}}}^{{(1)}}$):** `{format_vec(layers_history[1][target_node])}`"
            )
            if num_layers >= 2:
                st.info(
                    f"**Result after Layer 2 ($h_{{{target_node}}}^{{(2)}}$):** `{format_vec(layers_history[2][target_node])}` "
                    f"*(now incorporates 2-hop neighbors!)*"
                )
            if num_layers >= 3:
                st.info(
                    f"**Result after Layer 3 ($h_{{{target_node}}}^{{(3)}}$):** `{format_vec(layers_history[3][target_node])}` "
                    f"*(now incorporates 3-hop neighbors!)*"
                )

    # Full Table Comparing Initial & Updated Node Representations Across Every Layer
    st.subheader("📋 Node Feature Representations Across Layers (Initial vs. Updated)")
    comparison_rows = []
    for n in gnn_nodes:
        hop = shortest_hops.get(n, 999)
        role = (
            "🎯 Target"
            if hop == 0
            else (f"Hop {hop} Neighbor" if hop <= num_layers else "Outside Receptive Field")
        )
        row_dict = {
            "Node": n,
            "Role": role,
            "Neighbors N(v)": ", ".join(sorted(list(g_gnn.neighbors(n)))) or "None",
            "Initial Features h^(0)": format_vec(layers_history[0][n]),
        }
        for k in range(1, num_layers + 1):
            row_dict[f"Layer {k} Updated h^({k})"] = format_vec(layers_history[k][n])
        comparison_rows.append(row_dict)

    st.dataframe(pd.DataFrame(comparison_rows), use_container_width=True, hide_index=True)

    st.divider()

    # ==========================================================================
    # PART 2: CLEAR EXPLANATION OF AGGREGATION RULE & ASSUMPTIONS (BELOW GRAPH)
    # ==========================================================================
    st.header("2️⃣ Explanation: How Graph Neural Networks Process Information")

    exp_col1, exp_col2 = st.columns(2, gap="large")

    with exp_col1:
        with st.container(border=True):
            st.subheader("📐 Aggregation Rule & Layer Propagation")
            st.markdown(
                """
                In a Graph Neural Network, each vertex $v \\in V$ starts with an initial numerical feature vector
                $\\mathbf{h}_v^{(0)} \\in \\mathbb{R}^d$ (where $d \\in \\{1, 2, 3\\}$ is the number of features per node).

                At each GNN layer $k = 1, 2, \\dots, K$, node $v$ updates its representation by **aggregating**
                the feature vectors of itself and its immediate neighbors $\\tilde{\\mathcal{N}}(v) = \\{v\\} \\cup \\mathcal{N}(v)$:

                $$\\mathbf{h}_v^{(k)} = \\sigma\\left( \\frac{1}{|\\tilde{\\mathcal{N}}(v)|} \\sum_{u \\in \\tilde{\\mathcal{N}}(v)} \\mathbf{h}_u^{(k-1)} \\right)$$

                * **How Neighboring Nodes Influence Representations:**
                  * **Layer 1 ($k=1$):** Node $v$'s vector becomes a blend of its own features and its direct **1-hop** neighbors.
                  * **Layer 2 ($k=2$):** Because those 1-hop neighbors already absorbed information from *their* neighbors in Layer 1, Node $v$'s representation now reflects its **2-hop** neighborhood.
                  * **Smoothing Effect:** Across multiple layers, connected nodes gradually share structural context so nodes in similar neighborhoods develop similar embeddings.
                """
            )

    with exp_col2:
        with st.container(border=True):
            st.subheader("📝 Simplifying Assumptions in This Demonstration")
            st.markdown(
                """
                To make the message-passing mechanics transparent and easy to verify by hand, this
                introductory demonstration makes the following clear assumptions:

                1. **Fixed Identity Transformation ($\\mathbf{W}^{(k)} = \\mathbf{I}$):**
                   Full GNNs multiply aggregated vectors by learnable weight matrices $\\mathbf{W}^{(k)}$ trained via gradient descent. Here, we set $\\mathbf{W}^{(k)} = \\mathbf{I}$ (and zero bias) so you can directly observe pure neighborhood aggregation without random weight distortion.
                2. **Self-Loops Included ($\\tilde{\\mathcal{N}}(v) = \\{v\\} \\cup \\mathcal{N}(v)$):**
                   Every node includes its own previous feature vector $\\mathbf{h}_v^{(k-1)}$ during aggregation so its own identity is preserved alongside its neighbors'.
                3. **Undirected, Unweighted Message Passing:**
                   Information flows symmetrically across every edge with equal importance ($1 / |\\tilde{\\mathcal{N}}(v)|$ under Mean Aggregation).
                4. **No Training / Backpropagation Loop:**
                   This module demonstrates the **forward pass** (feature propagation) rather than training a classifier on labeled graph datasets.
                """
            )


# ==============================================================================
# MENU 6: THANK YOU PAGE
# ==============================================================================
def render_thank_you():
    st.markdown(
        """
        <div class="hero-box" style="text-align: center;">
            <h1>🙏 Thank You for Using Graph Theory Explorer!</h1>
            <p>
                We truly appreciate you exploring Graph Theory with us—from graph matrices and Dijkstra's
                algorithm to Java Island routing, social networks, and Graph Neural Networks.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("📌 Recap of What You Explored")
    c1, c2 = st.columns(2)
    c3, c4 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("**📊 Graph Visualization**")
            st.write("Built custom directed/undirected graphs, inspected Adjacency, Degree, Incidence, and Laplacian matrices, and visualized Dijkstra's shortest path.")
    with c2:
        with st.container(border=True):
            st.markdown("**🗺️ Java Route Finder**")
            st.write("Compared multiple route options across Java Island and confirmed your preferred path.")
    with c3:
        with st.container(border=True):
            st.markdown("**🌐 Social Network Lab**")
            st.write("Analyzed centrality, community clusters, degrees of separation, and friend suggestions.")
    with c4:
        with st.container(border=True):
            st.markdown("**🧠 Graph Neural Network Visualization**")
            st.write("Edited node feature vectors (1–3 features), simulated layer-by-layer neighborhood aggregation, and reviewed GNN assumptions.")

    st.divider()

    st.subheader("💬 Leave Quick Feedback for Our Team")
    with st.form("user_feedback_form"):
        visitor_name = st.text_input("Your Name (Optional):", placeholder="e.g., Guest Explorer")
        favorite_menu = st.selectbox(
            "Which module did you enjoy the most?",
            [
                "📊 Graph Visualization",
                "🗺️ Java Route Finder",
                "🌐 Social Network Lab",
                "🧠 Graph Neural Network Visualization",
                "🏠 All of them!",
            ],
        )
        rating = st.slider("Rate your experience (1 = Needs Work, 5 = Awesome!):", 1, 5, 5)
        comment = st.text_area("Any thoughts or suggestions for our group?", placeholder="Write a short message...")
        submitted = st.form_submit_button("Submit Feedback 🎉")

        if submitted:
            st.balloons()
            display_name = visitor_name.strip() if visitor_name.strip() else "Explorer"
            st.success(
                f"Thank you, **{display_name}**! Your **{rating}/5 ⭐** rating and feedback on "
                f"**{favorite_menu}** have been received."
            )
            if comment.strip():
                st.info(f'Your note: *"{comment.strip()}"*')

    st.divider()

    st.markdown("### 🎓 Developed With Appreciation By:")
    st.markdown(
        """
        * **Lois Nathania Aribowo** — `021202600041`
        * **Alqyla Shafina Jamalludin** — `021202600037`
        * **Medina Makkahi Karrin** — `021202600031`
        """
    )
    st.button(
        "🏠 Back to Home & Team Profile",
        key="btn_back_home",
        on_click=navigate_to,
        args=("🏠 Home & Team Profile",),
    )


# ==============================================================================
# SIDEBAR NAVIGATION & ROUTER
# ==============================================================================
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <h2>🕸️ Graph Theory Explorer</h2>
            <p>Interactive Graph Theory GNN Application</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 🧭 Choose a Menu")
    st.radio(
        "Navigation Menu",
        options=MENU_OPTIONS,
        key="selected_menu",
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown(
        """
        <div class="sidebar-team-box">
            <b>👥 Group Members</b><br/>
            • Lois Nathania Aribowo (<code>021202600041</code>)<br/>
            • Alqyla Shafina Jamalludin (<code>021202600037</code>)<br/>
            • Medina Makkahi Karrin (<code>021202600031</code>)
        </div>
        """,
        unsafe_allow_html=True,
    )

# Render active menu
active_menu = st.session_state.selected_menu

if active_menu == "🏠 Home & Team Profile":
    render_home()
elif active_menu == "📊 Graph Visualization":
    render_graph_visualization()
elif active_menu == "🗺️ Java Route Finder":
    render_java_route()
elif active_menu == "🌐 Social Network Lab":
    render_social_network()
elif active_menu == "🧠 Graph Neural Network Visualization":
    render_gnn()
elif active_menu == "🙏 Thank You":
    render_thank_you()
