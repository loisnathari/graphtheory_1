import base64
import heapq
import math
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# PAGE CONFIGURATION & GLOBAL STYLING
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
    .hero-box {
        background: linear-gradient(135deg, #1e3a8a 0%, #0f766e 100%);
        padding: 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
    }
    .hero-box h1 {
        color: white;
        margin-bottom: 0.4rem;
    }
    .hero-box p {
        color: #e2e8f0;
        font-size: 1.05rem;
        margin-bottom: 0;
    }
    .student-id {
        color: #475569;
        font-size: 0.92rem;
        font-weight: 600;
        margin-top: -0.4rem;
        margin-bottom: 0.5rem;
    }
    .role-badge {
        display: inline-block;
        background-color: #e0f2fe;
        color: #0369a1;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ASSETS_DIR = Path(__file__).resolve().parent / "assets"

MENU_OPTIONS = [
    "🏠 Home & Team Profile",
    "🗺️ Java Route Finder",
    "🌐 Social Network Lab",
    "🧠 Graph Neural Networks (GNN)",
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
                Java Island route optimization, social network analysis, and Graph Neural Networks (GNNs).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.header("👥 Meet Our Team")
    st.write(
        "This web application was created by our group of three members. "
        "Each member contributed to the mathematical modeling, algorithm design, and interactive visualizations."
    )

    team_members = [
        {
            "name": "Lois Nathania Aribowo",
            "student_id": "021202600041",
            "file_stem": "lois",
            "initials": "LN",
            "color": "#1d4ed8",
            "role": "Route Optimization & Geospatial Lead",
            "contribution": (
                "Modeled the Java Island inter-city highway graph, implemented Dijkstra's, "
                "A*, and BFS shortest-path algorithms, and built the interactive map & road-closure simulator."
            ),
        },
        {
            "name": "Alqyla Shafina Jamalludin",
            "student_id": "021202600037",
            "file_stem": "alqyla",
            "initials": "AS",
            "color": "#0f766e",
            "role": "Social Network Graph & UI/UX Lead",
            "contribution": (
                "Built the interactive Social Network Lab, implemented centrality metrics "
                "(Degree, Betweenness, Closeness, PageRank), community detection, and designed the app layout."
            ),
        },
        {
            "name": "Madina Makkahi Karrin",
            "student_id": "021202600031",
            "file_stem": "madina",
            "initials": "MM",
            "color": "#7c3aed",
            "role": "Graph Neural Networks & Theory Lead",
            "contribution": (
                "Developed the Graph Neural Network (GNN) module, created the interactive dynamic Message Passing "
                "simulator, and authored the theoretical explanations across the application."
            ),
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
                st.markdown("**Contribution:**")
                st.write(member["contribution"])

    st.divider()

    st.header("🧭 Explore the Graph Theory Modules")
    nav_cols = st.columns(3, gap="medium")

    with nav_cols[0]:
        with st.container(border=True):
            st.subheader("🗺️ 1. Java Route Finder")
            st.write(
                "Find the shortest route or fewest stops between 18 cities across Java Island "
                "using Dijkstra, A*, and BFS with road-closure testing."
            )
            st.button(
                "Open Java Route Finder ➡️",
                key="btn_go_java",
                on_click=navigate_to,
                args=("🗺️ Java Route Finder",),
                use_container_width=True,
            )

    with nav_cols[1]:
        with st.container(border=True):
            st.subheader("🌐 2. Social Network Lab")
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

    with nav_cols[2]:
        with st.container(border=True):
            st.subheader("🧠 3. Graph Neural Networks")
            st.write(
                "Learn how deep learning operates on non-Euclidean graphs with an interactive "
                "dynamic node simulator and architecture guide."
            )
            st.button(
                "Open GNN Explainer ➡️",
                key="btn_go_gnn",
                on_click=navigate_to,
                args=("🧠 Graph Neural Networks (GNN)",),
                use_container_width=True,
            )


# ==============================================================================
# MENU 2: JAVA ISLAND ROUTE FINDER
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
    ("Merak", "Serang", 32),
    ("Serang", "Jakarta", 88),
    ("Jakarta", "Bogor", 56),
    ("Jakarta", "Bandung", 152),
    ("Jakarta", "Cirebon", 218),
    ("Bogor", "Bandung", 122),
    ("Bandung", "Cirebon", 132),
    ("Bandung", "Tasikmalaya", 114),
    ("Cirebon", "Tegal", 75),
    ("Cirebon", "Purwokerto", 145),
    ("Tasikmalaya", "Purwokerto", 156),
    ("Tegal", "Purwokerto", 98),
    ("Tegal", "Semarang", 164),
    ("Purwokerto", "Yogyakarta", 168),
    ("Semarang", "Yogyakarta", 128),
    ("Semarang", "Surakarta", 104),
    ("Yogyakarta", "Surakarta", 65),
    ("Surakarta", "Madiun", 108),
    ("Yogyakarta", "Madiun", 168),
    ("Madiun", "Kediri", 76),
    ("Madiun", "Surabaya", 165),
    ("Kediri", "Malang", 104),
    ("Kediri", "Surabaya", 124),
    ("Surabaya", "Malang", 92),
    ("Surabaya", "Probolinggo", 101),
    ("Malang", "Probolinggo", 96),
    ("Probolinggo", "Banyuwangi", 192),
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


def run_pathfinding(graph: nx.Graph, start: str, goal: str, method: str):
    if method == "BFS (Fewest City Stops)":
        visited = {start}
        queue = [(start, [start])]
        explored = 0
        while queue:
            curr, path = queue.pop(0)
            explored += 1
            if curr == goal:
                dist = sum(graph[path[i]][path[i + 1]]["weight"] for i in range(len(path) - 1))
                return path, dist, explored
            for neighbor in sorted(graph.neighbors(curr)):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))
        return None, 0, explored

    use_heuristic = method.startswith("A* Search")
    pq = [(0.0, 0.0, start, [start])]
    best_g = {start: 0.0}
    explored = 0

    while pq:
        _, g_score, curr, path = heapq.heappop(pq)
        explored += 1
        if curr == goal:
            return path, g_score, explored
        if g_score > best_g.get(curr, float("inf")):
            continue
        for neighbor in graph.neighbors(curr):
            weight = graph[curr][neighbor]["weight"]
            tentative_g = g_score + weight
            if tentative_g < best_g.get(neighbor, float("inf")):
                best_g[neighbor] = tentative_g
                h = haversine_km(neighbor, goal) if use_heuristic else 0.0
                heapq.heappush(pq, (tentative_g + h, tentative_g, neighbor, path + [neighbor]))

    return None, 0, explored


def render_java_route():
    st.title("🗺️ Java Island Route Finder")
    st.write(
        "Model inter-city highways across **Java Island** as a weighted graph $G = (V, E, w)$, "
        "where vertices $V$ are cities and edge weights $w$ represent road distances in kilometers."
    )

    city_names = list(JAVA_CITIES.keys())

    with st.container(border=True):
        c1, c2, c3 = st.columns([1, 1, 1.3])
        with c1:
            origin = st.selectbox("Origin City", city_names, index=city_names.index("Jakarta"))
        with c2:
            destination = st.selectbox("Destination City", city_names, index=city_names.index("Surabaya"))
        with c3:
            algorithm = st.selectbox(
                "Graph Search Algorithm",
                [
                    "Dijkstra's Algorithm (Shortest Distance)",
                    "A* Search (Heuristic-Guided Shortest Distance)",
                    "BFS (Fewest City Stops)",
                ],
            )

        road_labels = [f"{u} — {v} ({w} km)" for u, v, w in JAVA_ROADS]
        blocked_labels = st.multiselect(
            "Simulate Closed Roads / Traffic Blockages (Optional):",
            options=road_labels,
            help="Select one or more road edges to remove from the graph and force an alternate route.",
        )

    g_java = nx.Graph()
    for city, (lat, lon, prov) in JAVA_CITIES.items():
        g_java.add_node(city, lat=lat, lon=lon, province=prov)

    blocked_pairs = set()
    for label in blocked_labels:
        pair_part = label.split(" (")[0]
        u, v = pair_part.split(" — ")
        blocked_pairs.add(tuple(sorted((u, v))))

    for u, v, w in JAVA_ROADS:
        if tuple(sorted((u, v))) not in blocked_pairs:
            g_java.add_edge(u, v, weight=w)

    if origin == destination:
        st.info("Origin and Destination are the same city! Select two different cities to compute a route.")
        return

    path, total_km, nodes_explored = run_pathfinding(g_java, origin, destination, algorithm)

    if path is None:
        st.error(
            f"No valid route exists between **{origin}** and **{destination}** with the current road closures! "
            "Try reopening a road above."
        )
        return

    est_hours = total_km / 65.0
    hrs = int(est_hours)
    mins = int(round((est_hours - hrs) * 60))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Distance", f"{int(total_km)} km")
    m2.metric("Est. Travel Time", f"{hrs}h {mins}m")
    m3.metric("Cities Along Route", f"{len(path)} cities")
    m4.metric("Nodes Explored", f"{nodes_explored} vertices")

    st.success(f"**Optimal Route:** {' ➔ '.join(path)}")

    path_edges = {tuple(sorted((path[i], path[i + 1]))) for i in range(len(path) - 1)}

    tab_map, tab_graph, tab_table = st.tabs(
        ["🗺️ Java Geographic Map", "🕸️ Abstract Graph Topology", "📋 Segment-by-Segment Table"]
    )

    with tab_map:
        fig_map = go.Figure()

        for u, v, data in g_java.edges(data=True):
            if tuple(sorted((u, v))) not in path_edges:
                lat_u, lon_u, _ = JAVA_CITIES[u]
                lat_v, lon_v, _ = JAVA_CITIES[v]
                fig_map.add_trace(
                    go.Scattermap(
                        lat=[lat_u, lat_v],
                        lon=[lon_u, lon_v],
                        mode="lines",
                        line=dict(width=2, color="#94a3b8"),
                        hoverinfo="text",
                        text=f"{u} - {v}: {data['weight']} km",
                        showlegend=False,
                    )
                )

        fig_map.add_trace(
            go.Scattermap(
                lat=[JAVA_CITIES[c][0] for c in path],
                lon=[JAVA_CITIES[c][1] for c in path],
                mode="lines",
                line=dict(width=5, color="#ef4444"),
                name="Optimal Route",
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
            is_opt = tuple(sorted((u, v))) in path_edges
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            fig_net.add_trace(
                go.Scatter(
                    x=[x0, x1, None],
                    y=[y0, y1, None],
                    mode="lines",
                    line=dict(width=4.5 if is_opt else 1.5, color="#ef4444" if is_opt else "#cbd5e1"),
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
                    "Segment Distance (km)": seg_km,
                    "Cumulative Distance (km)": cum_km,
                    "Est. Segment Time (min)": round((seg_km / 65.0) * 60),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ==============================================================================
# MENU 3: GRAPH THEORY IN SOCIAL NETWORKS (APPLICATION FIRST -> EXPLANATION AFTER)
# ==============================================================================
def render_social_network():
    st.title("🌐 Graph Theory in Social Networks")
    st.write(
        "Explore how social media platforms analyze friendships, influence, and communities—**try the "
        "interactive Social Network Lab first**, then read the **Graph Theory Explanation** below."
    )

    # --------------------------------------------------------------------------
    # PART 1: INTERACTIVE SOCIAL NETWORK APPLICATION (FIRST)
    # --------------------------------------------------------------------------
    st.header("1️⃣ Interactive Social Network Application")

    presets = {
        "University Student Club": [
            ("Lois", "Alqyla"),
            ("Lois", "Madina"),
            ("Alqyla", "Madina"),
            ("Lois", "Raka"),
            ("Alqyla", "Nadia"),
            ("Madina", "Dimas"),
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

    # --------------------------------------------------------------------------
    # PART 2: THEORETICAL EXPLANATION (AFTERWARD)
    # --------------------------------------------------------------------------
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
# MENU 4: GRAPH NEURAL NETWORKS (GNN) WITH DYNAMIC NODE BUILDER
# ==============================================================================
def build_gnn_preset_graph(num_nodes: int, topology: str) -> tuple[dict[str, np.ndarray], list[tuple[str, str]]]:
    """Generates a deterministic graph of `num_nodes` nodes and initial 3D features."""
    rng = np.random.default_rng(42)
    labels = [f"Node {chr(65 + i)}" if i < 26 else f"Node {i + 1}" for i in range(num_nodes)]
    features = {lbl: np.round(rng.uniform(0.15, 0.95, size=3), 2) for lbl in labels}

    edges: list[tuple[str, str]] = []
    if num_nodes >= 2:
        if topology == "Star Hub":
            for i in range(1, num_nodes):
                edges.append((labels[0], labels[i]))
        elif topology == "Ring Network":
            for i in range(num_nodes):
                edges.append((labels[i], labels[(i + 1) % num_nodes]))
        else:  # Connected Mesh (chain + cross-links)
            for i in range(num_nodes - 1):
                edges.append((labels[i], labels[i + 1]))
            for i in range(0, num_nodes - 2, 2):
                edges.append((labels[i], labels[i + 2]))

    return features, edges


def render_gnn():
    st.title("🧠 Graph Neural Networks (GNN)")
    st.write(
        "Standard neural networks excel on grids (images) and sequences (text), "
        "but real-world systems—molecules, social graphs, road networks—are irregular graphs. "
        "**Graph Neural Networks (GNNs)** bring deep learning directly to graph-structured data."
    )

    st.header("1️⃣ Why Traditional Deep Learning Isn't Enough")
    c1, c2, c3 = st.columns(3)

    with c1:
        with st.container(border=True):
            st.subheader("🖼️ Images (CNNs)")
            st.write("Fixed 2D grid structure. Every pixel has an exact top, bottom, left, and right neighbor.")

    with c2:
        with st.container(border=True):
            st.subheader("📝 Text / Audio (Transformers)")
            st.write("Fixed 1D sequential order. Tokens follow a clear left-to-right or positional sequence.")

    with c3:
        with st.container(border=True):
            st.subheader("🕸️ Graphs (GNNs)")
            st.write("Arbitrary topology! One node may have 2 neighbors while another has 2,000, with no fixed ordering.")

    st.divider()

    st.header("2️⃣ Core Mechanism: Message Passing & Aggregation")
    st.markdown(
        """
        A GNN updates each node's feature vector (embedding) $\\mathbf{h}_v$ by **aggregating messages**
        from its immediate neighbors $\\mathcal{N}(v)$ and combining them with its own features:

        $$\\mathbf{h}_v^{(k)} = \\sigma\\left( \\mathbf{W}^{(k)} \\cdot \\text{AGGREGATE}\\left( \\{\\mathbf{h}_v^{(k-1)}\\} \\cup \\{\\mathbf{h}_u^{(k-1)} : u \\in \\mathcal{N}(v)\\} \\right) \\right)$$

        * **1 GNN Layer ($k=1$)** = Node $v$ learns from its **1-hop** direct neighbors.
        * **2 GNN Layers ($k=2$)** = Node $v$ learns from its **2-hop** neighborhood (friends of friends).
        * **3 GNN Layers ($k=3$)** = Node $v$ learns from its **3-hop** neighborhood across the graph.
        """
    )

    st.subheader("🔬 Interactive Dynamic Message Passing Lab")
    st.write(
        "Customize the number of nodes, manually add or remove nodes and edges, and watch how the GNN "
        "visualization and node embeddings adapt dynamically:"
    )

    # Initialize dynamic GNN state
    if "gnn_features" not in st.session_state or "gnn_edges" not in st.session_state:
        init_feats, init_edges = build_gnn_preset_graph(6, "Connected Mesh")
        st.session_state.gnn_features = init_feats
        st.session_state.gnn_edges = init_edges

    # --- GRAPH BUILDER CONTROLS (AMOUNT OF NODES & MANUAL NODE/EDGE EDITING) ---
    with st.container(border=True):
        st.markdown("**🛠️ Dynamic Graph Controls (Set Node Count or Add/Edit Manually)**")
        b1, b2, b3 = st.columns([1.25, 1.35, 1.4])

        with b1:
            desired_count = st.slider(
                "Generate Graph by Node Count:",
                min_value=3,
                max_value=15,
                value=max(3, min(15, len(st.session_state.gnn_features))),
            )
            topo_choice = st.selectbox("Graph Structure:", ["Connected Mesh", "Star Hub", "Ring Network"])
            if st.button("Apply Node Count & Structure", use_container_width=True):
                new_feats, new_edges = build_gnn_preset_graph(desired_count, topo_choice)
                st.session_state.gnn_features = new_feats
                st.session_state.gnn_edges = new_edges
                st.rerun()

        with b2:
            existing_names = list(st.session_state.gnn_features.keys())
            default_next_name = (
                f"Node {chr(65 + len(existing_names))}"
                if len(existing_names) < 26
                else f"Node {len(existing_names) + 1}"
            )
            custom_node_name = st.text_input(
                "Manual Node Name:",
                value="",
                placeholder=f"e.g., {default_next_name}",
            )
            auto_link = st.checkbox("Auto-connect new node to graph", value=True)
            add_col, del_col = st.columns(2)
            with add_col:
                if st.button("➕ Add Node", use_container_width=True):
                    node_label = custom_node_name.strip() if custom_node_name.strip() else default_next_name
                    if node_label not in st.session_state.gnn_features:
                        rng = np.random.default_rng(len(existing_names) * 17 + 7)
                        st.session_state.gnn_features[node_label] = np.round(rng.uniform(0.15, 0.95, size=3), 2)
                        if auto_link and len(existing_names) > 0:
                            # Connect to the most recently added node so it joins the network immediately
                            anchor = existing_names[-1]
                            st.session_state.gnn_edges.append((anchor, node_label))
                        st.rerun()
            with del_col:
                if st.button("🗑️ Remove Last", use_container_width=True) and len(existing_names) > 2:
                    removed = existing_names[-1]
                    del st.session_state.gnn_features[removed]
                    st.session_state.gnn_edges = [
                        (u, v) for u, v in st.session_state.gnn_edges if u != removed and v != removed
                    ]
                    st.rerun()

        with b3:
            current_nodes = list(st.session_state.gnn_features.keys())
            if len(current_nodes) >= 2:
                ec1, ec2 = st.columns(2)
                with ec1:
                    edge_u = st.selectbox("From Node", current_nodes, key="gnn_edge_u")
                with ec2:
                    edge_v = st.selectbox(
                        "To Node",
                        current_nodes,
                        index=min(1, len(current_nodes) - 1),
                        key="gnn_edge_v",
                    )
                eb1, eb2 = st.columns(2)
                with eb1:
                    if st.button("🔗 Add Edge", use_container_width=True) and edge_u != edge_v:
                        pair = tuple(sorted((edge_u, edge_v)))
                        existing_pairs = {tuple(sorted(e)) for e in st.session_state.gnn_edges}
                        if pair not in existing_pairs:
                            st.session_state.gnn_edges.append(pair)
                            st.rerun()
                with eb2:
                    if st.button("✂️ Drop Edge", use_container_width=True) and edge_u != edge_v:
                        pair = tuple(sorted((edge_u, edge_v)))
                        st.session_state.gnn_edges = [
                            e for e in st.session_state.gnn_edges if tuple(sorted(e)) != pair
                        ]
                        st.rerun()

    # Build NetworkX Graph from dynamic state
    g_gnn = nx.Graph()
    for node_name in st.session_state.gnn_features:
        g_gnn.add_node(node_name)
    for u, v in st.session_state.gnn_edges:
        if u in g_gnn and v in g_gnn and u != v:
            g_gnn.add_edge(u, v)

    gnn_nodes = list(g_gnn.nodes())

    # --- MESSAGE PASSING PARAMETERS ---
    sim_c1, sim_c2, sim_c3 = st.columns(3)
    with sim_c1:
        focus_node = st.selectbox("Inspect Target Node:", gnn_nodes, index=min(1, len(gnn_nodes) - 1))
    with sim_c2:
        agg_type = st.selectbox("Aggregation Function:", ["Mean (GCN-style)", "Sum (GIN-style)", "Max Pooling"])
    with sim_c3:
        num_layers = st.slider("Number of Message Passing Layers (k):", min_value=0, max_value=3, value=1)

    # Run k layers of message passing dynamically for all user nodes
    features_by_layer = [{k: v.copy() for k, v in st.session_state.gnn_features.items()}]
    for _ in range(1, num_layers + 1):
        prev = features_by_layer[-1]
        curr = {}
        for node in gnn_nodes:
            neighborhood = [node] + list(g_gnn.neighbors(node))
            stacked = np.vstack([prev[n] for n in neighborhood])
            if agg_type.startswith("Mean"):
                agg_vec = np.mean(stacked, axis=0)
            elif agg_type.startswith("Sum"):
                agg_vec = np.sum(stacked, axis=0)
            else:
                agg_vec = np.max(stacked, axis=0)
            curr[node] = np.round(np.tanh(agg_vec), 3)
        features_by_layer.append(curr)

    active_features = features_by_layer[num_layers]

    # Compute hop distances from focus_node using shortest path lengths
    shortest_hops = nx.single_source_shortest_path_length(g_gnn, focus_node)

    # Dynamic layout that automatically adapts to any number of nodes
    pos_gnn = nx.spring_layout(g_gnn, seed=42, k=1.15 / math.sqrt(max(1, len(gnn_nodes) * 0.4)))

    # KPI bar reflecting current dynamic graph
    gk1, gk2, gk3, gk4 = st.columns(4)
    gk1.metric("Total Nodes |V|", g_gnn.number_of_nodes())
    gk2.metric("Total Edges |E|", g_gnn.number_of_edges())
    reached_count = sum(1 for n in gnn_nodes if shortest_hops.get(n, 999) <= num_layers)
    gk3.metric(f"Receptive Field (k={num_layers})", f"{reached_count} / {len(gnn_nodes)} nodes")
    gk4.metric("Target Degree", g_gnn.degree(focus_node))

    vis_col, data_col = st.columns([1.15, 1.15], gap="large")

    with vis_col:
        fig_gnn = go.Figure()

        # Draw edges; highlight edges actively passing messages within num_layers
        for u, v in g_gnn.edges():
            x0, y0 = pos_gnn[u]
            x1, y1 = pos_gnn[v]
            hu = shortest_hops.get(u, 999)
            hv = shortest_hops.get(v, 999)
            is_active_edge = (hu <= num_layers and hv <= num_layers) and (max(hu, hv) <= num_layers) and (abs(hu - hv) <= 1) and (min(hu, hv) < num_layers)

            fig_gnn.add_trace(
                go.Scatter(
                    x=[x0, x1, None],
                    y=[y0, y1, None],
                    mode="lines",
                    line=dict(
                        width=3.5 if is_active_edge else 1.8,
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
                colors.append("#dc2626")  # Target Node
            elif hop == 1 and num_layers >= 1:
                colors.append("#f59e0b")  # 1-Hop
            elif hop == 2 and num_layers >= 2:
                colors.append("#3b82f6")  # 2-Hop
            elif hop == 3 and num_layers >= 3:
                colors.append("#8b5cf6")  # 3-Hop
            else:
                colors.append("#cbd5e1")  # Unreached

        node_size = max(18, min(30, int(190 / math.sqrt(max(4, len(gnn_nodes))))))

        fig_gnn.add_trace(
            go.Scatter(
                x=[pos_gnn[n][0] for n in gnn_nodes],
                y=[pos_gnn[n][1] for n in gnn_nodes],
                mode="markers+text",
                marker=dict(size=node_size, color=colors, line=dict(width=2, color="white")),
                text=gnn_nodes,
                textposition="top center",
                hovertext=[
                    f"<b>{n}</b> (Hop: {shortest_hops[n] if n in shortest_hops else 'Disconnected'})<br>"
                    f"Embedding: {active_features[n].tolist()}"
                    for n in gnn_nodes
                ],
                hoverinfo="text",
                showlegend=False,
            )
        )
        fig_gnn.update_layout(
            title=f"Dynamic Receptive Field of {focus_node} ({len(gnn_nodes)} Nodes, Layer k = {num_layers})",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            margin=dict(l=10, r=10, t=40, b=10),
            height=380,
            plot_bgcolor="rgba(248, 250, 252, 0.9)",
        )
        st.plotly_chart(fig_gnn, use_container_width=True)
        st.caption(
            "🔴 Target | 🟠 1-Hop (k≥1) | 🔵 2-Hop (k≥2) | 🟣 3-Hop (k=3) | ⚪ Outside Receptive Field"
        )

    with data_col:
        st.markdown(f"**Updated Node Embeddings at Layer $k = {num_layers}$ ({agg_type}):**")
        rows = []
        for n in gnn_nodes:
            hop = shortest_hops.get(n, 999)
            if hop == 0:
                role = "🎯 Target"
            elif hop == 1 and num_layers >= 1:
                role = "🟠 1-Hop Neighbor"
            elif hop == 2 and num_layers >= 2:
                role = "🔵 2-Hop Neighbor"
            elif hop == 3 and num_layers >= 3:
                role = "🟣 3-Hop Neighbor"
            else:
                role = "⚪ Outside"

            rows.append(
                {
                    "Node": n,
                    "Role for Target": role,
                    "Feature 1": active_features[n][0],
                    "Feature 2": active_features[n][1],
                    "Feature 3": active_features[n][2],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True, height=350)

    st.divider()

    st.header("3️⃣ Popular GNN Architectures")
    arch_df = pd.DataFrame(
        [
            {
                "Architecture": "GCN (Graph Convolutional Network)",
                "How It Aggregates Neighbors": "Degree-normalized weighted average of neighbor features",
                "Best Use Cases": "Node classification, citation networks, semi-supervised learning",
            },
            {
                "Architecture": "GAT (Graph Attention Network)",
                "How It Aggregates Neighbors": "Learns attention weights (α_ij) so key neighbors matter more",
                "Best Use Cases": "Social networks, heterogeneous graphs, recommendation systems",
            },
            {
                "Architecture": "GraphSAGE (Sample & Aggregate)",
                "How It Aggregates Neighbors": "Samples a fixed-size neighborhood and applies Mean/LSTM/Pooling",
                "Best Use Cases": "Massive dynamic graphs (e.g., Pinterest, Uber Eats, e-commerce)",
            },
        ]
    )
    st.dataframe(arch_df, use_container_width=True, hide_index=True)

    st.header("4️⃣ Real-World Applications of GNNs")
    r1, r2, r3, r4 = st.columns(4)
    with r1:
        with st.container(border=True):
            st.markdown("**💊 Drug Discovery**")
            st.write("Atoms are nodes and chemical bonds are edges; GNNs predict molecular properties.")
    with r2:
        with st.container(border=True):
            st.markdown("**💳 Fraud Detection**")
            st.write("Detects suspicious transaction rings across bank accounts, devices, and merchants.")
    with r3:
        with st.container(border=True):
            st.markdown("**🛒 Recommendations**")
            st.write("Models user-item interaction graphs to recommend products, videos, and friends.")
    with r4:
        with st.container(border=True):
            st.markdown("**🚦 Traffic Forecasting**")
            st.write("Predicts road congestion and arrival times (used in Google Maps) over road graphs.")


# ==============================================================================
# MENU 5: THANK YOU PAGE
# ==============================================================================
def render_thank_you():
    st.markdown(
        """
        <div class="hero-box" style="text-align: center;">
            <h1>🙏 Thank You for Using Graph Theory Explorer!</h1>
            <p>
                We truly appreciate you exploring Graph Theory with us—from Java Island shortest paths
                to social network dynamics and Graph Neural Networks.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("📌 Recap of What You Explored")
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("**🗺️ Java Route Finder**")
            st.write("Applied Dijkstra, A*, and BFS on weighted inter-city graphs across Java Island.")
    with c2:
        with st.container(border=True):
            st.markdown("**🌐 Social Network Lab**")
            st.write("Analyzed centrality, community clusters, degrees of separation, and friend suggestions.")
    with c3:
        with st.container(border=True):
            st.markdown("**🧠 Graph Neural Networks**")
            st.write("Simulated layer-by-layer Message Passing on custom node graphs and explored GCN, GAT, and GraphSAGE.")

    st.divider()

    st.subheader("💬 Leave Quick Feedback for Our Team")
    with st.form("user_feedback_form"):
        visitor_name = st.text_input("Your Name (Optional):", placeholder="e.g., Guest Explorer")
        favorite_menu = st.selectbox(
            "Which module did you enjoy the most?",
            [
                "🗺️ Java Route Finder",
                "🌐 Social Network Lab",
                "🧠 Graph Neural Networks (GNN)",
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
        * **Madina Makkahi Karrin** — *to be added*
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
    st.markdown("## 🕸️ Graph Theory Explorer")
    st.caption("Interactive Discrete Math & Network Science Web App")
    st.divider()

    st.radio(
        "Navigation Menu",
        options=MENU_OPTIONS,
        key="selected_menu",
    )

    st.divider()
    st.markdown("**Group Members:**")
    st.markdown(
        "- Lois Nathania Aribowo (`021202600041`)\n"
        "- Alqyla Shafina Jamalludin (`021202600037`)\n"
        "- Madina Makkahi Karrin (`021202600031`)"
    )

# Render active menu
active_menu = st.session_state.selected_menu

if active_menu == "🏠 Home & Team Profile":
    render_home()
elif active_menu == "🗺️ Java Route Finder":
    render_java_route()
elif active_menu == "🌐 Social Network Lab":
    render_social_network()
elif active_menu == "🧠 Graph Neural Networks (GNN)":
    render_gnn()
elif active_menu == "🙏 Thank You":
    render_thank_you()
