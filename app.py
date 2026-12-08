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
        gap: 0.45rem;
    }
    [data-testid="stSidebar"] .stRadio > div > label {
        background-color: rgba(255, 255, 255, 0.07);
        padding: 0.65rem 0.9rem;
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
        font-size: 1.02rem !important;
        font-weight: 600 !important;
    }

    .sidebar-team-box {
        background-color: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 12px;
        padding: 0.85rem 0.95rem;
        font-size: 0.86rem;
        line-height: 1.55;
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
            "role": "Social Network Graph & UI/UX Lead",
            "contributions": [
                "Developed the interactive Social Network Lab with live node/edge editing and friend recommendations.",
                "Implemented centrality metrics (Degree, Betweenness, Closeness, PageRank) and community detection.",
                "Designed the colorful sidebar navigation, profile cards, and unified single-file app architecture.",
            ],
        },
        {
            "name": "Madina Makkahi Karrin",
            "student_id": "021202600031",
            "file_stem": "madina",
            "initials": "MM",
            "color": "#7c3aed",
            "role": "Graph Neural Networks & Theory Lead",
            "contributions": [
                "Built the interactive dynamic Graph Neural Network (GNN) simulator with customizable node counts.",
                "Implemented multi-layer Message Passing aggregation (Mean, Sum, Max) and structured hop layouts.",
                "Authored the mathematical formulas and theoretical explanations across all learning modules.",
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
    nav_cols = st.columns(3, gap="medium")

    with nav_cols[0]:
        with st.container(border=True):
            st.subheader("🗺️ 1. Java Route Finder")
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
                "Explore a dynamic, structured GNN graph simulator first, then read the deep-learning "
                "concepts and formulas underneath."
            )
            st.button(
                "Open GNN Explainer ➡️",
                key="btn_go_gnn",
                on_click=navigate_to,
                args=("🧠 Graph Neural Networks (GNN)",),
                use_container_width=True,
            )


# ==============================================================================
# MENU 2: JAVA ISLAND ROUTE FINDER (MULTIPLE ROUTE OPTIONS + USER CONFIRMATION)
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
    """
    Computes multiple distinct routes between `start` and `goal` using Yen's k-shortest
    simple paths plus BFS fewest-stops path, then annotates each option with suitability advice.
    """
    if not nx.has_path(graph, start, goal):
        return []

    candidate_paths: list[list[str]] = []

    # 1. Top k shortest-distance simple paths (Dijkstra / Yen's algorithm)
    for p in itertools.islice(nx.shortest_simple_paths(graph, start, goal, weight="weight"), max_options):
        if p not in candidate_paths:
            candidate_paths.append(p)

    # 2. Check BFS fewest-stops path; include it if it offers a distinct path
    bfs_path = nx.shortest_path(graph, start, goal)
    if bfs_path not in candidate_paths:
        if len(candidate_paths) < max_options:
            candidate_paths.append(bfs_path)
        else:
            candidate_paths[-1] = bfs_path

    # Compute metrics for each candidate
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

    # Reset confirmation status if origin, destination, or road closures change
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

    # --------------------------------------------------------------------------
    # STEP 1: COMPARE MULTIPLE ROUTE OPTIONS & CONFIRM CHOICE
    # --------------------------------------------------------------------------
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

    # Metrics row for the currently selected/confirmed route
    path = active_opt["path"]
    total_km = active_opt["total_km"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Selected Route Distance", f"{int(total_km)} km")
    m2.metric("Est. Travel Time", active_opt["time_str"])
    m3.metric("Cities Along Route", f"{len(path)} cities")
    m4.metric("Direct Air Distance", f"{int(round(haversine_km(origin, destination)))} km")

    path_edges = {tuple(sorted((path[i], path[i + 1]))) for i in range(len(path) - 1)}

    # Collect edges belonging to non-selected alternative routes for visual comparison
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

        # Base road network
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

        # Alternative candidate routes in blue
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

        # Confirmed / Selected route in bold coral-red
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
# MENU 4: GRAPH NEURAL NETWORKS (INTERACTIVE DYNAMIC GRAPH FIRST -> EXPLANATION BELOW)
# ==============================================================================
def build_gnn_preset_graph(num_nodes: int, topology: str) -> tuple[dict[str, np.ndarray], list[tuple[str, str]]]:
    """Generates a structured graph of `num_nodes` nodes and deterministic initial 3D features."""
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
        elif topology == "Binary Tree":
            for i in range(num_nodes):
                left = 2 * i + 1
                right = 2 * i + 2
                if left < num_nodes:
                    edges.append((labels[i], labels[left]))
                if right < num_nodes:
                    edges.append((labels[i], labels[right]))
        else:  # Connected Mesh
            for i in range(num_nodes - 1):
                edges.append((labels[i], labels[i + 1]))
            for i in range(0, num_nodes - 2, 2):
                edges.append((labels[i], labels[i + 2]))

    return features, edges


def compute_structured_gnn_layout(
    graph: nx.Graph, focus_node: str, shortest_hops: dict[str, int], layout_style: str
) -> dict[str, tuple[float, float]]:
    """Computes clean, structured 2D coordinates for any dynamic node count."""
    nodes = list(graph.nodes())
    n = len(nodes)
    if n == 0:
        return {}

    if layout_style == "Structured Hop Hierarchy (Left ➔ Right)":
        # Group nodes into clean vertical columns by hop distance from focus_node
        buckets: dict[int, list[str]] = {}
        for node in nodes:
            hop = shortest_hops.get(node, 99)
            buckets.setdefault(hop, []).append(node)

        pos = {}
        sorted_hops = sorted(buckets.keys())
        for col_idx, hop in enumerate(sorted_hops):
            group = buckets[hop]
            count = len(group)
            for row_idx, node in enumerate(group):
                y = 0.0 if count == 1 else (0.5 - row_idx / (count - 1)) * 1.8
                pos[node] = (float(col_idx) * 1.35, y)
        return pos

    if layout_style == "Structured Circular Ring":
        raw = nx.circular_layout(graph)
        return {k: (float(v[0]), float(v[1])) for k, v in raw.items()}

    if layout_style == "Structured Grid":
        cols = math.ceil(math.sqrt(n))
        pos = {}
        for idx, node in enumerate(nodes):
            r = idx // cols
            c = idx % cols
            pos[node] = (float(c) * 1.2, -float(r) * 1.1)
        return pos

    # Force-Directed Spring
    raw = nx.spring_layout(graph, seed=42, k=1.2 / math.sqrt(max(1, n * 0.4)))
    return {k: (float(v[0]), float(v[1])) for k, v in raw.items()}


def render_gnn():
    st.title("🧠 Graph Neural Networks (GNN)")
    st.write(
        "Interact with the **Dynamic & Structured GNN Simulator** first—adjust the node count, add/remove "
        "nodes or edges, and inspect how **Message Passing** propagates across layers—then read the "
        "**Theoretical Explanation** below."
    )

    # ==========================================================================
    # PART 1: INTERACTIVE DYNAMIC & STRUCTURED GNN VISUALIZATION (FIRST)
    # ==========================================================================
    st.header("1️⃣ Interactive Dynamic GNN Simulator")

    if "gnn_features" not in st.session_state or "gnn_edges" not in st.session_state:
        init_feats, init_edges = build_gnn_preset_graph(7, "Binary Tree")
        st.session_state.gnn_features = init_feats
        st.session_state.gnn_edges = init_edges

    # Structured Graph Builder Controls
    with st.container(border=True):
        st.markdown("**🛠️ Step A — Build or Customize Your Dynamic Graph**")
        b1, b2, b3 = st.columns([1.25, 1.35, 1.4])

        with b1:
            desired_count = st.slider(
                "Number of Nodes |V|:",
                min_value=3,
                max_value=15,
                value=max(3, min(15, len(st.session_state.gnn_features))),
            )
            topo_choice = st.selectbox(
                "Preset Topology:",
                ["Binary Tree", "Connected Mesh", "Star Hub", "Ring Network"],
            )
            if st.button("Generate Structured Graph", use_container_width=True):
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
                "Add Custom Node Name:",
                value="",
                placeholder=f"e.g., {default_next_name}",
            )
            auto_link = st.checkbox("Auto-connect new node to graph", value=True)
            add_col, del_col = st.columns(2)
            with add_col:
                if st.button("➕ Add Node", use_container_width=True):
                    node_label = custom_node_name.strip() if custom_node_name.strip() else default_next_name
                    if node_label not in st.session_state.gnn_features:
                        rng = np.random.default_rng(len(existing_names) * 19 + 11)
                        st.session_state.gnn_features[node_label] = np.round(rng.uniform(0.15, 0.95, size=3), 2)
                        if auto_link and len(existing_names) > 0:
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
                    if st.button("🔗 Connect Edge", use_container_width=True) and edge_u != edge_v:
                        pair = tuple(sorted((edge_u, edge_v)))
                        existing_pairs = {tuple(sorted(e)) for e in st.session_state.gnn_edges}
                        if pair not in existing_pairs:
                            st.session_state.gnn_edges.append(pair)
                            st.rerun()
                with eb2:
                    if st.button("✂️ Remove Edge", use_container_width=True) and edge_u != edge_v:
                        pair = tuple(sorted((edge_u, edge_v)))
                        st.session_state.gnn_edges = [
                            e for e in st.session_state.gnn_edges if tuple(sorted(e)) != pair
                        ]
                        st.rerun()

    # Build NetworkX Graph
    g_gnn = nx.Graph()
    for node_name in st.session_state.gnn_features:
        g_gnn.add_node(node_name)
    for u, v in st.session_state.gnn_edges:
        if u in g_gnn and v in g_gnn and u != v:
            g_gnn.add_edge(u, v)

    gnn_nodes = list(g_gnn.nodes())

    # Message Passing & Layout Controls
    with st.container(border=True):
        st.markdown("**⚙️ Step B — Configure Message Passing & Visual Structure**")
        sim_c1, sim_c2, sim_c3, sim_c4 = st.columns([1, 1.15, 1.1, 1.25])
        with sim_c1:
            focus_node = st.selectbox("Target Node:", gnn_nodes, index=0)
        with sim_c2:
            agg_type = st.selectbox("Aggregation Rule:", ["Mean (GCN-style)", "Sum (GIN-style)", "Max Pooling"])
        with sim_c3:
            num_layers = st.slider("GNN Layers (k):", min_value=0, max_value=3, value=2)
        with sim_c4:
            layout_style = st.selectbox(
                "Graph Visual Layout:",
                [
                    "Structured Hop Hierarchy (Left ➔ Right)",
                    "Structured Circular Ring",
                    "Structured Grid",
                    "Force-Directed Spring",
                ],
            )

    # Compute k layers of Message Passing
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
    shortest_hops = nx.single_source_shortest_path_length(g_gnn, focus_node)
    pos_gnn = compute_structured_gnn_layout(g_gnn, focus_node, shortest_hops, layout_style)

    # KPI Summary Row
    gk1, gk2, gk3, gk4 = st.columns(4)
    gk1.metric("Total Nodes |V|", g_gnn.number_of_nodes())
    gk2.metric("Total Edges |E|", g_gnn.number_of_edges())
    reached_count = sum(1 for n in gnn_nodes if shortest_hops.get(n, 999) <= num_layers)
    gk3.metric(f"Receptive Field (k={num_layers})", f"{reached_count} / {len(gnn_nodes)} nodes")
    gk4.metric("Target Embedding", str(active_features[focus_node].tolist()))

    vis_col, data_col = st.columns([1.2, 1.1], gap="large")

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
                colors.append("#dc2626")  # Target Node
            elif hop == 1 and num_layers >= 1:
                colors.append("#f59e0b")  # 1-Hop
            elif hop == 2 and num_layers >= 2:
                colors.append("#2563eb")  # 2-Hop
            elif hop == 3 and num_layers >= 3:
                colors.append("#7c3aed")  # 3-Hop
            else:
                colors.append("#94a3b8")  # Outside receptive field

        node_size = max(22, min(34, int(205 / math.sqrt(max(4, len(gnn_nodes))))))

        fig_gnn.add_trace(
            go.Scatter(
                x=[pos_gnn[n][0] for n in gnn_nodes],
                y=[pos_gnn[n][1] for n in gnn_nodes],
                mode="markers+text",
                marker=dict(size=node_size, color=colors, line=dict(width=2.5, color="white")),
                text=gnn_nodes,
                textposition="top center",
                hovertext=[
                    f"<b>{n}</b> (Hop: {shortest_hops[n] if n in shortest_hops else 'Disconnected'})<br>"
                    f"Initial: {st.session_state.gnn_features[n].tolist()}<br>"
                    f"Layer {num_layers}: {active_features[n].tolist()}"
                    for n in gnn_nodes
                ],
                hoverinfo="text",
                showlegend=False,
            )
        )

        # Add clean column labels when using Structured Hop Hierarchy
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
            title=f"Structured GNN Visualization — {focus_node} (Layer k = {num_layers})",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.25, 1.38]),
            margin=dict(l=15, r=15, t=45, b=15),
            height=410,
            plot_bgcolor="rgba(248, 250, 252, 0.95)",
        )
        st.plotly_chart(fig_gnn, use_container_width=True)
        st.caption(
            "🔴 Target (Hop 0) | 🟠 1-Hop (k≥1) | 🔵 2-Hop (k≥2) | 🟣 3-Hop (k=3) | ⚪ Unreached"
        )

    with data_col:
        st.markdown(f"**Updated Node Feature Vectors at Layer $k = {num_layers}$ ({agg_type}):**")
        rows = []
        for n in gnn_nodes:
            hop = shortest_hops.get(n, 999)
            if hop == 0:
                role = "🎯 Target (Hop 0)"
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
                    "Receptive Role": role,
                    "h₁": active_features[n][0],
                    "h₂": active_features[n][1],
                    "h₃": active_features[n][2],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True, height=380)

    st.divider()

    # ==========================================================================
    # PART 2: THEORETICAL EXPLANATION (UNDER THE INTERACTIVE VISUALIZATION)
    # ==========================================================================
    st.header("2️⃣ Explanation: Understanding Graph Neural Networks (GNNs)")
    st.write(
        "Standard deep learning models excel on regular grids (images) and sequences (text), "
        "but real-world networks—molecules, social graphs, and road maps—have arbitrary connections. "
        "**Graph Neural Networks (GNNs)** generalize neural networks to learn directly from graph structures."
    )

    st.subheader("A. Why Traditional Deep Learning Isn't Enough")
    c1, c2, c3 = st.columns(3)

    with c1:
        with st.container(border=True):
            st.markdown("**🖼️ Images (CNNs)**")
            st.write("Fixed 2D grid topology. Every pixel has an exact top, bottom, left, and right neighbor.")

    with c2:
        with st.container(border=True):
            st.markdown("**📝 Text / Audio (Transformers)**")
            st.write("Fixed 1D sequential order. Tokens follow a clear left-to-right or positional sequence.")

    with c3:
        with st.container(border=True):
            st.markdown("**🕸️ Graphs (GNNs)**")
            st.write("Irregular topology! One node may have 2 neighbors while another has 2,000, with no fixed node order.")

    st.subheader("B. How Message Passing & Aggregation Works")
    st.markdown(
        """
        As demonstrated in the simulator above, a GNN updates each node's embedding vector $\\mathbf{h}_v$
        across $k$ layers by **aggregating messages** from its immediate neighbors $\\mathcal{N}(v)$:

        $$\\mathbf{h}_v^{(k)} = \\sigma\\left( \\mathbf{W}^{(k)} \\cdot \\text{AGGREGATE}\\left( \\{\\mathbf{h}_v^{(k-1)}\\} \\cup \\{\\mathbf{h}_u^{(k-1)} : u \\in \\mathcal{N}(v)\\} \\right) \\right)$$

        * **Layer $k = 0$:** Each node holds only its own raw initial features $\\mathbf{h}_v^{(0)}$.
        * **Layer $k = 1$ (1-Hop):** Node $v$ aggregates features from its direct neighbors (orange nodes).
        * **Layer $k = 2$ (2-Hop):** Because neighbors already aggregated their own neighbors in Layer 1, Node $v$ now captures 2-hop structural context (blue nodes).
        * **Layer $k = 3$ (3-Hop):** Information reaches across 3 edges (purple nodes), expanding the receptive field.
        """
    )

    st.subheader("C. Popular GNN Architectures")
    arch_df = pd.DataFrame(
        [
            {
                "Architecture": "GCN (Graph Convolutional Network)",
                "How It Aggregates Neighbors": "Degree-normalized weighted average of neighbor features",
                "Best Use Cases": "Node classification, citation networks, semi-supervised learning",
            },
            {
                "Architecture": "GAT (Graph Attention Network)",
                "How It Aggregates Neighbors": "Learns attention weights (α_ij) so important neighbors matter more",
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

    st.subheader("D. Real-World Applications of GNNs")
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
                We truly appreciate you exploring Graph Theory with us—from Java Island route options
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
            st.write("Compared multiple route options across Java Island and confirmed your preferred path.")
    with c2:
        with st.container(border=True):
            st.markdown("**🌐 Social Network Lab**")
            st.write("Analyzed centrality, community clusters, degrees of separation, and friend suggestions.")
    with c3:
        with st.container(border=True):
            st.markdown("**🧠 Graph Neural Networks**")
            st.write("Built custom dynamic graphs, simulated structured Message Passing, and explored GNN theory.")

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
    st.markdown(
        """
        <div class="sidebar-brand">
            <h2>🕸️ Graph Theory Explorer</h2>
            <p>Interactive Discrete Math & AI App</p>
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
            • Madina Makkahi Karrin (<i>021202600031</i>)
        </div>
        """,
        unsafe_allow_html=True,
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
