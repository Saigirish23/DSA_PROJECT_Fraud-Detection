from collections import defaultdict, deque
import random

import networkx as nx
import pytest

from src.dynamic_graph import DynamicFraudGraph


def _oracle_undirected_graph(active_events):
    """Build an undirected NetworkX graph from active (ts, u, v, amt) events."""
    g = nx.Graph()
    for _, u, v, _ in active_events:
        if u != v:
            g.add_edge(u, v)
    return g


def _assert_matches_networkx(dg, active_events):
    g_nx = _oracle_undirected_graph(active_events)
    nx_triangles = nx.triangles(g_nx)
    nx_clustering = nx.clustering(g_nx)

    all_nodes = set(g_nx.nodes()) | set(dg.adj_sets.keys())
    for node in all_nodes:
        expected_tri = nx_triangles.get(node, 0)
        expected_clust = nx_clustering.get(node, 0.0)
        assert dg.triangle_count.get(node, 0) == expected_tri, (
            f"Triangle count mismatch for {node}: got {dg.triangle_count.get(node, 0)}, expected {expected_tri}"
        )
        assert dg.clustering_coeff.get(node, 0.0) == pytest.approx(expected_clust, abs=1e-12), (
            f"Clustering mismatch for {node}: got {dg.clustering_coeff.get(node, 0.0)}, expected {expected_clust}"
        )
        assert dg.adj_sets.get(node, set()) == set(g_nx.neighbors(node)) if node in g_nx else len(dg.adj_sets.get(node, set())) == 0


def test_single_directed_triangle():
    dg = DynamicFraudGraph(window_size=100)
    dg.add_transaction("a", "b", 10.0, 1)
    dg.add_transaction("b", "c", 20.0, 2)
    dg.add_transaction("c", "a", 30.0, 3)

    for node in ("a", "b", "c"):
        assert dg.triangle_count[node] == 1
        assert dg.clustering_coeff[node] == pytest.approx(1.0, abs=1e-12)


def test_reciprocal_triangle_no_double_counting():
    dg = DynamicFraudGraph(window_size=100)
    edges = [
        ("a", "b"),
        ("b", "a"),
        ("b", "c"),
        ("c", "b"),
        ("c", "a"),
        ("a", "c"),
    ]
    for idx, (u, v) in enumerate(edges, start=1):
        dg.add_transaction(u, v, 100.0, idx)

    for node in ("a", "b", "c"):
        assert dg.triangle_count[node] == 1
        assert dg.clustering_coeff[node] == pytest.approx(1.0, abs=1e-12)
        assert dg.clustering_coeff[node] <= 1.0


def test_asymmetric_window_expiry_preserves_reverse_edge():
    dg = DynamicFraudGraph(window_size=10)

    # t=1: x -> y (will expire once current_time > 11, i.e. threshold = t - 10)
    dg.add_transaction("x", "y", 10.0, 1)
    # t=8: y -> x (remains live when x -> y expires at t=12)
    dg.add_transaction("y", "x", 15.0, 8)
    # Complete triangle with z at t=10
    dg.add_transaction("y", "z", 20.0, 10)
    dg.add_transaction("z", "x", 25.0, 10)

    for node in ("x", "y", "z"):
        assert dg.triangle_count[node] == 1
        assert dg.clustering_coeff[node] == pytest.approx(1.0, abs=1e-12)

    # At t=12, threshold=2 -> (1, x, y) expires while (8, y, x) remains live.
    dg.add_transaction("p", "q", 5.0, 12)

    assert "y" in dg.adj_sets["x"]
    assert "x" in dg.adj_sets["y"]
    for node in ("x", "y", "z"):
        assert dg.triangle_count[node] == 1
        assert dg.clustering_coeff[node] == pytest.approx(1.0, abs=1e-12)

    # At t=19, threshold=9 -> (8, y, x) expires too; undirected {x, y} must now be gone.
    dg.add_transaction("p", "q", 5.0, 19)

    assert "y" not in dg.adj_sets.get("x", set())
    assert "x" not in dg.adj_sets.get("y", set())
    for node in ("x", "y", "z"):
        assert dg.triangle_count.get(node, 0) == 0
        assert dg.clustering_coeff.get(node, 0.0) == pytest.approx(0.0, abs=1e-12)


def test_random_multiedge_stream_fuzz_against_networkx():
    rng = random.Random(42)
    window = 25
    dg = DynamicFraudGraph(window_size=window)
    nodes = [f"n{i}" for i in range(10)]

    active = deque()
    edge_counts = defaultdict(int)
    ts = 0

    for step in range(250):
        # Monotonic timestamps with occasional bursts and gaps to trigger expiries
        ts += rng.choice([0, 0, 1, 2, 5])
        u, v = rng.sample(nodes, 2)
        amt = rng.uniform(1.0, 500.0)

        dg.add_transaction(u, v, amt, ts)
        active.append((ts, u, v, amt))
        edge_counts[(u, v)] += 1

        threshold = ts - window
        while active and active[0][0] < threshold:
            _, eu, ev, _ = active.popleft()
            edge_counts[(eu, ev)] -= 1
            if edge_counts[(eu, ev)] == 0:
                del edge_counts[(eu, ev)]

        _assert_matches_networkx(dg, active)
