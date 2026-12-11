import networkx as nx
import numpy as np

from conaction.estimators import independence_gap, reach_percentiles, reach_rank


def test_reach_rank_uses_descendants():
    g = nx.DiGraph([(0, 1), (1, 2)])
    assert reach_rank(g) == {0: 2, 1: 1, 2: 0}


def test_reach_percentiles_sums_to_one():
    g = nx.DiGraph([(0, 1), (1, 2)])
    result = reach_percentiles(g)
    assert np.isclose(sum(result.values()), 1.0)
    assert result[0] > result[1] > result[2]


def test_independence_gap_runs():
    x = np.array([[1, 2], [2, 1], [3, 3], [4, 4]], dtype=float)
    gap = independence_gap(x)
    assert gap.shape == (4,)
