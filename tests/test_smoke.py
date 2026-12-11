import numpy as np

from conaction.estimators import pearson_correlation, reflective_correlation


def test_pearson_correlation_identity_matrix():
    data = np.arange(100, dtype=float).reshape(10, 10)
    value = pearson_correlation(data)
    assert np.isclose(value, 1.0)


def test_reflective_correlation_returns_float():
    data = np.arange(1, 101, dtype=float).reshape(10, 10)
    value = reflective_correlation(data)
    assert np.isfinite(value)
