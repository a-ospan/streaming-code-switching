"""The sparse logistic regression used by the lexical baseline."""

import numpy as np
import scipy.sparse as sp

from scripts.baselines import LogReg, SparseLogReg, lexical_matrix


def toy(n=400, d=6, k=3, seed=0):
    rng = np.random.default_rng(seed)
    X = (rng.random((n, d)) < 0.3).astype(np.float32)
    y = (X @ rng.normal(size=(d, k)) + rng.normal(scale=0.5, size=(n, k))).argmax(1)
    return X, y


def test_sparse_and_dense_logreg_reach_the_same_fit():
    """Same convex objective, so both optimizers must agree on the predicted probabilities."""
    X, y = toy()
    dense = LogReg(l2=1e-3).fit(X, y).predict_proba(X)
    sparse = SparseLogReg(l2=1e-3).fit(sp.csr_matrix(X), y).predict_proba(sp.csr_matrix(X), chunk=97)
    assert np.abs(dense - sparse).max() < 1e-3
    assert np.allclose(sparse.sum(1), 1, atol=1e-5)


def test_lexical_matrix_marks_known_features_and_drops_unknown():
    vocab = {"cur=a": 0, "prev=<s>": 1, "bi=<s>|a": 2}
    M = lexical_matrix([("cur=a", "prev=<s>", "bi=<s>|a"), ("cur=b", "prev=a", "bi=a|b")], vocab)
    assert M.toarray().tolist() == [[1, 1, 1], [0, 0, 0]]


def test_grouped_rows_with_counts_fit_the_same_model_as_expanded_rows():
    """Training on all 14.4M positions is done on unique feature rows weighted by their count."""
    from src.metrics import best_threshold
    rng = np.random.default_rng(3)
    X = (rng.random((40, 5)) < 0.4).astype(np.float32)        # 40 distinct-ish rows
    y = rng.integers(0, 2, 40)
    counts = rng.integers(1, 30, 40)
    expanded = LogReg(l2=1e-3).fit(np.repeat(X, counts, axis=0), np.repeat(y, counts))
    grouped = LogReg(l2=1e-3).fit(X, y, sample_weight=counts)
    p_exp, p_grp = expanded.predict_proba(X)[:, 1], grouped.predict_proba(X)[:, 1]
    assert np.abs(p_exp - p_grp).max() < 1e-3
    t_exp = best_threshold(np.repeat(y, counts), np.repeat(p_exp, counts))
    t_grp = best_threshold(y, p_exp, sample_weight=counts)
    assert np.isclose(t_exp, t_grp)
