"""Frozen feature path for #47 and #48.

Neither GraphLaplacian() nor the Python builders accept a supplied matrix.
Write a minimal storage fixture instead. The test supplies indexed values;
the real binding prepares each query and ranks all rows. No graph is fitted.
"""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from arrowspace import load_arrowspace


EDGES = np.diff(np.eye(4), axis=0)
PATH = EDGES.T @ EDGES
QUERY = np.array([1., 1., 1., 0.])


def components(x):
    energy = x @ PATH @ x / (x @ x)
    directed = np.repeat((EDGES @ x) ** 2, 2)
    dispersion = 0.0 if not directed.any() else np.sum((directed / directed.sum()) ** 2)
    return energy, dispersion


def raw(x, mode):
    energy, dispersion = components(x)
    t = max(np.median(x), 1e-10) if mode == "median" else mode
    return t * energy / (energy + t) + (1 - t) * dispersion


def frozen_index(directory, rows, mode):
    values = np.array([raw(x, mode) for x in rows])
    low, span = values.min(), np.ptp(values)
    assert span > 0
    metadata = {
        "taumode": {"TauMode": "Median" if mode == "median" else {"Fixed": mode}},
        "min_lambdas": {"F64": low},
        "max_lambdas": {"F64": values.max()},
        "range_lambdas": {"F64": span},
    }
    (directory / "path-arrowspace_metadata.json").write_text(json.dumps(metadata))
    pq.write_table(pa.table({"lambda": (values - low) / span}), directory / "path-lambdas.parquet")

    def write_matrix(name, matrix, **columns):
        if not columns:
            columns = {f"col_{i}": col for i, col in enumerate(matrix.T)}
        size = len(next(iter(columns.values())))
        columns["n_rows"] = np.full(size, matrix.shape[0], dtype=np.uint64)
        columns["n_cols"] = np.full(size, matrix.shape[1], dtype=np.uint64)
        pq.write_table(pa.table(columns), directory / f"path-{name}.parquet")

    i, j = PATH.nonzero()
    write_matrix("gl-matrix", PATH, row=i.astype("uint64"), col=j.astype("uint64"), value=PATH[i, j])
    write_matrix("clustered-dm", np.eye(4))
    write_matrix("raw_input", rows)
    index, graph = load_arrowspace(str(directory), "path", {"topk": len(rows)}, False)
    np.testing.assert_array_equal(graph.to_dense(), PATH)
    return index, graph


@pytest.mark.parametrize("order", [(1, 2), (2, 1)])
@pytest.mark.parametrize("mode", [0.5, 1.0, "median"])
def test_collision(tmp_path, order, mode):
    # A constant row fixes the minimum at zero, below the accepted query.
    rows = np.vstack([np.eye(4)[list(order)], -np.ones(4)])
    for x in rows[:2]:
        assert components(x) == (2, 0.25)
        assert raw(x, mode) == raw(rows[0], mode)
        assert x @ QUERY / np.linalg.norm(QUERY) == pytest.approx(1 / np.sqrt(3))
    assert (rows[0] - rows[1]) @ EDGES[-1] == order[1] - order[0]
    index, graph = frozen_index(tmp_path, rows, mode)
    np.testing.assert_array_equal(index.lambdas(), [1, 1, 0])
    cosine = rows @ QUERY / (np.linalg.norm(rows, axis=1) * np.linalg.norm(QUERY))
    q = min(raw(QUERY, mode) / raw(rows[0], mode), 1)
    assert index.prepare_query_with_bands(QUERY, graph)[0] == pytest.approx(q, abs=1e-12)
    proximity = 1 - np.abs(q - np.array([1, 1, 0]))
    for tau in (0., 0.55, 0.72, 1.):
        scores = tau * cosine + (1 - tau) * proximity
        ids = np.argsort(-scores, kind="stable")
        for k in (1, len(rows)):
            scalar = index.search(QUERY, graph, tau, k=k)
            batch = index.search_batch(QUERY[None, :], graph, tau, k=k)
            for hits in (scalar, batch[0]):
                assert [i for i, _ in hits] == ids[:k].tolist()
                np.testing.assert_allclose([s for _, s in hits], scores[ids[:k]], atol=1e-12, rtol=0)


def test_dispersion_at_equal_energy(tmp_path):
    # Both medians hit the same floor. Only the edge shares differ.
    a = np.array([0., 1., 0., 0.])
    b = np.array([-3., 2., 1., -1.])
    assert components(a) == (2, 0.25)
    assert components(b) == pytest.approx((2, 107 / 300))
    rows = np.array([[-1., -1., -1., -1.], [0., 0., 0., -1.], [-1., 1., -1., 1.]])
    for mode in ("median", 1.0):
        index, graph = frozen_index(tmp_path, rows, mode)
        scale = max(raw(row, mode) for row in rows)
        prepared = [index.prepare_query_with_bands(x, graph)[0] for x in (a, b)]
        np.testing.assert_allclose(prepared, [raw(x, mode) / scale for x in (a, b)], rtol=1e-12)
        if mode == "median":
            assert prepared[0] < prepared[1]
        else:
            assert prepared[0] == prepared[1]


def test_rejection_is_not_a_tie(tmp_path):
    index, graph = frozen_index(tmp_path, np.vstack([np.eye(4)[1:3], -np.ones(4)]), 1.0)
    rejected = np.ones(4)
    with pytest.raises(ValueError):
        index.search(rejected, graph, 1.0)
    assert index.search_batch(np.vstack([rejected, QUERY]), graph, 1.0) == [
        None, index.search(QUERY, graph, 1.0)
    ]
