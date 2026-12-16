"""Index preparation policy is independent of the search weight (#47)."""

import json

import numpy as np
import pytest

from arrowspace import ArrowSpaceBuilder, load_arrowspace


def test_fixed_default_and_median_on_same_graph(tmp_path, small_corpus):
    params = {"eps": 1.29, "k": 29, "topk": 14}
    query = small_corpus[4] * 1.2
    results = {}
    for name in ("default", "fixed", "median"):
        builder = (
            ArrowSpaceBuilder()
            .with_seed(42)
            .with_dims_reduction(False, None)
            .with_sampling("simple", 1.0)
        )
        if name != "default":
            builder = builder.with_taumode(name)
        index, graph = builder.build_and_store(params, small_corpus, str(tmp_path), name)
        metadata = json.loads((tmp_path / f"{name}-arrowspace_metadata.json").read_text())
        expected = "Median" if name == "median" else {"Fixed": 1.0}
        assert metadata["taumode"]["TauMode"] == expected
        restored, gl = load_arrowspace(str(tmp_path), name, params, False)
        assert np.count_nonzero(abs(index.lambdas()) < 1e-12) <= 1
        hits = {}
        for t in (0.55, 0.72, 1.0):
            ranking = index.search(query, graph, t, k=len(small_corpus))
            saved = restored.search(query, gl, t, k=len(small_corpus))
            assert [i for i, _ in saved] == [i for i, _ in ranking]
            np.testing.assert_allclose(
                [s for _, s in saved], [s for _, s in ranking], rtol=0, atol=1e-12
            )
            hits[t] = ranking
        results[name] = graph.to_dense().tobytes(), index.lambdas().tobytes(), hits

    assert results["default"] == results["fixed"]
    graph, values, hits = results["fixed"]
    median_graph, median_values, median_hits = results["median"]
    assert graph == median_graph
    assert values != median_values
    assert hits[1.0] == median_hits[1.0]

    # Compare the same items even where the two rankings differ. Raising
    # search tau reduces each score gap in proportion to the spectral weight.
    gaps = {}
    for t in (0.55, 0.72):
        fixed = np.array([s for _, s in sorted(hits[t])])
        median = np.array([s for _, s in sorted(median_hits[t])])
        gaps[t] = fixed - median
    assert np.any(abs(gaps[0.55]) > 1e-6)
    np.testing.assert_allclose(gaps[0.72], gaps[0.55] * (0.28 / 0.45), atol=1e-12)


def test_unknown_taumode():
    with pytest.raises(ValueError, match="taumode"):
        ArrowSpaceBuilder().with_taumode("unknown")
