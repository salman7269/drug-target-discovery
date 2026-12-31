import numpy as np

from drug_target import features


def test_node_matrix_shape_and_order(small_data):
    index, matrix = features.node_matrix(small_data)
    assert matrix.shape == (len(small_data.proteins), len(features.NODE_FEATURES))
    assert sorted(index) == sorted(small_data.proteins)
    assert not np.isnan(matrix).any()


def test_latent_fields_never_reach_the_features(small_data):
    """The two latent drivers must be unrecoverable from any feature column."""
    index, matrix = features.node_matrix(small_data)
    uids = sorted(small_data.proteins)
    bias = np.asarray([small_data.proteins[u].directional_bias for u in uids])
    study = np.asarray([small_data.proteins[u].study_bias for u in uids])

    for column in range(matrix.shape[1]):
        values = matrix[:, column]
        if values.std() < 1e-9:
            continue
        for latent in (bias, study):
            correlation = abs(float(np.corrcoef(values, latent)[0, 1]))
            name = features.NODE_FEATURES[column]
            assert correlation < 0.25, f"column {name} tracks a latent field"


def test_edge_arrays_align_with_labels(small_data):
    index, _ = features.node_matrix(small_data)
    left, right, labels = features.edge_arrays(small_data.interactions, index)
    assert left.shape == right.shape == labels.shape
    first = small_data.interactions[0]
    assert left[0] == index[first.source]
    assert right[0] == index[first.target]
    assert labels[0] == (1.0 if first.forward else 0.0)


def test_ranking_matrix_drops_literature_columns(small_data):
    rows = small_data.candidates[:120]
    with_lit, _, names_with = features.ranking_matrix(rows, small_data, use_literature=True)
    without, _, names_without = features.ranking_matrix(rows, small_data, use_literature=False)

    assert with_lit.shape[1] == len(features.RANKING_FEATURES)
    assert without.shape[1] == len(features.NETWORK_FEATURES)
    for name in features.LITERATURE_FEATURES:
        assert name in names_with
        assert name not in names_without
    # The shared columns must be identical, not merely the same width.
    np.testing.assert_allclose(with_lit[:, : without.shape[1]], without)


def test_ranking_matrix_has_no_missing_values(small_data):
    matrix, labels, _ = features.ranking_matrix(small_data.candidates, small_data)
    assert not np.isnan(matrix).any()
    assert not np.isinf(matrix).any()
    assert set(np.unique(labels)) <= {0, 1, 2}


def test_proximity_falls_as_hops_rise(small_data):
    matrix, _, names = features.ranking_matrix(small_data.candidates, small_data)
    hops = matrix[:, names.index("hops_to_module")]
    proximity = matrix[:, names.index("proximity")]
    assert float(np.corrcoef(hops, proximity)[0, 1]) < -0.9


def test_standardiser_handles_a_constant_column():
    matrix = np.array([[1.0, 5.0], [1.0, 7.0]], dtype=np.float32)
    mean, scale = features.standardiser(matrix)
    assert scale[0] == 1.0
    assert scale[1] > 0
