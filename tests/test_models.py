import numpy as np
import pytest

from drug_target import evaluation as ev
from drug_target import features, splits
from drug_target.direction import build_encoder, train_direction_model
from drug_target.ranking import train_ranker


@pytest.fixture(scope="module")
def trained_direction(small_data):
    index, nodes = features.node_matrix(small_data)
    split = splits.random_edge_split(small_data.interactions, seed=2)
    train_proteins = sorted({p for e in split.train for p in (e.source, e.target)})
    rows = np.asarray([index[p] for p in train_proteins])
    left, right, labels = features.edge_arrays(split.train, index)
    model = train_direction_model(nodes, left, right, labels, rows, epochs=12, seed=5)
    return model, index, nodes, split


def test_prediction_is_antisymmetric(trained_direction):
    """P(a -> b) + P(b -> a) must be exactly 1, by construction."""
    model, index, nodes, split = trained_direction
    left, right, _ = features.edge_arrays(split.test, index)
    forward = model.predict_proba(nodes, left, right)
    backward = model.predict_proba(nodes, right, left)
    np.testing.assert_allclose(forward + backward, 1.0, atol=1e-5)


def test_a_protein_against_itself_is_undecided(trained_direction):
    model, index, nodes, _ = trained_direction
    same = np.arange(12, dtype=np.int32)
    probabilities = model.predict_proba(nodes, same, same)
    np.testing.assert_allclose(probabilities, 0.5, atol=1e-6)


def test_direction_model_learns_something(trained_direction):
    model, index, nodes, split = trained_direction
    left, right, labels = features.edge_arrays(split.test, index)
    auc = ev.roc_auc(labels, model.predict_proba(nodes, left, right))
    assert auc > 0.6


def test_encoder_output_is_one_score_per_protein():
    encoder = build_encoder(input_dim=17, hidden=(8,), seed=1)
    out = encoder.predict(np.zeros((5, 17), dtype=np.float32), verbose=0)
    assert out.shape == (5, 1)


def test_scaler_uses_training_proteins_only(small_data):
    index, nodes = features.node_matrix(small_data)
    split = splits.protein_disjoint_split(
        small_data.interactions, sorted(small_data.proteins), test_fraction=0.3, seed=2
    )
    train_proteins = sorted({p for e in split.train for p in (e.source, e.target)})
    rows = np.asarray([index[p] for p in train_proteins])
    left, right, labels = features.edge_arrays(split.train, index)
    model = train_direction_model(nodes, left, right, labels, rows, epochs=3, seed=5)

    expected_mean = nodes[rows].mean(axis=0)
    np.testing.assert_allclose(model.mean, expected_mean, rtol=1e-5)
    # The all-protein mean differs, which is what makes the distinction matter.
    assert not np.allclose(model.mean, nodes.mean(axis=0), rtol=1e-4)


def test_ranker_beats_a_shuffled_baseline(small_data):
    split = splits.indication_group_split(small_data.candidates, seed=2)
    x_train, y_train, names = features.ranking_matrix(split.train, small_data)
    x_test, y_test, _ = features.ranking_matrix(split.test, small_data)
    model = train_ranker(x_train, y_train, splits.group_sizes(split.train), names, rounds=60)

    groups = splits.group_sizes(split.test)
    learned = ev.grouped_ranking_metrics(y_test, model.predict(x_test), groups)
    rng = np.random.default_rng(0)
    random_scores = rng.normal(size=len(y_test))
    baseline = ev.grouped_ranking_metrics(y_test, random_scores, groups)
    assert learned["ndcg@10"] > baseline["ndcg@10"]


def test_ranker_reports_feature_gains(small_data):
    split = splits.indication_group_split(small_data.candidates, seed=2)
    x_train, y_train, names = features.ranking_matrix(split.train, small_data)
    model = train_ranker(x_train, y_train, splits.group_sizes(split.train), names, rounds=40)
    gains = model.gains()
    assert gains
    assert all(name in names for name in gains)
    assert sum(gains.values()) == pytest.approx(1.0, abs=1e-6)


def test_ranker_is_reproducible(small_data):
    split = splits.indication_group_split(small_data.candidates, seed=2)
    x_train, y_train, names = features.ranking_matrix(split.train, small_data)
    x_test, _, _ = features.ranking_matrix(split.test, small_data)
    groups = splits.group_sizes(split.train)
    first = train_ranker(x_train, y_train, groups, names, rounds=40, seed=3).predict(x_test)
    second = train_ranker(x_train, y_train, groups, names, rounds=40, seed=3).predict(x_test)
    np.testing.assert_allclose(first, second)


def test_results_tables_carry_the_harness_tag():
    """A number quoted without its build tag cannot be checked against the code.

    Measurements are only comparable within one release, so the tag travels with the
    table rather than living in a README a reader may never open.
    """
    from drug_target.experiments import BUILD_TAG, Measurement, format_table

    rows = [Measurement(label="baseline", values={"auc": [0.70, 0.72]})]
    table = format_table(rows, ("auc",))
    assert BUILD_TAG in table
    assert "baseline" in table
