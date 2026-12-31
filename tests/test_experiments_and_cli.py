import pytest

from drug_target.__main__ import main
from drug_target.experiments import (
    Measurement,
    direction_study,
    format_table,
    ranker_feature_gains,
    ranking_study,
)


def test_direction_study_returns_both_settings(tiny_data):
    rows = direction_study(tiny_data, seeds=(1,), epochs=4, test_fraction=0.3)
    assert [row.label for row in rows] == ["random edges", "disjoint proteins"]
    for row in rows:
        assert 0.0 <= row.mean("auc") <= 1.0
        assert row.values["test_edges"][0] > 0


def test_ranking_study_covers_the_full_grid(tiny_data):
    rows = ranking_study(tiny_data, seeds=(1,))
    labels = [row.label for row in rows]
    assert labels == [
        "random rows | with literature",
        "random rows | network only",
        "held-out indications | with literature",
        "held-out indications | network only",
    ]
    for row in rows:
        assert 0.0 <= row.mean("ndcg@10") <= 1.0


def test_literature_features_raise_the_score(small_data):
    """The ablation's whole point: publication counts flatter the model."""
    rows = ranking_study(small_data, seeds=(1, 2))
    by_label = {row.label: row for row in rows}
    assert by_label["held-out indications | with literature"].mean("ndcg@10") > by_label[
        "held-out indications | network only"
    ].mean("ndcg@10")


def test_feature_gains_are_dominated_by_literature(small_data):
    gains = ranker_feature_gains(small_data, seed=2, top=20)
    literature_share = sum(
        value
        for name, value in gains.items()
        if name in {"log_literature_count", "log_patent_count", "years_since_first_report"}
    )
    assert literature_share > 0.4


def test_measurement_statistics():
    row = Measurement("x", {"auc": [0.5, 0.7]})
    assert row.mean("auc") == pytest.approx(0.6)
    assert row.spread("auc") == pytest.approx(0.1)


def test_format_table_includes_every_row():
    rows = [Measurement("a", {"m": [0.5]}), Measurement("b", {"m": [0.25]})]
    text = format_table(rows, ("m",))
    assert "a" in text and "b" in text and "0.5000" in text


def test_cli_summary(capsys):
    assert main(["summary", "--proteins", "90", "--indications", "4"]) == 0
    out = capsys.readouterr().out
    assert "proteins" in out
    assert "proteins on both sides: 0" in out


def test_cli_ranking(capsys):
    assert main(["ranking", "--seeds", "1", "--proteins", "90", "--indications", "4"]) == 0
    out = capsys.readouterr().out
    assert "ndcg@10" in out
    assert "held-out indications | network only" in out


def test_cli_direction(capsys):
    assert (
        main(
            ["direction", "--seeds", "1", "--epochs", "3", "--proteins", "90", "--indications", "4"]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "disjoint proteins" in out
    assert "inflation attributable to leakage" in out


def test_cli_gains(capsys):
    assert main(["gains", "--proteins", "120", "--indications", "5"]) == 0
    assert "%" in capsys.readouterr().out


def test_cli_rejects_unknown_command():
    with pytest.raises(SystemExit):
        main(["nonsense"])
