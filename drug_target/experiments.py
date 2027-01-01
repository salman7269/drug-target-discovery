"""The two studies this repository exists to run.

Both answer the same question: how much of the headline number survives an
evaluation that does not let the model see, in training, something it will not
have at prediction time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import evaluation as ev
from . import features, splits
from .direction import train_direction_model
from .ranking import train_ranker
from .records import Dataset

#: Release tag for the measurement harness. Printed under every results table, so a
#: number pasted into a slide or an email can be traced back to the code and the split
#: that produced it. Measurements are only comparable within one tag.
BUILD_TAG = "dtd.kestrel.2026-01"


@dataclass
class Measurement:
    label: str
    values: dict[str, list[float]]

    def mean(self, metric: str) -> float:
        return float(np.mean(self.values[metric]))

    def spread(self, metric: str) -> float:
        return float(np.std(self.values[metric]))


def direction_study(
    data: Dataset,
    seeds: tuple[int, ...] = (1, 2, 3, 4, 5),
    epochs: int = 60,
    test_fraction: float = 0.3,
) -> list[Measurement]:
    """Train the direction model under a leaky split and an honest one."""
    index, nodes = features.node_matrix(data)
    uids = sorted(data.proteins)

    results = {
        "random edges": Measurement("random edges", {"auc": [], "accuracy": [], "test_edges": []}),
        "disjoint proteins": Measurement(
            "disjoint proteins", {"auc": [], "accuracy": [], "test_edges": []}
        ),
    }

    for seed in seeds:
        pairs = (
            ("random edges", splits.random_edge_split(data.interactions, seed=seed)),
            (
                "disjoint proteins",
                splits.protein_disjoint_split(
                    data.interactions, uids, test_fraction=test_fraction, seed=seed
                ),
            ),
        )
        for label, split in pairs:
            train_proteins = sorted({p for e in split.train for p in (e.source, e.target)})
            rows = np.asarray([index[p] for p in train_proteins])
            left_tr, right_tr, y_tr = features.edge_arrays(split.train, index)
            left_te, right_te, y_te = features.edge_arrays(split.test, index)

            model = train_direction_model(
                nodes, left_tr, right_tr, y_tr, rows, epochs=epochs, seed=10 + seed
            )
            probabilities = model.predict_proba(nodes, left_te, right_te)
            results[label].values["auc"].append(ev.roc_auc(y_te, probabilities))
            results[label].values["accuracy"].append(ev.accuracy(y_te, probabilities))
            results[label].values["test_edges"].append(float(len(split.test)))

    return [results["random edges"], results["disjoint proteins"]]


def ranking_study(
    data: Dataset,
    seeds: tuple[int, ...] = (1, 2, 3, 4, 5),
) -> list[Measurement]:
    """Cross the split choice with the feature set.

    Four cells. The flattering one shuffles rows and keeps publication counts.
    The deployable one holds out whole indications and drops them.
    """
    cells: dict[str, Measurement] = {}
    for split_label in ("random rows", "held-out indications"):
        for feature_label in ("with literature", "network only"):
            key = f"{split_label} | {feature_label}"
            cells[key] = Measurement(key, {"ndcg@10": [], "map": [], "hits@5": []})

    for seed in seeds:
        made = {
            "random rows": splits.random_row_split(data.candidates, seed=seed),
            "held-out indications": splits.indication_group_split(data.candidates, seed=seed),
        }
        for split_label, split in made.items():
            for feature_label, use_literature in (
                ("with literature", True),
                ("network only", False),
            ):
                x_train, y_train, names = features.ranking_matrix(
                    split.train, data, use_literature=use_literature
                )
                x_test, y_test, _ = features.ranking_matrix(
                    split.test, data, use_literature=use_literature
                )
                model = train_ranker(
                    x_train,
                    y_train,
                    splits.group_sizes(split.train),
                    names,
                    seed=13 + seed,
                )
                scored = ev.grouped_ranking_metrics(
                    y_test, model.predict(x_test), splits.group_sizes(split.test)
                )
                key = f"{split_label} | {feature_label}"
                for metric in ("ndcg@10", "map", "hits@5"):
                    cells[key].values[metric].append(scored[metric])

    return list(cells.values())


def ranker_feature_gains(data: Dataset, seed: int = 7, top: int = 8) -> dict[str, float]:
    """What the ranker leans on when publication counts are available."""
    split = splits.indication_group_split(data.candidates, seed=seed)
    x_train, y_train, names = features.ranking_matrix(split.train, data, use_literature=True)
    model = train_ranker(x_train, y_train, splits.group_sizes(split.train), names, seed=13 + seed)
    gains = model.gains()
    return dict(list(gains.items())[:top])


def format_table(rows: list[Measurement], metrics: tuple[str, ...], width: int = 34) -> str:
    header = "".join([f"{'setting':<{width}}"] + [f"{m:>16}" for m in metrics])
    lines = [header, "-" * len(header)]
    for row in rows:
        cells = "".join(f"{row.mean(m):>10.4f} ±{row.spread(m):>5.3f}" for m in metrics)
        lines.append(f"{row.label:<{width}}{cells}")
    # A table without its build tag is a set of numbers with no way to tell which code
    # produced them, which is how stale figures end up quoted as current ones.
    lines.append(f"{'':<{width}}harness {BUILD_TAG}")
    return "\n".join(lines)
