"""Train/test splits, including the leakage-free ones.

Two splits exist for each task. The naive one is what most notebooks do. The
disjoint one is what the number should be reported under. Both are provided so
the gap can be measured rather than argued about.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .records import Candidate, Interaction


@dataclass(frozen=True)
class EdgeSplit:
    train: list[Interaction]
    test: list[Interaction]
    name: str
    dropped: int = 0

    @property
    def shared_proteins(self) -> int:
        """How many proteins appear on both sides. Zero is the honest case."""
        train_p = {p for e in self.train for p in (e.source, e.target)}
        test_p = {p for e in self.test for p in (e.source, e.target)}
        return len(train_p & test_p)


@dataclass(frozen=True)
class RowSplit:
    train: list[Candidate]
    test: list[Candidate]
    name: str

    @property
    def shared_indications(self) -> int:
        return len({c.indication for c in self.train} & {c.indication for c in self.test})


def random_edge_split(
    interactions: list[Interaction], test_fraction: float = 0.25, seed: int = 7
) -> EdgeSplit:
    """Shuffle the edges. Proteins appear on both sides, which is the problem."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(interactions))
    cut = int(len(interactions) * (1.0 - test_fraction))
    train = [interactions[i] for i in order[:cut]]
    test = [interactions[i] for i in order[cut:]]
    return EdgeSplit(train=train, test=test, name="random edges")


def protein_disjoint_split(
    interactions: list[Interaction],
    proteins: list[str],
    test_fraction: float = 0.25,
    seed: int = 7,
) -> EdgeSplit:
    """Hold out proteins, not edges.

    An edge is used for testing only when both of its endpoints are held out, so
    no protein seen during training appears at test time. Edges that cross the
    boundary are discarded; that loss is reported rather than hidden, because it
    is the price of the honest measurement.
    """
    rng = np.random.default_rng(seed)
    shuffled = list(proteins)
    rng.shuffle(shuffled)
    cut = int(len(shuffled) * (1.0 - test_fraction))
    train_proteins = set(shuffled[:cut])
    test_proteins = set(shuffled[cut:])

    train, test, dropped = [], [], 0
    for edge in interactions:
        ends = {edge.source, edge.target}
        if ends <= train_proteins:
            train.append(edge)
        elif ends <= test_proteins:
            test.append(edge)
        else:
            dropped += 1
    return EdgeSplit(train=train, test=test, name="disjoint proteins", dropped=dropped)


def random_row_split(
    candidates: list[Candidate], test_fraction: float = 0.25, seed: int = 7
) -> RowSplit:
    """Shuffle candidate rows, so the same indication is on both sides."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(candidates))
    cut = int(len(candidates) * (1.0 - test_fraction))
    train = [candidates[i] for i in order[:cut]]
    test = [candidates[i] for i in order[cut:]]
    # Ranking needs rows grouped by indication; keep that order stable.
    train.sort(key=lambda c: (c.indication, c.protein))
    test.sort(key=lambda c: (c.indication, c.protein))
    return RowSplit(train=train, test=test, name="random rows")


def indication_group_split(
    candidates: list[Candidate], test_fraction: float = 0.25, seed: int = 7
) -> RowSplit:
    """Hold out whole indications, which is what deployment looks like."""
    rng = np.random.default_rng(seed)
    groups = sorted({c.indication for c in candidates})
    rng.shuffle(groups)
    cut = int(len(groups) * (1.0 - test_fraction))
    train_groups = set(groups[:cut])

    train = sorted(
        (c for c in candidates if c.indication in train_groups),
        key=lambda c: (c.indication, c.protein),
    )
    test = sorted(
        (c for c in candidates if c.indication not in train_groups),
        key=lambda c: (c.indication, c.protein),
    )
    return RowSplit(train=train, test=test, name="held-out indications")


def group_sizes(rows: list[Candidate]) -> list[int]:
    """Contiguous group lengths for XGBoost ranking, in row order."""
    sizes: list[int] = []
    current = None
    for row in rows:
        if row.indication != current:
            sizes.append(0)
            current = row.indication
        sizes[-1] += 1
    return sizes
