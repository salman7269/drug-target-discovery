"""Feature construction for both models.

Nothing here reads `Protein.directional_bias`. That field drives the data and is
deliberately unobservable, so a model can only recover it by memorising the
proteins it saw in training.
"""

from __future__ import annotations

import numpy as np

from .records import COMPARTMENTS, LAYERS, Candidate, Dataset, Interaction, Protein
from .synthesis import shortest_hops

NODE_FEATURES = (
    *[f"layer_{name}" for name in LAYERS],
    *[f"compartment_{name}" for name in COMPARTMENTS],
    "is_kinase",
    "is_phosphatase",
    "is_receptor",
    "is_transcription_factor",
    "is_secreted",
    "abundance",
    "domain_count",
    "pocket_score",
    "degree",
)

NETWORK_FEATURES = (
    "hops_to_module",
    "proximity",
    "seeds_within_two",
    "degree",
    "out_degree",
    "in_degree",
    "pocket_score",
    "is_kinase",
    "is_receptor",
    "is_phosphatase",
    "is_transcription_factor",
    "is_secreted",
    "abundance",
    "domain_count",
    "layer_index",
    "compartment_index",
)

LITERATURE_FEATURES = (
    "log_literature_count",
    "log_patent_count",
    "years_since_first_report",
)

RANKING_FEATURES = NETWORK_FEATURES + LITERATURE_FEATURES


def node_vector(protein: Protein, degree: int) -> np.ndarray:
    values = [1.0 if protein.layer == name else 0.0 for name in LAYERS]
    values += [1.0 if protein.compartment == name else 0.0 for name in COMPARTMENTS]
    values += [
        float(protein.is_kinase),
        float(protein.is_phosphatase),
        float(protein.is_receptor),
        float(protein.is_transcription_factor),
        float(protein.is_secreted),
        protein.abundance,
        float(protein.domain_count),
        protein.pocket_score,
        float(degree),
    ]
    return np.asarray(values, dtype=np.float32)


def node_matrix(data: Dataset) -> tuple[dict[str, int], np.ndarray]:
    """Index every protein once, so both models share one encoding."""
    adjacency = data.neighbours()
    uids = sorted(data.proteins)
    index = {uid: position for position, uid in enumerate(uids)}
    rows = [node_vector(data.proteins[uid], len(adjacency[uid])) for uid in uids]
    return index, np.vstack(rows)


def edge_arrays(
    interactions: list[Interaction], index: dict[str, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (left indices, right indices, labels) for the direction task.

    The label is 1 when flow runs left -> right. Pairs are emitted in their
    stored orientation; the model is antisymmetric, so no augmentation is needed
    to keep the task balanced.
    """
    left = np.asarray([index[e.source] for e in interactions], dtype=np.int32)
    right = np.asarray([index[e.target] for e in interactions], dtype=np.int32)
    labels = np.asarray([1.0 if e.forward else 0.0 for e in interactions], dtype=np.float32)
    return left, right, labels


def standardiser(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale[scale < 1e-6] = 1.0
    return mean.astype(np.float32), scale.astype(np.float32)


def ranking_matrix(
    rows: list[Candidate],
    data: Dataset,
    use_literature: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build the candidate feature matrix, labels and the column names used."""
    adjacency = data.neighbours()
    out_edges = data.directed_out()
    in_degree: dict[str, int] = {uid: 0 for uid in data.proteins}
    for targets in out_edges.values():
        for target in targets:
            in_degree[target] += 1

    hop_cache: dict[str, dict[str, int]] = {}
    features: list[list[float]] = []
    labels: list[int] = []

    for row in rows:
        indication = data.indications[row.indication]
        if row.indication not in hop_cache:
            hop_cache[row.indication] = shortest_hops(adjacency, indication.seed_proteins)
        hops_map = hop_cache[row.indication]

        protein = data.proteins[row.protein]
        hops = float(hops_map.get(row.protein, 5))
        neighbours = adjacency[row.protein]
        seeds_within_two = float(
            sum(
                1
                for seed in indication.seed_proteins
                if seed in neighbours or (neighbours & adjacency[seed])
            )
        )

        values = [
            hops,
            max(0.0, 1.0 - 0.3 * hops),
            seeds_within_two,
            float(len(neighbours)),
            float(len(out_edges[row.protein])),
            float(in_degree[row.protein]),
            protein.pocket_score,
            float(protein.is_kinase),
            float(protein.is_receptor),
            float(protein.is_phosphatase),
            float(protein.is_transcription_factor),
            float(protein.is_secreted),
            protein.abundance,
            float(protein.domain_count),
            float(protein.layer_index),
            float(protein.compartment_index),
        ]
        if use_literature:
            values += [
                float(np.log1p(row.literature_count)),
                float(np.log1p(row.patent_count)),
                row.years_since_first_report,
            ]

        features.append(values)
        labels.append(row.relevance)

    names = list(NETWORK_FEATURES) + (list(LITERATURE_FEATURES) if use_literature else [])
    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(labels, dtype=np.int32),
        names,
    )
