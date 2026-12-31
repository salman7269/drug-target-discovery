"""Generate the protein network, indications and candidate targets.

The records here are invented. They are not downloaded from STRING, Open Targets
or ChEMBL, and no real protein, drug or patient data is involved. The generating
process is written to reproduce three properties that make target-discovery
models hard to evaluate honestly:

1. Interaction direction is partly predictable from what a model can observe
   (signalling layer, compartment, enzyme class) and partly driven by a latent
   per-protein bias that is never exposed as a feature. A model that sees the
   same protein in training and in test can memorise that bias through the
   protein's near-unique continuous features; a model evaluated on unseen
   proteins cannot. That gap is the leakage this repository measures.

2. Therapeutic relevance depends on where a protein sits relative to the disease
   module and on whether it is druggable at all.

3. Publication and patent counts are generated *from* relevance, because the
   literature records targets that are already known. They are therefore the
   strongest features available and the least useful ones for finding a target
   nobody has written about yet.
"""

from __future__ import annotations

import numpy as np

from .records import COMPARTMENTS, LAYERS, Candidate, Dataset, Indication, Interaction, Protein

# Which compartment a protein of each layer usually sits in.
_LAYER_COMPARTMENT = {
    "receptor": (0.86, 0.12, 0.02),
    "adaptor": (0.18, 0.74, 0.08),
    "kinase": (0.08, 0.76, 0.16),
    "transcription_factor": (0.01, 0.17, 0.82),
    "effector": (0.10, 0.55, 0.35),
}

_LAYER_WEIGHTS = (0.17, 0.20, 0.26, 0.17, 0.20)


def _choice(rng: np.random.Generator, options, weights) -> str:
    return str(rng.choice(list(options), p=np.asarray(weights, dtype=float)))


def make_proteins(count: int, rng: np.random.Generator) -> dict[str, Protein]:
    proteins: dict[str, Protein] = {}
    for index in range(count):
        layer = _choice(rng, LAYERS, _LAYER_WEIGHTS)
        compartment = _choice(rng, COMPARTMENTS, _LAYER_COMPARTMENT[layer])

        is_kinase = layer == "kinase" and bool(rng.random() < 0.93)
        is_phosphatase = layer in {"kinase", "effector"} and bool(rng.random() < 0.13)
        is_receptor = layer == "receptor" and bool(rng.random() < 0.95)
        is_tf = layer == "transcription_factor" and bool(rng.random() < 0.94)
        is_secreted = compartment == "membrane" and bool(rng.random() < 0.22)

        # Enzymes and receptors tend to have better defined pockets.
        pocket_base = 0.56 if (is_kinase or is_receptor or is_phosphatase) else 0.33
        pocket = float(np.clip(rng.normal(pocket_base, 0.17), 0.01, 0.99))

        proteins[f"P{index:05d}"] = Protein(
            uid=f"P{index:05d}",
            layer=layer,
            compartment=compartment,
            is_kinase=is_kinase,
            is_phosphatase=is_phosphatase,
            is_receptor=is_receptor,
            is_transcription_factor=is_tf,
            is_secreted=is_secreted,
            abundance=float(rng.normal(4.6, 0.85)),
            domain_count=int(rng.poisson(3.1) + 1),
            pocket_score=pocket,
            # Latent. Some proteins simply sit upstream of their partners more
            # often than their class would suggest. Never used as a feature.
            directional_bias=float(rng.normal(0.0, 1.25)),
            # Latent. Some proteins attract papers whatever the disease, which
            # is why publication counts are a confounded signal rather than a
            # clean one. Never used as a feature either.
            study_bias=float(rng.normal(0.0, 0.85)),
        )
    return proteins


def _direction_logit(a: Protein, b: Protein) -> float:
    """Log-odds that flow runs a -> b rather than b -> a.

    Antisymmetric by construction: swapping the arguments negates the result.
    """
    layer_gap = (b.layer_index - a.layer_index) * 0.95
    compartment_gap = (b.compartment_index - a.compartment_index) * 0.55
    enzyme = (float(a.is_kinase) - float(b.is_kinase)) * 0.80
    receptor = (float(a.is_receptor) - float(b.is_receptor)) * 0.70
    tf_sink = (float(b.is_transcription_factor) - float(a.is_transcription_factor)) * 0.45
    abundance = (a.abundance - b.abundance) * 0.18
    latent = a.directional_bias - b.directional_bias
    return layer_gap + compartment_gap + enzyme + receptor + tf_sink + abundance + latent


def make_interactions(
    proteins: dict[str, Protein],
    rng: np.random.Generator,
    mean_degree: float = 6.0,
) -> list[Interaction]:
    uids = sorted(proteins)
    count = len(uids)
    target_edges = int(mean_degree * count / 2)

    seen: set[tuple[str, str]] = set()
    interactions: list[Interaction] = []
    attempts = 0
    max_attempts = target_edges * 40

    while len(interactions) < target_edges and attempts < max_attempts:
        attempts += 1
        i, j = rng.integers(0, count, size=2)
        if i == j:
            continue
        a, b = proteins[uids[int(i)]], proteins[uids[int(j)]]
        key = (a.uid, b.uid) if a.uid <= b.uid else (b.uid, a.uid)
        if key in seen:
            continue

        # Proteins interact more readily within or next to their own layer.
        gap = abs(a.layer_index - b.layer_index)
        if rng.random() > float(np.exp(-0.55 * gap)):
            continue

        seen.add(key)
        logit = _direction_logit(a, b)
        forward = bool(rng.random() < 1.0 / (1.0 + np.exp(-logit)))
        interactions.append(
            Interaction(
                source=a.uid,
                target=b.uid,
                forward=forward,
                confidence=float(np.clip(rng.beta(5.0, 2.0), 0.05, 0.999)),
            )
        )
    return interactions


_DISEASE_NAMES = (
    "inflammatory bowel disease",
    "idiopathic pulmonary fibrosis",
    "lupus nephritis",
    "triple-negative breast cancer",
    "atopic dermatitis",
    "type 2 diabetes",
    "rheumatoid arthritis",
    "non-alcoholic steatohepatitis",
    "multiple sclerosis",
    "chronic kidney disease",
    "psoriasis",
    "heart failure",
    "ulcerative colitis",
    "pancreatic adenocarcinoma",
    "asthma",
    "osteoarthritis",
    "Crohn disease",
    "hepatocellular carcinoma",
    "systemic sclerosis",
    "endometriosis",
)


def make_indications(
    proteins: dict[str, Protein],
    count: int,
    rng: np.random.Generator,
    seeds_per_indication: int = 6,
) -> dict[str, Indication]:
    uids = sorted(proteins)
    indications: dict[str, Indication] = {}
    for index in range(count):
        picked = rng.choice(uids, size=seeds_per_indication, replace=False)
        name = _DISEASE_NAMES[index % len(_DISEASE_NAMES)]
        if index >= len(_DISEASE_NAMES):
            name = f"{name} (subtype {index // len(_DISEASE_NAMES) + 1})"
        indications[f"IND{index:03d}"] = Indication(
            uid=f"IND{index:03d}", name=name, seed_proteins=tuple(str(p) for p in picked)
        )
    return indications


def shortest_hops(
    adjacency: dict[str, set[str]], sources: tuple[str, ...], cap: int = 4
) -> dict[str, int]:
    """Breadth-first hop count from the nearest seed, capped."""
    distance = {uid: 0 for uid in sources}
    frontier = sorted(sources)
    depth = 0
    while frontier and depth < cap:
        depth += 1
        nxt: list[str] = []
        for node in frontier:
            # Sorted on purpose. The adjacency values are sets, and Python
            # randomises string hashing per process, so iterating them directly
            # makes the traversal order differ between runs of the same seed.
            for neighbour in sorted(adjacency.get(node, ())):
                if neighbour not in distance:
                    distance[neighbour] = depth
                    nxt.append(neighbour)
        frontier = nxt
    return distance


def make_candidates(
    data: Dataset,
    rng: np.random.Generator,
    candidates_per_indication: int = 60,
) -> list[Candidate]:
    adjacency = data.neighbours()
    uids = sorted(data.proteins)
    candidates: list[Candidate] = []

    for indication in data.indications.values():
        hops = shortest_hops(adjacency, indication.seed_proteins)
        near = sorted(uid for uid, d in hops.items() if 0 < d <= 3)
        rng.shuffle(near)
        far_pool = [uid for uid in uids if uid not in hops]
        rng.shuffle(far_pool)

        # Roughly two thirds of the slate sits near the disease module; the rest
        # is drawn from elsewhere in the network, as a real screen would be.
        take_near = min(len(near), int(candidates_per_indication * 0.65))
        chosen = near[:take_near] + far_pool[: candidates_per_indication - take_near]

        for uid in chosen:
            protein = data.proteins[uid]
            distance = hops.get(uid, 5)
            proximity = max(0.0, 1.0 - 0.3 * distance)
            promise = (
                1.9 * proximity
                + 1.5 * protein.pocket_score
                + 0.45 * float(protein.is_kinase or protein.is_receptor)
                - 0.35 * float(protein.is_secreted)
                + float(rng.normal(0.0, 0.42))
            )
            if promise > 2.25:
                relevance = 2
            elif promise > 1.55:
                relevance = 1
            else:
                relevance = 0

            # Literature follows relevance: the papers exist because the link is
            # already known. Same for patents, more weakly.
            popularity = float(np.exp(protein.study_bias))
            lit_rate = (0.9, 5.5, 18.0)[relevance] * popularity
            literature = int(rng.poisson(lit_rate))
            patents = int(rng.poisson((0.3, 1.4, 4.5)[relevance] * popularity))
            first_report = float(np.clip(rng.normal(22.0 - 5.5 * relevance, 5.0), 0.4, 40.0))

            candidates.append(
                Candidate(
                    indication=indication.uid,
                    protein=uid,
                    relevance=relevance,
                    literature_count=literature,
                    patent_count=patents,
                    years_since_first_report=first_report,
                )
            )
    return candidates


def build_dataset(
    protein_count: int = 1100,
    indication_count: int = 36,
    seed: int = 20260101,
) -> Dataset:
    rng = np.random.default_rng(seed)
    data = Dataset()
    data.proteins = make_proteins(protein_count, rng)
    data.interactions = make_interactions(data.proteins, rng)
    data.indications = make_indications(data.proteins, indication_count, rng)
    data.candidates = make_candidates(data, rng)
    return data
