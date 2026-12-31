import numpy as np

from drug_target.records import COMPARTMENTS, LAYERS
from drug_target.synthesis import build_dataset, shortest_hops


def test_dataset_is_deterministic():
    first = build_dataset(protein_count=120, indication_count=5, seed=321)
    second = build_dataset(protein_count=120, indication_count=5, seed=321)
    assert list(first.proteins) == list(second.proteins)
    assert [e.forward for e in first.interactions] == [e.forward for e in second.interactions]
    assert [c.relevance for c in first.candidates] == [c.relevance for c in second.candidates]


def test_different_seeds_differ():
    a = build_dataset(protein_count=120, indication_count=5, seed=1)
    b = build_dataset(protein_count=120, indication_count=5, seed=2)
    assert [e.forward for e in a.interactions] != [e.forward for e in b.interactions]


def test_direction_is_not_trivially_predictable(small_data):
    forward = sum(1 for e in small_data.interactions if e.forward)
    share = forward / len(small_data.interactions)
    # Always predicting "forward" should be near useless.
    assert 0.4 < share < 0.6


def test_protein_fields_are_in_range(small_data):
    for protein in small_data.proteins.values():
        assert protein.layer in LAYERS
        assert protein.compartment in COMPARTMENTS
        assert 0.0 < protein.pocket_score < 1.0
        assert protein.domain_count >= 1


def test_no_self_interactions_and_no_duplicate_pairs(small_data):
    seen = set()
    for edge in small_data.interactions:
        assert edge.source != edge.target
        key = edge.unordered()
        assert key not in seen
        seen.add(key)


def test_literature_rises_with_relevance_but_overlaps(small_data):
    by_grade = {0: [], 1: [], 2: []}
    for candidate in small_data.candidates:
        by_grade[candidate.relevance].append(candidate.literature_count)

    medians = {grade: float(np.median(values)) for grade, values in by_grade.items() if values}
    assert medians[0] < medians[1] < medians[2]

    # The confound must leave the classes overlapping, otherwise publication
    # count would separate them perfectly and the ablation would prove nothing.
    assert max(by_grade[0]) > min(by_grade[2])


def test_shortest_hops_respects_the_cap():
    adjacency = {"a": {"b"}, "b": {"a", "c"}, "c": {"b", "d"}, "d": {"c"}}
    hops = shortest_hops(adjacency, ("a",), cap=2)
    assert hops["a"] == 0
    assert hops["b"] == 1
    assert hops["c"] == 2
    assert "d" not in hops


def test_relevance_grades_are_all_present(small_data):
    grades = {candidate.relevance for candidate in small_data.candidates}
    assert grades == {0, 1, 2}


def _signature_in_subprocess() -> str:
    """Build the dataset in a fresh interpreter and fingerprint it."""
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        """
        import hashlib
        from drug_target.synthesis import build_dataset

        data = build_dataset(protein_count=160, indication_count=6, seed=777)
        payload = "".join(
            f"{c.indication}{c.protein}{c.relevance}{c.literature_count}" for c in data.candidates
        )
        payload += "".join(f"{e.source}{e.target}{e.forward}" for e in data.interactions)
        print(hashlib.sha256(payload.encode()).hexdigest())
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def test_dataset_is_identical_across_processes():
    """Guards against set-iteration order leaking into the data.

    Python randomises string hashing per process, so a breadth-first search that
    iterates a set of neighbours produces different hop distances in different
    runs even with the seed fixed. An in-process check cannot see that, because
    both builds then share one hash seed.
    """
    assert _signature_in_subprocess() == _signature_in_subprocess()
