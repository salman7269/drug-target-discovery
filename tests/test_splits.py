import pytest

from drug_target import splits


def test_random_edge_split_leaks_proteins(small_data):
    split = splits.random_edge_split(small_data.interactions, seed=3)
    # This is the behaviour the repository exists to warn about, so it is
    # asserted rather than assumed.
    assert split.shared_proteins > 0


def test_disjoint_split_shares_no_protein(small_data):
    split = splits.protein_disjoint_split(
        small_data.interactions, sorted(small_data.proteins), test_fraction=0.3, seed=3
    )
    assert split.shared_proteins == 0
    assert split.train and split.test


def test_disjoint_split_reports_the_edges_it_discards(small_data):
    split = splits.protein_disjoint_split(
        small_data.interactions, sorted(small_data.proteins), test_fraction=0.3, seed=3
    )
    assert split.dropped > 0
    assert len(split.train) + len(split.test) + split.dropped == len(small_data.interactions)


def test_random_row_split_keeps_indications_on_both_sides(small_data):
    split = splits.random_row_split(small_data.candidates, seed=3)
    assert split.shared_indications > 0


def test_indication_split_shares_no_indication(small_data):
    split = splits.indication_group_split(small_data.candidates, seed=3)
    assert split.shared_indications == 0
    assert split.train and split.test


def test_every_candidate_is_used_exactly_once(small_data):
    split = splits.indication_group_split(small_data.candidates, seed=3)
    assert len(split.train) + len(split.test) == len(small_data.candidates)


def test_group_sizes_match_row_order(small_data):
    split = splits.indication_group_split(small_data.candidates, seed=3)
    sizes = splits.group_sizes(split.test)
    assert sum(sizes) == len(split.test)
    # Rows are sorted by indication, so each group must be contiguous.
    assert len(sizes) == len({c.indication for c in split.test})


def test_group_sizes_on_empty_input():
    assert splits.group_sizes([]) == []


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_disjoint_split_is_stable_for_a_seed(small_data, seed):
    first = splits.protein_disjoint_split(
        small_data.interactions, sorted(small_data.proteins), seed=seed
    )
    second = splits.protein_disjoint_split(
        small_data.interactions, sorted(small_data.proteins), seed=seed
    )
    assert [e.source for e in first.test] == [e.source for e in second.test]
