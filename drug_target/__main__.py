"""Command line entry point.

python -m drug_target summary
python -m drug_target direction   [--seeds 5] [--epochs 60]
python -m drug_target ranking     [--seeds 5]
python -m drug_target gains
"""

from __future__ import annotations

import argparse
import sys

from .experiments import (
    direction_study,
    format_table,
    ranker_feature_gains,
    ranking_study,
)
from .splits import protein_disjoint_split, random_edge_split
from .synthesis import build_dataset


def _seeds(count: int) -> tuple[int, ...]:
    return tuple(range(1, count + 1))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="drug-target", description=__doc__)
    parser.add_argument(
        "command", choices=("summary", "direction", "ranking", "gains"), help="what to run"
    )
    parser.add_argument("--seeds", type=int, default=5, help="repeats, averaged (default 5)")
    parser.add_argument("--epochs", type=int, default=60, help="direction model epochs")
    parser.add_argument("--proteins", type=int, default=1100)
    parser.add_argument("--indications", type=int, default=36)
    args = parser.parse_args(argv)

    data = build_dataset(protein_count=args.proteins, indication_count=args.indications)

    if args.command == "summary":
        uids = sorted(data.proteins)
        naive = random_edge_split(data.interactions, seed=1)
        honest = protein_disjoint_split(data.interactions, uids, test_fraction=0.3, seed=1)
        forward = sum(1 for e in data.interactions if e.forward) / len(data.interactions)
        print(f"proteins            {len(data.proteins)}")
        print(f"interactions        {len(data.interactions)}  ({forward:.1%} stored forward)")
        print(f"indications         {len(data.indications)}")
        print(f"candidate rows      {len(data.candidates)}")
        print()
        print(f"random edge split   proteins on both sides: {naive.shared_proteins}")
        print(
            f"disjoint split      proteins on both sides: {honest.shared_proteins}"
            f"   edges discarded: {honest.dropped}"
        )
        return 0

    if args.command == "direction":
        rows = direction_study(data, seeds=_seeds(args.seeds), epochs=args.epochs)
        print(format_table(rows, ("auc", "accuracy")))
        gap = rows[0].mean("auc") - rows[1].mean("auc")
        print(f"\ninflation attributable to leakage: {gap:+.4f} AUC")
        return 0

    if args.command == "ranking":
        rows = ranking_study(data, seeds=_seeds(args.seeds))
        print(format_table(rows, ("ndcg@10", "map", "hits@5")))
        flattering = rows[0].mean("ndcg@10")
        deployable = rows[3].mean("ndcg@10")
        print(f"\nflattering cell {flattering:.4f}  vs  deployable cell {deployable:.4f}")
        print(f"difference: {flattering - deployable:+.4f} nDCG@10")
        return 0

    gains = ranker_feature_gains(data)
    width = max(len(name) for name in gains)
    for name, value in gains.items():
        print(f"{name:<{width}}  {value:6.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
