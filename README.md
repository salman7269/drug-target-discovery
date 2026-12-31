# Drug-target discovery: direction prediction and target ranking

Two models from a drug-discovery workflow, and an evaluation harness built to
stop them flattering themselves:

- a neural network that predicts the **direction** of a protein-protein
  interaction, for pathway reconstruction;
- an **XGBoost ranker** that prioritises therapeutic targets within an
  indication from druggability, novelty, literature and network features.

The models are ordinary. The part worth reading is the harness, because in this
problem the headline number is usually decided by how the data was split rather
than by how good the model is.

> **About this repository.** I built protein-network and target-prioritisation
> models in a production engagement. That code, and the data behind it, belong
> to the client and are not here. This is an independent implementation written
> from scratch to show the design and the evaluation discipline. It ships with a
> generated dataset, so it runs with no API key, no download and no network.

## The claim this repository tests

Both tasks have an obvious split that is wrong, and a duller split that is
right.

**Direction.** Shuffle the edges and the same protein lands in train and test.
The model then scores that protein from memory rather than from its biology.
Holding out *proteins* instead of edges removes that crutch.

**Ranking.** Shuffle the candidate rows and the same indication appears on both
sides, so the model learns which targets that disease is known for. Holding out
*whole indications* is what deployment actually looks like: a new disease, no
history.

There is a second trap in the ranking task that has nothing to do with splits.
Publication and patent counts are the strongest features available, and they are
a record of what is already known. A model leaning on them scores well and is
useless for the only question worth asking, which is what to look at next.

Both effects are measured below rather than asserted.

## Measured results

Five repeats per cell, mean ± standard deviation. Every number is reproducible
with the commands in [Running it](#running-it).

### Interaction direction

| split | ROC-AUC | accuracy |
|---|---|---|
| random edges (836 proteins on both sides) | 0.7660 ± 0.007 | 0.6950 ± 0.010 |
| **disjoint proteins (0 on both sides)** | **0.6882 ± 0.047** | **0.6384 ± 0.029** |

Shuffling edges inflates AUC by **+0.078**. The honest figure was lower in all
five repeats, and it is also less stable, because holding out proteins leaves a
smaller test set: 1,397 of 3,300 edges cross the boundary and are discarded.
That cost is reported rather than hidden.

### Target ranking

| split | features | nDCG@10 | MAP | hits@5 |
|---|---|---|---|---|
| random rows | with literature | 0.9580 ± 0.016 | 0.9252 ± 0.022 | 0.5760 ± 0.033 |
| random rows | network only | 0.8680 ± 0.026 | 0.7916 ± 0.032 | 0.5163 ± 0.028 |
| held-out indications | with literature | 0.9291 ± 0.023 | 0.9156 ± 0.014 | 0.9956 ± 0.009 |
| **held-out indications** | **network only** | **0.7627 ± 0.027** | **0.7533 ± 0.036** | **0.8400 ± 0.059** |

The cell most likely to be quoted is the top one. The cell that describes what
the model would do on a disease it has never seen, using features that are not a
record of past attention, is the bottom one. The difference is **+0.195
nDCG@10**, and almost none of it is model quality.

A caveat on `hits@5`: it moves the other way between splits, and that is an
artefact, not a finding. Shuffling rows leaves partial slates — a median of 12
candidates with 3 relevant, against 47 with 11 when whole indications are held
out — so the top five cannot contain many relevant targets. nDCG and MAP are
normalised per slate and are comparable across splits; `hits@5` is only
comparable within a split.

### What the ranker leans on

Total gain, trained with every feature available:

| feature | share |
|---|---|
| `log_literature_count` | 59.6% |
| `years_since_first_report` | 14.8% |
| `log_patent_count` | 8.9% |
| `pocket_score` | 7.7% |
| `hops_to_module` | 4.7% |
| everything else | 4.3% |

**83.3% of the model's gain comes from three features that describe how much
attention a target has already received.** Druggability and network position
together account for around 13%. That is the ablation above, seen from the
inside.

## The models

### Direction: antisymmetric by construction

A protein's place in a signalling hierarchy is a property of the protein, and
the direction of an edge follows from comparing two of them. The network is
built that way: a shared encoder scores each protein, and the edge logit is the
difference.

```
logit(a -> b) = g(a) - g(b)
```

So `P(a -> b) + P(b -> a) == 1` exactly, for every input, with no mirrored
training copies and no symmetry penalty. `P(a -> a) == 0.5` falls out too. Both
are asserted in the tests rather than hoped for.

Standardisation statistics come from the training proteins only. Fitting the
scaler on all proteins is a quieter version of the same leak the repository is
about.

### Ranking: grouped, not flattened

Targets are only ever compared against other candidates for the same disease, so
this is learning-to-rank with one group per indication (`rank:ndcg`), not a
regression over a flat table. Flattening it would let the model win by learning
which diseases have well-studied targets.

## Reproducibility

Two defects were found and fixed while building this, both of which made the
numbers drift between runs of the same seeded command:

1. **Set iteration.** The breadth-first search over the interaction network
   iterated a `set` of neighbours. Python randomises string hashing per process,
   so hop distances — and therefore the candidate slates — differed on every
   run. A test now rebuilds the dataset in a **subprocess** and compares a
   fingerprint, because an in-process check shares one hash seed and cannot see
   this at all.
2. **Threaded histograms.** XGBoost accumulated histograms in thread completion
   order. It now runs single-threaded; these models are small and determinism is
   worth more than the seconds.

Every table above is byte-identical across repeated runs.

## What this is not

The dataset is **generated, not downloaded**. There are no real proteins, drugs,
patients or trial outcomes in this repository, and nothing here is evidence
about any actual target. The generator is written so that direction is partly
predictable from observable properties and partly driven by a latent per-protein
bias that is never exposed as a feature, and so that publication counts are
produced *from* relevance and confounded by how well studied each protein is.

That makes the numbers a statement about **the method**: this is how much a
leaky split flatters a model whose true signal is known, because here it can be
known. On real STRING, Open Targets or ChEMBL extracts the absolute values would
differ. The direction of the effect, and the reason for it, would not.

## Project structure

```
drug_target/
  records.py      proteins, interactions, indications, candidates
  synthesis.py    the generator, and why each quantity is built the way it is
  splits.py       random and leakage-free splits for both tasks
  features.py     node and candidate features; latent fields never reach them
  direction.py    antisymmetric Keras model and its scaler
  ranking.py      XGBoost learning-to-rank, grouped by indication
  evaluation.py   ROC-AUC, nDCG@k, MAP, hits@k, grouped averaging
  experiments.py  the two studies and the feature-gain report
tests/            58 tests, no network and no keys needed
```

## Running it

```bash
pip install -e ".[dev]"

python -m drug_target summary                  # dataset and what each split leaks
python -m drug_target direction --seeds 5      # the leakage table
python -m drug_target ranking   --seeds 5      # the split x features grid
python -m drug_target gains                    # what the ranker leans on
```

`--seeds` sets the number of repeats, `--epochs` the direction model's training
length, and `--proteins` / `--indications` the size of the generated network.

## Tests

```bash
pytest
```

58 tests, around eight seconds, no network and no API keys. They cover the
metrics against hand-computed values, the antisymmetry and self-comparison
properties of the direction model, the guarantee that no split shares a protein
or an indication, a check that no feature column correlates with either latent
field, cross-process determinism, and every CLI command.

## Stack

TensorFlow (Keras), XGBoost, scikit-learn, NumPy, pandas, pytest, ruff.
