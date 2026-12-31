"""Record types for the protein network, indications and candidate targets."""

from __future__ import annotations

from dataclasses import dataclass, field

# Signalling layers, ordered. Direction of information flow normally runs from a
# lower layer to a higher one: a receptor signals to an adaptor, an adaptor to a
# kinase, and so on. Real networks violate this often enough that the ordering is
# a useful prior rather than a rule.
LAYERS = ("receptor", "adaptor", "kinase", "transcription_factor", "effector")
COMPARTMENTS = ("membrane", "cytosol", "nucleus")


@dataclass(frozen=True)
class Protein:
    """One protein, with the properties a target-discovery model can observe."""

    uid: str
    layer: str
    compartment: str
    is_kinase: bool
    is_phosphatase: bool
    is_receptor: bool
    is_transcription_factor: bool
    is_secreted: bool
    abundance: float  # log10 copies per cell
    domain_count: int
    pocket_score: float  # 0-1, structural druggability of the best pocket
    directional_bias: float  # latent; never exposed as a feature
    study_bias: float  # latent; how heavily this protein is studied overall

    @property
    def layer_index(self) -> int:
        return LAYERS.index(self.layer)

    @property
    def compartment_index(self) -> int:
        return COMPARTMENTS.index(self.compartment)


@dataclass(frozen=True)
class Interaction:
    """An interacting pair. `forward` is True when the flow runs source -> target."""

    source: str
    target: str
    forward: bool
    confidence: float

    def unordered(self) -> tuple[str, str]:
        if self.source <= self.target:
            return (self.source, self.target)
        return (self.target, self.source)


@dataclass(frozen=True)
class Indication:
    """A disease, defined by the protein module it dysregulates."""

    uid: str
    name: str
    seed_proteins: tuple[str, ...]


@dataclass(frozen=True)
class Candidate:
    """A protein considered as a therapeutic target for one indication.

    `relevance` is the graded label used for ranking: 2 for a clinically
    validated target, 1 for one with supporting evidence, 0 otherwise.
    """

    indication: str
    protein: str
    relevance: int
    literature_count: int  # papers linking this protein to this indication
    patent_count: int
    years_since_first_report: float


@dataclass
class Dataset:
    proteins: dict[str, Protein] = field(default_factory=dict)
    interactions: list[Interaction] = field(default_factory=list)
    indications: dict[str, Indication] = field(default_factory=dict)
    candidates: list[Candidate] = field(default_factory=list)

    def neighbours(self) -> dict[str, set[str]]:
        adj: dict[str, set[str]] = {uid: set() for uid in self.proteins}
        for edge in self.interactions:
            adj[edge.source].add(edge.target)
            adj[edge.target].add(edge.source)
        return adj

    def directed_out(self) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {uid: set() for uid in self.proteins}
        for edge in self.interactions:
            a, b = (edge.source, edge.target) if edge.forward else (edge.target, edge.source)
            out[a].add(b)
        return out
