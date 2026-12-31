"""Models and an honest evaluation harness for drug-target discovery."""

from .records import Candidate, Dataset, Indication, Interaction, Protein
from .synthesis import build_dataset

__all__ = ["Candidate", "Dataset", "Indication", "Interaction", "Protein", "build_dataset"]
__version__ = "0.1.0"
