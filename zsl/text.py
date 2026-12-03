"""Text preprocessing. Owner: A.

Spec (Sec. 4.3): lowercase word tokens; vocabulary from training-class descriptions only
(words appearing at least twice, others -> UNK); at most 30 tokens per description.
"""
from __future__ import annotations

from dataclasses import dataclass, field

PAD, UNK = "<pad>", "<unk>"
MAX_TOKENS = 30
MIN_COUNT = 2


def tokenize(sentence: str) -> list[str]:
    """Lowercase word tokens."""
    raise NotImplementedError("A")


@dataclass
class Vocab:
    itos: list[str] = field(default_factory=lambda: [PAD, UNK])   # id 0 = PAD, id 1 = UNK

    @classmethod
    def build(cls, sentences: list[str], min_count: int = MIN_COUNT) -> "Vocab":
        """Fit on fit-class sentences ONLY."""
        raise NotImplementedError("A")

    def encode(self, sentence: str, max_tokens: int = MAX_TOKENS) -> list[int]:
        raise NotImplementedError("A")

    def __len__(self) -> int:
        return len(self.itos)


def fit_tfidf(sentences: list[str]):
    """TF-IDF vectorizer for PCA + CCA, fitted on fit-class sentences only (sklearn)."""
    raise NotImplementedError("A")
