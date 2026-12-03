"""Text preprocessing. Owner: A.

Spec (Sec. 4.3): lowercase word tokens; vocabulary from training-class descriptions only
(words appearing at least twice, others -> UNK); at most 30 tokens per description.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import re

PAD, UNK = "<pad>", "<unk>"
MAX_TOKENS = 30
MIN_COUNT = 2


def tokenize(sentence: str) -> list[str]:
    """Return lowercase ASCII words matched by [a-z]+; ignore digits and punctuation."""
    return re.findall(r"[a-z]+", sentence.lower())


@dataclass
class Vocab:
    itos: list[str] = field(default_factory=lambda: [PAD, UNK])   # id 0 = PAD, id 1 = UNK
    stoi: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.itos[:2] != [PAD, UNK] or len(set(self.itos)) != len(self.itos):
            raise ValueError("Vocabulary must start with PAD and UNK and contain unique words")
        self.stoi = {word: i for i, word in enumerate(self.itos)}

    @classmethod
    def build(cls, sentences: list[str], min_count: int = MIN_COUNT) -> "Vocab":
        """Fit on fit-class sentences only, sorting by decreasing count then alphabetically."""
        if min_count < 1:
            raise ValueError("min_count must be positive")
        counts = Counter(word for sentence in sentences for word in tokenize(sentence))
        kept = sorted((word for word, count in counts.items() if count >= min_count),
                      key=lambda word: (-counts[word], word))
        return cls(itos=[PAD, UNK] + kept)

    def encode(self, sentence: str, max_tokens: int = MAX_TOKENS) -> list[int]:
        """Encode and truncate without padding; unseen words map to UNK (id 1)."""
        if max_tokens < 0:
            raise ValueError("max_tokens must be nonnegative")
        return [self.stoi.get(word, 1) for word in tokenize(sentence)[:max_tokens]]

    def __len__(self) -> int:
        return len(self.itos)


def _token_ids(ids: list[int]) -> list[str]:
    """Use the already encoded sequence verbatim; a named analyzer is pickleable."""
    return [str(i) for i in ids]


def fit_tfidf(token_lists: list[list[int]]):
    """Fit TF-IDF on fit-class token-id sequences only.

    These are the same truncated, UNK-mapped sequences used by the neural encoders.
    Vocabulary and IDF statistics are learned only here; inference calls transform.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(analyzer=_token_ids, min_df=MIN_COUNT)
    return vec.fit(token_lists)
