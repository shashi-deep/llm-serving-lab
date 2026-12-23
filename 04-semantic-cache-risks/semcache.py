"""A small semantic cache, and a count of how often it returns the wrong answer."""

from __future__ import annotations

import hashlib
import re
import struct
from collections.abc import Callable
from dataclasses import dataclass
from operator import mul
from pathlib import Path

HERE = Path(__file__).parent
SIZE = 768


@dataclass(frozen=True)
class Question:
    text: str
    group: int  # the cached question it was written for
    kind: str  # "cached", "same", "unrelated", or how a look-alike differs


@dataclass(frozen=True)
class Lookup:
    question: Question
    match: Question  # the most similar cached question
    similarity: float

    @property
    def right(self) -> bool:
        return self.question.kind == "same" and self.question.group == self.match.group


def load_questions(path: Path = HERE / "questions.txt") -> list[Question]:
    out, group = [], 0
    for line in path.read_text("utf-8").splitlines():
        mark, _, text = line.partition(" ")
        if mark == "Q":
            group += 1
            out.append(Question(text, group, "cached"))
        elif mark == "=":
            out.append(Question(text, group, "same"))
        elif mark == "!":
            kind, _, text = text.partition(" | ")
            out.append(Question(text, group, kind))
        elif mark == "?":
            out.append(Question(text, 0, "unrelated"))
    return out


def fingerprint(texts: list[str]) -> bytes:
    """32 bytes at the start of embeddings.bin that tie it to the questions it was made from."""
    return hashlib.sha256("\n".join(texts).encode()).digest()


def load_vectors(path: Path = HERE / "embeddings.bin") -> list[tuple[float, ...]]:
    data = path.read_bytes()
    if data[:32] != fingerprint([q.text for q in load_questions()]):
        raise ValueError("questions.txt changed since the embeddings were made; run embed.py")
    return list(struct.iter_unpack(f"<{SIZE}e", data[32:]))


def look_up_all() -> list[Lookup]:
    """Send every question that is not in the cache to the cache, with no threshold yet."""
    pairs = list(zip(load_questions(), load_vectors(), strict=True))
    cache = [(q, v) for q, v in pairs if q.kind == "cached"]
    out = []
    for question, vector in pairs:
        if question.kind == "cached":
            continue
        similarity, match = max(
            ((sum(map(mul, vector, v)), q) for q, v in cache), key=lambda pair: pair[0]
        )
        out.append(Lookup(question, match, similarity))
    return out


Guard = Callable[[str, str], bool]


@dataclass(frozen=True)
class Score:
    right: int  # hits that returned the right answer
    wrong: int  # hits that returned an answer to another question
    missed: int  # paraphrases that could have been answered but were not

    @property
    def hit_rate(self) -> float:
        return self.right / (self.right + self.missed)

    @property
    def wrong_share(self) -> float:
        hits = self.right + self.wrong
        return self.wrong / hits if hits else 0.0


def score(lookups: list[Lookup], threshold: float, guard: Guard | None = None) -> Score:
    hits = [
        x
        for x in lookups
        if x.similarity >= threshold and (guard is None or guard(x.match.text, x.question.text))
    ]
    right = sum(x.right for x in hits)
    possible = sum(x.question.kind == "same" for x in lookups)
    return Score(right, len(hits) - right, possible - right)


# --- a cheap second check ---------------------------------------------------------------

NEGATIONS = {"not", "no", "never", "without", "cannot", "avoid", "longer"}
OPPOSITES = [
    ("enable", "disable"), ("add", "remove"), ("open", "close"), ("start", "stop"),
    ("grant", "revoke"), ("increase", "decrease"), ("upgrade", "downgrade"), ("on", "off"),
    ("before", "after"), ("pause", "resume"), ("backup", "restore"), ("running", "stopped"),
    ("minimum", "maximum"), ("default", "maximum"), ("read", "write"), ("free", "paid"),
]  # fmt: skip


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9.]*[a-z0-9]", text.lower().replace("n't", " not"))


def names(text: str) -> set[str]:
    """Capitalised words, leaving out the first word of the sentence."""
    return {w.lower() for w in re.findall(r"(?<=\s)[A-Z][A-Za-z0-9-]+", text)}


def direction(text: list[str]) -> tuple[set[str], set[str]]:
    """The words right after 'from', and the words right after 'to' or 'into'."""
    pairs = list(zip(text, text[1:], strict=False))
    return {b for a, b in pairs if a == "from"}, {b for a, b in pairs if a in ("to", "into")}


def details_agree(cached: str, asked: str) -> bool:
    """False if the two questions differ in a detail that usually changes the answer."""
    a, b = words(cached), words(asked)
    if {w for w in a if w[0].isdigit()} != {w for w in b if w[0].isdigit()}:
        return False
    if bool(NEGATIONS & set(a)) != bool(NEGATIONS & set(b)):
        return False
    for x, y in OPPOSITES:
        if (x in a and y in b and x not in b) or (y in a and x in b and y not in b):
            return False
    if names(cached) - names(asked) and names(asked) - names(cached):
        return False  # one name was replaced by another
    (from_a, to_a), (from_b, to_b) = direction(a), direction(b)
    return not (from_a & to_b or from_b & to_a)
