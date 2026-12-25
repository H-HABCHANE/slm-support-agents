"""Recherche d'anomalies déjà résolues, à partir de tickets Jira et des logs qu'ils contiennent.

Trois classements : mots-clés (BM25), sens (embeddings), et leur fusion. Un ticket n'est comparé qu'aux tickets
déjà résolus au moment où il a été créé : l'outil n'a jamais accès à l'avenir.
"""

from __future__ import annotations

import gzip
import json
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import sparse

KEY_RE = re.compile(r"\b[A-Z][A-Z0-9]+-\d+\b")
URL_RE = re.compile(r"https?://\S+")
MARKUP_RE = re.compile(r"\{(?:code|noformat|quote|color|panel)[^}]*\}|h[1-6]\.\s|\{\{|\}\}")
FRAME_RE = re.compile(r"\bat\s+((?:[\w$]+\.)+[\w$<>]+)\(([^)\n]*)\)")
ERROR_RE = re.compile(r"\b(?:[a-z_]\w*\.)*([A-Z]\w*(?:Exception|Error|Throwable))\b")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9]+|\d{3,}")
CAMEL_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
RRF = 10  # choisi sur YARN : plus petit, il favorise les tout premiers rangs (60 est la valeur habituelle)
LIBRARIES = ("java.", "javax.", "sun.", "jdk.", "junit.", "org.junit.", "scala.", "org.mockito.")


@dataclass
class Ticket:
    key: str
    summary: str
    description: str = ""
    components: list[str] = field(default_factory=list)
    created: float = 0.0
    resolved: float | None = None
    resolution: str | None = None
    duplicates: list[str] = field(default_factory=list)


def _time(value: str | None) -> float | None:
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%f%z").timestamp() if value else None


def load_tickets(path: str | Path) -> list[Ticket]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    return [Ticket(**{**r, "created": _time(r["created"]), "resolved": _time(r["resolved"])}) for r in rows]


def clean(text: str) -> str:
    """Retire le balisage Jira, les liens et les numéros de tickets (« doublon de HDFS-123 » donnerait la réponse)."""
    return MARKUP_RE.sub(" ", KEY_RE.sub(" ", URL_RE.sub(" ", text)))


def signature(text: str, frames: int = 5) -> list[str]:
    """Empreinte d'un log : types d'erreur et premières méthodes du code applicatif, sans numéro de ligne."""
    errors = list(dict.fromkeys(ERROR_RE.findall(text)))
    methods = [m for m, _ in FRAME_RE.findall(text) if not m.startswith(LIBRARIES)]
    methods = list(dict.fromkeys(".".join(m.split(".")[-2:]) for m in methods))
    return errors + methods[:frames]


def tokens(text: str) -> list[str]:
    """Mots, avec les identifiants entiers et découpés : NodeManager → nodemanager, node, manager."""
    out = []
    for w in WORD_RE.findall(text):
        out.append(w.lower())
        parts = CAMEL_RE.findall(w)
        if len(parts) > 1:
            out += [p.lower() for p in parts if len(p) > 1]
    return out


def bm25_matrix(bags: Sequence[Counter], k1: float = 1.5, b: float = 0.75) -> tuple[sparse.csr_matrix, dict[str, int]]:
    vocab: dict[str, int] = {}
    rows, cols, tf = [], [], []
    for i, bag in enumerate(bags):
        for w, c in bag.items():
            rows.append(i)
            cols.append(vocab.setdefault(w, len(vocab)))
            tf.append(c)
    r, c, tf = np.array(rows, dtype=int), np.array(cols, dtype=int), np.array(tf, dtype=np.float32)
    sizes = np.array([sum(bag.values()) for bag in bags], dtype=np.float32)
    df = np.bincount(c, minlength=len(vocab))
    idf = np.log(1 + (len(bags) - df + 0.5) / (df + 0.5))
    weights = idf[c] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * sizes[r] / max(sizes.mean(), 1)))
    return sparse.csr_matrix((weights.astype(np.float32), (r, c)), shape=(len(bags), len(vocab))), vocab


@dataclass
class Match:
    ticket: Ticket
    score: float
    shared: list[str]          # éléments du log communs aux deux tickets : la justification affichée


class IncidentIndex:
    """`vectors` : embeddings normalisés, un par ticket ; `embed` : texte → vecteur (pour un nouveau ticket)."""

    def __init__(self, tickets: Sequence[Ticket], vectors: np.ndarray | None = None, embed=None, max_words: int = 400):
        self.tickets, self.vectors, self.embed, self.max_words = list(tickets), vectors, embed, max_words
        self.created = np.array([t.created for t in self.tickets])
        self.resolved = np.array([np.inf if t.resolved is None else t.resolved for t in self.tickets])
        self.matrix, self.vocab = bm25_matrix([self.bag(t) for t in self.tickets])

    def bag(self, t: Ticket) -> Counter:
        """Le titre compte triple ; la description est coupée pour qu'un log de 5 000 lignes ne noie pas le reste."""
        bag = Counter(tokens(clean(t.description))[: self.max_words])
        for w in tokens(clean(t.summary)):
            bag[w] += 3
        for s in signature(t.description):
            bag["sig:" + s] += 1
        return bag

    def scores(self, query: Ticket, method: str, vector: np.ndarray | None = None,
               allowed: np.ndarray | None = None) -> np.ndarray:
        if method == "keywords":
            ids = [self.vocab[w] for w in self.bag(query) if w in self.vocab]
            q = np.zeros(len(self.vocab), dtype=np.float32)
            q[ids] = 1
            return self.matrix @ q
        if method == "vectors":
            if self.vectors is None:
                raise ValueError("index construit sans embeddings")
            return self.vectors @ (vector if vector is not None else self.embed(embedding_text(query)))
        if method == "fusion":  # rangs réciproques : pas de réglage d'échelle entre les deux scores
            total = np.zeros(len(self.tickets))
            for m in ("keywords", "vectors"):
                s = self.scores(query, m, vector)
                if allowed is not None:
                    s = np.where(allowed, s, -np.inf)
                rank = np.empty(len(s))
                rank[np.argsort(-s, kind="stable")] = np.arange(len(s))
                total += 1 / (RRF + rank)
            return total
        raise ValueError(f"méthode inconnue : {method}")

    def allowed(self, query: Ticket, resolved_only: bool = True) -> np.ndarray:
        """Ce que l'on savait à la création du ticket : les tickets déjà résolus (ou, au choix, déjà ouverts)."""
        when = self.resolved if resolved_only else self.created
        return (when < query.created) & (self.created < query.created)

    def rank(self, query: Ticket, method: str = "fusion", k: int = 10, vector: np.ndarray | None = None,
             resolved_only: bool = True) -> list[tuple[int, float]]:
        ok = self.allowed(query, resolved_only)
        s = np.where(ok, self.scores(query, method, vector, ok), -np.inf)
        order = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in order if np.isfinite(s[i])]

    def search(self, query: Ticket, method: str = "fusion", k: int = 5) -> list[Match]:
        mine = signature(query.description)
        out = []
        for i, score in self.rank(query, method, k):
            theirs = set(signature(self.tickets[i].description))
            out.append(Match(self.tickets[i], score, [s for s in mine if s in theirs]))
        return out

    def suggest_components(self, query: Ticket, method: str = "fusion", k: int = 10,
                           vector: np.ndarray | None = None) -> list[str]:
        """Composants probables : vote des tickets les plus proches, les premiers pesant davantage."""
        votes: dict[str, float] = defaultdict(float)
        for rank, (i, _) in enumerate(self.rank(query, method, k, vector)):
            for c in self.tickets[i].components:
                votes[c] += 1 / (rank + 1)
        return sorted(votes, key=lambda c: (-votes[c], c))


def embedding_text(t: Ticket) -> str:
    return f"{clean(t.summary)}\n{' '.join(signature(t.description))}\n{clean(t.description)[:1500]}"


def duplicate_groups(tickets: Sequence[Ticket]) -> dict[str, set[str]]:
    """Tickets reliés par « Duplicate », de proche en proche : si B et C sont des doublons de A, C aide aussi pour B."""
    parent = {t.key: t.key for t in tickets}

    def root(k: str) -> str:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for t in tickets:
        for d in t.duplicates:
            if d in parent:
                parent[root(d)] = root(t.key)
    groups: dict[str, set[str]] = defaultdict(set)
    for k in parent:
        groups[root(k)].add(k)
    return {k: groups[root(k)] - {k} for k in parent}
