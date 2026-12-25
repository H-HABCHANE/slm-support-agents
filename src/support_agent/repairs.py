"""Recherche d'anciens cas de réparation de structure, sur les rapports publics de la FAA (Service Difficulty Reports).

Même principe que `incidents` (mots-clés, sens, fusion), avec ce que le métier ajoute : abréviations d'atelier, position
sur l'avion (cadre, station, lisse), et un score de confiance pour dire « je n'ai pas de cas comparable ».
"""

from __future__ import annotations

import csv
import gzip
import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from support_agent.incidents import RRF, bm25_matrix

STRUCTURE = tuple(str(c) for c in range(51, 58))  # chapitres ATA 51 à 57
FAMILIES = (("ATR", "ATR"), ("CL600", "CRJ"), ("ERJ", "E-Jet"), ("EMB1", "ERJ-145"), ("DHC8", "Dash 8"))
UNKNOWN = {"", "NONE", "UNKNOWN"}
ZONE_INCHES = 20.0

# le constat s'arrête là où commence la réparation
ACTION_RE = re.compile(
    r"\b(?:CORRECTIVE ACTION|REMOVED|REMOVE|REPLACED|REPLACE|REPAIRED|"
    r"(?<!MAJOR )(?<!MINOR )REPAIR(?!S? DRAWING)|REWORKED|"
    r"FABRICATED|INSTALLED|BLENDED|TREATED|CLEANED|COMPLIED|ACCOMPLISHED|PERFORMED|C/W|R&R|R/R|RO \d|"
    r"IAW|I\.A\.W|IN ACCORDANCE|PER (?:SRM|AMM|EO|ERJ|CRJ|ATR))\b"
)
WORD_RE = re.compile(r"[A-Z][A-Z]+|\d+(?:\.\d+)?")
SYNONYMS = {
    "LH": "LEFT",
    "LT": "LEFT",
    "LHS": "LEFT",
    "RH": "RIGHT",
    "RT": "RIGHT",
    "RHS": "RIGHT",
    "FWD": "FORWARD",
    "UPR": "UPPER",
    "LWR": "LOWER",
    "OTBD": "OUTBOARD",
    "INBD": "INBOARD",
    "OB": "OUTBOARD",
    "IB": "INBOARD",
    "FUSE": "FUSELAGE",
    "FUS": "FUSELAGE",
    "STAB": "STABILIZER",
    "HORIZ": "HORIZONTAL",
    "VERT": "VERTICAL",
    "CORROSION": "CORRODED",
    "CORR": "CORRODED",
    "CRACK": "CRACKED",
    "CRACKS": "CRACKED",
    "CRACKING": "CRACKED",
    "DENT": "DENTED",
    "DENTS": "DENTED",
    "DELAM": "DELAMINATED",
    "DELAMINATION": "DELAMINATED",
    "GOUGE": "GOUGED",
    "FLOORBEAM": "FLOOR BEAM",
    "BRKT": "BRACKET",
    "PNL": "PANEL",
    "FTG": "FITTING",
    "ASSY": "ASSEMBLY",
    "STR": "STRINGER",
    "STGR": "STRINGER",
    "STRGR": "STRINGER",
    "FR": "FRAME",
    "FRS": "FRAME",
    "FRAMES": "FRAME",
    "STRINGERS": "STRINGER",
    "BLKHD": "BULKHEAD",
    "BHD": "BULKHEAD",
    "COMPT": "COMPARTMENT",
    "LAV": "LAVATORY",
    "ENG": "ENGINE",
}
STATION_RE = re.compile(r"\b(?:F\.?\s?S\.?|B\.?S\.?|STATION|STA\.?|X)\s*[-:#=]?\s*(\d{2,4}(?:\.\d+)?)")
FRAME_RE = re.compile(r"\b(?:FRAMES?|FRM|FR)\.?\s*[-:#]?\s*(\d{1,3})\b")
STRINGER_RE = re.compile(r"\b(?:STRINGERS?|STRGR|STGR|STR|S)\s*[-.:#]?\s*(\d{1,2})\s*([LR])?\b")
METHODS = ("keywords", "vectors", "fusion", "domain_keywords", "domain")
VECTOR_WEIGHT = 0.5  # poids du sens dans la méthode « domain », choisi sur 2023-2024


@dataclass
class Report:
    key: str
    submitted: str  # date ISO : seuls les rapports antérieurs sont consultables
    family: str
    model: str
    aircraft: str
    operator: str
    text: str
    ata: str  # ces quatre champs servent à juger le résultat, jamais à chercher
    part: str
    condition: str
    station: float | None = None


def family(model: str) -> str | None:
    return next((name for prefix, name in FAMILIES if model.startswith(prefix)), None)


def number(s: str) -> float | None:
    return float(s) if re.fullmatch(r"\d+(\.\d+)?", s or "") and float(s) > 0 else None


def read_csv(path: str | Path) -> Iterable[Report]:
    csv.field_size_limit(10**8)
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        for r in csv.DictReader(fh):
            fam = family(r["AircraftModel"])
            text = " ".join(r["Discrepancy"].split())
            if fam and r["JASCCode"][:2] in STRUCTURE and text:
                yield Report(
                    r["OperatorControlNumber"],
                    r["SubmissionDate"][:10],
                    fam,
                    r["AircraftModel"],
                    r["AircraftSerialNumber"] or r["RegistryNNumber"],
                    r["OperatorDesignator"],
                    text,
                    r["JASCCode"],
                    re.sub(r"[^A-Z0-9]", "", r["PartName"].upper()),
                    r["PartCondition"],
                    number(r["FuselageStationFrom"]),
                )


def save(reports: Iterable[Report], path: str | Path) -> int:
    n = 0
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for r in reports:
            fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
            n += 1
    return n


def load(path: str | Path) -> list[Report]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [Report(**json.loads(line)) for line in fh]


def finding(text: str) -> str:
    """Le constat seul. Chercher avec la réparation déjà écrite serait tricher : on ne la connaît pas encore."""
    m = next((m for m in ACTION_RE.finditer(text.upper()) if m.start() >= 25), None)
    return text[: m.start()].strip(" .,;:-(") if m else text


def words(text: str) -> list[str]:
    return [w for w in WORD_RE.findall(text.upper())]


def zones(text: str) -> list[str]:
    """Position citée dans le texte. Deux stations proches partagent au moins une case (cases de 20 pouces décalées)."""
    t, out = text.upper(), []
    for s in STATION_RE.findall(t):
        x = float(s)
        out += [f"sta:{int(x // ZONE_INCHES)}", f"sta+:{int((x + ZONE_INCHES / 2) // ZONE_INCHES)}"]
    out += [f"fr:{int(f)}" for f in FRAME_RE.findall(t)]
    out += [f"str:{int(n)}{side}" for n, side in STRINGER_RE.findall(t)]
    return list(dict.fromkeys(out))


def domain_words(text: str) -> list[str]:
    return [p for w in words(text) for p in SYNONYMS.get(w, w).split()]


def same_zone(a: float | None, b: float | None) -> bool:
    """Le champ « station » contient des pouces (CRJ) ou un numéro de cadre, toujours inférieur à 100 (ERJ-145)."""
    if a is None or b is None or (a < 100) != (b < 100):
        return False
    return abs(a - b) <= (1 if a < 100 else ZONE_INCHES)


def relevant(query: Report, other: Report, zone: bool = True) -> bool:
    """Cas comparable : même famille, chapitre, pièce et dommage ; et même endroit si `zone`."""
    if query.part in UNKNOWN or query.condition in UNKNOWN or query.family != other.family:
        return False
    if (query.ata, query.part, query.condition) != (other.ata, other.part, other.condition):
        return False
    return not zone or same_zone(query.station, other.station)


class RepairIndex:
    """Index d'une famille d'avions. `vectors` : embeddings normalisés, un par rapport."""

    def __init__(
        self,
        reports: Sequence[Report],
        vectors: np.ndarray | None = None,
        embed=None,
        zone_weight: float = 1.0,
        vector_weight: float = VECTOR_WEIGHT,
    ):
        self.reports, self.vectors, self.embed, self.zone_weight = list(reports), vectors, embed, zone_weight
        self.vector_weight = vector_weight
        self.submitted = np.array([r.submitted for r in self.reports])
        self.aircraft = np.array([r.aircraft for r in self.reports])
        self.plain, self.plain_vocab = bm25_matrix([Counter(words(r.text)) for r in self.reports])
        self.domain, self.domain_vocab = bm25_matrix([Counter(domain_words(r.text)) for r in self.reports])
        self.zone, self.zone_vocab = bm25_matrix([Counter(zones(r.text)) for r in self.reports], b=0.0)

    @staticmethod
    def _score(matrix, vocab, terms) -> np.ndarray:
        q = np.zeros(len(vocab), dtype=np.float32)
        q[[vocab[w] for w in set(terms) if w in vocab]] = 1
        return matrix @ q

    def allowed(self, date: str, aircraft: str | None = None) -> np.ndarray:
        ok = self.submitted < date
        return ok & (self.aircraft != aircraft) if aircraft else ok

    def scores(self, text: str, method: str, ok: np.ndarray, vector: np.ndarray | None = None) -> np.ndarray:
        if method == "keywords":
            return self._score(self.plain, self.plain_vocab, words(text))
        if method == "domain_keywords":
            return self._score(self.domain, self.domain_vocab, domain_words(text)) + self.zone_weight * self._score(
                self.zone, self.zone_vocab, zones(text)
            )
        if method == "vectors":
            if self.vectors is None:
                raise ValueError("index construit sans embeddings")
            return self.vectors @ (vector if vector is not None else self.embed(text))
        if method in ("fusion", "domain"):
            total = np.zeros(len(self.reports))
            first = "keywords" if method == "fusion" else "domain_keywords"
            for m, weight in ((first, 1 + 1e-6), ("vectors", 1.0 if method == "fusion" else self.vector_weight)):
                s = np.where(ok, self.scores(text, m, ok, vector), -np.inf)
                rank = np.empty(len(s))
                rank[np.argsort(-s, kind="stable")] = np.arange(len(s))
                total += weight / (RRF + rank)
            return total
        raise ValueError(f"méthode inconnue : {method}")

    def rank(
        self,
        text: str,
        date: str,
        method: str = "domain",
        k: int = 10,
        aircraft: str | None = None,
        vector: np.ndarray | None = None,
    ) -> list[int]:
        """`aircraft` : avion à exclure (évaluation), pour ne pas compter un autre rapport de la même visite."""
        ok = self.allowed(date, aircraft)
        s = np.where(ok, self.scores(text, method, ok, vector), -np.inf)
        return [int(i) for i in np.argsort(-s, kind="stable")[:k] if np.isfinite(s[i])]

    def confidence(self, text: str, ranked: Sequence[int], vector: np.ndarray) -> float:
        """Entre 0 et 1 environ : proximité de sens des 5 premiers, et accord sur la position citée."""
        if not ranked:
            return 0.0
        top = list(ranked[:5])
        near = float(np.mean(self.vectors[top] @ vector))
        mine = set(zones(text))
        agree = float(np.mean([bool(mine & set(zones(self.reports[i].text))) for i in top])) if mine else 0.0
        return 0.5 * near + 0.5 * agree
