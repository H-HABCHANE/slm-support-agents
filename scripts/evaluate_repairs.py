"""Une IA retrouve-t-elle d'anciens cas de réparation comparables ? Mesure sur de vrais rapports de la FAA.

Requête : le constat seul, sans la réparation. Candidats : rapports plus anciens, même famille, AUTRE avion.
Cas comparable : même chapitre, pièce, dommage et zone, lus dans des champs que la recherche ne voit pas.
    python scripts/evaluate_repairs.py --dev   # 2023-2024 : réglages
    python scripts/evaluate_repairs.py         # 2025-2026 : mesure finale, écrit reports/repairs.json
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from support_agent.config import load_config, resolve
from support_agent.repairs import METHODS, VECTOR_WEIGHT, RepairIndex, Report, finding, load, relevant, same_zone
from support_agent.stats import cluster_bootstrap, holm, sign_flip_test

LABELS = {
    "recent": "sans IA : même chapitre ATA, plus récents d'abord",
    "keywords": "mots-clés (BM25)",
    "vectors": "sens (embeddings)",
    "fusion": "fusion des deux",
    "domain_keywords": "mots-clés + vocabulaire et position",
    "domain": "la même + un peu de sens",
}
REFERENCE, DEPTH, PER_FAMILY = "keywords", 50, 400
DEV, TEST = ("2023", "2024"), ("2025", "2026")
MAIN = ("CRJ", "E-Jet", "ERJ-145")
THRESHOLD = 0.80  # confiance minimale, choisie sur 2023-2024


def typos(text: str, rng: random.Random, rate: float = 0.15) -> str:
    """Inverse deux lettres voisines dans une partie des mots : saisie rapide en atelier."""
    out = []
    for w in text.split():
        if len(w) > 3 and w.isalpha() and rng.random() < rate:
            i = rng.randrange(len(w) - 1)
            w = w[:i] + w[i + 1] + w[i] + w[i + 2 :]
        out.append(w)
    return " ".join(out)


def pick(pool: list[int], reports: list[Report], n: int, rng: random.Random) -> list[int]:
    """Au plus 5 rapports par avion, pour qu'une seule grande visite ne pèse pas trop."""
    rng.shuffle(pool)
    seen, out = defaultdict(int), []
    for i in pool:
        if seen[reports[i].aircraft] < 5:
            seen[reports[i].aircraft] += 1
            out.append(i)
    return out[:n]


def first(ranked: list[int], good) -> int:
    return next((r for r, i in enumerate(ranked, 1) if good(i)), 0)


def evaluate(index: RepairIndex, queries: list[int], vectors, zone: bool, noisy=None) -> list[dict]:
    out, reports = [], index.reports
    ata = np.array([r.ata for r in reports])
    same = defaultdict(list)
    for i, r in enumerate(reports):
        same[r.ata, r.part, r.condition].append(i)
    for q in queries:
        r, text = reports[q], finding(reports[q].text)
        ok = index.allowed(r.submitted, r.aircraft)
        broad = {i for i in same[r.ata, r.part, r.condition] if ok[i] and relevant(r, reports[i], zone=False)}
        good = {i for i in broad if relevant(r, reports[i])} if zone else broad
        other = {i for i in good if reports[i].operator != r.operator}
        row = {"family": r.family, "aircraft": r.aircraft, "candidates": int(ok.sum()), "relevant": len(good)}
        recent = np.flatnonzero(ok & (ata == r.ata))[::-1]
        ranks = {"recent": list(recent[:DEPTH])}
        for m in METHODS:
            ranks[m] = index.rank(text, r.submitted, m, DEPTH, r.aircraft, vectors[q])
        if noisy:
            t, v = noisy[q]
            for m in METHODS:
                ranks[m + "_typos"] = index.rank(t, r.submitted, m, 10, r.aircraft, v)
        for m, ranked in ranks.items():
            row[m] = first(ranked, good.__contains__)
            row[m + "_p5"] = sum(i in broad for i in ranked[:5]) / 5
            row[m + "_other"] = first(ranked, other.__contains__)
        row["other_exists"] = bool(other)
        row["confidence"] = index.confidence(text, ranks["domain"], vectors[q])
        row["zone_right"] = float(np.mean([same_zone(r.station, reports[i].station) for i in ranks["domain"][:5]]))
        out.append(row)
    return out


def summary(rows: list[dict]) -> dict:
    groups = [r["aircraft"] for r in rows]
    out = {
        "n": len(rows),
        "aircraft": len(set(groups)),
        "candidates_median": float(np.median([r["candidates"] for r in rows])),
        "relevant_median": float(np.median([r["relevant"] for r in rows])),
    }
    ref = np.array([0 < r[REFERENCE] <= 5 for r in rows], dtype=float)
    for m in LABELS:
        hit = np.array([0 < r[m] <= 5 for r in rows], dtype=float)
        out[m] = {f"hit@{k}": float(np.mean([0 < r[m] <= k for r in rows])) for k in (1, 5, 10)}
        out[m] |= {
            "precision@5": float(np.mean([r[m + "_p5"] for r in rows])),
            "hit@5_ci95": cluster_bootstrap(hit, groups),
            "read_median": float(np.median([r[m] or DEPTH + 1 for r in rows])),
        }
        if m != REFERENCE:
            d = hit - ref
            by = defaultdict(float)
            for g, x in zip(groups, d, strict=True):
                by[g] += x
            out[m] |= {
                "gain": float(d.mean()),
                "gain_ci95": cluster_bootstrap(d, groups),
                "p": sign_flip_test(list(by.values())),
            }
        if m + "_typos" in rows[0]:
            out[m]["hit@5_typos"] = float(np.mean([0 < r[m + "_typos"] <= 5 for r in rows]))
    for m, p in holm({m: out[m]["p"] for m in LABELS if m != REFERENCE}).items():
        out[m]["p_holm"] = p
    other = [r for r in rows if r["other_exists"]]
    out["other_operator"] = (
        {"n": len(other)} | {m: float(np.mean([0 < r[m + "_other"] <= 5 for r in other])) for m in LABELS}
        if other
        else {"n": 0}
    )
    return out


def abstention(rows: list[dict], threshold: float) -> dict:
    """`rows` : toutes les requêtes, y compris celles sans aucun cas comparable dans la base."""
    ok = np.array([0 < r["domain"] <= 5 for r in rows])
    c = np.array([r["confidence"] for r in rows])
    pos, neg = c[ok], c[~ok]
    auc = float(np.mean([(p > neg).mean() + 0.5 * (p == neg).mean() for p in pos])) if len(pos) and len(neg) else None
    keep = c >= threshold
    return {
        "n": len(rows),
        "without_case": int(sum(r["relevant"] == 0 for r in rows)),
        "auc": auc,
        "all": float(ok.mean()),
        "threshold": threshold,
        "answered": float(keep.mean()),
        "right_when_answered": float(ok[keep].mean()) if keep.any() else None,
        "right_when_silent": float(ok[~keep].mean()) if (~keep).any() else None,
        "no_case_but_answered": float(np.mean([k for k, r in zip(keep, rows, strict=True) if r["relevant"] == 0])),
    }


def usable(r: Report) -> bool:
    return bool(r.part and r.part not in ("NONE", "UNKNOWN") and r.condition not in ("", "NONE", "UNKNOWN"))


def one_family(task: tuple) -> tuple[list[dict], float]:
    """Une famille d'avions : tirage des requêtes, vecteurs, classements. Unité de travail parallèle."""
    fam, years, zone_weight, vector_weight, with_typos, n = task
    from sentence_transformers import SentenceTransformer

    reports = load(resolve("data/sdr/regional.jsonl.gz"))
    ids = [i for i, r in enumerate(reports) if r.family == fam]
    sub = [reports[i] for i in ids]
    docs = np.load(resolve("data/sdr/documents.npy"), mmap_mode="r")[ids].astype(np.float32)
    index = RepairIndex(sub, docs, zone_weight=zone_weight, vector_weight=vector_weight)
    model = SentenceTransformer(load_config()["kb"]["embedding_model"], device="cpu")
    model.max_seq_length = 128
    rng = random.Random(0)
    # ATR : trop peu de positions saisies, donc critère large (sans la zone) et toutes les années depuis 2020
    pool = [
        i
        for i, r in enumerate(sub)
        if usable(r) and (r.submitted >= "2020" if fam == "ATR" else r.submitted[:4] in years and r.station)
    ]
    chosen = pick(pool, sub, n, rng)

    def encode(texts):
        return model.encode(texts, batch_size=64, normalize_embeddings=True)

    clean = [finding(sub[i].text) for i in chosen]
    vectors = dict(zip(chosen, encode(clean), strict=True))
    noisy = None
    if with_typos:
        texts = [typos(t, rng) for t in clean]
        noisy = {i: (t, v) for i, t, v in zip(chosen, texts, encode(texts), strict=True)}
    t0 = time.perf_counter()
    for i in chosen[:20]:
        index.rank(finding(sub[i].text), sub[i].submitted, "domain", 5, vector=vectors[i])
    seconds = (time.perf_counter() - t0) / 20
    return evaluate(index, chosen, vectors, fam != "ATR", noisy), seconds


def run(years: tuple[str, ...], zone_weight: float, vector_weight: float, with_typos: bool, atr: bool, n: int) -> dict:
    names = (*MAIN, "ATR") if atr else MAIN
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(one_family, [(f, years, zone_weight, vector_weight, with_typos, n) for f in names]))
    zone_rows = [r for rows, _ in results[:3] for r in rows]
    atr_rows = [r for rows, _ in results[3:] for r in rows]
    out = {
        "years": years,
        "seconds_per_search_max": max(t for _, t in results),
        "abstention": abstention(zone_rows, THRESHOLD),
    }
    known = [r for r in zone_rows if r["relevant"]]
    out["all"] = summary(known)
    out["by_family"] = {
        f: {m: float(np.mean([0 < r[m] <= 5 for r in known if r["family"] == f])) for m in LABELS}
        | {"n": sum(r["family"] == f for r in known)}
        for f in MAIN
    }
    if atr_rows:
        out["atr"] = summary([r for r in atr_rows if r["relevant"]]) | {"asked": len(atr_rows)}
    out["rows"] = zone_rows + atr_rows
    return out


def pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.0f} %"


def table(s: dict) -> list[str]:
    lines = [
        "| Recherche | 1er résultat | 5 premiers | 10 premiers | Écart sur les 5 premiers | p (Holm) "
        "| avec fautes de frappe |",
        "|---|---|---|---|---|---|---|",
    ]
    for m, label in LABELS.items():
        v, gap, p = s[m], "référence", ""
        if m != REFERENCE:
            lo, hi = v["gain_ci95"]
            gap, p = f"{100 * v['gain']:+.0f} pts [{100 * lo:+.0f} ; {100 * hi:+.0f}]", f"{v['p_holm']:.4f}"
        lo, hi = v["hit@5_ci95"]
        lines.append(
            f"| {label} | {pct(v['hit@1'])} | {pct(v['hit@5'])} [{100 * lo:.0f} ; {100 * hi:.0f}] "
            f"| {pct(v['hit@10'])} "
            f"| {gap} | {p} | {pct(v.get('hit@5_typos'))} |"
        )
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--zone-weight", type=float, default=1.0)
    ap.add_argument("--vector-weight", type=float, default=VECTOR_WEIGHT)
    a = ap.parse_args()
    if a.dev:
        r = run(DEV, a.zone_weight, a.vector_weight, False, False, 150)
        c = np.array([x["confidence"] for x in r["rows"]])
        print("poids", a.zone_weight, r["all"]["n"], {m: pct(r["all"][m]["hit@5"]) for m in LABELS}, r["by_family"])
        for q in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            print(q, abstention(r["rows"], q))
        print("confiance", np.quantile(c, [0.1, 0.5, 0.9]))
        return
    r = run(TEST, a.zone_weight, a.vector_weight, True, True, PER_FAMILY)
    ids: dict[str, int] = {}
    for x in r["rows"]:  # numéro anonyme : le rapport publié ne contient aucun numéro d'avion
        x["aircraft"] = ids.setdefault(x["aircraft"], len(ids))
    resolve("reports/repairs.json").write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(table(r["all"])), "\n\nATR", r["atr"]["n"], "/", r["atr"]["asked"])
    print("\n".join(table(r["atr"])))
    print(json.dumps({k: r[k] for k in ("abstention", "by_family", "seconds_per_search_max")}, indent=1))
    s = r["all"]
    print(*(s[k] for k in ("n", "aircraft", "candidates_median", "relevant_median", "other_operator")))
    print({m: (s[m]["read_median"], round(s[m]["precision@5"], 2), r["atr"][m]["read_median"]) for m in LABELS})


if __name__ == "__main__":
    main()
