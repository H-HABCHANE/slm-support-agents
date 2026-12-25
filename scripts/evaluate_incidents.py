"""Retrouve-t-on une anomalie déjà résolue ? Mesure sur de vrais tickets Jira d'Apache.

Vérité terrain : les doublons déclarés par les développeurs. Chaque ticket n'est comparé qu'aux tickets résolus avant
sa création. Les choix sont faits sur YARN ; HDFS, KAFKA, HBASE et HADOOP ne servent qu'à la mesure finale.
    python scripts/evaluate_incidents.py --dev     # YARN
    python scripts/evaluate_incidents.py           # les 4 projets de test, écrit reports/incidents.json et ANOMALIES.md
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from support_agent.config import resolve
from support_agent.incidents import IncidentIndex, duplicate_groups, load_tickets, signature
from support_agent.stats import cluster_bootstrap, holm, sign_flip_test

DEV, TEST = ["YARN"], ["HDFS", "KAFKA", "HBASE", "HADOOP"]
METHODS = {"keywords": "mots-clés (BM25)", "vectors": "sens (embeddings)", "fusion": "fusion des deux"}
REFERENCE, KS, SAMPLE = "keywords", (1, 5, 10), 400


def title(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def evaluate(project: str) -> dict:
    tickets = load_tickets(resolve(f"data/jira/{project}.jsonl.gz"))
    index = IncidentIndex(tickets, np.load(resolve(f"data/jira/{project}.npy")))
    position = {t.key: i for i, t in enumerate(tickets)}
    groups = duplicate_groups(tickets)
    out = {"project": project, "tickets": len(tickets), "resolved": [], "opened": [], "components": []}
    for i, t in enumerate(tickets):
        if t.resolution != "Duplicate" or not groups[t.key]:
            continue
        # un titre identique est un envoi en double, trop facile à retrouver
        targets = [position[k] for k in groups[t.key] if title(tickets[position[k]].summary) != title(t.summary)]
        for name, resolved_only in (("resolved", True), ("opened", False)):
            ok = index.allowed(t, resolved_only)
            good = {j for j in targets if ok[j]}
            if not good:
                continue
            row = {"key": t.key, "group": min(groups[t.key] | {t.key}), "log": bool(signature(t.description)),
                   "candidates": int(ok.sum())}
            for m in METHODS:
                found = [r for r, (j, _) in enumerate(index.rank(t, m, max(KS), index.vectors[i], resolved_only), 1)
                         if j in good]
                row[m] = found[0] if found else 0
            out[name].append(row)
    # composant touché : derniers tickets dont le composant est connu, contre le composant le plus fréquent jusque-là
    last = [i for i, t in enumerate(tickets) if t.components][-SAMPLE:]
    for i in last:
        t = tickets[i]
        past = Counter(c for u, ok in zip(tickets, index.allowed(t), strict=True) if ok for c in u.components)
        row = {"key": t.key, "frequent": [c for c, _ in past.most_common(3)]}
        for m in METHODS:
            row[m] = index.suggest_components(t, m, vector=index.vectors[i])[:3]
        out["components"].append({k: v if k == "key" else [int(bool(set(v[:n]) & set(t.components))) for n in (1, 3)]
                                  for k, v in row.items()})
    return out


def summary(rows: list[dict]) -> dict:
    groups = [r["group"] for r in rows]
    out = {"n": len(rows), "groups": len(set(groups)),
           "candidates_median": float(np.median([r["candidates"] for r in rows]))}
    hit = {m: {k: np.array([0 < r[m] <= k for r in rows], dtype=float) for k in KS} for m in METHODS}
    for m in METHODS:
        out[m] = {f"hit@{k}": float(hit[m][k].mean()) for k in KS} | {
            "mrr@10": float(np.mean([1 / r[m] if r[m] else 0 for r in rows])),
            "hit@5_ci95": cluster_bootstrap(hit[m][5], groups)}
        if m != REFERENCE:
            d = hit[m][5] - hit[REFERENCE][5]
            by = [float(d[[i for i, g in enumerate(groups) if g == name]].sum()) for name in sorted(set(groups))]
            out[m] |= {"gain": float(d.mean()), "gain_ci95": cluster_bootstrap(d, groups), "p": sign_flip_test(by)}
    for m, p in holm({m: out[m]["p"] for m in METHODS if m != REFERENCE}).items():
        out[m]["p_holm"] = p
    return out


def report(results: list[dict]) -> dict:
    out = {"projects": {r["project"]: {"tickets": r["tickets"], "resolved": len(r["resolved"]),
                                       "opened": len(r["opened"])} for r in results}}
    for name in ("resolved", "opened"):
        rows = [q for r in results for q in r[name]]
        out[name] = summary(rows)
        for label, keep in (("with_log", True), ("without_log", False)):
            out[name][label] = summary([q for q in rows if q["log"] == keep])
        out[name]["by_project"] = {r["project"]: {m: float(np.mean([0 < q[m] <= 5 for q in r[name]])) for m in METHODS}
                                   for r in results}
    comp = [q for r in results for q in r["components"]]
    out["components"] = {"n": len(comp)} | {m: {"top1": float(np.mean([q[m][0] for q in comp])),
                                              "top3": float(np.mean([q[m][1] for q in comp]))}
                                           for m in ("frequent", *METHODS)}
    return out


def pct(x: float) -> str:
    return f"{100 * x:.0f} %"


def markdown(r: dict) -> str:
    lines = ["# Retrouver une anomalie déjà résolue", "",
             "Fichier produit par `scripts/evaluate_incidents.py`. Tickets « Bug » du Jira public d'Apache : "
             + ", ".join(f"{p} ({v['tickets']})" for p, v in r["projects"].items()) + ".", ""]
    for name, text in (("resolved", "Recherche parmi les tickets déjà résolus (critère principal)"),
                       ("opened", "Recherche parmi tous les tickets déjà ouverts, résolus ou non")):
        s = r[name]
        lines += [f"## {text}", "", f"{s['n']} doublons réels, {s['groups']} groupes indépendants ; en médiane "
                  f"{s['candidates_median']:.0f} tickets candidats.", "",
                  "| Recherche | 1er résultat | 5 premiers | 10 premiers | Écart sur les 5 premiers | p (Holm) |",
                  "|---|---|---|---|---|---|"]
        for m, label in METHODS.items():
            v, gap, p = s[m], "référence", ""
            if m != REFERENCE:
                lo, hi = v["gain_ci95"]
                gap, p = f"{100 * v['gain']:+.0f} pts [{100 * lo:+.0f} ; {100 * hi:+.0f}]", f"{v['p_holm']:.3f}"
            lo, hi = v["hit@5_ci95"]
            lines.append(f"| {label} | {pct(v['hit@1'])} | {pct(v['hit@5'])} [{100 * lo:.0f} ; {100 * hi:.0f}] | "
                         f"{pct(v['hit@10'])} | {gap} | {p} |")
        lines += ["", "Dans les 5 premiers, selon le contenu et le projet :", "",
                  "| Tickets | n | " + " | ".join(METHODS.values()) + " |", "|---|---|---|---|---|"]
        for key, label in (("with_log", "avec un log d'erreur"), ("without_log", "sans log")):
            lines.append(f"| {label} | {s[key]['n']} | " + " | ".join(pct(s[key][m]["hit@5"]) for m in METHODS) + " |")
        for p, v in s["by_project"].items():
            lines.append(f"| {p} | {r['projects'][p][name]} | " + " | ".join(pct(v[m]) for m in METHODS) + " |")
        lines.append("")
    c = r["components"]
    lines += [f"## Composant touché ({c['n']} tickets récents)", "",
              "| Méthode | 1re proposition | 3 premières |", "|---|---|---|"]
    for m, label in {"frequent": "composants les plus fréquents (référence)", **METHODS}.items():
        lines.append(f"| {label} | {pct(c[m]['top1'])} | {pct(c[m]['top3'])} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true", help="projet de réglage seulement, sans écrire de rapport")
    dev = ap.parse_args().dev
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(evaluate, DEV if dev else TEST))
    r = report(results)
    text = markdown(r)
    if not dev:
        resolve("reports/ANOMALIES.md").write_text(text, encoding="utf-8")
        r["details"] = {x["project"]: {"resolved": x["resolved"], "opened": x["opened"]} for x in results}
        resolve("reports/incidents.json").write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
