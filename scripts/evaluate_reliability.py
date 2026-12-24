"""Que peut-on vraiment conclure de l'évaluation de la recherche ?

1. Le RAG vectoriel fait-il mieux qu'une recherche par mots-clés (BM25) ? Écarts appariés et incertitude.
2. Des questions écrites par un LLM donnent-elles la même conclusion que les tickets réalistes ?
3. Combien de questions faudrait-il pour trancher ?

Le système de référence et le critère (hit@3, ce que lit le générateur) sont fixés ici, avant la mesure.
Résultats : reports/reliability.json et reports/FIABILITE.md
"""

from __future__ import annotations

import argparse
import json
from itertools import groupby

import numpy as np

from support_agent.config import load_config, resolve
from support_agent.data import load_realistic_tickets
from support_agent.kb import WORD_RE, BM25Retriever, build_retriever, get_embeddings, load_kb_documents
from support_agent.stats import cluster_bootstrap, holm, paired_sample_size, sign_flip_test, wilson

REFERENCE = "mots-clés (BM25)"


def hits(retriever, questions: list[dict], k: int = 3) -> list[int]:
    return [int(any(d.metadata.get("intent") == q["intent"] for d in retriever.invoke(q["text"])[:k]))
            for q in questions]


def overlap(questions: list[dict], sections: dict[str, str]) -> float:
    """Part des mots (4 lettres et plus) de la question déjà présents dans la bonne section."""
    parts = []
    for q in questions:
        words = {w for w in WORD_RE.findall(q["text"].lower()) if len(w) > 3}
        if words:
            parts.append(len(words & set(WORD_RE.findall(sections[q["intent"]].lower()))) / len(words))
    return float(np.mean(parts))


def by_group(diffs: np.ndarray, groups: list[str]) -> dict[str, float]:
    order = sorted(range(len(groups)), key=lambda i: groups[i])
    return {k: float(np.mean([diffs[i] for i in g])) for k, g in groupby(order, key=lambda i: groups[i])}


def analyse(questions: list[dict], results: dict[str, list[int]]) -> dict:
    groups, n = [q["intent"] for q in questions], len(questions)
    ref = np.array(results[REFERENCE])
    out = {"n": n, "n_intents": len(set(groups)), "systems": {}, "vs_reference": {}}
    for name, h in results.items():
        out["systems"][name] = {"hits": sum(h), "hit@3": sum(h) / n, "wilson95": wilson(sum(h), n),
                                "cluster95": cluster_bootstrap(h, groups)}
        if name != REFERENCE:
            d = np.array(h) - ref
            out["vs_reference"][name] = {
                "gain": float(d.mean()), "ci95": cluster_bootstrap(d, groups),
                "only_system": int((d > 0).sum()), "only_reference": int((d < 0).sum()),
                "p": sign_flip_test(list(by_group(d, groups).values()))}
    adjusted = holm({k: v["p"] for k, v in out["vs_reference"].items()})
    for k, v in out["vs_reference"].items():
        v["p_holm"] = adjusted[k]
    return out


def bias_of_generated(questions: dict[str, list[dict]], results: dict[str, dict], system: str) -> dict:
    """Le gain mesuré sur les questions générées est-il plus petit que sur les vraies ? Apparié par intention."""
    gains = {}
    for key, qs in questions.items():
        d = np.array(results[key][system]) - np.array(results[key][REFERENCE])
        gains[key] = by_group(d, [q["intent"] for q in qs])
    diff = [gains["real"][k] - gains["synthetic"][k] for k in sorted(gains["real"].keys() & gains["synthetic"].keys())]
    return {"gain_difference": float(np.mean(diff)), "p": sign_flip_test(diff),
            "ci95": cluster_bootstrap(diff, [str(i) for i in range(len(diff))])}


def pct(x: float) -> str:
    return f"{100 * x:.0f} %"


def markdown(r: dict) -> str:
    lines = ["# Fiabilité de l'évaluation de la recherche", "",
             "Fichier produit par `scripts/evaluate_reliability.py`. Critère : la bonne section est dans les "
             "3 premiers résultats (hit@3). Requête : texte seul.", ""]
    for key, title in (("real", "Tickets réalistes"), ("synthetic", "Questions écrites par un LLM")):
        a = r[key]
        lines += [f"## {title} ({a['n']} questions, {a['n_intents']} intentions)", "",
                  "| Recherche | hit@3 | Intervalle à 95 % | Écart avec les mots-clés | p corrigée (Holm) |",
                  "|---|---|---|---|---|"]
        for name, s in a["systems"].items():
            v = a["vs_reference"].get(name)
            gap = "référence"
            if v:
                lo, hi = v["ci95"]
                gap = f"{100 * v['gain']:+.0f} pts [{100 * lo:+.0f} ; {100 * hi:+.0f}]"
            lines.append(f"| {name} | {s['hits']}/{a['n']} ({pct(s['hit@3'])}) | {pct(s['cluster95'][0])} à "
                         f"{pct(s['cluster95'][1])} | {gap} | {format(v['p_holm'], '.3f') if v else ''} |")
        lines += ["", f"Mots de la question déjà présents dans la bonne section : {pct(a['overlap'])}.", ""]
    b, c = r["bias"], r["bias_without_malformed"]
    lines += ["## Les questions générées donnent-elles la même conclusion ?", "",
              f"Le gain de la recherche vectorielle est plus grand de {100 * b['gain_difference']:.0f} points sur les "
              f"tickets réalistes (intervalle à 95 % : {100 * b['ci95'][0]:+.0f} à {100 * b['ci95'][1]:+.0f} ; "
              f"p = {b['p']:.3f}, comparaison par intention). Sans les {c['removed']} questions mal formées : "
              f"{100 * c['gain_difference']:.0f} points, p = {c['p']:.3f}.", ""]
    lines += ["## Nombre de questions nécessaires", "",
              "Pour détecter un écart entre deux systèmes testés sur les mêmes questions (80 % de puissance, "
              f"seuil 5 %), avec {pct(r['discordance'])} de questions où un seul des deux réussit "
              "(valeur observée, la plus élevée) :", "",
              "| Écart à détecter | Questions indépendantes |", "|---|---|"]
    lines += [f"| {k} points | {n} |" for k, n in r["sample_size"].items()]
    lines += ["", "Les intervalles et les tests regroupent les questions d'une même intention, qui ne sont pas "
              "indépendantes."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cached", action="store_true", help="refaire les calculs sans relancer les recherches")
    cached = ap.parse_args().cached
    docs = load_kb_documents()
    if cached:
        saved = json.loads(resolve("reports/reliability.json").read_text(encoding="utf-8"))["details"]
    else:
        emb = get_embeddings()
        systems = {REFERENCE: BM25Retriever(docs=docs, k=3),
                   "vectorielle": build_retriever(docs, emb, k=3, rerank=False),
                   "vectorielle + reranking": build_retriever(docs, emb, k=3, rerank=True)}
    path = resolve("data/eval/synthetic_questions.jsonl")
    sets = {"real": load_realistic_tickets(load_config()),
            "synthetic": [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]}
    sections = {d.metadata["intent"]: d.page_content for d in docs if d.metadata["intent"]}
    report, details, results = {}, {}, {}
    for key, qs in sets.items():
        if cached:
            res = {name: [saved[key][q["id"]][name] for q in qs] for name in next(iter(saved[key].values()))}
        else:
            res = {name: hits(s, qs) for name, s in systems.items()}
        results[key] = res
        report[key] = analyse(qs, res) | {"overlap": overlap(qs, sections)}
        details[key] = {q["id"]: {name: h[i] for name, h in res.items()} for i, q in enumerate(qs)}
    # questions mal formées (consigne recopiée par le LLM) : le constat tient-il sans elles ?
    valid = {"real": sets["real"], "synthetic": [q for q in sets["synthetic"] if q["text"][-1] in "?.!"]}
    kept = [i for i, q in enumerate(sets["synthetic"]) if q["text"][-1] in "?.!"]
    clean = {"real": results["real"], "synthetic": {k: [h[i] for i in kept] for k, h in results["synthetic"].items()}}
    report["bias"] = bias_of_generated(sets, results, "vectorielle")
    report["bias_without_malformed"] = bias_of_generated(valid, clean, "vectorielle") | {
        "removed": len(sets["synthetic"]) - len(kept)}
    v = report["real"]["vs_reference"].values()
    report["discordance"] = max((x["only_system"] + x["only_reference"]) / report["real"]["n"] for x in v)
    report["sample_size"] = {str(d): paired_sample_size(d / 100, report["discordance"]) for d in (5, 10, 20)}
    resolve("reports/FIABILITE.md").write_text(markdown(report), encoding="utf-8")
    report["details"] = details
    resolve("reports/reliability.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(markdown(report))


if __name__ == "__main__":
    main()
