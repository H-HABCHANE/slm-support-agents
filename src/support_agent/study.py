"""Analyse de l'étude utilisateur (évaluation extrinsèque) : l'assistant aide-t-il à répondre juste, et plus vite ?

Chaque participant utilise les deux outils sur des demandes différentes. L'unité d'analyse est le participant."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict

from .stats import cluster_bootstrap, sign_flip_test


def validate(rows: list[dict], tasks: dict[str, dict]) -> None:
    by_participant = defaultdict(list)
    for r in rows:
        if r["task"] not in tasks or r["tool"] not in ("rag", "search") or r["seconds"] <= 0:
            raise ValueError(f"réponse invalide : {r}")
        by_participant[r["participant"]].append(r["task"])
    for p, done in by_participant.items():
        if sorted(done) != sorted(tasks):
            raise ValueError(f"{p} : chaque demande doit apparaître une fois et une seule")


def analyse(rows: list[dict], tasks: dict[str, dict]) -> dict:
    validate(rows, tasks)
    people = sorted({r["participant"] for r in rows})
    ok = {id(r): int(r["choice"] == tasks[r["task"]]["correct"]) for r in rows}
    gain, log_time = [], []
    for p in people:
        mine = {t: [r for r in rows if r["participant"] == p and r["tool"] == t] for t in ("rag", "search")}
        acc = {t: statistics.mean(ok[id(r)] for r in v) for t, v in mine.items()}
        sec = {t: statistics.mean(math.log(r["seconds"]) for r in v) for t, v in mine.items()}
        gain.append(acc["rag"] - acc["search"])
        log_time.append(sec["rag"] - sec["search"])

    def rate(sel: list[dict], f) -> dict:
        vals = [f(r) for r in sel]
        return {"n": len(vals), "rate": statistics.mean(vals),
                "ci95": cluster_bootstrap(vals, [r["participant"] for r in sel])} if vals else {"n": 0}

    rag = [r for r in rows if r["tool"] == "rag"]
    wrong = [r for r in rag if not tasks[r["task"]]["rag_correct"]]
    lo, hi = cluster_bootstrap(log_time, people)
    return {
        "participants": len(people),
        "accuracy": {t: rate([r for r in rows if r["tool"] == t], lambda r: ok[id(r)]) for t in ("rag", "search")},
        "accuracy_gain": {"mean": statistics.mean(gain), "ci95": cluster_bootstrap(gain, people),
                          "p": sign_flip_test(gain)},
        "time_ratio": {"rag/search": math.exp(statistics.mean(log_time)), "ci95": (math.exp(lo), math.exp(hi)),
                       "p": sign_flip_test(log_time)},
        "assistant_errors_missed": rate(wrong, lambda r: 1 - ok[id(r)]),
        "sources_opened": rate(rag, lambda r: r["sources_opened"]),
    }
