"""Cherche les anomalies déjà résolues qui ressemblent à un nouveau problème.

    python scripts/search_incidents.py HDFS --title "DataNode fails to start" --log erreur.log
"""

import argparse
import time
from pathlib import Path

import numpy as np

from support_agent.config import load_config, resolve
from support_agent.incidents import IncidentIndex, Ticket, load_tickets


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("project")
    ap.add_argument("--title", required=True)
    ap.add_argument("--log", type=Path, help="fichier contenant le log ou la description")
    ap.add_argument("--method", choices=["keywords", "vectors", "fusion"], default="fusion")
    ap.add_argument("-k", type=int, default=5)
    a = ap.parse_args()
    vectors = embed = None
    if a.method != "keywords":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(load_config()["kb"]["embedding_model"], device="cpu")
        vectors = np.load(resolve(f"data/jira/{a.project}.npy"))

        def embed(text):
            return model.encode(text, normalize_embeddings=True)

    index = IncidentIndex(load_tickets(resolve(f"data/jira/{a.project}.jsonl.gz")), vectors, embed)
    text = a.log.read_text(encoding="utf-8", errors="replace") if a.log else ""
    query = Ticket("nouveau", a.title, text, created=time.time())
    print("Composants à examiner :", ", ".join(index.suggest_components(query, a.method)[:3]) or "aucun")
    for m in index.search(query, a.method, a.k):
        t = m.ticket
        print(f"\n{t.key} ({t.resolution}) {t.summary}\n  https://issues.apache.org/jira/browse/{t.key}")
        if m.shared:
            print("  En commun dans le log :", ", ".join(m.shared))


if __name__ == "__main__":
    main()
