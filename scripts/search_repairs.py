"""Cherche d'anciens cas de réparation comparables à un constat, dans les rapports publics de la FAA.

    python scripts/search_repairs.py ATR "CORROSION ON FLOOR BEAM AT FRAME 25, LEFT SIDE"
"""

import argparse

import numpy as np

from support_agent.config import load_config, resolve
from support_agent.repairs import FAMILIES, RepairIndex, finding, load, zones

THRESHOLD = 0.80      # même seuil que scripts/evaluate_repairs.py


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("family", choices=[name for _, name in FAMILIES])
    ap.add_argument("finding")
    ap.add_argument("-k", type=int, default=5)
    a = ap.parse_args()
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(load_config()["kb"]["embedding_model"], device="cpu")
    model.max_seq_length = 128
    reports = load(resolve("data/sdr/regional.jsonl.gz"))
    ids = [i for i, r in enumerate(reports) if r.family == a.family]
    vectors = np.load(resolve("data/sdr/documents.npy"), mmap_mode="r")[ids].astype(np.float32)
    index = RepairIndex([reports[i] for i in ids], vectors)
    v = model.encode(a.finding, normalize_embeddings=True)
    ranked = index.rank(a.finding, "9999", "domain", a.k, vector=v)
    c = index.confidence(a.finding, ranked, v)
    print(f"Confiance {c:.2f}" + ("" if c >= THRESHOLD else " : FAIBLE, peut-être aucun cas comparable"))
    if not zones(a.finding):
        print("Aucune position reconnue (cadre, station ou lisse) : la préciser améliore la recherche.")
    for i in ranked:
        r = index.reports[i]
        fact = finding(r.text)
        shared = sorted(set(zones(a.finding)) & set(zones(r.text)))
        print(f"\n{r.key} | {r.submitted} | {r.model} | ATA {r.ata}")
        if shared:
            print("  Position commune :", ", ".join(shared))
        print("  Constat    :", fact)
        print("  Réparation :", r.text[len(fact):].strip(" .,;:-)") or "non décrite")
    print("\nPiste à vérifier par un ingénieur : ces rapports ne remplacent ni le SRM ni l'accord du constructeur.")


if __name__ == "__main__":
    main()
