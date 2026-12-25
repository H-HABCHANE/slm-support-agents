"""Calcule une fois les vecteurs des tickets d'un projet (CPU), pour ne pas les refaire à chaque évaluation."""

import sys
import time

import numpy as np

from support_agent.config import load_config, resolve
from support_agent.incidents import embedding_text, load_tickets


def main(projects: list[str]) -> None:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(load_config()["kb"]["embedding_model"], device="cpu")
    for project in projects:
        t0 = time.time()
        texts = [embedding_text(t) for t in load_tickets(resolve(f"data/jira/{project}.jsonl.gz"))]
        v = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        np.save(resolve(f"data/jira/{project}.npy"), v.astype(np.float32))
        print(f"{project} : {len(texts)} vecteurs en {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["YARN", "HDFS", "KAFKA", "HBASE", "HADOOP"])
