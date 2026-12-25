"""Vecteurs des rapports de la FAA, calculés une fois sur CPU (environ 20 minutes pour 75 000 rapports)."""

import time

import numpy as np

from support_agent.config import load_config, resolve
from support_agent.repairs import load


def main() -> None:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(load_config()["kb"]["embedding_model"], device="cpu")
    model.max_seq_length = 128
    texts = [r.text for r in load(resolve("data/sdr/regional.jsonl.gz"))]
    t0 = time.time()
    unique = sorted(set(texts))
    v = model.encode(unique, batch_size=64, normalize_embeddings=True, show_progress_bar=True).astype(np.float16)
    position = {t: i for i, t in enumerate(unique)}
    np.save(resolve("data/sdr/documents.npy"), v[[position[t] for t in texts]])
    print(f"{len(texts)} textes en {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
