"""Fait écrire des questions par un LLM local à partir de chaque section de la documentation.

C'est la méthode courante quand les vraies questions manquent. scripts/evaluate_reliability.py mesure ce qu'elle
vaut. Demande un serveur compatible OpenAI (llama.cpp, vLLM). Sortie : data/eval/synthetic_questions.jsonl
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from support_agent.config import resolve
from support_agent.kb import load_kb_documents

PROMPT = """Here is one section of a shop's help pages.

{section}

Write {n} different messages that customers could send and that this section answers. Write as customers do.
/no_think"""


def ask(url: str, section: str, n: int) -> list[str]:
    item = {"type": "string", "minLength": 15, "maxLength": 220}  # sans borne, le modèle peut ne jamais s'arrêter
    schema = {"type": "array", "items": item, "minItems": n, "maxItems": n}
    body = {"messages": [{"role": "user", "content": PROMPT.format(section=section, n=n)}], "temperature": 0.7,
            "seed": 0, "max_tokens": 400, "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "questions", "schema": schema}}}
    req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(json.load(r)["choices"][0]["message"]["content"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8091")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--sections", type=int, help="limiter le nombre de sections (essai)")
    ap.add_argument("--model", default="Qwen3-4B-Q4_K_M", help="nom enregistré avec les questions")
    args = ap.parse_args()
    docs = [d for d in load_kb_documents() if d.metadata["intent"]][: args.sections]
    out, total = resolve("data/eval/synthetic_questions.jsonl"), 0
    with ThreadPoolExecutor(2) as ex, open(out, "w", encoding="utf-8") as f:
        for d, qs in zip(docs, ex.map(lambda d: ask(args.url, d.page_content, args.n), docs), strict=True):
            for i, q in enumerate(qs):
                f.write(json.dumps({"id": f"S-{d.metadata['intent']}-{i + 1}", "text": q.lstrip("] ").strip(),
                                    "intent": d.metadata["intent"], "model": args.model}, ensure_ascii=False) + "\n")
            f.flush()
            total += len(qs)
    print(f"{total} questions → {out}")


if __name__ == "__main__":
    main()
