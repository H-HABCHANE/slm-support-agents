"""Banc de comparaison des moteurs d'inférence : même modèle, mêmes prompts, mêmes réglages.

Question posée : pour servir le rédacteur de l'agent (étape la plus coûteuse), que change le moteur
d'inférence (Hugging Face Transformers, vLLM, Ollama…) en latence, débit, mémoire et tenue de la charge,
et la qualité des réponses reste-t-elle la même ?

Protocole
  - prompts figés : les 54 tickets réalistes, avec le contexte RAG retrouvé à partir de l'intention RÉELLE
    (le classifieur est sorti de la boucle : tous les moteurs reçoivent exactement les mêmes messages) ;
  - décodage glouton (température 0), 200 tokens au plus, comme dans l'agent ;
  - charge : 1, 4, 16… requêtes simultanées (« utilisateurs ») ; à chaque niveau au moins 54 requêtes
    et au moins 8 par utilisateur, après 2 requêtes de chauffe ;
  - qualité, mesurée sur les réponses du niveau 1 : chiffres absents de la documentation (contrôle de
    l'agent), similarité avec la fiche de référence, et accord des textes entre moteurs.

Étapes
  python scripts/bench_inference.py prepare                       # -> data/eval/bench_prompts.jsonl
  python scripts/bench_inference.py run --engine openai --base-url http://localhost:8000/v1 \\
         --model Qwen/Qwen2.5-1.5B-Instruct --label vllm_T4 --concurrency 1 4 16
  python scripts/bench_inference.py run --engine transformers --model Qwen/Qwen2.5-1.5B-Instruct --label hf_T4
  python scripts/bench_inference.py report                        # -> reports/INFERENCE.md

`--engine openai` sert pour tout serveur compatible OpenAI (vLLM, Ollama, llama.cpp…) : le client est le même,
seul le serveur change. `--engine transformers` est la référence (le code actuel de l'agent) : sans
serveur ni regroupement des requêtes, il ne traite qu'une requête à la fois.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import statistics
import subprocess
import threading
import time
from pathlib import Path

from support_agent.config import load_config, resolve

PROMPTS = resolve("data/eval/bench_prompts.jsonl")
OUT_DIR = resolve("reports/inference")
WARMUP = 2


# --------------------------------------------------------------------------- préparation des prompts
def prepare() -> None:
    from support_agent.data import load_realistic_tickets
    from support_agent.graph import ANSWER_PROMPT
    from support_agent.kb import build_retriever, format_context, get_embeddings, load_kb_documents

    docs = load_kb_documents()
    retriever = build_retriever(docs, get_embeddings())
    section = {d.metadata["intent"]: d.page_content for d in docs if d.metadata.get("intent")}
    role = {"system": "system", "human": "user", "ai": "assistant"}
    n = 0
    with open(PROMPTS, "w", encoding="utf-8") as f:
        for t in load_realistic_tickets():
            ctx = retriever.invoke(f"{t['intent'].replace('_', ' ')}: {t['text']}")  # même requête que l'agent
            msgs = ANSWER_PROMPT.format_messages(context=format_context(ctx), intent=t["intent"],
                                                 ticket=t["text"], feedback="")
            f.write(json.dumps({
                "id": t["id"], "intent": t["intent"], "ticket": t["text"],
                "messages": [{"role": role[m.type], "content": m.content} for m in msgs],
                "context": [d.page_content for d in ctx],
                "reference": section.get(t["intent"], ""),
            }, ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} prompts -> {PROMPTS}")


def load_prompts() -> list[dict]:
    with open(PROMPTS, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --------------------------------------------------------------------------- mémoire GPU
class GpuMemorySampler:
    """Relève la mémoire GPU occupée (nvidia-smi) toutes les 0,2 s ; vide si aucun GPU NVIDIA."""

    def __init__(self):
        self.peak_mb: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    @staticmethod
    def read() -> float | None:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            return sum(float(x) for x in out.split())
        except (OSError, ValueError, subprocess.SubprocessError):
            return None

    def _loop(self):
        while not self._stop.is_set():
            v = self.read()
            if v is not None:
                self.peak_mb = max(self.peak_mb or 0.0, v)
            self._stop.wait(0.2)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def gpu_name() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        return out or "aucun GPU"
    except OSError:
        return "aucun GPU"


# --------------------------------------------------------------------------- moteurs
async def openai_request(client, base_url: str, model: str, messages: list[dict], max_tokens: int) -> dict:
    """Une requête en streaming : temps jusqu'au premier token (TTFT), latence totale, tokens générés."""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0,
            "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    ttft, parts, usage = None, [], None
    async with client.stream("POST", f"{base_url}/chat/completions", json=body) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for c in chunk.get("choices") or []:
                piece = (c.get("delta") or {}).get("content") or ""
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    parts.append(piece)
    total = time.perf_counter() - t0
    text = "".join(parts)
    out_tokens = usage["completion_tokens"] if usage else len(parts)  # sans usage : ~1 morceau = 1 token
    return {"text": text, "ttft_s": ttft if ttft is not None else total, "latency_s": total,
            "output_tokens": out_tokens, "tokens_exact": usage is not None}


async def run_level_openai(base_url: str, model: str, prompts: list[dict], concurrency: int, n_req: int,
                           max_tokens: int) -> tuple[list[dict], float]:
    import httpx

    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0)) as client:
        async def one(i: int) -> dict:
            p = prompts[i % len(prompts)]
            async with sem:
                r = await openai_request(client, base_url, model, p["messages"], max_tokens)
            return {"id": p["id"], **r}

        for i in range(WARMUP):
            await openai_request(client, base_url, model, prompts[i]["messages"], max_tokens)
        t0 = time.perf_counter()
        rows = await asyncio.gather(*(one(i) for i in range(n_req)))
        wall = time.perf_counter() - t0
    return list(rows), wall


class TransformersEngine:
    """Référence : le modèle chargé par Transformers, une requête à la fois (pas de serveur, pas de batching)."""

    def __init__(self, model_id: str, device: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()

    def request(self, messages: list[dict], max_tokens: int) -> dict:
        from transformers import TextIteratorStreamer

        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True).to(self.device)
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        result = {}

        def gen():
            with self.torch.no_grad():
                result["out"] = self.model.generate(**ids, max_new_tokens=max_tokens, do_sample=False,
                                                    streamer=streamer)

        t0 = time.perf_counter()
        th = threading.Thread(target=gen)
        th.start()
        ttft, parts = None, []
        for piece in streamer:
            if piece and ttft is None:
                ttft = time.perf_counter() - t0
            parts.append(piece)
        th.join()
        total = time.perf_counter() - t0
        n_out = result["out"].shape[1] - ids["input_ids"].shape[1]
        return {"text": "".join(parts), "ttft_s": ttft if ttft is not None else total, "latency_s": total,
                "output_tokens": int(n_out), "tokens_exact": True}


def run_level_transformers(engine: TransformersEngine, prompts: list[dict], n_req: int,
                           max_tokens: int) -> tuple[list[dict], float]:
    for i in range(WARMUP):
        engine.request(prompts[i]["messages"], max_tokens)
    t0 = time.perf_counter()
    rows = [{"id": prompts[i % len(prompts)]["id"], **engine.request(prompts[i % len(prompts)]["messages"], max_tokens)}
            for i in range(n_req)]
    return rows, time.perf_counter() - t0


# --------------------------------------------------------------------------- mesures
def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, max(0, round(q * (len(s) - 1))))]


def summarize(rows: list[dict], wall: float, concurrency: int, peak_mb: float | None) -> dict:
    lat = [r["latency_s"] for r in rows]
    ttft = [r["ttft_s"] for r in rows]
    toks = sum(r["output_tokens"] for r in rows)
    decode = [(r["output_tokens"] - 1) / (r["latency_s"] - r["ttft_s"])
              for r in rows if r["output_tokens"] > 1 and r["latency_s"] > r["ttft_s"]]
    return {
        "concurrency": concurrency, "requests": len(rows), "wall_s": round(wall, 2),
        "requests_per_s": round(len(rows) / wall, 3),
        "output_tokens_per_s": round(toks / wall, 1),                  # débit total du serveur
        "latency_p50_s": round(pct(lat, 0.5), 2), "latency_p90_s": round(pct(lat, 0.9), 2),
        "ttft_p50_s": round(pct(ttft, 0.5), 3), "ttft_p90_s": round(pct(ttft, 0.9), 3),
        "decode_tokens_per_s_per_user": round(statistics.median(decode), 1) if decode else None,
        "mean_output_tokens": round(toks / len(rows), 1),
        "gpu_memory_peak_mb": round(peak_mb) if peak_mb is not None else None,
        "tokens_exact": all(r["tokens_exact"] for r in rows),
    }


def quality(answers: dict[str, str], prompts: list[dict]) -> dict:
    """Qualité des réponses (niveau 1) : contrôle des chiffres de l'agent et similarité avec la référence."""
    from langchain_core.documents import Document

    from support_agent.grounding import unsupported_numbers
    from support_agent.kb import get_embeddings

    by_id = {p["id"]: p for p in prompts}
    ok_numbers = sum(
        not unsupported_numbers(a, [Document(page_content=c) for c in by_id[i]["context"]], by_id[i]["ticket"])
        for i, a in answers.items())
    emb = get_embeddings()
    sims = []
    for i, a in answers.items():
        if a.strip() and by_id[i]["reference"]:
            x, y = emb.embed_documents([a, by_id[i]["reference"]])
            sims.append(sum(u * v for u, v in zip(x, y, strict=True)))
    return {"n": len(answers),
            "numbers_supported_rate": round(ok_numbers / len(answers), 3),
            "similarity_to_reference": round(statistics.mean(sims), 4) if sims else None,
            "empty_answers": sum(not a.strip() for a in answers.values())}


def run(args) -> None:
    prompts = load_prompts()
    max_tokens = args.max_tokens or load_config()["llm"]["max_new_tokens"]
    engine = None
    if args.engine == "transformers":
        import torch
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        t0 = time.perf_counter()
        engine = TransformersEngine(args.model, device)
        load_s = time.perf_counter() - t0
        levels = [1]                                     # une requête à la fois : la charge ne fait que s'empiler
    else:
        load_s, levels = None, args.concurrency

    result = {"label": args.label, "engine": args.engine, "model": args.model, "server": args.server or args.engine,
              "base_url": args.base_url, "gpu": gpu_name(), "cpu": platform.processor() or platform.machine(),
              "max_tokens": max_tokens, "temperature": 0.0, "load_s": round(load_s, 1) if load_s else None,
              "levels": [], "answers": {}}
    for c in levels:
        n_req = args.requests or (len(prompts) if c == 1 else max(len(prompts), 8 * c))
        with GpuMemorySampler() as mem:
            if engine is not None:
                rows, wall = run_level_transformers(engine, prompts, n_req, max_tokens)
            else:
                rows, wall = asyncio.run(run_level_openai(args.base_url, args.model, prompts, c, n_req, max_tokens))
        s = summarize(rows, wall, c, mem.peak_mb)
        result["levels"].append(s)
        print(json.dumps(s, ensure_ascii=False))
        if c == 1:
            result["answers"] = {r["id"]: r["text"] for r in rows[:len(prompts)]}
    result["quality"] = quality(result["answers"], prompts)
    print(json.dumps(result["quality"], ensure_ascii=False))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{args.label}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {path}")


# --------------------------------------------------------------------------- rapport
def agreement(a: dict[str, str], b: dict[str, str]) -> float:
    common = [i for i in a if i in b]
    return sum(a[i].strip() == b[i].strip() for i in common) / len(common) if common else float("nan")


def report() -> None:
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT_DIR.glob("*.json"))]
    if not runs:
        raise SystemExit(f"aucun résultat dans {OUT_DIR}")
    lines = ["# Banc des moteurs d'inférence", "",
             "Mêmes 54 prompts (tickets réalistes + contexte RAG), décodage glouton, 200 tokens au plus. "
             "Généré par `scripts/bench_inference.py report`.", "",
             "## Charge", "",
             "| Moteur | Matériel | Utilisateurs simultanés | Requêtes/s | Tokens/s (total) | Latence p50 (p90) "
             "| 1er token p50 | Tokens/s par utilisateur | Mémoire GPU max |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        for s in r["levels"]:
            mem = f"{s['gpu_memory_peak_mb']} Mo" if s["gpu_memory_peak_mb"] is not None else "—"
            lines.append(f"| {r['label']} | {r['gpu']} | {s['concurrency']} | {s['requests_per_s']} | "
                         f"{s['output_tokens_per_s']} | {s['latency_p50_s']} s ({s['latency_p90_s']} s) | "
                         f"{s['ttft_p50_s']} s | {s['decode_tokens_per_s_per_user']} | {mem} |")
    lines += ["", "## Qualité (niveau 1, 54 réponses)", "",
              "| Moteur | Chiffres tous présents dans la doc | Similarité / fiche de référence | Réponses vides |",
              "|---|---|---|---|"]
    for r in runs:
        q = r["quality"]
        lines.append(f"| {r['label']} | {q['numbers_supported_rate']:.1%} | {q['similarity_to_reference']} | "
                     f"{q['empty_answers']} |")
    if len(runs) > 1:
        lines += ["", "## Accord des textes entre moteurs (réponses identiques au caractère près)", "",
                  "| | " + " | ".join(r["label"] for r in runs) + " |",
                  "|---|" + "---|" * len(runs)]
        for a in runs:
            lines.append(f"| {a['label']} | " + " | ".join(f"{agreement(a['answers'], b['answers']):.0%}"
                                                          for b in runs) + " |")
    out = resolve("reports/INFERENCE.md")
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    r = sub.add_parser("run")
    r.add_argument("--engine", choices=["openai", "transformers"], required=True)
    r.add_argument("--model", required=True, help="identifiant envoyé au serveur ou chargé par Transformers")
    r.add_argument("--label", required=True, help="nom du résultat, ex. vllm_T4")
    r.add_argument("--server", help="nom du serveur derrière l'API OpenAI (vllm, ollama…), pour le rapport")
    r.add_argument("--base-url", default="http://localhost:8000/v1")
    r.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16])
    r.add_argument("--requests", type=int, help="requêtes par niveau (défaut : max(54, 8 × utilisateurs))")
    r.add_argument("--max-tokens", type=int)
    r.add_argument("--device", choices=["cpu", "cuda"])
    sub.add_parser("report")
    args = ap.parse_args()
    {"prepare": lambda: prepare(), "run": lambda: run(args), "report": lambda: report()}[args.cmd]()


if __name__ == "__main__":
    main()
