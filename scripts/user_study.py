"""Étude utilisateur : `build` crée la page à donner aux participants, `analyse` lit leurs fichiers.

    python scripts/user_study.py build                      # study/etude.html (fonctionne hors ligne)
    python scripts/user_study.py analyse study/reponses/    # un fichier JSON par participant
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from support_agent.config import resolve
from support_agent.kb import load_kb_documents
from support_agent.study import analyse

SOURCE = "reports/agent_Qwen2.5-1.5B-Instruct.json"


def load_tasks() -> list[dict]:
    return json.loads(resolve("study/tasks.json").read_text(encoding="utf-8"))


def build() -> Path:
    tickets = {t["id"]: t for t in json.loads(resolve(SOURCE).read_text(encoding="utf-8"))["tickets"]}
    tasks = []
    for t in load_tasks():
        r = tickets[t["id"]]
        # « correct » et « rag_correct » restent hors de la page
        tasks.append({k: t[k] for k in ("id", "set", "question", "options")} | {
            "ticket": r["ticket"], "answer": r["draft_answer"] or r["answer"],
            "sources": re.split(r"\n\n(?=\[\d+\] \()", r["context"])})
    data = {"tasks": tasks, "sections": [d.page_content for d in load_kb_documents()]}
    page = resolve("study/template.html").read_text(encoding="utf-8")
    out = resolve("study/etude.html")
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    out.write_text(page.replace("__DATA__", payload), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("analyse").add_argument("folder", type=Path)
    args = ap.parse_args()
    if args.cmd == "build":
        print(build())
        return
    rows = [r for f in sorted(args.folder.glob("*.json")) for r in json.loads(f.read_text(encoding="utf-8"))]
    if not rows:
        raise SystemExit(f"Aucun fichier de réponses dans {args.folder}")
    print(json.dumps(analyse(rows, {t["id"]: t for t in load_tasks()}), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
