import importlib.util
import json

import pytest

from support_agent.config import resolve
from support_agent.study import analyse

TASKS = {t["id"]: t for t in json.loads(resolve("study/tasks.json").read_text(encoding="utf-8"))}


def simulate(n, trusting):
    """Participants SIMULÉS, pour tester le calcul seulement : ils copient l'assistant, ou vérifient toujours."""
    rows = []
    for p in range(n):
        for t in TASKS.values():
            tool = "rag" if (t["set"] == 1) == (p % 2 == 0) else "search"
            fooled = tool == "rag" and trusting and not t["rag_correct"]
            rows.append({"participant": f"P{p:02d}", "task": t["id"], "tool": tool,
                         "choice": (t["correct"] + 1) % 3 if fooled else t["correct"],
                         "seconds": 20 if tool == "rag" else 40, "sources_opened": int(not trusting)})
    return rows


def test_tasks_are_balanced():
    for s in (1, 2):
        part = [t for t in TASKS.values() if t["set"] == s]
        assert len(part) == 6 and sum(not t["rag_correct"] for t in part) == 2


def test_over_reliance_is_measured():
    r = analyse(simulate(8, trusting=True), TASKS)
    assert r["assistant_errors_missed"]["rate"] == 1
    assert r["accuracy_gain"]["mean"] == pytest.approx(-1 / 3)
    assert r["time_ratio"]["rag/search"] == pytest.approx(0.5)
    assert analyse(simulate(8, trusting=False), TASKS)["assistant_errors_missed"]["rate"] == 0


def test_incomplete_participant_is_refused():
    with pytest.raises(ValueError):
        analyse(simulate(2, True)[:-1], TASKS)


def test_page_does_not_reveal_answers():
    spec = importlib.util.spec_from_file_location("user_study", resolve("scripts/user_study.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    html = mod.build().read_text(encoding="utf-8")
    assert "__DATA__" not in html and "rag_correct" not in html and '"correct"' not in html
