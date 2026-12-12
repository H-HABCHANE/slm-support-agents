"""Calculs du banc d'inférence (sans modèle ni serveur)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("bench", Path(__file__).parents[1] / "scripts" / "bench_inference.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def row(latency, ttft, tokens):
    return {"latency_s": latency, "ttft_s": ttft, "output_tokens": tokens, "tokens_exact": True}


def test_summarize_debit_et_latences():
    rows = [row(2.0, 0.5, 31), row(4.0, 1.0, 61), row(3.0, 0.2, 1)]
    s = bench.summarize(rows, wall=5.0, concurrency=2, peak_mb=None)
    assert s["requests_per_s"] == 0.6
    assert s["output_tokens_per_s"] == 18.6          # 93 tokens en 5 s : débit total, pas par requête
    assert s["latency_p50_s"] == 3.0
    assert s["decode_tokens_per_s_per_user"] == 20.0  # 30/1,5 et 60/3 ; la réponse d'un seul token est exclue


def test_accord_des_textes():
    a = {"R01": "Bonjour ", "R02": "x"}
    b = {"R01": "Bonjour", "R02": "y", "R03": "z"}
    assert bench.agreement(a, b) == 0.5
