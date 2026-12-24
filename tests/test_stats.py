import pytest
from langchain_core.documents import Document

from support_agent.kb import BM25Retriever
from support_agent.stats import cluster_bootstrap, holm, paired_sample_size, sign_flip_test, wilson


def test_wilson_reference_value():
    lo, hi = wilson(47, 54)
    assert (round(lo, 3), round(hi, 3)) == (0.756, 0.936)
    assert wilson(0, 10)[0] == 0 and wilson(10, 10)[1] == pytest.approx(1)


def test_cluster_interval_is_wider_when_groups_agree():
    values, groups = [0, 0, 1, 1] * 10, [str(i // 2) for i in range(40)]
    lo, hi = cluster_bootstrap(values, groups)
    lo_i, hi_i = cluster_bootstrap(values, [str(i) for i in range(40)])
    assert hi - lo > hi_i - lo_i


def test_sign_flip_exact():
    assert sign_flip_test([1, 1, 1, 1, 1]) == pytest.approx(2 / 32)
    assert sign_flip_test([1, -1]) == 1.0
    assert sign_flip_test([0, 0]) == 1.0
    assert sign_flip_test([1.0] * 20) < 0.001


def test_holm_is_monotone():
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_sample_size_has_announced_power():
    import numpy as np

    n, rng = paired_sample_size(0.10, 0.20), np.random.default_rng(1)
    d = rng.choice([1, -1, 0], p=[0.15, 0.05, 0.80], size=(4000, n))
    z = d.sum(1) / np.sqrt((d**2).sum(1))
    assert 0.76 < (np.abs(z) > 1.96).mean() < 0.85


def test_bm25_prefers_rare_words_and_ignores_unknown():
    docs = [Document(page_content=t) for t in ("the order invoice", "the order refund", "the order")]
    r = BM25Retriever(docs=docs, k=1)
    assert r.invoke("where is the refund")[0].page_content == "the order refund"
    assert r.invoke("zzz") == []
