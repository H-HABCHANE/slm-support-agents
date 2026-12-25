"""Recherche d'anciens cas de réparation : lecture, constat, position, classement, confiance (données inventées)."""

import csv
import importlib.util
import random
from pathlib import Path

import numpy as np
import pytest

from support_agent.repairs import (
    RepairIndex,
    Report,
    domain_words,
    finding,
    load,
    read_csv,
    relevant,
    same_zone,
    save,
    zones,
)

spec = importlib.util.spec_from_file_location(
    "evaluate_repairs", Path(__file__).parents[1] / "scripts" / "evaluate_repairs.py"
)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def rep(
    key,
    text,
    date="2024-01-01",
    aircraft="A1",
    part="FLOORBEAM",
    condition="CORRODED",
    station=None,
    ata="5310",
    op="X",
):
    return Report(key, date, "ATR", "ATR72212", aircraft, op, text, ata, part, condition, station)


CASES = [
    rep("a", "FLOOR BEAM CORRODED AT FS 380. REPLACED FLOOR BEAM IAW SRM.", "2023-01-01", "A1", station=380.0),
    rep("b", "FLOOR BEAM CORRODED AT FS 900. BLENDED CORROSION.", "2023-02-01", "A2", station=900.0),
    rep("c", "CARGO DOOR SEAL TORN. REPLACED SEAL.", "2023-03-01", "A3", part="SEAL", condition="TORN", ata="5230"),
    rep("d", "SKIN DENTED NEAR WINDOW. WITHIN LIMITS.", "2025-03-01", "A4", part="SKIN", condition="DENTED"),
]


def embed(text):
    v = np.array(
        [sum(w in text.upper() for w in g) for g in (("FLOOR", "BEAM"), ("DOOR", "SEAL"), ("SKIN", "DENT"))], float
    )
    return v / (np.linalg.norm(v) or 1)


@pytest.fixture
def index():
    return RepairIndex(CASES, np.array([embed(r.text) for r in CASES]), embed)


def test_finding_stops_before_the_repair():
    assert finding(CASES[0].text) == "FLOOR BEAM CORRODED AT FS 380"
    assert finding("ANGLE CRACKED AT FRAME 23, CORRECTIVE ACTION: REPLACED") == "ANGLE CRACKED AT FRAME 23"
    atr = "WO 1 NR 2 HEAVY CHECK COE/MAJOR REPAIR: FLOORBEAM CORRODED AT FRAME 25. CORRECTIVE ACTION: REPAIRED"
    assert finding(atr).endswith("FLOORBEAM CORRODED AT FRAME 25")  # « MAJOR REPAIR » est une catégorie, pas l'action
    assert finding("REPLACED SHEAR TIE") == "REPLACED SHEAR TIE"  # rien d'autre à garder


def test_zones_and_neighbours():
    assert "fr:25" in zones("MID FLOORBEAM AT FR 25") and "str:15R" in zones("SHEAR CLIP STR15R-16R")
    assert "str:26R" in zones("BETWEEN STGR 26R AND 24R")
    near, far = set(zones("F.S. 379.00")), set(zones("STA 388"))
    assert near & far and not near & set(zones("FS 420"))
    assert zones("PAX DOOR HINGE WORN, S/N 12345") == []


def test_same_zone_does_not_mix_frames_and_inches():
    assert same_zone(380, 399) and not same_zone(380, 401)
    assert same_zone(25, 26) and not same_zone(25, 28)  # numéros de cadre
    assert not same_zone(99, 101) and not same_zone(101, 99) and not same_zone(None, 25)


def test_domain_words_unify_shop_abbreviations():
    assert domain_words("CORROSION LH FWD FLOORBEAM") == ["CORRODED", "LEFT", "FORWARD", "FLOOR", "BEAM"]


def test_relevant_uses_hidden_fields():
    q = rep("q", "", aircraft="Z", station=390.0)
    assert relevant(q, CASES[0]) and not relevant(q, CASES[1]) and relevant(q, CASES[1], zone=False)
    assert not relevant(rep("q", "", condition="UNKNOWN"), rep("r", "", condition="UNKNOWN"), zone=False)


def test_ranking_never_sees_the_future_nor_the_same_aircraft(index):
    keys = [index.reports[i].key for i in index.rank("SKIN DENTED FLOOR BEAM", "2024-06-01", "domain", 10)]
    assert "d" not in keys and set(keys) == {"a", "b", "c"}
    assert "a" not in [
        index.reports[i].key for i in index.rank("FLOOR BEAM", "2024-06-01", "domain", 10, aircraft="A1")
    ]
    assert index.rank("FLOOR BEAM", "2020-01-01", "domain", 10) == []


def test_position_breaks_the_tie(index):
    assert index.reports[index.rank("CORRODED FLOORBEAM STA 895", "2024-06-01", "domain", 1)[0]].key == "b"
    assert index.reports[index.rank("CORROSION ON FLOORBEAM FS 385", "2024-06-01", "domain", 1)[0]].key == "a"


def test_confidence_is_higher_for_a_known_case(index):
    def c(t):
        v = embed(t)
        return index.confidence(t, index.rank(t, "2024-06-01", "domain", 1, vector=v), v)

    assert c("FLOOR BEAM CORRODED FS 380") > 0.9 > 0.5 > c("SKIN DENTED FR 12")
    assert index.confidence("X", [], embed("X")) == 0


def test_unknown_method_and_missing_vectors(index):
    with pytest.raises(ValueError):
        index.rank("X", "2024", "magic")
    with pytest.raises(ValueError):
        RepairIndex(CASES).rank("FLOOR", "2024", "vectors")


def test_csv_round_trip_keeps_regional_structure_only(tmp_path):
    names = [
        "OperatorControlNumber",
        "SubmissionDate",
        "AircraftModel",
        "AircraftSerialNumber",
        "RegistryNNumber",
        "OperatorDesignator",
        "Discrepancy",
        "JASCCode",
        "PartName",
        "PartCondition",
        "FuselageStationFrom",
    ]
    rows = [
        [
            "1",
            "2024-05-06T10:00",
            "ATR72212",
            "300",
            "N1",
            "COEA",
            "FLOOR BEAM\nCRACKED",
            "5310",
            "FLOOR BEAM",
            "CRACKED",
            "25",
        ],
        ["2", "2024-05-06T10:00", "ATR72212", "300", "N1", "COEA", "PUMP LEAK", "2910", "PUMP", "LEAK", ""],
        ["3", "2024-05-06T10:00", "7378H4", "300", "N1", "SWAA", "SKIN DENT", "5330", "SKIN", "DENTED", ""],
    ]
    with open(tmp_path / "s.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([names, *rows])
    got = list(read_csv(tmp_path / "s.csv"))
    assert [r.key for r in got] == ["1"] and got[0].text == "FLOOR BEAM CRACKED" and got[0].part == "FLOORBEAM"
    assert got[0].station == 25 and got[0].submitted == "2024-05-06"
    assert save(got, tmp_path / "r.gz") == 1 and load(tmp_path / "r.gz") == got


def test_evaluation_counts_on_a_hand_checked_case(index):
    q = rep("q", "CORROSION ON FLOORBEAM FS 385. REPLACED BEAM.", "2024-06-01", "Z", station=385.0, op="Y")
    idx = RepairIndex([*CASES, q], np.array([embed(r.text) for r in [*CASES, q]]), embed)
    row = ev.evaluate(idx, [4], np.array([embed(finding(r.text)) for r in idx.reports]), True)[0]
    assert row["domain"] == 1 and row["relevant"] == 1 and row["candidates"] == 3
    assert row["domain_p5"] == pytest.approx(2 / 5) and row["other_exists"] and row["domain_other"] == 1
    assert row["recent"] == 2  # b est plus récent que a


def test_abstention_counts():
    rows = [
        {"domain": 1, "confidence": 0.9, "relevant": 3},
        {"domain": 0, "confidence": 0.8, "relevant": 0},
        {"domain": 9, "confidence": 0.2, "relevant": 1},
        {"domain": 2, "confidence": 0.1, "relevant": 1},
    ]
    a = ev.abstention(rows, 0.5)
    assert a["auc"] == pytest.approx(0.5) and a["answered"] == 0.5 and a["right_when_answered"] == 0.5
    assert a["without_case"] == 1 and a["no_case_but_answered"] == 1


def test_typos_and_pick():
    rng = random.Random(0)
    t = "CORROSION FOUND ON FLOOR BEAM AT FS 385"
    noisy = ev.typos(t, rng, 1.0)
    assert noisy != t and sorted(noisy) == sorted(t) and noisy.endswith("FS 385")
    many = [rep(str(i), "x", aircraft="A" if i < 20 else str(i)) for i in range(30)]
    got = ev.pick(list(range(30)), many, 30, rng)
    assert sum(many[i].aircraft == "A" for i in got) == 5
