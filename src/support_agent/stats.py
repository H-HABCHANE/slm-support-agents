"""Fiabilité statistique d'une évaluation : intervalles, comparaisons appariées, taille d'échantillon.

Les tickets d'une même intention portent sur la même section de la documentation : ils ne sont pas indépendants.
Les intervalles sur les écarts et les moyennes tirent donc des intentions entières (bootstrap par groupes).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np

Z95, Z80 = 1.959964, 0.841621


def wilson(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Intervalle de Wilson d'une proportion (observations supposées indépendantes)."""
    if n <= 0:
        raise ValueError("n doit être positif")
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def cluster_bootstrap(values: Sequence[float], groups: Sequence[str], n_boot: int = 10_000,
                      seed: int = 0) -> tuple[float, float]:
    """Intervalle à 95 % de la moyenne, en tirant des groupes entiers avec remise."""
    v, g = np.asarray(values, dtype=float), np.asarray(groups)
    if len(v) != len(g) or len(v) == 0:
        raise ValueError("valeurs et groupes : même longueur non nulle attendue")
    names = np.unique(g)
    sums = np.array([v[g == k].sum() for k in names])
    sizes = np.array([(g == k).sum() for k in names])
    idx = np.random.default_rng(seed).integers(0, len(names), size=(n_boot, len(names)))
    means = sums[idx].sum(1) / sizes[idx].sum(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def sign_flip_test(diffs: Sequence[float], n_perm: int = 20_000, seed: int = 0) -> float:
    """Test bilatéral : l'écart moyen est-il compatible avec zéro ? Une valeur par unité indépendante.

    Exact jusqu'à 14 unités non nulles, par tirage au-delà."""
    d = np.asarray([x for x in diffs if x != 0], dtype=float)
    if len(d) == 0:
        return 1.0
    observed = abs(d.sum()) - 1e-9
    if len(d) <= 14:
        signs = np.array(list(itertools.product((-1, 1), repeat=len(d))))
        return float((np.abs(signs @ d) >= observed).mean())
    signs = np.random.default_rng(seed).choice((-1, 1), size=(n_perm, len(d)))
    return float(((np.abs(signs @ d) >= observed).sum() + 1) / (n_perm + 1))


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Correction de Holm : à utiliser dès que plusieurs systèmes sont comparés à la même référence."""
    out, running, m = {}, 0.0, len(p_values)
    for i, (k, p) in enumerate(sorted(p_values.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def paired_sample_size(delta: float, discordance: float) -> int:
    """Questions nécessaires pour détecter un écart `delta` entre deux systèmes testés sur les mêmes questions
    (80 % de puissance, seuil 5 %). `discordance` : part des questions où un seul des deux réussit."""
    if delta <= 0:
        raise ValueError("delta doit être positif")
    pd = max(discordance, delta)
    return math.ceil((Z95 * math.sqrt(pd) + Z80 * math.sqrt(pd - delta**2)) ** 2 / delta**2)
