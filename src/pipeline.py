"""Funções de apoio compartilhadas pelas etapas (para os scripts ficarem curtos)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import get_data
from .forecast import ForecastResult, forecast_family
from .ga import GAConfig, run_ga
from .problem import Params, Problem, build_problem

for _f in (sys.stdout, sys.stderr):  # evita erro de acentos/σ no console do Windows
    if hasattr(_f, "reconfigure"):
        _f.reconfigure(encoding="utf-8")

RAIZ = Path(__file__).resolve().parents[1]
RESULTADOS = RAIZ / "results"
FAMILIA = "GROCERY I"
GA_SEEDS = (0, 1, 2)  # o GA é aleatório: rodamos 3 vezes e reportamos a média


def ler_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true",
                    help="usa data/raw/train.csv (Favorita, Kaggle) em vez de dados sintéticos")
    ap.add_argument("--familia", default=FAMILIA)
    return ap.parse_args()


def carregar_previsao(real: bool = False, familia: str = FAMILIA) -> ForecastResult:
    return forecast_family(get_data(synthetic=not real), familia)


def montar_problema(fc: ForecastResult, **params) -> Problem:
    return build_problem(fc.per_store, Params(**params))


def rodar_ga(prob: Problem, fitness, ub: np.ndarray, geracoes: int = 400):
    """Roda o GA com 3 sementes aleatórias. Devolve (alocações, históricos, tempo_total)."""
    t0 = time.time()
    allocs, hists = [], []
    for s in GA_SEEDS:
        a, h = run_ga(prob, fitness, ub, GAConfig(seed=s, generations=geracoes))
        allocs.append(a)
        hists.append(h)
    return allocs, hists, time.time() - t0


def salvar_resultado(linhas: list[dict], nome: str) -> pd.DataFrame:
    RESULTADOS.mkdir(exist_ok=True)
    df = pd.DataFrame(linhas)
    df.to_csv(RESULTADOS / f"{nome}.csv", index=False)
    return df
