"""Dados: carrega o Favorita real (Kaggle) ou gera dados sintéticos no mesmo schema.

Schema de saída (igual ao train.csv do Kaggle "Store Sales - Time Series Forecasting"):
    date | store_nbr | family | sales | onpromotion
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def load_favorita(path: Path | None = None) -> pd.DataFrame:
    """Lê o train.csv oficial do Kaggle (coloque em data/raw/train.csv)."""
    path = path or RAW_DIR / "train.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} não encontrado. Baixe em: "
            "kaggle competitions download -c store-sales-time-series-forecasting "
            "e extraia em data/raw/. Ou use --synthetic."
        )
    df = pd.read_csv(path, parse_dates=["date"])
    return df[["date", "store_nbr", "family", "sales", "onpromotion"]]


def make_synthetic(
    n_stores: int = 20,
    families: tuple[str, ...] = ("GROCERY I", "DAIRY", "PRODUCE"),
    days: int = 540,
    seed: int = 42,
) -> pd.DataFrame:
    """Gera vendas diárias sintéticas com sazonalidade semanal/anual, promoção e ruído.

    NÃO são dados reais: serve só para o pipeline rodar sem baixar nada.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2016-01-01", periods=days, freq="D")
    rows = []
    for store in range(1, n_stores + 1):
        store_scale = rng.lognormal(mean=0.0, sigma=0.5)
        for fam in families:
            fam_scale = {"GROCERY I": 600, "DAIRY": 250, "PRODUCE": 300}.get(fam, 200)
            base = fam_scale * store_scale
            dow = np.array([0.85, 0.9, 0.95, 1.0, 1.1, 1.3, 1.2])[dates.dayofweek]
            yearly = 1 + 0.10 * np.sin(2 * np.pi * dates.dayofyear / 365.25)
            trend = 1 + 0.0003 * np.arange(days)
            promo = (rng.random(days) < 0.12).astype(int)
            lift = 1 + 0.25 * promo
            mu = base * dow * yearly * trend * lift
            sales = rng.poisson(mu * 0.1) * 10 + rng.normal(0, mu * 0.03)
            sales = np.clip(sales, 0, None).round(0)
            rows.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "store_nbr": store,
                        "family": fam,
                        "sales": sales,
                        "onpromotion": promo * rng.integers(1, 15, days),
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def get_data(synthetic: bool) -> pd.DataFrame:
    return make_synthetic() if synthetic else load_favorita()
