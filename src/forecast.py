"""Previsão de demanda por loja para UMA família de produtos.

Ideia: prever as vendas dos próximos H dias (H = ciclo de reposição CD -> loja).
Usamos a abordagem "direta": todas as variáveis de atraso (lags) são >= H, então
não precisa de previsão recursiva (usar a previsão de ontem para prever amanhã).

Dois modelos são comparados:
  1. Baseline ingênuo: "vai vender o mesmo que vendeu há 7 dias".
  2. LightGBM: aprende padrões de dia da semana, sazonalidade e promoções.

A saída alimenta a otimização: demanda média e incerteza (sigma) por loja.
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

H = 7  # horizonte (dias)
FEATURES = ["store_nbr", "dow", "doy", "onpromotion", "lag_7", "lag_14", "lag_28", "roll7", "roll28"]


@dataclass
class ForecastResult:
    per_store: pd.DataFrame  # store_nbr, mean_demand, sigma (somados no horizonte H)
    metrics: dict            # WAPE do baseline e do modelo na validação
    val_preds: pd.DataFrame  # date, store_nbr, real, modelo, ingenuo (para gráfico)


def _wape(y: np.ndarray, yhat: np.ndarray) -> float:
    """Erro percentual ponderado: soma|erro| / soma|real|. Quanto menor, melhor."""
    return float(np.abs(y - yhat).sum() / max(np.abs(y).sum(), 1e-9))


def _build_panel(df: pd.DataFrame, family: str) -> pd.DataFrame:
    d = df[df["family"] == family].copy()
    last = d["date"].max()
    future_dates = pd.date_range(last + pd.Timedelta(days=1), periods=H, freq="D")
    stores = d["store_nbr"].unique()
    fut = pd.DataFrame([(dt, s) for s in stores for dt in future_dates], columns=["date", "store_nbr"])
    # Promoções futuras: no mundo real viriam do plano promocional. Aqui, média recente.
    promo_avg = d[d["date"] > last - pd.Timedelta(days=28)].groupby("store_nbr")["onpromotion"].mean()
    fut["onpromotion"] = fut["store_nbr"].map(promo_avg).round(0)
    fut["sales"] = np.nan
    fut["is_future"] = True
    d["is_future"] = False
    p = pd.concat([d[["date", "store_nbr", "sales", "onpromotion", "is_future"]], fut], ignore_index=True)
    p = p.sort_values(["store_nbr", "date"]).reset_index(drop=True)

    g = p.groupby("store_nbr")["sales"]
    p["lag_7"], p["lag_14"], p["lag_28"] = g.shift(7), g.shift(14), g.shift(28)
    shifted = g.shift(7)
    p["roll7"] = shifted.groupby(p["store_nbr"]).transform(lambda s: s.rolling(7, min_periods=3).mean())
    p["roll28"] = shifted.groupby(p["store_nbr"]).transform(lambda s: s.rolling(28, min_periods=7).mean())
    p["dow"] = p["date"].dt.dayofweek
    p["doy"] = p["date"].dt.dayofyear
    return p


def _fit(train: pd.DataFrame) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(
        n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8,
        colsample_bytree=0.8, random_state=0, verbose=-1,
    )
    model.fit(train[FEATURES], train["sales"], categorical_feature=["store_nbr"])
    return model


def forecast_family(df: pd.DataFrame, family: str, val_days: int = 28) -> ForecastResult:
    p = _build_panel(df, family)
    hist = p[~p["is_future"]].dropna(subset=["lag_28", "roll28"])
    cut = hist["date"].max() - pd.Timedelta(days=val_days)
    train, val = hist[hist["date"] <= cut], hist[hist["date"] > cut]

    # 1) Validação honesta: treina no passado, testa nos últimos `val_days` dias
    model = _fit(train)
    pred_val = np.clip(model.predict(val[FEATURES]), 0, None)
    metrics = {
        "wape_baseline_ingenuo": _wape(val["sales"].values, val["lag_7"].values),
        "wape_lightgbm": _wape(val["sales"].values, pred_val),
    }
    val_preds = pd.DataFrame({
        "date": val["date"].values, "store_nbr": val["store_nbr"].values,
        "real": val["sales"].values, "modelo": pred_val, "ingenuo": val["lag_7"].values,
    })

    # Incerteza: desvio dos erros diários por loja, agregado para H dias (assume independência)
    err = val.assign(err=val["sales"].values - pred_val).groupby("store_nbr")["err"].std().fillna(0.0)

    # 2) Refit com todo o histórico e previsão dos próximos H dias
    final = _fit(hist)
    fut = p[p["is_future"]].copy()
    fut["pred"] = np.clip(final.predict(fut[FEATURES]), 0, None)
    per_store = fut.groupby("store_nbr")["pred"].sum().rename("mean_demand").to_frame()
    per_store["sigma"] = err.reindex(per_store.index).fillna(err.mean()) * np.sqrt(H)
    return ForecastResult(per_store.reset_index(), metrics, val_preds)
