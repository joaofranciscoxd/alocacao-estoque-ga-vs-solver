"""Gráficos usados pelas etapas (matplotlib, rótulos em português)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .problem import Problem

CORES = {"Solver": "#2b6cb0", "GA": "#dd6b20", "Solver estocástico": "#2f855a", "Proporcional": "#a0aec0"}


def _salvar(fig, caminho: Path) -> None:
    caminho.parent.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(caminho, dpi=140)
    plt.close(fig)


def grafico_previsao(val_preds: pd.DataFrame, caminho: Path) -> None:
    """Vendas reais x previsão do modelo x baseline ingênuo (soma de todas as lojas)."""
    d = val_preds.groupby("date")[["real", "modelo", "ingenuo"]].sum()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(d.index, d["real"], color="black", lw=2, label="Real")
    ax.plot(d.index, d["modelo"], color=CORES["GA"], lw=1.8, label="LightGBM")
    ax.plot(d.index, d["ingenuo"], color=CORES["Proporcional"], lw=1.5, ls="--", label="Ingênuo (7 dias atrás)")
    ax.set_title("Previsão de demanda na janela de validação (todas as lojas)")
    ax.set_ylabel("unidades por dia")
    ax.legend()
    ax.tick_params(axis="x", rotation=30)
    _salvar(fig, caminho)


def grafico_alocacao(prob: Problem, alocs: dict[str, np.ndarray], titulo: str, caminho: Path) -> None:
    """Quanto cada método envia a cada loja, em % da demanda média prevista."""
    n = prob.n
    x = np.arange(n)
    w = 0.8 / len(alocs)
    fig, ax = plt.subplots(figsize=(10, 4))
    for j, (nome, a) in enumerate(alocs.items()):
        ax.bar(x + j * w, 100 * a / prob.mean, w, label=nome, color=CORES.get(nome))
    ax.axhline(100, color="black", lw=0.8, ls=":")
    ax.set_xticks(x + 0.4 - w / 2)
    ax.set_xticklabels([f"L{int(s)}" for s in prob.stores["store_nbr"]], fontsize=8)
    ax.set_ylabel("% da demanda média")
    ax.set_title(titulo)
    ax.legend(fontsize=8, ncol=len(alocs))
    _salvar(fig, caminho)


def grafico_convergencia(hists: list[list[float]], titulo: str, caminho: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, h in enumerate(hists):
        ax.plot(h, lw=1.5, label=f"execução {i + 1}")
    ax.set_xlabel("geração")
    ax.set_ylabel("melhor lucro da população")
    ax.set_title(titulo)
    ax.legend()
    _salvar(fig, caminho)


def grafico_escada(df: pd.DataFrame, caminho: Path) -> None:
    """df: colunas rotulo, ga_vs_solver (%), ga_vs_estocastico (% ou NaN)."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(df))
    w = 0.38
    b1 = ax.bar(x - w / 2, df["ga_vs_solver"], w, color=CORES["GA"], label="GA vs solver clássico")
    b2 = ax.bar(x + w / 2, df["ga_vs_estocastico"].fillna(0), w, color=CORES["Solver estocástico"],
                label="GA vs solver estocástico (SAA)")
    for rect, v in zip(b1, df["ga_vs_solver"]):
        ax.annotate(f"{v:+.2f}%", (rect.get_x() + rect.get_width() / 2, v),
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    for rect, v in zip(b2, df["ga_vs_estocastico"]):
        if pd.notna(v):
            ax.annotate(f"{v:+.2f}%", (rect.get_x() + rect.get_width() / 2, v),
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(df["rotulo"], fontsize=9)
    ax.set_ylabel("diferença de lucro do GA (%)")
    ax.set_title("Escada de complexidade: acima de zero o GA vence, abaixo o solver vence")
    ax.legend(loc="upper left", fontsize=9)
    _salvar(fig, caminho)
