"""Algoritmo Genético (GA) em numpy puro, passo a passo.

Analogia com a evolução:
  indivíduo   = uma alocação completa (quantas unidades enviar a cada loja)
  população   = várias alocações candidatas ao mesmo tempo
  fitness     = lucro da alocação (quanto maior, mais "apta")
  seleção     = as melhores têm mais chance de virar "pais" (torneio)
  cruzamento  = o filho é uma mistura de dois pais
  mutação     = pequenas alterações aleatórias (explora soluções novas)
  elitismo    = os melhores passam intactos para a próxima geração

O GA NÃO precisa saber a fórmula do lucro: só precisa de uma função que devolva a nota
de cada indivíduo. Por isso funciona com qualquer regra de negócio ("caixa-preta").
O preço: não prova que achou o ótimo e precisa de muitas avaliações.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .problem import Problem


@dataclass
class GAConfig:
    pop: int = 150               # tamanho da população
    generations: int = 400       # nº de gerações
    tournament: int = 3          # nº de competidores por torneio
    crossover_rate: float = 0.9
    mutation_rate: float = 0.25  # chance de cada gene (loja) sofrer mutação
    mutation_scale: float = 0.10  # intensidade inicial (fração da demanda média da loja)
    elite: int = 3
    seed: int = 0


def _repair(A: np.ndarray, ub: np.ndarray, stock: float) -> np.ndarray:
    """Conserta indivíduos inválidos: respeita os limites por loja e o estoque do CD."""
    A = np.clip(A, 0, ub)
    tot = A.sum(1, keepdims=True)
    return A * np.where(tot > stock, stock / np.maximum(tot, 1e-9), 1.0)


def run_ga(
    prob: Problem,
    fitness: Callable[[np.ndarray], np.ndarray],
    ub: np.ndarray,
    cfg: GAConfig | None = None,
    seeds: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, list[float]]:
    """fitness: recebe a população (P, lojas) e devolve o lucro de cada indivíduo (P,).
    ub: quantidade máxima a enviar por loja. seeds: soluções iniciais opcionais
    (ex.: a do solver — vira um GA 'híbrido'; por padrão NÃO usamos, para ser justo).
    Retorna (melhor alocação, melhor lucro por geração)."""
    cfg = cfg or GAConfig()
    rng = np.random.default_rng(cfg.seed)
    S, mean = prob.n, prob.mean

    # 1) População inicial: alocações aleatórias em torno da demanda média
    pop = mean * rng.uniform(0.6, 1.2, (cfg.pop, S))
    if seeds:
        for i, s in enumerate(seeds):
            pop[i] = s
    pop = _repair(pop, ub, prob.stock)

    history: list[float] = []
    for g in range(cfg.generations):
        # 2) Avaliação: nota de cada indivíduo, ordenados do melhor para o pior
        fit = fitness(pop)
        order = np.argsort(-fit)
        pop, fit = pop[order], fit[order]
        history.append(float(fit[0]))

        # 3) Seleção por torneio: sorteia `tournament` indivíduos e o melhor vira pai
        idx = rng.integers(0, cfg.pop, (cfg.pop, cfg.tournament))
        parents = pop[idx[np.arange(cfg.pop), np.argmax(fit[idx], axis=1)]]

        # 4) Cruzamento aritmético: filho = w * pai + (1 - w) * parceiro
        mates = parents[rng.permutation(cfg.pop)]
        w = rng.random((cfg.pop, 1))
        do_cross = rng.random((cfg.pop, 1)) < cfg.crossover_rate
        children = np.where(do_cross, w * parents + (1 - w) * mates, parents)

        # 5) Mutação gaussiana — começa forte (explora) e diminui (refina)
        scale = cfg.mutation_scale * (1 - 0.8 * g / cfg.generations)
        mask = rng.random((cfg.pop, S)) < cfg.mutation_rate
        children = children + mask * rng.normal(0, scale, (cfg.pop, S)) * mean

        # 6) Conserta inválidos e aplica elitismo (os melhores sobrevivem intactos)
        children = _repair(children, ub, prob.stock)
        children[: cfg.elite] = pop[: cfg.elite]
        pop = children

    fit = fitness(pop)
    best = int(np.argmax(fit))
    history.append(float(fit[best]))
    return pop[best], history
