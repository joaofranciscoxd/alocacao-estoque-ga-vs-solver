"""Solvers EXATOS com PuLP (usa o motor CBC, que vem junto).

Um solver não "tenta": ele resolve equações e PROVA que a solução é a melhor possível.
Mas só entende problemas escritos como:
    maximizar  (soma linear)      sujeito a restrições lineares
  - LP   (Programação Linear): variáveis contínuas
  - MILP (Programação Linear Inteira Mista): algumas variáveis são inteiras (ex.: caminhões)

Funções:
  solve_lp    nível 1: o problema linear puro
  solve_milp  nível 2: + gôndola e caminhões inteiros (também é a 'melhor aposta
              determinística' dos níveis 3 e 4: usa a demanda MÉDIA, sem enxergar o risco)
  solve_saa   bônus do nível 3: solver ESTOCÁSTICO (Sample Average Approximation) —
              coloca vários cenários dentro do MILP. É um adversário mais forte.
"""
from __future__ import annotations

import numpy as np
import pulp

from .problem import Problem


def _solve(m: pulp.LpProblem, time_limit: int | None = None) -> None:
    m.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit))
    if pulp.LpStatus[m.status] != "Optimal":
        raise RuntimeError(f"Solver não achou ótimo: {pulp.LpStatus[m.status]}")


def solve_milp(
    prob: Problem,
    demand: np.ndarray | None = None,   # demanda que o solver 'acredita' (padrão: previsão média)
    price: np.ndarray | None = None,    # preço efetivo por loja (padrão: preço cheio)
    use_trucks: bool = True,
    use_shelf: bool = True,
    min_fill: float = 0.0,              # piso de atendimento: enviar >= min_fill * demanda
    md_demand: np.ndarray | None = None,  # 2º degrau de receita: demanda vendável em liquidação...
    md_price: np.ndarray | None = None,   # ...e seu preço (menor). Receita côncava, ainda linear.
) -> np.ndarray:
    p, S = prob.p, range(prob.n)
    demand = prob.mean if demand is None else demand
    price = np.full(prob.n, p.price) if price is None else price

    m = pulp.LpProblem("alocacao", pulp.LpMaximize)
    a = [pulp.LpVariable(f"a_{i}", lowBound=0) for i in S]      # unidades ENVIADAS
    sold = [pulp.LpVariable(f"s_{i}", lowBound=0) for i in S]   # vendidas a preço cheio
    sold2 = [pulp.LpVariable(f"d_{i}", lowBound=0) for i in S]  # vendidas em liquidação
    for i in S:
        m += sold[i] + sold2[i] <= a[i]       # não vende o que não enviou
        m += sold[i] <= demand[i]             # não vende além da demanda
        m += sold2[i] <= (md_demand[i] if md_demand is not None else 0.0)
        if use_shelf:
            m += a[i] <= prob.shelf[i]        # não cabe mais que a gôndola
        if min_fill > 0:   # piso de atendimento (limitado pelo que cabe na gôndola)
            m += a[i] >= min(min_fill * demand[i], prob.shelf[i] if use_shelf else np.inf)
    m += pulp.lpSum(a) <= prob.stock          # estoque limitado do CD

    md_price = np.zeros(prob.n) if md_price is None else md_price
    obj = pulp.lpSum(price[i] * sold[i] + md_price[i] * sold2[i]
                     - (p.cost + prob.freight[i]) * a[i] for i in S)
    if use_trucks:
        for r in range(p.n_regions):
            n_tr = pulp.LpVariable(f"trucks_{r}", lowBound=0, cat="Integer")  # nº INTEIRO
            idx = [i for i in S if prob.region[i] == r]
            m += pulp.lpSum(a[i] for i in idx) <= p.truck_capacity * n_tr
            obj -= p.truck_cost * n_tr
    m += obj
    _solve(m)
    return np.array([v.value() or 0.0 for v in a])


def solve_lp(prob: Problem) -> np.ndarray:
    """Nível 1: só variáveis contínuas, sem gôndola nem caminhões."""
    return solve_milp(prob, use_trucks=False, use_shelf=False)


def solve_saa(prob: Problem, D: np.ndarray) -> np.ndarray:
    """Solver estocástico (SAA). Para cada um dos K cenários de demanda D (K, lojas)
    criamos variáveis de venda; o objetivo é o lucro MÉDIO. Fica grande (K x lojas
    variáveis), mas ainda é um MILP exato — para o problema amostrado."""
    p, S, K = prob.p, range(prob.n), len(D)
    m = pulp.LpProblem("alocacao_saa", pulp.LpMaximize)
    a = [pulp.LpVariable(f"a_{i}", lowBound=0, upBound=float(prob.shelf[i])) for i in S]
    sold = [[pulp.LpVariable(f"s_{k}_{i}", lowBound=0) for i in S] for k in range(K)]
    md = [[pulp.LpVariable(f"m_{k}_{i}", lowBound=0) for i in S] for k in range(K)]
    for k in range(K):
        for i in S:
            m += sold[k][i] <= a[i]
            m += sold[k][i] <= float(D[k, i])
            m += md[k][i] <= a[i] - sold[k][i]                       # liquida só a sobra
            m += md[k][i] <= float(p.markdown_cap * prob.mean[i])    # ...até o teto
    m += pulp.lpSum(a) <= prob.stock
    rev = pulp.lpSum(p.price * sold[k][i] + p.markdown_price * p.price * md[k][i]
                     for k in range(K) for i in S) / K
    obj = rev - pulp.lpSum((p.cost + prob.freight[i]) * a[i] for i in S)
    for r in range(p.n_regions):
        n_tr = pulp.LpVariable(f"trucks_{r}", lowBound=0, cat="Integer")
        idx = [i for i in S if prob.region[i] == r]
        m += pulp.lpSum(a[i] for i in idx) <= p.truck_capacity * n_tr
        obj -= p.truck_cost * n_tr
    m += obj
    _solve(m, time_limit=120)
    return np.array([v.value() or 0.0 for v in a])
