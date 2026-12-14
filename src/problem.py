"""O problema de alocação CD -> lojas e os QUATRO níveis de complexidade.

Pergunta: o CD tem um estoque limitado. Quanto enviar a cada loja para maximizar o lucro?

Cada nível adiciona uma dificuldade e tem seu próprio "avaliador de lucro":

  Nível 1  Linear puro .............. demanda conhecida; só custo de frete/produto
  Nível 2  + Caminhões e gôndola .... número INTEIRO de caminhões; limite de prateleira
  Nível 3  + Incerteza de demanda ... a demanda é uma variável aleatória (Monte Carlo)
  Nível 4  + Regras de negócio ...... validade dia a dia, "efeito vitrine" e multa contratual

ATENÇÃO: custos, preços, frete, gôndola, validade e multa são PREMISSAS SIMULADAS.
O dataset (Favorita) só tem vendas e promoções. Os resultados mostram o comportamento
dos métodos, NÃO o lucro real de uma rede de supermercados.

Contabilidade (por ciclo de reposição):
    lucro = receita - (custo do produto + frete) * unidades enviadas - caminhões - multas
Unidades NÃO enviadas ficam no CD (sem perda). Enviadas e não vendidas perdem o custo.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Params:
    # --- economia
    price: float = 10.0            # preço cheio por unidade
    cost: float = 6.0              # custo do produto por unidade
    # --- logística (níveis 2+)
    truck_capacity: float = 10_000  # unidades por caminhão
    truck_cost: float = 1_500.0     # custo fixo por caminhão
    n_regions: int = 4              # lojas agrupadas por região (rota)
    # --- sobras (níveis 3+)
    markdown_price: float = 0.40    # liquidação a 40% do preço
    markdown_cap: float = 0.05      # nível 3: sobra liquidável <= 5% da demanda média
    # --- regras de negócio (nível 4)
    days: int = 7                   # dias do ciclo
    shelf_life_days: int = 8        # validade do produto ao sair do CD
    markdown_days: int = 2          # nos 2 últimos dias de validade, vende com desconto
    vitrine_gain: float = 0.5       # "efeito vitrine": mais produto exposto, mais demanda
    fill_target: float = 0.90       # contrato: atender >= 90% da demanda da loja...
    fill_penalty: float = 1_500.0   # ...senão paga multa por loja/ciclo
    # --- cenário
    stock_ratio: float = 0.95       # estoque do CD = 95% da demanda média total (escassez)
    sigma_mult: float = 1.0         # multiplica a incerteza da previsão (ver docs)
    seed: int = 7


@dataclass
class Problem:
    stores: pd.DataFrame
    stock: float
    p: Params = field(default_factory=Params)

    n = property(lambda s: len(s.stores))
    mean = property(lambda s: s.stores["mean_demand"].to_numpy())
    sigma = property(lambda s: s.stores["sigma"].to_numpy())
    freight = property(lambda s: s.stores["freight"].to_numpy())
    shelf = property(lambda s: s.stores["shelf_cap"].to_numpy())
    region = property(lambda s: s.stores["region"].to_numpy())
    life = property(lambda s: s.stores["life_days"].to_numpy())


def build_problem(forecast: pd.DataFrame, p: Params | None = None) -> Problem:
    """Junta a previsão (dado real/sintético) com atributos logísticos SIMULADOS por loja."""
    p = p or Params()
    rng = np.random.default_rng(p.seed)
    s = forecast[forecast["mean_demand"] > 1].copy().reset_index(drop=True)  # ignora lojas sem vendas
    n = len(s)
    s["freight"] = rng.uniform(0.10, 0.80, n)                       # frete por unidade (distância)
    s["shelf_cap"] = s["mean_demand"] * rng.uniform(0.85, 1.25, n)  # espaço de gôndola
    s["region"] = s["store_nbr"].astype(int) % p.n_regions
    lead = np.digitize(s["freight"], [0.30, 0.50, 0.70])            # 0..3 dias de transporte
    s["life_days"] = p.shelf_life_days - lead                       # validade restante na chegada
    s["sigma"] = s["sigma"] * p.sigma_mult
    return Problem(s, stock=p.stock_ratio * float(s["mean_demand"].sum()), p=p)


# ------------------------------------------------------------------ cenários aleatórios
def sample_demand(prob: Problem, k: int, seed: int) -> np.ndarray:
    """k cenários de demanda total do ciclo, formato (K, lojas). Gamma: média = previsão."""
    rng = np.random.default_rng(seed)
    m, sd = prob.mean, np.maximum(prob.sigma, 1e-6)
    return rng.gamma((m / sd) ** 2, sd**2 / m, size=(k, prob.n))


def sample_daily_demand(prob: Problem, k: int, seed: int) -> np.ndarray:
    """Igual à anterior, mas dividida em dias: formato (K, lojas, dias). Soma dos dias = total."""
    total = sample_demand(prob, k, seed)
    w = np.array([0.85, 0.9, 0.95, 1.0, 1.1, 1.3, 1.2])[: prob.p.days]
    shares = np.random.default_rng(seed + 1).dirichlet(60 * w / w.sum(), size=(k, prob.n))
    return total[..., None] * shares


# ------------------------------------------------------------------ avaliadores de lucro
# Todos aceitam A com formato (P, lojas) [P alocações candidatas de uma vez] ou (lojas,)
# e devolvem um vetor (P,) de lucros. Assim o GA avalia a população inteira de uma vez.
def _trucks(A: np.ndarray, prob: Problem) -> np.ndarray:
    """Caminhões = soma, por região, de ceil(carga / capacidade). É uma função DEGRAU."""
    t = np.zeros(A.shape[0])
    for r in range(prob.p.n_regions):
        t += np.ceil(A[:, prob.region == r].sum(1) / prob.p.truck_capacity - 1e-6)
    return t


def profit_nivel1(A: np.ndarray, prob: Problem) -> np.ndarray:
    """NÍVEL 1 — linear. Demanda = previsão (certa). Vende min(enviado, demanda)."""
    A = np.atleast_2d(A)
    p = prob.p
    sold = np.minimum(A, prob.mean)
    return p.price * sold.sum(1) - ((p.cost + prob.freight) * A).sum(1)


def profit_nivel2(A: np.ndarray, prob: Problem) -> np.ndarray:
    """NÍVEL 2 — + gôndola (só vende o que cabe) e caminhões inteiros (custo em degraus)."""
    A = np.atleast_2d(A)
    p = prob.p
    sold = np.minimum(np.minimum(A, prob.shelf), prob.mean)
    return (p.price * sold.sum(1) - ((p.cost + prob.freight) * A).sum(1)
            - _trucks(A, prob) * p.truck_cost)


def profit_nivel3(A: np.ndarray, prob: Problem, D: np.ndarray) -> np.ndarray:
    """NÍVEL 3 — + demanda incerta. Média do lucro sobre K cenários D (K, lojas).
    Sobra pode ser liquidada (até um teto); o resto é perdido."""
    A = np.atleast_2d(A)
    p = prob.p
    a, d = A[:, None, :], D[None, :, :]
    sold = np.minimum(np.minimum(a, prob.shelf), d)
    left = a - sold
    sold_md = np.minimum(left, p.markdown_cap * prob.mean)
    revenue = p.price * sold + p.markdown_price * p.price * sold_md
    var_cost = (p.cost + prob.freight) * a
    return (revenue - var_cost).sum(2).mean(1) - _trucks(A, prob) * p.truck_cost


def profit_nivel4(A: np.ndarray, prob: Problem, Dd: np.ndarray) -> np.ndarray:
    """NÍVEL 4 — + regras de negócio, simuladas dia a dia (Dd: cenários (K, lojas, dias)):
      * VALIDADE: o produto vence; dias depois da validade restante não vendem nada.
      * LIQUIDAÇÃO: nos últimos `markdown_days` dias de validade o preço cai.
      * EFEITO VITRINE: mais produto exposto => mais demanda (função raiz: não linear).
      * MULTA: se a loja atende menos que `fill_target` da demanda, paga multa fixa
        (função DEGRAU por cenário e por loja).
    É uma 'caixa-preta': o GA só precisa chamar esta função; um solver precisaria que
    cada regra fosse reescrita como equações lineares."""
    A = np.atleast_2d(A)
    p = prob.p
    T = Dd.shape[2]
    t = np.arange(T)
    shown = np.minimum(A, prob.shelf)                                   # (P,S)
    mult = 1 + p.vitrine_gain * (np.sqrt(shown / prob.mean) - 1)        # (P,S)
    alive = t[None, :] < prob.life[:, None]                             # (S,T) ainda não venceu
    d = Dd[None] * alive[None, None] * mult[:, None, :, None]           # (P,K,S,T)
    cum_dem = np.cumsum(d, axis=3)
    cum_sold = np.minimum(cum_dem, shown[:, None, :, None])             # vende até acabar a gôndola
    sold_t = np.diff(cum_sold, axis=3, prepend=0.0)                     # vendas de cada dia
    in_md = t[None, :] >= (prob.life - p.markdown_days)[:, None]        # (S,T) dias de liquidação
    price_t = p.price * np.where(in_md, p.markdown_price, 1.0)
    revenue = (sold_t * price_t[None, None]).sum(3)                     # (P,K,S)
    fill = cum_sold[..., -1] / np.maximum(cum_dem[..., -1], 1e-9)
    fine = np.where(fill < p.fill_target, p.fill_penalty, 0.0)
    var_cost = (p.cost + prob.freight) * A
    profit = (revenue - fine - var_cost[:, None, :]).sum(2).mean(1)
    return profit - _trucks(A, prob) * p.truck_cost


def kpis_nivel3(a: np.ndarray, prob: Problem, D: np.ndarray) -> dict:
    """Indicadores operacionais de UMA alocação no nível 3."""
    p = prob.p
    sold = np.minimum(np.minimum(a, prob.shelf), D)
    left = a - sold
    sold_md = np.minimum(left, p.markdown_cap * prob.mean)
    return {
        "atendimento": float(sold.sum() / D.sum()),            # % da demanda atendida
        "desperdicio_un": float((left - sold_md).sum(1).mean()),  # unidades perdidas por ciclo
        "caminhoes": int(_trucks(np.atleast_2d(a), prob)[0]),
    }
