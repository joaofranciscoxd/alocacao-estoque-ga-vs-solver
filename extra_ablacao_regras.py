"""EXTRA — O que explica a vantagem do GA no nível 4? (ablação das regras)

Na etapa 3, o nível 4 mistura várias coisas: incerteza, venda dia a dia com validade e
liquidação, efeito vitrine e multa. Para não atribuir o mérito à regra errada, rodamos o
mesmo experimento LIGANDO e DESLIGANDO as duas regras não lineares:
    * efeito vitrine (vitrine_gain)
    * multa por atendimento baixo (fill_penalty)
Em cada variante o solver recebe a mesma modelagem linear; o GA otimiza o simulador.

Rodar:   python extra_ablacao_regras.py   [--real]      (leva ~2 minutos)
"""
import numpy as np

from src.pipeline import carregar_previsao, ler_args, montar_problema, rodar_ga, salvar_resultado
from src.problem import profit_nivel4, sample_daily_demand
from src.solver import solve_milp

args = ler_args()
fc = carregar_previsao(args.real, args.familia)

VARIANTES = [
    ("só incerteza + validade/liquidação", dict(vitrine_gain=0.0, fill_penalty=0.0)),
    ("+ efeito vitrine", dict(fill_penalty=0.0)),
    ("+ multa contratual", dict(vitrine_gain=0.0)),
    ("tudo (nível 4 completo)", dict()),
]

linhas = []
print(f"{'variante':<38} {'solver':>10} {'GA':>10} {'GA vs solver':>13}")
for nome, kw in VARIANTES:
    prob = montar_problema(fc, sigma_mult=4, **kw)
    p, T = prob.p, prob.p.days
    D_treino = sample_daily_demand(prob, 120, seed=1)
    D_teste = sample_daily_demand(prob, 3000, seed=999)
    avalia = lambda a: float(profit_nivel4(a, prob, D_teste)[0])

    W = np.minimum(prob.life, T)
    dias_md = np.maximum(0, W - np.maximum(prob.life - p.markdown_days, 0))
    a_solver = solve_milp(prob, demand=prob.mean * (W - dias_md) / T, md_demand=prob.mean * dias_md / T,
                          md_price=np.full(prob.n, p.price * p.markdown_price))
    allocs, _, _ = rodar_ga(prob, lambda A: profit_nivel4(A, prob, D_treino), prob.shelf)
    l_s, l_g = avalia(a_solver), float(np.mean([avalia(a) for a in allocs]))
    print(f"{nome:<38} {l_s:>10,.0f} {l_g:>10,.0f} {l_g / l_s - 1:>+13.2%}", flush=True)
    linhas.append(dict(variante=nome, solver=l_s, ga=l_g, ga_vs_solver_pct=100 * (l_g / l_s - 1)))

salvar_resultado(linhas, "ablacao_nivel4")
print("\nSalvo: results/ablacao_nivel4.csv")
