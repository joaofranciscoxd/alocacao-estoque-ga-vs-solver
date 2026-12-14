"""ETAPA 3 — Níveis 3 e 4: a complexidade cresce e o GA se destaca.

NÍVEL 3 — + INCERTEZA: a demanda real pode ser maior ou menor que a prevista.
   Testamos três graus de incerteza (σ×1, ×4 e ×8; veja docs/01_conceitos.md).
   Competidores:
     * Proporcional ........ divide o estoque na proporção da demanda (sem otimizar)
     * Solver (média) ...... o MILP da etapa 2, que acredita na demanda média
     * Solver estocástico .. MILP com 200 cenários dentro (SAA): o adversário forte
     * GA .................. otimiza o lucro MÉDIO sobre os mesmos 200 cenários

NÍVEL 4 — + REGRAS DE NEGÓCIO simuladas dia a dia: validade, liquidação nos últimos dias,
   "efeito vitrine" (mais produto exposto vende mais; função raiz) e multa contratual se
   a loja atender menos de 90% da demanda (função degrau). O solver recebe a MELHOR
   modelagem linear possível de validade e liquidação (ver código), mas não enxerga a
   incerteza, o efeito vitrine nem a multa. O GA só precisa do simulador.
   (Para saber o quanto cada regra pesa: python extra_ablacao_regras.py)

IMPORTANTE: todos são avaliados em 3.000 cenários INÉDITOS (nunca vistos na otimização),
para não premiar quem apenas decorou os cenários de treino.

Rodar:   python etapa_3_ga_se_destaca.py   [--real]      (leva ~1 minuto)
"""
import time

import numpy as np

from src.graficos import grafico_alocacao, grafico_convergencia
from src.pipeline import RESULTADOS, carregar_previsao, ler_args, montar_problema, rodar_ga, salvar_resultado
from src.problem import (kpis_nivel3, profit_nivel3, profit_nivel4, sample_daily_demand,
                         sample_demand)
from src.solver import solve_milp, solve_saa

args = ler_args()
fc = carregar_previsao(args.real, args.familia)
K_TREINO, K_TESTE = 200, 3000
linhas3, linhas4 = [], []


def linha(lista, nivel, cenario, metodo, lucros, tempo):
    lucros = np.atleast_1d(lucros)
    lista.append(dict(nivel=nivel, cenario=cenario, metodo=metodo, lucro=float(np.mean(lucros)),
                      lucro_min=float(lucros.min()), lucro_max=float(lucros.max()), tempo_s=tempo))


# ====================================================================== NÍVEL 3
for mult in (1, 4, 8):
    cenario = f"N3 incerteza σ×{mult}"
    prob = montar_problema(fc, sigma_mult=mult)
    D_treino = sample_demand(prob, K_TREINO, seed=1)    # o que os otimizadores enxergam
    D_teste = sample_demand(prob, K_TESTE, seed=999)    # o que NINGUÉM viu
    avalia = lambda a: float(profit_nivel3(a, prob, D_teste)[0])

    a_prop = prob.mean / prob.mean.sum() * prob.stock
    t0 = time.time(); a_det = solve_milp(prob); t_det = time.time() - t0
    t0 = time.time(); a_saa = solve_saa(prob, D_treino); t_saa = time.time() - t0
    allocs, hists, t_ga = rodar_ga(prob, lambda A: profit_nivel3(A, prob, D_treino), prob.shelf)
    l_ga = [avalia(a) for a in allocs]

    linha(linhas3, 3, cenario, "proporcional", avalia(a_prop), 0.0)
    linha(linhas3, 3, cenario, "solver", avalia(a_det), t_det)
    linha(linhas3, 3, cenario, "solver_estocastico", avalia(a_saa), t_saa)
    linha(linhas3, 3, cenario, "ga", l_ga, t_ga / 3)

    print(f"\n=== {cenario} (lucro médio em {K_TESTE} cenários inéditos) ===")
    for nome, v, t in (("Proporcional", avalia(a_prop), 0), ("Solver (média)", avalia(a_det), t_det),
                       ("Solver estocástico", avalia(a_saa), t_saa), ("GA (média de 3)", np.mean(l_ga), t_ga / 3)):
        print(f"  {nome:<20} {v:>10,.0f}   ({v / avalia(a_det) - 1:+.2%} vs solver média) | {t:5.1f}s")
    if mult == 4:
        k = {"Solver (média)": a_det, "GA": allocs[int(np.argmax(l_ga))]}
        for nome, a in k.items():
            print(f"    {nome:<15} KPIs: {kpis_nivel3(a, prob, D_teste)}")
        grafico_alocacao(prob, {"Solver": a_det, "Solver estocástico": a_saa, "GA": allocs[int(np.argmax(l_ga))]},
                         "Nível 3 (σ×4): quanto cada método envia a cada loja (% da demanda média)",
                         RESULTADOS / "alocacao_nivel3.png")
        grafico_convergencia(hists, "Nível 3: o GA 'aprendendo' ao longo das gerações",
                             RESULTADOS / "convergencia_ga_nivel3.png")

salvar_resultado(linhas3, "nivel_3")

# ====================================================================== NÍVEL 4
cenario = "N4 regras de negócio (σ×4)"
prob = montar_problema(fc, sigma_mult=4)
p, T = prob.p, prob.p.days
Dd_treino = sample_daily_demand(prob, 120, seed=1)
Dd_teste = sample_daily_demand(prob, K_TESTE, seed=999)
avalia = lambda a: float(profit_nivel4(a, prob, Dd_teste)[0])

# A MELHOR modelagem linear que um analista faria para as regras de validade/liquidação:
#   - janela de venda W = dias de validade restantes (limitada ao ciclo)
#   - demanda a preço cheio  = média * (dias antes da liquidação) / T
#   - demanda em liquidação  = média * (dias de liquidação) / T, a 40% do preço
W = np.minimum(prob.life, T)
dias_md = np.maximum(0, W - np.maximum(prob.life - p.markdown_days, 0))
a_prop = prob.mean / prob.mean.sum() * prob.stock
a_det = solve_milp(prob, demand=prob.mean * (W - dias_md) / T, md_demand=prob.mean * dias_md / T,
                   md_price=np.full(prob.n, p.price * p.markdown_price))
allocs, hists, t_ga = rodar_ga(prob, lambda A: profit_nivel4(A, prob, Dd_treino), prob.shelf)
l_ga = [avalia(a) for a in allocs]
linha(linhas4, 4, cenario, "proporcional", avalia(a_prop), 0.0)
linha(linhas4, 4, cenario, "solver", avalia(a_det), 0.0)
linha(linhas4, 4, cenario, "ga", l_ga, t_ga / 3)

print(f"\n=== {cenario} (lucro médio em {K_TESTE} cenários inéditos) ===")
for nome, v in (("Proporcional", avalia(a_prop)), ("Solver (melhor modelo linear)", avalia(a_det)),
                ("GA (média de 3)", np.mean(l_ga))):
    print(f"  {nome:<30} {v:>10,.0f}   ({v / avalia(a_det) - 1:+.2%} vs solver)")
from src.problem import _trucks
print(f"  unidades enviadas: solver {a_det.sum():,.0f} | GA {np.mean([a.sum() for a in allocs]):,.0f} | estoque do CD {prob.stock:,.0f}")
print(f"  caminhões: solver {int(_trucks(a_det[None], prob)[0])} | GA {np.mean([_trucks(a[None], prob)[0] for a in allocs]):.0f}")
salvar_resultado(linhas4, "nivel_4")
grafico_alocacao(prob, {"Solver": a_det, "GA": allocs[int(np.argmax(l_ga))]},
                 "Nível 4: quanto cada método envia a cada loja (% da demanda média)",
                 RESULTADOS / "alocacao_nivel4.png")

print("""
O QUE OBSERVAR
  * Nível 3: o solver que acredita na demanda MÉDIA perde, e perde mais quanto maior a incerteza.
    O GA, que otimiza o lucro sobre cenários, ganha dele. MAS o solver estocástico (SAA) empata
    com o GA: se você consegue escrever o problema como MILP com cenários, o solver ainda serve.
  * Nível 4: validade dia a dia + liquidação + efeito vitrine + multa. O GA vence o melhor solver
    linear. Parte da vantagem vem da incerteza e da dinâmica diária; parte vem das regras não
    lineares (veja extra_ablacao_regras.py). Note também que o GA envia MENOS unidades e usa
    menos caminhões que o solver (compare os números impressos acima).
  * Honestidade: é POSSÍVEL modelar multa com variáveis binárias por cenário e linearizar o efeito
    vitrine por partes, mas o esforço de modelagem e o tempo de solução crescem muito. O GA troca
    a prova de otimalidade por flexibilidade: basta ter um simulador.
Próximo passo: python etapa_4_resumo_final.py
""")
