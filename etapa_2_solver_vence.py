"""ETAPA 2 — Níveis 1 e 2: aqui o SOLVER vence (ou empata).

O problema: o CD tem estoque limitado; quanto enviar a cada loja para maximizar o lucro?

NÍVEL 1 — Linear puro: a demanda é conhecida, só há custo de produto + frete.
          É um problema de Programação Linear (LP). O solver acha o ótimo PROVADO.
NÍVEL 2 — + caminhões (número INTEIRO, custo em degraus) e limite de gôndola.
          Vira Programação Linear Inteira Mista (MILP). O solver ainda resolve exato.

O GA recebe o mesmo problema, mas NÃO conhece a fórmula: só sabe a "nota" (lucro) de cada
tentativa. Ele chega perto, mas não passa do solver — e isso é o esperado!
Lição: se o problema cabe em equações lineares, use um solver.

Rodar:   python etapa_2_solver_vence.py   [--real]
"""
import time

import numpy as np

from src.graficos import grafico_alocacao
from src.pipeline import RESULTADOS, carregar_previsao, ler_args, montar_problema, rodar_ga, salvar_resultado
from src.problem import profit_nivel1, profit_nivel2
from src.solver import solve_lp, solve_milp

args = ler_args()
fc = carregar_previsao(args.real, args.familia)
prob = montar_problema(fc)  # estoque do CD = 95% da demanda total (escassez)
print(f"{prob.n} lojas | demanda média total {prob.mean.sum():,.0f} un | estoque do CD {prob.stock:,.0f} un")

linhas = []


def comparar(rotulo: str, nivel: int, solver_fn, fitness, ub: np.ndarray, avaliar) -> dict:
    # --- Solver exato
    t0 = time.time()
    a_solver = solver_fn(prob)
    t_solver = time.time() - t0
    lucro_solver = float(avaliar(a_solver, prob)[0])
    # --- Algoritmo genético (3 execuções com sementes diferentes)
    allocs, hists, t_ga = rodar_ga(prob, fitness, ub)
    lucros_ga = [float(avaliar(a, prob)[0]) for a in allocs]
    ga = float(np.mean(lucros_ga))
    gap = ga / lucro_solver - 1

    print(f"\n=== {rotulo} ===")
    print(f"  Solver (PuLP/CBC) : lucro {lucro_solver:>10,.0f} | {t_solver:5.2f}s | ótimo PROVADO")
    print(f"  GA (média de 3)   : lucro {ga:>10,.0f} | {t_ga / 3:5.2f}s cada | {gap:+.2%} vs solver")
    linhas.append(dict(nivel=nivel, cenario=rotulo, metodo="solver", lucro=lucro_solver,
                       lucro_min=lucro_solver, lucro_max=lucro_solver, tempo_s=t_solver))
    linhas.append(dict(nivel=nivel, cenario=rotulo, metodo="ga", lucro=ga,
                       lucro_min=min(lucros_ga), lucro_max=max(lucros_ga), tempo_s=t_ga / 3))
    return {"Solver": a_solver, "GA": allocs[int(np.argmax(lucros_ga))]}


# ------------------------------------------------------------------ NÍVEL 1
comparar("N1 Linear puro", 1, solve_lp,
         lambda A: profit_nivel1(A, prob), ub=1.5 * prob.mean, avaliar=profit_nivel1)

# ------------------------------------------------------------------ NÍVEL 2
aloc2 = comparar("N2 +caminhões inteiros +gôndola", 2, solve_milp,
                 lambda A: profit_nivel2(A, prob), ub=prob.shelf, avaliar=profit_nivel2)

salvar_resultado(linhas, "nivel_1_2")
grafico_alocacao(prob, aloc2, "Nível 2: quanto cada método envia a cada loja (% da demanda média)",
                 RESULTADOS / "alocacao_nivel2.png")

print("""
O QUE OBSERVAR
  * O solver acha o ótimo em milissegundos e PROVA que não existe nada melhor.
  * O GA chega muito perto (diferença pequena), mas nunca tem certeza de ter achado o melhor.
  * Mesmo com caminhões inteiros (nível 2), o solver continua exato: MILP não é 'só linear'.
  * No gráfico results/alocacao_nivel2.png as barras quase coincidem: o GA redescobriu, sozinho,
    a estratégia do solver (enviar a cada loja o que ela vende e que cabe na gôndola).
Próximo passo: python etapa_3_ga_se_destaca.py
""")
