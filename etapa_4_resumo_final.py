"""ETAPA 4 — Resumo final: a escada de complexidade num único gráfico.

Lê os resultados salvos pelas etapas 2 e 3 (pasta results/) e monta:
  * results/escada_de_complexidade.png  (a figura para o post)
  * results/RESUMO.md                   (tabela pronta para colar no README)

Rodar:   python etapa_4_resumo_final.py   (depois das etapas 2 e 3)
"""
import pandas as pd

from src.graficos import grafico_escada
from src.pipeline import RESULTADOS

try:
    df = pd.concat([pd.read_csv(RESULTADOS / f"{n}.csv") for n in ("nivel_1_2", "nivel_3", "nivel_4")])
except FileNotFoundError:
    raise SystemExit("Rode antes: python etapa_2_solver_vence.py e python etapa_3_ga_se_destaca.py")

ROTULOS = {
    "N1 Linear puro": "N1\nLinear puro",
    "N2 +caminhões inteiros +gôndola": "N2\n+caminhões\n+gôndola",
    "N3 incerteza σ×1": "N3\nincerteza σ×1",
    "N3 incerteza σ×4": "N3\nincerteza σ×4",
    "N3 incerteza σ×8": "N3\nincerteza σ×8",
    "N4 regras de negócio (σ×4)": "N4\n+regras de\nnegócio",
}

linhas = []
for cenario, g in df.groupby("cenario", sort=False):
    v = g.set_index("metodo")["lucro"]
    est = v.get("solver_estocastico")
    linhas.append({
        "cenario": cenario,
        "rotulo": ROTULOS.get(cenario, cenario),
        "solver": v["solver"],
        "solver_estocastico": est,
        "ga": v["ga"],
        "ga_vs_solver": 100 * (v["ga"] / v["solver"] - 1),
        "ga_vs_estocastico": 100 * (v["ga"] / est - 1) if est is not None and pd.notna(est) else float("nan"),
    })
res = pd.DataFrame(linhas)
grafico_escada(res, RESULTADOS / "escada_de_complexidade.png")

md = ["| Cenário | Solver | Solver estocástico | GA | GA vs solver | GA vs estocástico |",
      "|---|---:|---:|---:|---:|---:|"]
for _, r in res.iterrows():
    est = f"{r.solver_estocastico:,.0f}" if pd.notna(r.solver_estocastico) else "—"
    ve = f"{r.ga_vs_estocastico:+.2f}%" if pd.notna(r.ga_vs_estocastico) else "—"
    md.append(f"| {r.cenario} | {r.solver:,.0f} | {est} | {r.ga:,.0f} | {r.ga_vs_solver:+.2f}% | {ve} |")
(RESULTADOS / "RESUMO.md").write_text("\n".join(md) + "\n", encoding="utf-8")

print("\n".join(md))
print("\nSalvos: results/escada_de_complexidade.png e results/RESUMO.md")
