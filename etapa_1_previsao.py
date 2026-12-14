"""ETAPA 1 — Prever a demanda de cada loja.

Antes de otimizar a distribuição, precisamos saber QUANTO cada loja deve vender.
Aqui treinamos um modelo (LightGBM) e comparamos com um baseline bem simples.
A saída (demanda média e incerteza por loja) é a ENTRADA das etapas seguintes.

Rodar:   python etapa_1_previsao.py            (dados sintéticos, sem baixar nada)
         python etapa_1_previsao.py --real     (usa data/raw/train.csv do Kaggle)
"""
from src.graficos import grafico_previsao
from src.pipeline import RESULTADOS, carregar_previsao, ler_args

args = ler_args()
print(f"Carregando dados ({'REAIS - Favorita' if args.real else 'SINTÉTICOS'}) e treinando o modelo...")
fc = carregar_previsao(args.real, args.familia)

print(f"\nFamília de produtos: {args.familia} | {len(fc.per_store)} lojas")
print("\nErro percentual ponderado (WAPE) na validação — quanto MENOR, melhor:")
print(f"  baseline ingênuo (vendeu há 7 dias, vende de novo): {fc.metrics['wape_baseline_ingenuo']:.1%}")
print(f"  LightGBM                                         : {fc.metrics['wape_lightgbm']:.1%}")

print("\nSaída para a otimização (próximos 7 dias):")
print("  mean_demand = demanda média prevista (unidades)")
print("  sigma       = incerteza da previsão (desvio-padrão, unidades)")
print(fc.per_store.head(5).round(1).to_string(index=False))

RESULTADOS.mkdir(exist_ok=True)
fc.per_store.to_csv(RESULTADOS / "previsao_por_loja.csv", index=False)
grafico_previsao(fc.val_preds, RESULTADOS / "previsao_vs_real.png")
print("\nSalvos: results/previsao_por_loja.csv e results/previsao_vs_real.png")
print("Próximo passo: python etapa_2_solver_vence.py")
