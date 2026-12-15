# Alocação de estoque CD → lojas: solver exato vs algoritmo genético

> **Quando o algoritmo genético (GA) ganha de um solver de otimização, e quando não ganha?**
> Uma prova de conceito didática, em Python, que sobe a complexidade do problema em 4 níveis
> e mede onde cada técnica vence.

![Escada de complexidade](results/escada_de_complexidade.png)

> ⚠️ **Projeto independente e educacional.** Não usa dados de nenhuma empresa. As **vendas são
> reais**, do dataset público *Favorita* (Kaggle, 54 lojas do Equador), mas o dataset não traz custo,
> margem, estoque, frete nem gôndola: **esses são premissas simuladas**. Os números mostram o
> comportamento dos métodos, **não** o lucro real de uma rede de supermercados.

---

## O problema, em linguagem simples

Um centro de distribuição (CD) tem um estoque limitado. Cada loja vende uma quantidade diferente,
fica a uma distância diferente (frete) e tem uma prateleira de tamanho diferente. **Quanto enviar a
cada loja para maximizar o lucro?**

Enviar de menos perde vendas. Enviar de mais gasta frete e produto que pode ser liquidado ou
estragar. O caminho para responder tem duas partes:

1. **Prever** quanto cada loja vai vender (`etapa_1`).
2. **Otimizar** a distribuição, comparando um **solver** (matemática exata) com um **GA**
   (busca inspirada na evolução) (`etapas 2 a 4`).

## A escada de complexidade

Cada nível adiciona uma dificuldade ao anterior:

| Nível | O que muda | Quem vence | Por quê |
|---|---|---|---|
| **1** Linear puro | Demanda conhecida; custo de produto + frete | **Solver** | É Programação Linear: o solver acha o ótimo *provado* |
| **2** + caminhões e gôndola | Nº **inteiro** de caminhões (custo em degraus), limite de prateleira | **Solver** | Vira MILP (linear inteira mista); o solver ainda é exato |
| **3** + incerteza | A demanda é aleatória (simulação Monte Carlo) | **GA > solver "da média"**, mas **GA ≈ solver estocástico** | Quem ignora o risco perde; quem modela cenários empata |
| **4** + regras de negócio | Validade dia a dia, liquidação, "efeito vitrine", multa contratual | **GA** | Regras não lineares: o GA só precisa de um simulador |

> 💡 Sobre o termo: o solver faz **programação linear**, não "regressão linear". A regressão ajusta
> uma reta a dados; a programação linear escolhe valores que maximizam um objetivo respeitando
> restrições. Veja [`docs/01_conceitos.md`](docs/01_conceitos.md).

## Resultados (vendas reais do Favorita, 54 lojas, família `GROCERY I`)

Previsão de demanda (7 dias, validação): erro (WAPE) de **16,3%** no baseline ingênuo contra
**11,1%** no LightGBM.

Lucro médio por ciclo de 7 dias, em unidades monetárias simuladas. Os níveis 3 e 4 são avaliados em
**3.000 cenários inéditos**, que nenhum método viu durante a otimização. O GA é a média de 3
execuções com sementes diferentes.

| Cenário | Solver | Solver estocástico | GA | GA vs solver | GA vs estocástico |
|---|---:|---:|---:|---:|---:|
| N1 Linear puro | 5.575.833 | — | 5.556.841 | −0,34% | — |
| N2 + caminhões inteiros + gôndola | 5.326.753 | — | 5.313.162 | −0,26% | — |
| N3 incerteza σ×1 | 5.142.427 | 5.222.829 | 5.214.781 | +1,41% | −0,15% |
| N3 incerteza σ×4 | 4.232.353 | 4.368.191 | 4.364.400 | +3,12% | −0,09% |
| N3 incerteza σ×8 | 2.898.495 | 3.234.140 | 3.232.568 | +11,53% | −0,05% |
| N4 regras de negócio (σ×4) | 2.308.227 | — | 2.425.292 | +5,07% | — |

### Como ler isso, sem exagero

- **Níveis 1 e 2:** o solver vence, como esperado. O GA fica a ~0,3% do ótimo e "redescobre"
  sozinho a estratégia do solver (veja `results/alocacao_nivel2.png`).
- **Nível 3:** o GA supera o solver que usa a **demanda média** (de +1,4% a +11,5%, crescendo com a
  incerteza). **Mas** um *solver estocástico* (SAA), que coloca os mesmos 200 cenários dentro do
  MILP, fica **ligeiramente à frente** do GA (0,05% a 0,15%). Ou seja: o GA venceu quem ignora o
  risco, não quem o modela.
- **Nível 4:** o GA vence o melhor modelo linear que consegui escrever (+5,07%). Ele também envia
  menos unidades (≈951 mil contra ≈1,10 milhão) e usa menos caminhões (96 contra 112).
  Ainda é possível, em teoria, modelar multa e efeito vitrine num MILP com binários por cenário e
  linearização por partes, mas o esforço de modelagem e o tempo de solução crescem muito.
  O GA troca a prova de otimalidade por **flexibilidade**: basta ter um simulador.
- **O que explica a vantagem do N4?** A ablação (`extra_ablacao_regras.py`) liga e desliga as regras:

  | Variante do nível 4 | GA vs solver |
  |---|---:|
  | só incerteza + validade/liquidação | +2,41% |
  | + efeito vitrine | +5,42% |
  | + multa contratual | +2,23% |
  | tudo | +5,07% |

  Mesmo sem as regras não lineares o GA ganha ~2,4% (incerteza e dinâmica diária). O efeito vitrine
  amplia a vantagem; a multa, neste cenário, não ajuda o GA.
- Rodando com dados sintéticos (o modo padrão, sem `--real`), o quadro é o mesmo, com diferenças
  menores no nível 3: lá o GA empata com o solver estocástico.

### Limitações (leia antes de citar os números)

- A incerteza usada nos cenários vem do erro de previsão do modelo, que pode ser menor ou maior
  que a incerteza real de uma rede (por isso o parâmetro `sigma_mult`).
- Custos, frete, gôndola, validade, vitrine e multa são **inventados** e ilustrativos. Mudar os
  parâmetros em `src/problem.py` muda os números (não o raciocínio).
- Uma única família de produtos (`GROCERY I`); perecíveis como `PRODUCE` e `DAIRY` não foram testados.
- O solver do nível 4 recebe a melhor modelagem *linear* que escrevi; um especialista poderia
  construir um modelo mais forte.

## Como rodar

Requer Python 3.10+.

```bash
# 1) (opcional) ambiente virtual
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/macOS: source .venv/bin/activate)

# 2) dependências
pip install -r requirements.txt

# 3) as etapas, em ordem
python etapa_1_previsao.py          # prevê a demanda por loja
python etapa_2_solver_vence.py      # níveis 1 e 2
python etapa_3_ga_se_destaca.py     # níveis 3 e 4 (≈1 a 4 minutos)
python etapa_4_resumo_final.py      # gráfico e tabela finais
python extra_ablacao_regras.py      # (opcional, ≈2 a 10 min) o que explica a vantagem no nível 4
```

Os resultados (CSV e PNG) ficam em `results/`.

### Com os dados reais (Favorita)

1. Baixe *Store Sales – Time Series Forecasting* no Kaggle (precisa aceitar as regras da competição).
2. Extraia o `train.csv` em `data/raw/`.
3. Rode cada etapa com `--real`, por exemplo `python etapa_1_previsao.py --real`.
   (Os resultados em `results/` foram gerados assim.)

## Estrutura

```
├── etapa_1_previsao.py          Prever a demanda (LightGBM vs baseline ingênuo)
├── etapa_2_solver_vence.py      Níveis 1 e 2: o solver vence
├── etapa_3_ga_se_destaca.py     Níveis 3 e 4: o GA se destaca
├── etapa_4_resumo_final.py      Resumo: a escada de complexidade
├── extra_ablacao_regras.py      Extra: o que explica a vantagem no nível 4
├── src/
│   ├── data.py                  Dados sintéticos ou Favorita real
│   ├── forecast.py              Previsão de demanda
│   ├── problem.py               O problema e os 4 avaliadores de lucro (leia este!)
│   ├── solver.py                Solvers exatos (PuLP): LP, MILP e SAA
│   ├── ga.py                    Algoritmo genético (numpy puro, comentado passo a passo)
│   ├── graficos.py              Gráficos
│   └── pipeline.py              Funções de apoio das etapas
├── docs/
│   ├── 01_conceitos.md          Glossário didático (LP, MILP, GA, Monte Carlo, SAA...)
│   └── 02_roteiro_post_linkedin.md
└── results/                     Saídas geradas (CSV e PNG)
```

**Sugestão de leitura para aprender:** `docs/01_conceitos.md` → `src/problem.py` →
`src/ga.py` → `src/solver.py` → as etapas na ordem.

## Próximos passos

- Rodar outras famílias (perecíveis como `PRODUCE` e `DAIRY`).
- Calibrar a incerteza com erros reais de previsão (correlacionados por promoção e feriado).
- Escrever o nível 4 como MILP estocástico (binários de multa) e comparar com o GA.
- Painel interativo (Streamlit) com sliders de estoque e incerteza.

## Licença

MIT. Veja [`LICENSE`](LICENSE).
