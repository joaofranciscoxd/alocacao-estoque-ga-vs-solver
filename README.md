# Alocação de estoque CD → lojas: solver exato vs algoritmo genético

> **Quando o algoritmo genético (GA) ganha de um solver de otimização, e quando não ganha?**
> Uma prova de conceito didática, em Python, que sobe a complexidade do problema em 4 níveis
> e mede onde cada técnica vence.

![Escada de complexidade](results/escada_de_complexidade.png)

> ⚠️ **Projeto independente e educacional.** Não usa dados de nenhuma empresa. As vendas são
> **sintéticas** (no formato do dataset público *Favorita*, do Kaggle) e **custos, frete, gôndola,
> validade e multa são premissas simuladas**. Os números mostram o comportamento dos métodos,
> **não** o lucro real de uma rede de supermercados.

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

## Resultados (dados sintéticos, 20 lojas, família `GROCERY I`)

Lucro médio por ciclo de 7 dias. Os níveis 3 e 4 são avaliados em **3.000 cenários inéditos**, que
nenhum método viu durante a otimização. O GA é a média de 3 execuções com sementes diferentes.

| Cenário | Solver | Solver estocástico | GA | GA vs solver | GA vs estocástico |
|---|---:|---:|---:|---:|---:|
| N1 Linear puro | 568.526 | — | 567.410 | −0,20% | — |
| N2 + caminhões inteiros + gôndola | 538.548 | — | 537.716 | −0,15% | — |
| N3 incerteza σ×1 | 531.182 | 531.230 | 531.053 | −0,02% | −0,03% |
| N3 incerteza σ×4 | 483.559 | 486.782 | 486.739 | +0,66% | −0,01% |
| N3 incerteza σ×8 | 398.890 | 409.476 | 409.466 | +2,65% | −0,00% |
| N4 regras de negócio (σ×4) | 231.583 | — | 243.068 | +4,96% | — |

### Como ler isso, sem exagero

- **Níveis 1 e 2:** o solver vence, como esperado. O GA fica a ~0,2% do ótimo e "redescobre"
  sozinho a estratégia do solver (veja `results/alocacao_nivel2.png`).
- **Nível 3:** a vantagem do GA sobre o solver que usa a **demanda média** cresce com a incerteza
  (de 0% a +2,65%). **Mas** um *solver estocástico* (SAA), que coloca os mesmos 200 cenários dentro
  do MILP, **empata** com o GA. Ou seja: o GA venceu quem ignora o risco, não quem o modela.
- **Nível 4:** o GA vence o melhor modelo linear que consegui escrever (+4,96%). Ele também envia
  menos unidades (≈97 mil contra ≈111 mil) e usa menos caminhões (10 contra 14).
  Ainda é possível, em teoria, modelar multa e efeito vitrine num MILP com binários por cenário e
  linearização por partes, mas o esforço de modelagem e o tempo de solução crescem muito.
  O GA troca a prova de otimalidade por **flexibilidade**: basta ter um simulador.
- **O que explica a vantagem do N4?** A ablação (`extra_ablacao_regras.py`) liga e desliga as regras:

  | Variante do nível 4 | GA vs solver |
  |---|---:|
  | só incerteza + validade/liquidação | +2,67% |
  | + efeito vitrine | +6,14% |
  | + multa contratual | +2,19% |
  | tudo | +4,96% |

  Mesmo sem as regras não lineares o GA ganha ~2,7% (incerteza e dinâmica diária). O efeito vitrine
  amplia a vantagem; a multa, neste cenário, não ajuda o GA.

### Limitações (leia antes de citar os números)

- Dados **sintéticos**; a incerteza real de vendas por loja pode ser bem maior ou menor
  (por isso o parâmetro `sigma_mult`).
- Custos, frete, gôndola, validade, vitrine e multa são **inventados** e ilustrativos. Mudar os
  parâmetros em `src/problem.py` muda os números (não o raciocínio).
- Um único conjunto de 20 lojas e uma família de produtos.
- O solver do nível 4 recebe a melhor modelagem *linear* que escrevi; um especialista poderia
  construir um modelo mais forte.
- O caminho com dados reais (`--real`) foi testado apenas com um arquivo no formato do Kaggle,
  não com o arquivo original.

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
python etapa_3_ga_se_destaca.py     # níveis 3 e 4 (≈1 minuto)
python etapa_4_resumo_final.py      # gráfico e tabela finais
python extra_ablacao_regras.py      # (opcional, ≈2 min) o que explica a vantagem no nível 4
```

Os resultados (CSV e PNG) ficam em `results/`.

### Com os dados reais (Favorita)

1. Baixe *Store Sales – Time Series Forecasting* no Kaggle (precisa aceitar as regras da competição).
2. Extraia o `train.csv` em `data/raw/`.
3. Rode cada etapa com `--real`, por exemplo `python etapa_1_previsao.py --real`.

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

- Rodar com o Favorita real e outras famílias (perecíveis como `PRODUCE` e `DAIRY`).
- Calibrar a incerteza com erros reais de previsão (correlacionados por promoção e feriado).
- Escrever o nível 4 como MILP estocástico (binários de multa) e comparar com o GA.
- Painel interativo (Streamlit) com sliders de estoque e incerteza.

## Licença

MIT. Veja [`LICENSE`](LICENSE).
