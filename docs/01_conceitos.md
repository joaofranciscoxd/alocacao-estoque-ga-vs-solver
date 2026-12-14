# Conceitos explicados (glossário didático)

Leia na ordem. Cada item tem uma analogia e o ponto onde aparece no código.

## 1. Otimização

Escolher valores (aqui, **quantas unidades enviar a cada loja**) que **maximizam um objetivo**
(o lucro) **respeitando restrições** (estoque do CD, prateleira, caminhões).

- **Variável de decisão:** o que você controla. Aqui: `a[i]` = unidades enviadas à loja `i`.
- **Função objetivo:** o que você quer maximizar. Aqui: o lucro.
- **Restrição:** uma regra que não pode ser violada. Ex.: `soma(a) <= estoque do CD`.

## 2. Programação linear (LP) — não é regressão linear

| | Regressão linear | Programação linear |
|---|---|---|
| Para que serve | Ajustar uma reta aos dados e **prever** | **Decidir** valores que maximizam/minimizam um objetivo |
| Entrada | Dados históricos | Equações do objetivo e das restrições |
| Saída | Coeficientes / previsão | A melhor decisão |

Só têm o nome "linear" em comum: nos dois, as contas são somas e multiplicações por constantes.

Um problema é **linear** quando objetivo e restrições são somas de (número × variável). Ex.:
`lucro = 4 * vendidas_loja1 − 0,5 * enviadas_loja1 + ...`.

## 3. MILP (Programação Linear Inteira Mista)

Igual à LP, mas algumas variáveis precisam ser **inteiras**. Exemplo clássico: **caminhões**.
Você não aluga 3,4 caminhões: aluga 4, e paga o custo fixo de cada um. Isso cria uma função em
**degraus** (ver `_trucks` em `src/problem.py` e `n_tr` em `src/solver.py`).

## 4. Solver

Programa que resolve LP/MILP **de forma exata** e **prova** que a solução é a melhor possível.
Usamos o **PuLP** (que traz o motor **CBC**). Limitação: o problema precisa caber em equações
lineares. Código: `src/solver.py`.

## 5. Algoritmo genético (GA)

Busca inspirada na evolução. Ele **não** conhece a fórmula do lucro; só recebe uma nota para cada
tentativa.

| Evolução | No nosso código (`src/ga.py`) |
|---|---|
| Indivíduo | Uma alocação completa (um vetor com as unidades de cada loja) |
| População | 150 alocações candidatas ao mesmo tempo |
| Aptidão (*fitness*) | O lucro da alocação |
| Seleção | **Torneio**: sorteia 3 e o melhor vira "pai" |
| Cruzamento | O filho é uma mistura de dois pais |
| Mutação | Pequenos ajustes aleatórios (começam grandes e diminuem) |
| Elitismo | Os 3 melhores sobrevivem intactos |
| Reparo | Conserta alocações que estouram o estoque do CD |

**Prós:** aceita qualquer regra (basta um simulador); não exige reescrever o problema como equações.
**Contras:** não prova que achou o melhor; depende de sorte (por isso rodamos 3 sementes); precisa de
muitas avaliações.

## 6. Incerteza e simulação Monte Carlo

A previsão é uma **média**, e a demanda real varia. Em vez de assumir "a loja vende exatamente
10.000", sorteamos **milhares de cenários** possíveis (função `sample_demand`) e medimos o lucro
**médio** de uma alocação em todos eles.

- **`sigma`**: desvio-padrão do erro de previsão (calculado na validação, `src/forecast.py`).
- **`sigma_mult`**: multiplicador de incerteza (σ×1, ×4, ×8). Existe porque os erros reais de
  previsão são **correlacionados** (promoções e feriados erram todas as lojas juntas), então a
  incerteza semanal real costuma ser maior do que a calculada assumindo erros independentes.

### Intuição do "jornaleiro" (*newsvendor*)

Mandar uma unidade a mais é uma aposta: se vender, ganha a margem; se sobrar, perde o custo (menos
o que a liquidação recuperar). Quando a demanda é incerta, o melhor nem sempre é mandar exatamente
a média. Um solver que só enxerga a média não faz essa conta. O GA e o solver estocástico fazem.

## 7. Treino × teste (não decorar)

O GA otimiza sobre **200 cenários de treino**. Se avaliássemos nesses mesmos cenários, ele poderia
apenas "decorá-los". Por isso todos os métodos são avaliados em **3.000 cenários inéditos**
(`D_teste`, semente diferente). É a mesma ideia do *train/test split* de machine learning.

## 8. Solver estocástico (SAA — *Sample Average Approximation*)

Truque para o solver lidar com incerteza: coloque **vários cenários dentro do MILP** e maximize o
lucro médio entre eles. É exato para os cenários dados. Fica grande (cenários × lojas variáveis),
mas ainda é um MILP. É o adversário forte do GA no nível 3 (`solve_saa`).

## 9. Por que o GA "só" vence quando as regras não são lineares?

Quando o problema (mesmo com incerteza) cabe num MILP, um solver pode ser tão bom quanto o GA, e
com prova de otimalidade. O GA brilha quando:

- as regras são **degraus ou curvas** (multa por atendimento baixo, efeito vitrine);
- você já tem (ou prefere escrever) um **simulador** em vez de equações;
- reescrever tudo como MILP seria trabalhoso ou lento.

## 10. Previsão de demanda (etapa 1)

- **Baseline ingênuo:** "vai vender o mesmo que há 7 dias". Todo modelo precisa vencer isso.
- **LightGBM:** modelo de árvores que aprende dia da semana, sazonalidade e promoções.
- **WAPE:** `soma(|erro|) / soma(real)`. Quanto menor, melhor.
- **Lags ≥ 7:** como prevemos 7 dias à frente, só usamos informação com 7 dias ou mais de atraso.
  Assim não precisamos usar previsões como entrada de outras previsões.

## Mapa conceito → arquivo

| Conceito | Arquivo |
|---|---|
| Os 4 níveis e o lucro de cada um | `src/problem.py` |
| LP, MILP e SAA | `src/solver.py` |
| Algoritmo genético | `src/ga.py` |
| Previsão de demanda | `src/forecast.py` |
