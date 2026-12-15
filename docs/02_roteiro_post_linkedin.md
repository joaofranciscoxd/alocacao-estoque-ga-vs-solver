# Roteiro do post no LinkedIn

## Antes de publicar (checklist)

- [x] Rodado com os **dados reais** do Favorita (`--real`); README e post com os números reais.
- [ ] Substituir `<SEU NOME>` no arquivo `LICENSE`.
- [ ] Conferir que nenhum dado interno de empresa entrou no repositório (não entrou: só dados
      sintéticos e o formato do dataset público).
- [ ] Deixar claro que é um **projeto independente**; não sugerir que a empresa citada apoia ou
      participou. Decida se quer ou não citá-la no texto.
- [ ] Trocar `[LINK DO REPOSITÓRIO]` pelo link do GitHub.
- [ ] Anexar a imagem `results/escada_de_complexidade.png` (e, se quiser, um carrossel).

## Ideia central (o gancho)

**"Algoritmo genético ganha de solver? Depende, e eu medi onde."**

A mensagem é madura porque **não** vende o GA como melhor em tudo: mostra onde o solver vence,
onde empata e onde o GA compensa.

## Rascunho do post

> Algoritmo genético é melhor que solver de otimização? Depende. E eu medi onde. 👇
>
> Montei uma prova de conceito em Python para um problema clássico do varejo alimentar: como
> distribuir um estoque limitado do CD entre as lojas para maximizar o lucro?
>
> Fui aumentando a complexidade em 4 níveis:
>
> 1️⃣ Problema linear → o solver (PuLP) vence. O GA chega a ~0,3% do ótimo, mas sem prova.
> 2️⃣ + caminhões inteiros e gôndola → o solver ainda vence (MILP não é "só linear").
> 3️⃣ + demanda incerta → o GA passa o solver que usa a demanda média (de +1,4% a +11,5%), mas um solver
>    estocástico (cenários dentro do MILP) fica no mesmo nível, até 0,15% à frente.
> 4️⃣ + regras de negócio (validade, efeito vitrine, multa) → o GA vence o melhor modelo linear
>    por +5,1%.
>
> O que aprendi:
> • Se o problema cabe em equações, use o solver: é rápido e prova o ótimo.
> • O GA brilha quando as regras são não lineares e você tem um simulador, não equações.
> • Comparar com o adversário certo (o solver estocástico) muda a conclusão.
> • Avaliar em cenários que o otimizador nunca viu é o que separa resultado de ilusão.
>
> Ressalvas: vendas reais do Favorita (Kaggle, 54 lojas), com custos, estoque e regras simulados. Os números
> mostram o comportamento dos métodos, não o lucro de uma rede real.
>
> Código aberto e didático (cada etapa explicada): [LINK DO REPOSITÓRIO]
>
> #CiênciaDeDados #Otimização #AlgoritmosGenéticos #Python #Varejo #Logística

## Ideias de imagens

1. **Capa:** `escada_de_complexidade.png` (a figura que resume tudo).
2. `alocacao_nivel4.png`: "o que cada método decidiu enviar a cada loja".
3. `convergencia_ga_nivel3.png`: "o GA aprendendo ao longo das gerações".
4. Um slide com a tabela de resultados (`results/RESUMO.md`).

## Perguntas que podem aparecer nos comentários (e as respostas honestas)

- **"E um solver estocástico?"** Já está no repositório (SAA) e fica no mesmo nível do GA no nível 3 (até 0,15% à frente).
- **"O nível 4 poderia ser um MILP?"** Em teoria sim (binários de multa por cenário e linearização
  por partes), mas com esforço e tempo de solução bem maiores. Está nos próximos passos.
- **"Os dados são reais?"** As vendas são reais (Favorita, Kaggle); custos, estoque e regras são simulados.
- **"O GA sempre acha o mesmo resultado?"** Não; por isso são 3 execuções (mostradas com mínimo e
  máximo em `results/*.csv`).
