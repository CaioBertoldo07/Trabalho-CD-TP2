# Roteiro de estudo para a defesa (uso interno da dupla, não vai no .zip)

A defesa tem 20 minutos e a nota é **individual**. Os dois precisam saber explicar o trabalho inteiro, não só a própria parte.
As notas de apresentador do PowerPoint trazem o que falar em cada slide.

## Divisão sugerida (≈ 12 min de fala + demonstração + perguntas)

| Slides | Quem | Conteúdo |
|---|---|---|
| 1–2 | Caio | Abertura e método (Pipeline, validação cruzada só no treino) |
| 3–9 | Caio | Experimento A: Bank Marketing |
| 10–14 | Leonardo | Experimento B: Auto MPG |
| 15–18 | os dois | Análise crítica: Caio responde 1, 4 e 6; Leonardo responde 2, 3 e 5 |
| 19 + notebook | Leonardo | Demonstração (seção C do notebook) |

## Números que precisam estar na ponta da língua

- Bank: 41.188 registros, 11,3% de `yes`. Baseline com 88,7% de acurácia.
- Naive Bayes: F1 0,430, recall 0,493, AUC 0,783. KNN K=11: acurácia 0,897, recall 0,27. Árvore depth=10: F1 0,395.
- Auto MPG: 398 carros. KNN normalizado K=7: RMSE 2,52, R² 0,882. Sem normalização: RMSE 3,51. Regressão linear: 2,89. Árvore depth=4: 3,37.
- Normalização: RMSE de validação −28% no KNN regressor; F1 de 0,312 → 0,370 no KNN classificador.

## Perguntas prováveis e respostas curtas

**Por que usar Pipeline?** Para que o `StandardScaler`, o `OneHotEncoder` e o `SimpleImputer` sejam ajustados só com o treino,
inclusive dentro de cada fold da validação cruzada. Se o scaler fosse ajustado na base inteira, a média e o desvio do teste
"vazariam" para o treino.

**Por que tirar o `duration`?** Ele só é conhecido depois da ligação (se for 0, o resultado é sempre `no`). Um modelo com ele
não serve para decidir para quem ligar. A própria documentação da UCI recomenda descartá-lo.

**Por que não trocar `unknown` pela moda?** Porque "não informou" carrega informação: a taxa de adesão com `default=unknown` é 5%,
contra 13% com `no`. Com o one-hot, `unknown` vira apenas mais uma coluna.

**Por que o F1 e não a acurácia para escolher K?** Com 89% de `no`, a acurácia premia o modelo que quase nunca diz `yes`.
Pela acurácia, o K escolhido seria 31, um modelo que acha menos clientes.

**O que é precisão, recall e F1?** Precisão: dos que previ como `yes`, quantos eram `yes`. Recall: dos `yes` reais, quantos eu
encontrei. F1: média harmônica dos dois.

**Por que o Naive Bayes deu P(yes) = 1,00 na demonstração?** Ele supõe que os atributos são independentes e multiplica
as evidências. Como vários atributos são muito correlacionados (indicadores econômicos de 0,91 a 0,97), a mesma evidência é
contada várias vezes e a probabilidade vai para os extremos. A classificação é útil, mas a probabilidade é mal calibrada.

**Por que a normalização não muda a árvore?** A árvore compara um atributo por vez com um limiar (`weight <= 2800`). Mudar a
escala muda o número do limiar, mas não a divisão dos dados.

**E a regressão linear?** As previsões são idênticas com ou sem escala. A célula de verificação da seção B.3.2 mostra uma diferença
máxima de 4e-13 mpg, que é só arredondamento. Os coeficientes só ficam comparáveis quando os atributos estão padronizados.

**E o Naive Bayes? Ele não deveria ser invariante à escala?** Na teoria, sim. Mas o `var_smoothing` do scikit-learn soma a todas
as variâncias `var_smoothing × maior variância`. Sem normalização, a maior variância é a de `nr.employed` (≈ 5.250), então
o termo somado vira ≈ 52 e "apaga" os atributos one-hot, cuja variância é de no máximo 0,25. Testamos na seção A.3.2: o recall
cai de 0,484 para 0,355 e o F1 de 0,420 para 0,409 sem normalização.

**Se o professor rodar e der um número um pouco diferente?** Pode variar a partir da 4ª casa decimal em outra máquina ou com
outras versões das bibliotecas, por causa do desempate entre vizinhos à mesma distância no KNN. As escolhas (K = 11, depth = 10,
K = 7) e as conclusões continuam as mesmas.

**Por que o coeficiente de `displacement` é positivo?** Por multicolinearidade: `displacement`, `weight`, `cylinders` e
`horsepower` têm correlação de 0,84 a 0,95 entre si, e o peso "absorve" o efeito. Por isso não interpretamos coeficientes isolados.

**Como identificar overfitting?** O desempenho no treino é muito melhor que na validação (ex.: árvore sem limite, F1 de 0,98 × 0,32).
Underfitting é quando os dois são ruins (árvore com depth de 2 a 4).

**Por que o RMSE de teste ficou menor que o da validação?** O teste tem só 80 carros e saiu um pouco mais "fácil". A validação
cruzada usa 5 partições e por isso é a estimativa mais confiável.

**O que é R²?** A fração da variância do alvo explicada pelo modelo. Prever sempre a média dá R² = 0; o KNN explica 88%.

**RMSE × MAE?** O MAE é o erro médio absoluto. O RMSE eleva os erros ao quadrado antes da média, então pune mais os erros grandes. Os dois estão em mpg.

## Se o professor pedir para mudar algo ao vivo

- **Outro K ou outra profundidade:** editar a lista no `GridSearchCV` (ex.: `'knn__n_neighbors': [1, 3, 5, ...]`) e reexecutar a célula e as seguintes.
- **Nova previsão:** seção C, alterar os valores em `novo_cliente` ou `novo_carro` e executar a célula.
- **Outra proporção de teste:** alterar `test_size` no `train_test_split` e reexecutar o notebook a partir dali.
- **Testar só um modelo com K fixo:** `KNeighborsClassifier(n_neighbors=5)` dentro de um `Pipeline([('prep', preproc_a()), ('knn', ...)])`, depois `.fit(X_tr_a, y_tr_a)` e `.score(X_te_a, y_te_a)`.
