# TP2 — Projeto de Aprendizado de Máquina: Classificação e Regressão

**UEA / EST · Engenharia da Computação · Ciência de Dados 1 · 2026/02**
**Professor:** Márcio Palheta Piedade, D.Sc.

**Dupla:** Caio Bertoldo Bezerra · Leonardo Abinader Nobre Filho

| Experimento | Base (UCI) | Problema | Algoritmos |
|---|---|---|---|
| A — Classificação | Bank Marketing (`bank-additional-full.csv`) | O cliente vai aderir ao depósito a prazo? | KNN, Naive Bayes Gaussiano, Árvore de Decisão |
| B — Regressão | Auto MPG (`auto-mpg.data`) | Quantas milhas por galão o carro faz? | KNN Regressor (com e sem normalização), Regressão Linear, Árvore de Regressão |

## Estrutura do projeto

```
TP2_Caio_Leonardo.ipynb     notebook principal: código, explicações, gráficos e conclusões
TP2_Caio_Leonardo.html      o mesmo notebook já executado, para leitura sem Jupyter
requirements.txt            dependências
dados/                      bases de dados + documentação original + FONTES.md (origem e links)
figuras/                    gráficos e tabelas gerados pelo notebook (usados na apresentação)
apresentacao/               TP2_Caio_Leonardo.pptx: slides da defesa
```

## Como executar

Requer **Python 3.10 ou superior**.

```bash
# 1. (opcional) criar um ambiente virtual
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 2. instalar as dependências
pip install -r requirements.txt

# 3. abrir o notebook e executar todas as células (Kernel > Restart & Run All)
jupyter notebook TP2_Caio_Leonardo.ipynb
```

Para executar tudo pela linha de comando, do início ao fim:

```bash
jupyter nbconvert --to notebook --execute --inplace TP2_Caio_Leonardo.ipynb
```

- A execução completa leva cerca de **1 a 3 minutos**, dependendo da máquina. O passo mais lento é a validação cruzada do KNN na base Bank Marketing.
- O notebook lê as bases da pasta `dados/` (caminho relativo), por isso deve ser executado a partir da pasta do projeto.
- Os resultados são reprodutíveis: a semente aleatória é fixa (`SEED = 42`). Em outra máquina ou com outras versões das bibliotecas,
  alguns valores do KNN podem variar a partir da **4ª casa decimal** (ex.: ROC-AUC 0,7651 × 0,7647). A causa é o desempate entre
  vizinhos à mesma distância, que é comum com atributos *one-hot*. As configurações escolhidas e as conclusões não mudam.
- Testado com Python 3.14, pandas 3.1.1, numpy 2.5.5, matplotlib 3.11.2 e scikit-learn 1.9.1.

## Metodologia (resumo)

1. Divisão treino/teste com semente fixa (estratificada na classificação).
2. Imputação, *one-hot encoding* e normalização dentro de um `Pipeline`, ajustados **apenas no treino**.
3. Hiperparâmetros (K do KNN, `max_depth` da árvore, `var_smoothing` do Naive Bayes) escolhidos por
   `GridSearchCV` com validação cruzada de 5 *folds* **somente no treino**.
4. Avaliação final, uma única vez, no conjunto de teste, sempre comparada a um *baseline* (`Dummy`).

## Principais resultados (conjunto de teste)

**Classificação:** o Naive Bayes teve o melhor F1 da classe `yes` (0,430), o melhor recall (0,493) e o melhor ROC-AUC (0,783).
KNN e árvore tiveram maior acurácia (≈ 0,897), mas deixaram de identificar mais de 70% dos clientes que aderem.

**Regressão:** o KNN normalizado (K = 7) teve o menor erro: MAE 1,86, RMSE 2,52 e R² 0,882. Sem normalização, o RMSE do KNN sobe para 3,51.

A análise crítica completa, com as respostas às seis questões do enunciado, está na seção **D** do notebook.
