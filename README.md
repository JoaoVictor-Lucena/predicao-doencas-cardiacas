# Predição de Doenças Cardíacas (UCI / Cleveland)

Projeto de Machine Learning que compara Regressão Logística, Árvore de Decisão, Random Forest e SVM
na predição de doença cardíaca (0 = saudável, 1 = doença) com o dataset Heart Disease (UCI, id=45).

## Estrutura
```
data/heart.csv                      # cópia local do dataset (gerada automaticamente)
notebooks/experimento_cardiaco.ipynb
src/train.py                        # script completo e comentado
results/                            # gráficos (300 DPI) e tabela_comparativa.csv
requirements.txt
```

## Como executar
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/train.py                # roda todo o pipeline
jupyter notebook notebooks/experimento_cardiaco.ipynb   # ou o notebook
```
O dataset é baixado automaticamente (via `ucimlrepo`, com fallback para o CSV da UCI) e salvo em `data/heart.csv`.
Se o arquivo já existir, ele é reutilizado.

## Pipeline
1. Análise exploratória (shape, nulos, balanceamento do alvo binarizado `num > 0`).
2. Imputação (mediana para numéricas, moda para categóricas), `StandardScaler` e `OneHotEncoder` (`cp`, `restecg`, `slope`, `thal`).
3. Divisão estratificada 80/20 (`random_state=42`).
4. Métricas no teste: Acurácia, Precisão, Recall, F1, ROC-AUC + acurácia média em validação cruzada 5-fold (feita sobre o conjunto de treino).
5. O "melhor modelo" (matriz de confusão) é escolhido pela maior acurácia de CV, sem usar o teste.

## Saídas (`results/`)
- `comparacao_modelos.png` — Acurácia, Recall e F1 dos 4 modelos
- `matriz_confusao.png` — matriz de confusão do melhor modelo
- `importancia_variaveis.png` — top 10 variáveis (Random Forest)
- `tabela_comparativa.csv`

> Observação: com apenas 303 amostras (61 no teste), as métricas variam bastante com a semente; interprete com cautela.
