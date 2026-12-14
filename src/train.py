#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Predição de doenças cardíacas - dataset Heart Disease (UCI / Cleveland).

Pipeline completo:
  1. Download/carregamento do dataset (salvo em data/heart.csv)
  2. Análise exploratória básica
  3. Pré-processamento (imputação + StandardScaler + OneHotEncoder)
  4. Divisão estratificada 80/20 (random_state=42)
  5. Treino e avaliação de 4 modelos (+ validação cruzada 5-fold)
  6. Gráficos em português (300 DPI) salvos em results/

Uso:  python src/train.py
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")  # backend sem interface gráfica (funciona em servidores)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Configurações
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAMINHO_CSV = os.path.join(RAIZ, "data", "heart.csv")
PASTA_RESULTADOS = os.path.join(RAIZ, "results")
DPI = 300

# Colunas do dataset Cleveland
COLUNAS_NUMERICAS = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca",
                     "sex", "fbs", "exang"]            # numéricas / binárias
COLUNAS_CATEGORICAS = ["cp", "restecg", "slope", "thal"]  # categóricas nominais
UCI_URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
           "heart-disease/processed.cleveland.data")
NOMES_COLUNAS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                 "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]

# Nomes em português para os gráficos
NOMES_PT = {
    "age": "Idade", "sex": "Sexo", "trestbps": "Pressão em repouso",
    "chol": "Colesterol", "fbs": "Glicemia jejum >120", "thalach": "FC máxima",
    "exang": "Angina por exercício", "oldpeak": "Depressão ST (oldpeak)",
    "ca": "Nº vasos coloridos (ca)", "cp": "Dor no peito", "restecg": "ECG repouso",
    "slope": "Inclinação ST", "thal": "Talassemia",
}


def baixar_dataset():
    """Obtém o dataset (ucimlrepo id=45; fallback: CSV direto da UCI)
    e salva uma cópia local em data/heart.csv. Se já existir, reutiliza."""
    if os.path.exists(CAMINHO_CSV):
        print(f"[dados] Usando cópia local: {CAMINHO_CSV}")
        return pd.read_csv(CAMINHO_CSV)

    os.makedirs(os.path.dirname(CAMINHO_CSV), exist_ok=True)
    try:
        from ucimlrepo import fetch_ucirepo
        print("[dados] Baixando via ucimlrepo (id=45)...")
        heart = fetch_ucirepo(id=45)
        df = pd.concat([heart.data.features, heart.data.targets], axis=1)
    except Exception as erro:  # sem rede para a API, biblioteca ausente etc.
        print(f"[dados] ucimlrepo falhou ({erro}); baixando CSV direto da UCI...")
        df = pd.read_csv(UCI_URL, header=None, names=NOMES_COLUNAS, na_values="?")
    df.to_csv(CAMINHO_CSV, index=False)
    print(f"[dados] Cópia salva em {CAMINHO_CSV}")
    return df


def analise_exploratoria(df):
    """Imprime shape, nulos e balanceamento da variável alvo binarizada."""
    print("\n" + "=" * 70 + "\nANÁLISE EXPLORATÓRIA\n" + "=" * 70)
    print(f"Dimensões do dataset: {df.shape[0]} linhas x {df.shape[1]} colunas")
    print("\nValores nulos por coluna:")
    nulos = df.isnull().sum()
    print(nulos[nulos > 0].to_string() if nulos.sum() else "Nenhum")
    print(f"Total de valores nulos: {int(nulos.sum())}")
    print("\nDistribuição original do alvo 'num' (0-4):")
    print(df["num"].value_counts().sort_index().to_string())
    alvo = (df["num"] > 0).astype(int)
    print("\nAlvo binarizado (0 = saudável, 1 = doença cardíaca):")
    contagem = alvo.value_counts().sort_index()
    for classe, n in contagem.items():
        print(f"  Classe {classe}: {n} ({n / len(alvo) * 100:.1f}%)")


def construir_preprocessador():
    """Numéricas: imputação pela mediana + StandardScaler.
    Categóricas: imputação pela moda + OneHotEncoder."""
    numerico = Pipeline([("imputador", SimpleImputer(strategy="median")),
                         ("escalonador", StandardScaler())])
    categorico = Pipeline([("imputador", SimpleImputer(strategy="most_frequent")),
                           ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", numerico, COLUNAS_NUMERICAS),
                              ("cat", categorico, COLUNAS_CATEGORICAS)])


def nome_amigavel(nome_feature):
    """Converte 'cat__cp_4.0' em 'Dor no peito = 4' e 'num__age' em 'Idade'."""
    nome = nome_feature.split("__", 1)[1]
    for col in sorted(NOMES_PT, key=len, reverse=True):
        if nome == col:
            return NOMES_PT[col]
        if nome.startswith(col + "_"):
            valor = nome[len(col) + 1:]
            try:
                valor = str(int(float(valor)))
            except ValueError:
                pass
            return f"{NOMES_PT[col]} = {valor}"
    return nome


def main():
    os.makedirs(PASTA_RESULTADOS, exist_ok=True)
    df = baixar_dataset()
    analise_exploratoria(df)

    # --- Alvo binário e matriz de atributos ---
    y = (df["num"] > 0).astype(int)
    X = df[COLUNAS_NUMERICAS + COLUNAS_CATEGORICAS]

    # --- Divisão estratificada 80/20 ---
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    print(f"\nTreino: {X_tr.shape[0]} amostras | Teste: {X_te.shape[0]} amostras")

    # --- Modelos (cada um em um Pipeline: pré-processamento + classificador) ---
    modelos = {
        "Regressão Logística": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Árvore de Decisão": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "SVM": SVC(probability=True, random_state=RANDOM_STATE),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    linhas, ajustados = [], {}
    for nome, clf in modelos.items():
        pipe = Pipeline([("prep", construir_preprocessador()), ("clf", clf)])
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_te)
        y_prob = pipe.predict_proba(X_te)[:, 1]
        # Validação cruzada 5-fold (no conjunto de treino, evitando vazamento)
        acc_cv = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="accuracy").mean()
        linhas.append({
            "Modelo": nome,
            "Acurácia": accuracy_score(y_te, y_pred),
            "Precisão": precision_score(y_te, y_pred),
            "Recall": recall_score(y_te, y_pred),
            "F1-Score": f1_score(y_te, y_pred),
            "ROC-AUC": roc_auc_score(y_te, y_prob),
            "Acurácia CV (5-fold)": acc_cv,
        })
        ajustados[nome] = pipe

    tabela = pd.DataFrame(linhas).set_index("Modelo")
    print("\n" + "=" * 70 + "\nTABELA COMPARATIVA (conjunto de teste)\n" + "=" * 70)
    print(tabela.round(4).to_string())
    tabela.round(4).to_csv(os.path.join(PASTA_RESULTADOS, "tabela_comparativa.csv"))

    # --- Melhor modelo: maior acurácia na validação cruzada (desempate: ROC-AUC).
    # Escolher pela CV evita "espiar" o conjunto de teste.
    melhor = tabela.sort_values(["Acurácia CV (5-fold)", "ROC-AUC"],
                                ascending=False).index[0]
    print(f"\nMelhor modelo (maior acurácia em CV): {melhor}")

    # --- Gráfico 1: comparação dos modelos ---
    metricas = ["Acurácia", "Recall", "F1-Score"]
    ax = tabela[metricas].plot(kind="bar", figsize=(10, 6), width=0.8,
                               color=["#4C72B0", "#DD8452", "#55A868"])
    ax.set_title("Comparação de desempenho dos modelos (conjunto de teste)")
    ax.set_xlabel("Modelo")
    ax.set_ylabel("Valor da métrica")
    ax.set_ylim(0, 1.1)
    ax.set_xticklabels(tabela.index, rotation=0)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.2f", fontsize=8, padding=2)
    ax.legend(title="Métrica", loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_RESULTADOS, "comparacao_modelos.png"), dpi=DPI)
    plt.close()

    # --- Gráfico 2: matriz de confusão do melhor modelo ---
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_te, ajustados[melhor].predict(X_te), ax=ax, cmap="Blues",
        display_labels=["Saudável", "Doença cardíaca"])
    ax.set_title(f"Matriz de confusão - {melhor}")
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe real")
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_RESULTADOS, "matriz_confusao.png"), dpi=DPI)
    plt.close()

    # --- Gráfico 3: top 10 variáveis mais importantes (Random Forest) ---
    rf = ajustados["Random Forest"]
    nomes = [nome_amigavel(n) for n in rf.named_steps["prep"].get_feature_names_out()]
    imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=nomes)
    top10 = imp.sort_values(ascending=False).head(10)[::-1]
    print("\nTop 10 variáveis (Random Forest):")
    print(top10[::-1].round(4).to_string())
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top10.index, top10.values, color="#4C72B0")
    ax.set_title("Top 10 variáveis mais importantes (Random Forest)")
    ax.set_xlabel("Importância (redução média de impureza)")
    ax.set_ylabel("Variável")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_RESULTADOS, "importancia_variaveis.png"), dpi=DPI)
    plt.close()

    print(f"\nGráficos salvos em: {PASTA_RESULTADOS}")


if __name__ == "__main__":
    main()
