"""Compara modelos na planilha, com a mesma validação da regressão logística."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from treinar_planilha import carregar, colunas_uteis, fazer_pipeline  # noqa: E402


def pipeline_com(estimador) -> Pipeline:
    dados = carregar()
    binarias, categoricas = colunas_uteis(dados)
    base = fazer_pipeline(binarias, categoricas)
    base.steps[-1] = ("clf", estimador)
    return base


def avaliar(nome: str, pipe: Pipeline, x, y) -> dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(y), dtype=float)
    aucs = []
    for treino, teste in cv.split(x, y):
        from sklearn.base import clone
        fold = clone(pipe)
        fold.fit(x.iloc[treino], y.iloc[treino])
        prob = fold.predict_proba(x.iloc[teste])[:, 1]
        oof[teste] = prob
        aucs.append(roc_auc_score(y.iloc[teste], prob))
    limiar = 0.5
    positivos = int((y == 1).sum()) or 1
    for corte in np.round(np.arange(0.05, 0.95, 0.01), 2):
        if int(((oof >= corte) & (y.to_numpy() == 1)).sum()) / positivos >= 0.80:
            limiar = float(corte)
    previsto = oof >= limiar
    tn, fp, fn, tp = confusion_matrix(y, previsto).ravel()
    return {
        "modelo": nome,
        "auc": round(float(np.mean(aucs)), 3),
        "auc_dp": round(float(np.std(aucs)), 3),
        "pr_auc": round(float(average_precision_score(y, oof)), 3),
        "limiar_sens_80": limiar,
        "sensibilidade": round(tp / max(tp + fn, 1), 3),
        "especificidade": round(tn / max(tn + fp, 1), 3),
        "valor_preditivo": round(tp / max(tp + fp, 1), 3),
        "encaminhados": int(tp + fp),
        "verdadeiros_positivos": int(tp),
        "falsos_negativos": int(fn),
    }


def main() -> None:
    dados = carregar()
    y = dados["cardiopatia"]
    binarias, categoricas = colunas_uteis(dados)
    x = dados[binarias + categoricas]
    modelos = {
        "Regressão logística": LogisticRegression(
            class_weight="balanced", C=0.5, max_iter=1000, solver="lbfgs"
        ),
        "Elastic net": LogisticRegression(
            class_weight="balanced",
            C=0.5,
            l1_ratio=0.5,
            solver="saga",
            max_iter=4000,
        ),
        "Floresta aleatória": RandomForestClassifier(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=8,
            class_weight="balanced_subsample",
            random_state=42,
        ),
        "Gradiente boosting": HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.05,
            max_iter=150,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=42,
        ),
    }
    saida = []
    for nome, estimador in modelos.items():
        base = fazer_pipeline(binarias, categoricas)
        base.steps[-1] = ("clf", estimador)
        saida.append(avaliar(nome, base, x, y))
        print(json.dumps(saida[-1], ensure_ascii=False), flush=True)
    print(json.dumps({"n": int(len(dados)), "cardiopatias": int(y.sum()), "modelos": saida}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
