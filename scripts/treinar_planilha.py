"""Treina a regressão logística da planilha e grava models/best_model.joblib."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
CSV = Path(r"c:\Users\Carol Jorgino\OneDrive\Documentos\GitHub\sistemapretriagem\storage\app\planilha_treino.csv")

BINARIAS = [
    "prematuridade",
    "gestacao_gemelar",
    "abortamentos_previos",
    "historia_familiar_cardiopatia",
    "diabetes_gestacional",
    "diabetes_pre_gestacional",
    "lupus",
    "sindrome_sjogren",
    "fenilcetonuria",
    "rubeola",
    "doenca_tireoide",
    "hipertensao_cronica",
    "hipertensao_pre_eclampsia",
    "eclampsia",
    "drogas_ilicitas",
    "licitas_teratogenicas",
    "polidramnio",
    "oligodramnio",
    "infeccao_materna_bacteriana",
]
CATEGORICAS = ["etnia", "imc_gestacional_categoria", "paridade"]


def carregar() -> pd.DataFrame:
    bruto = pd.read_csv(CSV).dropna(subset=["registro_planilha"]).drop_duplicates("registro_planilha")
    liquido = bruto["polidramnio_oligoidramnio"].fillna("").str.lower()
    dados = pd.DataFrame({
        "prematuridade": bruto["prematuridade"].fillna(0).astype(int),
        "gestacao_gemelar": (bruto["tipo_gestacao"].fillna("").str.lower() == "gemelar").astype(int),
        "paridade": bruto["paridade"].fillna(0).astype(int).astype(str),
        "etnia": bruto["etnia"].fillna("Não informada").astype(str),
        "imc_gestacional_categoria": bruto["imc_gestacional_categoria"].fillna(-1).astype(int).astype(str),
        "abortamentos_previos": bruto["abortamentos_previos"].fillna(0).astype(int),
        "historia_familiar_cardiopatia": bruto["historico_familiar_chd"].fillna(0).astype(int),
        "diabetes_gestacional": bruto["diabetes_gestacional"].fillna(0).astype(int),
        "diabetes_pre_gestacional": bruto["diabetes_pre_gestacional"].fillna(0).astype(int),
        "lupus": bruto["lupus_eritomatoso_sistemico"].fillna(0).astype(int),
        "sindrome_sjogren": bruto["sindrome_sjogren"].fillna(0).astype(int),
        "fenilcetonuria": bruto["fenilcetonuria"].fillna(0).astype(int),
        "rubeola": bruto["rubeola"].fillna(0).astype(int),
        "doenca_tireoide": bruto["doencas_tireoidianas"].fillna(0).astype(int),
        "hipertensao_cronica": bruto["hipertensao_cronica"].fillna(0).astype(int),
        "hipertensao_pre_eclampsia": bruto["hipertensao_pre_eclampsia"].fillna(0).astype(int),
        "eclampsia": bruto["eclampsia"].fillna(0).astype(int),
        "drogas_ilicitas": bruto["drogas_ilicitas"].fillna(0).astype(int),
        "licitas_teratogenicas": bruto["licitas_teratogenicas"].fillna(0).astype(int),
        "polidramnio": (liquido == "polidramnio").astype(int),
        "oligodramnio": (liquido == "oligodramnio").astype(int),
        "infeccao_materna_bacteriana": bruto["infeccao_materna_bacteriana"].fillna(0).astype(int),
        "cardiopatia": bruto["chd_confirmada"].fillna(0).astype(int),
    })
    return dados


def colunas_uteis(dados: pd.DataFrame) -> tuple[list[str], list[str]]:
    binarias = [c for c in BINARIAS if dados[c].nunique() > 1]
    categoricas = [c for c in CATEGORICAS if dados[c].nunique() > 1]
    return binarias, categoricas


def fazer_pipeline(binarias: list[str], categoricas: list[str]) -> Pipeline:
    prep = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="most_frequent"), binarias),
            (
                "cat",
                Pipeline([
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                categoricas,
            ),
        ]
    )
    return Pipeline([
        ("prep", prep),
        (
            "clf",
            LogisticRegression(
                class_weight="balanced",
                C=0.5,
                max_iter=1000,
                solver="lbfgs",
            ),
        ),
    ])


def avaliar(pipe: Pipeline, x: pd.DataFrame, y: pd.Series) -> dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(pipe, x, y, cv=cv, method="predict_proba")[:, 1]
    aucs = []
    for treino, teste in cv.split(x, y):
        fold = fazer_pipeline(
            [c for c in x.columns if c not in CATEGORICAS],
            [c for c in x.columns if c in CATEGORICAS],
        )
        fold.fit(x.iloc[treino], y.iloc[treino])
        prob = fold.predict_proba(x.iloc[teste])[:, 1]
        aucs.append(roc_auc_score(y.iloc[teste], prob))
    limiar = 0.5
    for corte in np.round(np.arange(0.05, 0.95, 0.01), 2):
        if ((oof >= corte) & (y == 1)).sum() / max((y == 1).sum(), 1) >= 0.80:
            limiar = float(corte)
    previsto = oof >= limiar
    tn, fp, fn, tp = confusion_matrix(y, previsto).ravel()
    return {
        "auc_mean": round(float(np.mean(aucs)), 3),
        "auc_sd": round(float(np.std(aucs)), 3),
        "pr_auc": round(float(average_precision_score(y, oof)), 3),
        "limiar": limiar,
        "sensibilidade": round(tp / max(tp + fn, 1), 3),
        "especificidade": round(tn / max(tn + fp, 1), 3),
        "valor_preditivo": round(tp / max(tp + fp, 1), 3),
        "verdadeiros_positivos": int(tp),
        "falsos_positivos": int(fp),
        "falsos_negativos": int(fn),
        "encaminhados": int(tp + fp),
    }


def main() -> None:
    dados = carregar()
    y = dados["cardiopatia"]
    binarias, categoricas = colunas_uteis(dados)
    features = binarias + categoricas
    x = dados[features]
    pipe = fazer_pipeline(binarias, categoricas)
    metricas = avaliar(pipe, x, y)
    pipe.fit(x, y)
    destino = ROOT / "models" / "best_model.joblib"
    joblib.dump(pipe, destino)
    meta = {
        "modelo": "Regressão logística",
        "modo": "planilha",
        "balanceamento": "class_weight",
        "features": features,
        "binarias": binarias,
        "categoricas": categoricas,
        "limiar_encaminhar": metricas["limiar"],
        "n_registros": int(len(dados)),
        "n_cardiopatias": int(y.sum()),
        "cv": metricas,
        "origem": "planilha",
    }
    (ROOT / "models" / "model_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
