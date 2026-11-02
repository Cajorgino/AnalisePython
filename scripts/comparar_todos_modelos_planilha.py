"""Avalia todos os modelos do registro na planilha, com validação cruzada."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.models import get_model_registry  # noqa: E402
from treinar_planilha import colunas_uteis, fazer_pipeline  # noqa: E402


def pesos_balanceados(y: pd.Series) -> dict[int, float]:
    n = len(y)
    classes = y.nunique()
    return {int(classe): n / (classes * int((y == classe).sum())) for classe in y.unique()}


def carregar(caminho: Path) -> pd.DataFrame:
    bruto = pd.read_csv(caminho).dropna(subset=["registro_planilha"]).drop_duplicates("registro_planilha")
    liquido = bruto["polidramnio_oligoidramnio"].fillna("").astype(str).str.lower()

    def coluna(nome: str, padrao: int = 0) -> pd.Series:
        if nome not in bruto.columns:
            return pd.Series(padrao, index=bruto.index)
        return bruto[nome].fillna(padrao)

    return pd.DataFrame({
        "prematuridade": coluna("prematuridade").astype(int),
        "gestacao_gemelar": (bruto["tipo_gestacao"].fillna("").astype(str).str.lower() == "gemelar").astype(int),
        "paridade": coluna("paridade").astype(int).astype(str),
        "etnia": bruto["etnia"].fillna("Não informada").astype(str),
        "imc_gestacional_categoria": coluna("imc_gestacional_categoria", -1).astype(int).astype(str),
        "abortamentos_previos": coluna("abortamentos_previos").astype(int),
        "historia_familiar_cardiopatia": coluna("historico_familiar_chd").astype(int),
        "diabetes_gestacional": coluna("diabetes_gestacional").astype(int),
        "diabetes_pre_gestacional": coluna("diabetes_pre_gestacional").astype(int),
        "lupus": coluna("lupus_eritomatoso_sistemico").astype(int),
        "sindrome_sjogren": coluna("sindrome_sjogren").astype(int),
        "fenilcetonuria": coluna("fenilcetonuria").astype(int),
        "rubeola": coluna("rubeola").astype(int),
        "doenca_tireoide": coluna("doencas_tireoidianas").astype(int),
        "hipertensao_cronica": coluna("hipertensao_cronica").astype(int),
        "hipertensao_pre_eclampsia": coluna("hipertensao_pre_eclampsia").astype(int),
        "eclampsia": coluna("eclampsia").astype(int),
        "drogas_ilicitas": coluna("drogas_ilicitas").astype(int),
        "licitas_teratogenicas": coluna("licitas_teratogenicas").astype(int),
        "polidramnio": (liquido == "polidramnio").astype(int),
        "oligodramnio": (liquido == "oligodramnio").astype(int),
        "infeccao_materna_bacteriana": coluna("infeccao_materna_bacteriana").astype(int),
        "cardiopatia": coluna("chd_confirmada").astype(int),
    })


def avaliar(nome: str, x: pd.DataFrame, y: pd.Series, binarias: list[str], categoricas: list[str]) -> dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(y), dtype=float)
    aucs = []
    for treino, teste in cv.split(x, y):
        pesos = pesos_balanceados(y.iloc[treino])
        estimador = get_model_registry(class_weight=pesos)[nome]
        pipe = fazer_pipeline(binarias, categoricas)
        pipe.steps[-1] = ("clf", estimador)
        fold = clone(pipe)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fold.fit(x.iloc[treino], y.iloc[treino])
            prob = fold.predict_proba(x.iloc[teste])[:, 1]
        oof[teste] = prob
        aucs.append(roc_auc_score(y.iloc[teste], prob))

    positivos = int((y == 1).sum()) or 1
    cortes = np.unique(np.round(oof, 4))
    limiar = 0.5
    atinge = False
    for corte in cortes:
        achados = int(((oof >= corte) & (y.to_numpy() == 1)).sum())
        if achados / positivos >= 0.80:
            limiar = float(corte)
            atinge = True
    previsto = oof >= limiar
    tn, fp, fn, tp = confusion_matrix(y, previsto, labels=[0, 1]).ravel()
    return {
        "modelo": nome,
        "auc": round(float(np.mean(aucs)), 3),
        "auc_dp": round(float(np.std(aucs)), 3),
        "pr_auc": round(float(average_precision_score(y, oof)), 3),
        "limiar": round(limiar, 4),
        "atinge_80": atinge,
        "sensibilidade": round(tp / max(tp + fn, 1), 3),
        "especificidade": round(tn / max(tn + fp, 1), 3),
        "valor_preditivo": round(tp / max(tp + fp, 1), 3),
        "encaminhados": int(tp + fp),
        "verdadeiros_positivos": int(tp),
        "falsos_negativos": int(fn),
    }


def main() -> None:
    caminho = Path(sys.argv[1])
    dados = carregar(caminho)
    y = dados["cardiopatia"]
    binarias, categoricas = colunas_uteis(dados)
    x = dados[binarias + categoricas]
    nomes = list(get_model_registry(class_weight={0: 1.0, 1: 1.0}))
    saida = []
    for nome in nomes:
        print(f"avaliando {nome}", flush=True)
        item = avaliar(nome, x, y, binarias, categoricas)
        saida.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)
    resumo = {
        "n": int(len(dados)),
        "cardiopatias": int(y.sum()),
        "modelos": saida,
    }
    destino = ROOT / "models" / "comparacao_todos.json"
    destino.write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"gravado": str(destino), "n": resumo["n"], "modelos": len(saida)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
