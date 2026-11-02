"""Treina o SVM da planilha. A regressão logística continua responsável pela explicação."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from comparar_todos_modelos_planilha import carregar  # noqa: E402
from src.models import get_model_registry  # noqa: E402
from treinar_planilha import colunas_uteis, fazer_pipeline  # noqa: E402
from comparar_todos_modelos_planilha import pesos_balanceados  # noqa: E402


def main() -> None:
    caminho = Path(sys.argv[1])
    dados = carregar(caminho)
    y = dados["cardiopatia"]
    binarias, categoricas = colunas_uteis(dados)
    x = dados[binarias + categoricas]
    pesos = pesos_balanceados(y)
    svm = get_model_registry(class_weight=pesos)["SVM"]
    pipe = fazer_pipeline(binarias, categoricas)
    pipe.steps[-1] = ("clf", svm)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(x, y)
    destino = ROOT / "models" / "svm_planilha.joblib"
    joblib.dump(pipe, destino)
    meta = {
        "modelo": "SVM",
        "papel": "classificacao",
        "analise": "regressao_logistica",
        "limiar": 0.009,
        "n_registros": int(len(dados)),
        "n_cardiopatias": int(y.sum()),
        "features": binarias + categoricas,
    }
    (ROOT / "models" / "svm_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"gravado": str(destino), "n": meta["n_registros"], "casos": meta["n_cardiopatias"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
