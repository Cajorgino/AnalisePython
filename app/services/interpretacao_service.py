"""Interpretação clínica individualizada — Fase 2 (longitudinal + texto gestante).

Não altera probabilidade/classe/SHAP do CatBoost. Apenas narra o contexto recebido.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from app.config import get_settings
from app.prompts.interpretacao_system_v2 import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_user_prompt,
)
from app.schemas_interpretacao import FatorExplicado, InterpretacaoRequest, InterpretacaoResponse
from app.services.gemini_client import (
    GeminiUnavailableError,
    gemini_disponivel,
    gerar_narrativa,
)

logger = logging.getLogger(__name__)

_LABELS_CAMPO = {
    "idade_gestacional": "Idade gestacional",
    "pressao_sistolica": "PA sistólica",
    "bpm_materno": "BPM materno",
    "saturacao": "Saturação",
    "imc_pre_gestacional": "IMC pré-gestacional",
    "probabilidade_risco": "Probabilidade CatBoost",
    "classificacao_risco": "Classificação de risco",
}


def _ecoar_predicao(pred: dict[str, Any]) -> dict[str, Any]:
    """Força eco da verdade CatBoost (ignora qualquer alteração do LLM)."""
    return {
        "probabilidade_risco": pred.get("probabilidade_risco"),
        "classificacao_risco": pred.get("classificacao_risco"),
        "analise_id": pred.get("analise_id"),
    }


_NOMES_FATOR = {
    "idade_materna": "Idade materna",
    "etnia": "Etnia",
    "imc_pre_gestacional": "IMC pré-gestacional",
    "paridade": "Paridade",
    "abortamentos_previos": "Abortamentos prévios",
    "historia_natimorto": "História de natimorto",
    "filho_anterior_cardiopatia": "Filho anterior com cardiopatia",
    "historia_familiar_cardiopatia": "História familiar de cardiopatia",
    "diabetes_pre_gestacional": "Diabetes pré-gestacional",
    "diabetes_gestacional": "Diabetes gestacional",
    "lupus": "Lúpus",
    "fenilcetonuria": "Fenilcetonúria",
    "doenca_tireoide": "Doença da tireoide",
    "hipertensao_cronica": "Hipertensão crônica",
    "rubeola": "Rubéola",
    "citomegalovirus": "Citomegalovírus",
    "toxoplasmose": "Toxoplasmose",
    "sifilis": "Sífilis",
    "isotretinoina": "Isotretinoína",
    "acido_valproico": "Ácido valproico",
    "litio": "Lítio",
    "alcool": "Álcool",
    "tabagismo": "Tabagismo",
    "drogas_ilicitas": "Drogas ilícitas",
    "solventes": "Solventes",
    "pesticidas": "Pesticidas",
    "idade_gestacional": "Idade gestacional",
    "gestacao_gemelar": "Gestação gemelar",
    "corionicidade": "Corionicidade",
    "translucencia_nucal_aumentada": "Translucência nucal aumentada",
    "alteracao_ducto_venoso": "Alteração do ducto venoso",
    "regurgitacao_tricuspide": "Regurgitação tricúspide",
    "malformacao_extracardiaca": "Malformação extracardíaca",
    "restricao_crescimento_fetal": "Restrição de crescimento fetal",
    "polidramnio": "Polidrâmnio",
    "oligodramnio": "Oligodrâmnio",
    "prematuridade": "Prematuridade",
    "sindrome_sjogren": "Síndrome de Sjögren",
    "eclampsia": "Eclâmpsia",
    "hipertensao_pre_eclampsia": "Pré-eclâmpsia",
    "licitas_teratogenicas": "Lícitas teratogênicas",
    "infeccao_materna_bacteriana": "Infecção materna bacteriana",
    "imc_gestacional_categoria": "IMC gestacional",
}


def _nome_fator(codigo: str) -> str:
    chave = str(codigo or "").strip()
    if chave in _NOMES_FATOR:
        return _NOMES_FATOR[chave]
    return chave.replace("_", " ").strip().capitalize() or "Fator clínico"


def _frase_fator(aumenta: bool, principal: bool) -> str:
    if principal and aumenta:
        return "É o que mais pesa para maior atenção nesta triagem."
    if principal and not aumenta:
        return "É o que mais pesa para menor atenção nesta triagem."
    if aumenta:
        return "Também pesa para maior atenção, em menor grau."
    return "Pesa para menor atenção nesta triagem."


def _fatores_from_shap(shap: Any, limit: int = 8) -> list[FatorExplicado]:
    if not isinstance(shap, list):
        return []
    itens = [item for item in shap if isinstance(item, dict)]
    fatores: list[FatorExplicado] = []
    for indice, item in enumerate(itens[:limit]):
        feat = str(item.get("feature") or item.get("nome") or "").strip()
        impact = item.get("impact", item.get("impacto"))
        try:
            impact_f = float(impact) if impact is not None else None
        except (TypeError, ValueError):
            impact_f = None
        aumenta = (impact_f or 0) >= 0
        fatores.append(
            FatorExplicado(
                feature=_nome_fator(feat),
                impacto=impact_f,
                explicacao=_frase_fator(aumenta, indice == 0),
            )
        )
    return fatores


def _pct_br(prob: float | None) -> str | None:
    if prob is None:
        return None
    return f"{prob * 100:.1f}".replace(".", ",") + "%"


def _inteiro(valor: Any) -> int | None:
    if valor is None or valor == "":
        return None
    try:
        return int(round(float(valor)))
    except (TypeError, ValueError):
        return None


def _risco_feminino(risco: str) -> str:
    return {"baixo": "baixa", "moderado": "moderada", "alto": "alta"}.get(risco, risco)


def _fmt_valor(campo: str, valor: Any) -> str:
    if valor is None:
        return "N/D"
    if campo == "probabilidade_risco":
        try:
            return f"{float(valor) * 100:.1f}%"
        except (TypeError, ValueError):
            return str(valor)
    if isinstance(valor, float):
        return f"{valor:.1f}" if abs(valor) >= 1 else f"{valor:.4f}"
    return str(valor)


def _deltas_from_numericos(ctx: InterpretacaoRequest) -> list[str]:
    raw = getattr(ctx, "deltas_numericos", None)
    if raw is None and isinstance(getattr(ctx, "__dict__", None), dict):
        raw = ctx.__dict__.get("deltas_numericos")
    # Pydantic extra / model_dump
    data = ctx.model_dump(mode="json") if hasattr(ctx, "model_dump") else {}
    items = data.get("deltas_numericos") if isinstance(data, dict) else None
    if not isinstance(items, list):
        items = raw if isinstance(raw, list) else []

    frases: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        campo = str(item.get("campo") or "")
        if not campo:
            continue
        label = _LABELS_CAMPO.get(campo, campo.replace("_", " "))
        ant = item.get("anterior")
        atu = item.get("atual")
        unidade = item.get("unidade") or ""
        uni_txt = f" {unidade}" if unidade and unidade != "fracao" else ""
        if campo == "classificacao_risco":
            frases.append(f"{label}: {ant or 'N/D'} → {atu or 'N/D'}")
            continue
        frases.append(
            f"{label}: {_fmt_valor(campo, ant)} → {_fmt_valor(campo, atu)}{uni_txt}".rstrip()
        )
    return frases


_IMC_FAIXA = {0: "normal", 1: "acima de 24,9", 2: "abaixo de 18,5"}
_PARIDADE_ROTULO = {0: "primigesta", 1: "1 filho", 2: "2 filhos", 3: "mais de 3 filhos"}
_ACHADOS_POSITIVOS = (
    ("prematuridade", "prematuridade"),
    ("historico_familiar_chd", "cardiopatia em primeiro grau"),
    ("diabetes_gestacional", "diabetes gestacional"),
    ("diabetes_pre_gestacional", "diabetes prévio"),
    ("lupus_eritomatoso_sistemico", "lúpus"),
    ("sindrome_sjogren", "síndrome de Sjögren"),
    ("hipotireoidismo", "hipotireoidismo"),
    ("hipertireoidismo", "hipertireoidismo"),
    ("doencas_tireoidianas", "doença da tireoide"),
    ("hipertensao_cronica", "hipertensão crônica"),
    ("hipertensao_pre_eclampsia", "pré-eclâmpsia"),
    ("eclampsia", "eclâmpsia"),
    ("drogas_ilicitas", "drogas ilícitas"),
    ("licitas_teratogenicas", "exposição a lícitas teratogênicas"),
    ("infeccao_materna_bacteriana", "infecção bacteriana"),
    ("rubeola", "rubéola"),
    ("fenilcetonuria", "fenilcetonúria"),
)


def _trechos_descritivos(consulta: Any) -> list[str]:
    """Descreve só o que a ficha traz. Não menciona campo vazio."""
    if not isinstance(consulta, dict):
        return []
    frases: list[str] = []
    if consulta.get("chd_confirmada") is True:
        frases.append("A ficha registra cardiopatia congênita confirmada.")
    elif consulta.get("chd_confirmada") is False:
        frases.append("A ficha não registra cardiopatia congênita confirmada.")

    idade = consulta.get("idade_crianca_meses")
    if idade not in (None, ""):
        frases.append(f"A criança tem {idade} meses.")

    etnia = consulta.get("etnia")
    if isinstance(etnia, str) and etnia.strip() and etnia.strip().lower() not in {"null", "nao informada", "não informada"}:
        frases.append(f"Etnia registrada: {etnia.strip()}.")

    paridade = consulta.get("paridade")
    if paridade not in (None, ""):
        try:
            rotulo_paridade = _PARIDADE_ROTULO.get(int(paridade))
        except (TypeError, ValueError):
            rotulo_paridade = None
        if rotulo_paridade:
            frases.append(f"Paridade: {rotulo_paridade}.")

    imc = consulta.get("imc_gestacional_categoria")
    if imc not in (None, ""):
        try:
            faixa = _IMC_FAIXA.get(int(imc))
        except (TypeError, ValueError):
            faixa = None
        if faixa:
            frases.append(f"IMC gestacional na faixa {faixa}.")

    ativos: list[str] = []
    for chave, nome in _ACHADOS_POSITIVOS:
        if consulta.get(chave) is True:
            ativos.append(nome)
    if str(consulta.get("tipo_gestacao") or "").strip().lower() == "gemelar":
        ativos.append("gestação gemelar")
    liquido = str(consulta.get("polidramnio_oligoidramnio") or "").strip().lower()
    if liquido == "polidramnio":
        ativos.append("polidrâmnio")
    elif liquido == "oligodramnio":
        ativos.append("oligodrâmnio")
    if ativos:
        frases.append("Registros positivos: " + ", ".join(ativos) + ".")
    return frases


def _texto_gestante(risco: str, tem_longitudinal: bool) -> str:
    return (
        "Este texto descreve os campos da ficha que entram no modelo. "
        "O escore não estima a chance de cardiopatia e não define o ecocardiograma."
    )


def interpretar_gestante_mock(ctx: InterpretacaoRequest) -> InterpretacaoResponse:
    started = time.perf_counter()
    pred = ctx.predicao_catboost or {}
    data = ctx.model_dump(mode="json")

    risco = str(pred.get("classificacao_risco") or "baixo")
    prob = pred.get("probabilidade_risco")
    try:
        prob_f = float(prob) if prob is not None else None
    except (TypeError, ValueError):
        prob_f = None

    fatores = _fatores_from_shap(pred.get("shap"))
    deltas = _deltas_from_numericos(ctx)
    tem_longitudinal = len(deltas) > 0

    risco_txt = str(risco).strip().lower() or "baixo"
    prob_txt = _pct_br(prob_f)

    resumo_medico = "Escore do modelo"
    if prob_txt:
        resumo_medico += f" {prob_txt}"
    resumo_medico += "."
    trechos = _trechos_descritivos(data.get("consulta_atual") if isinstance(data, dict) else None)
    if trechos:
        resumo_medico += " " + " ".join(trechos)

    if tem_longitudinal:
        resumo_medico += " A evolução dos sinais entre as consultas está descrita neste laudo."

    pred_ant = data.get("predicao_anterior") if isinstance(data, dict) else None
    if tem_longitudinal and isinstance(pred_ant, dict) and pred_ant.get("classificacao_risco"):
        ant_risco = str(pred_ant.get("classificacao_risco")).strip().lower()
        ant_prob = None
        try:
            if pred_ant.get("probabilidade_risco") is not None:
                ant_prob = _pct_br(float(pred_ant.get("probabilidade_risco")))
        except (TypeError, ValueError):
            ant_prob = None
        ant_txt = _risco_feminino(ant_risco)
        if ant_risco == risco_txt:
            resumo_medico += (
                f" A classificação se mantém {ant_txt} em relação à consulta anterior."
            )
        else:
            extra = f" ({ant_prob})" if ant_prob else ""
            resumo_medico += (
                f" Na consulta anterior, a classificação era {ant_txt}{extra}."
            )

    recomendacoes = [
        "Ler este resumo junto com o exame e os dados desta consulta.",
    ]
    if tem_longitudinal:
        recomendacoes.append(
            "Comparar a evolução dos sinais clínicos com o exame atual."
        )
    if pred.get("recomenda_ecocardiograma"):
        prioridade = pred.get("prioridade_ecocardiograma") or "não informada"
        recomendacoes.append(
            "Considerar a priorização do ecocardiograma fetal conforme o protocolo do serviço "
            f"(prioridade {prioridade})."
        )

    elapsed_ms = (time.perf_counter() - started) * 1000.0

    return InterpretacaoResponse(
        mock=True,
        model_id="mock-fase2",
        prompt_version=PROMPT_VERSION,
        schema_version=str(ctx.schema_version or "1.1"),
        cache_hit=False,
        resumo_medico=resumo_medico,
        resumo_gestante=_texto_gestante(risco, tem_longitudinal),
        fatores_explicados=fatores,
        recomendacoes=recomendacoes,
        deltas=deltas,
        predicao_ecoada=_ecoar_predicao(pred),
        tokens_in=0,
        tokens_out=0,
        latency_ms=round(elapsed_ms, 3),
        aviso="Fallback mock Fase 2: Vertex/Gemini indisponível ou desabilitado.",
    )


def _parse_fatores_llm(raw: list[dict[str, Any]], shap_fallback: Any) -> list[FatorExplicado]:
    fatores: list[FatorExplicado] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        feat = str(item.get("feature") or item.get("nome") or "").strip()
        if not feat:
            continue
        impact = item.get("impacto", item.get("impact"))
        try:
            impact_f = float(impact) if impact is not None else None
        except (TypeError, ValueError):
            impact_f = None
        expl = str(item.get("explicacao") or item.get("explanation") or "").strip()
        if not expl or "SHAP" in expl or "sem recálculo" in expl.lower() or "sem recalculo" in expl.lower():
            aumenta = (impact_f or 0) >= 0
            expl = _frase_fator(aumenta, len(fatores) == 0)
        fatores.append(FatorExplicado(feature=_nome_fator(feat), impacto=impact_f, explicacao=expl))
    return fatores if fatores else _fatores_from_shap(shap_fallback)


def interpretar_gestante_gemini(ctx: InterpretacaoRequest) -> InterpretacaoResponse:
    settings = get_settings()
    started = time.perf_counter()
    pred = ctx.predicao_catboost or {}

    payload = ctx.model_dump(mode="json")
    user_prompt = build_user_prompt(json.dumps(payload, ensure_ascii=False, default=str))

    narrativa, meta = gerar_narrativa(SYSTEM_PROMPT, user_prompt, settings)

    fatores = _parse_fatores_llm(narrativa.fatores_explicados, pred.get("shap"))
    deltas = [str(d).strip() for d in (narrativa.deltas or []) if str(d).strip()]
    if not deltas:
        deltas = _deltas_from_numericos(ctx)

    resumo_gestante = (narrativa.resumo_gestante or "").strip() or None
    if not resumo_gestante:
        risco = str(pred.get("classificacao_risco") or "baixo")
        resumo_gestante = _texto_gestante(risco, len(_deltas_from_numericos(ctx)) > 0)

    elapsed_ms = (time.perf_counter() - started) * 1000.0

    return InterpretacaoResponse(
        mock=False,
        model_id=str(meta.get("model_id") or settings.gemini_model),
        prompt_version=PROMPT_VERSION,
        schema_version=str(ctx.schema_version or "1.1"),
        cache_hit=False,
        resumo_medico=narrativa.resumo_medico.strip(),
        resumo_gestante=resumo_gestante,
        fatores_explicados=fatores,
        recomendacoes=[str(r).strip() for r in (narrativa.recomendacoes or []) if str(r).strip()],
        deltas=deltas,
        predicao_ecoada=_ecoar_predicao(pred),
        tokens_in=int(meta.get("tokens_in") or 0),
        tokens_out=int(meta.get("tokens_out") or 0),
        latency_ms=round(elapsed_ms, 3),
        aviso=None,
    )


def interpretar_gestante(ctx: InterpretacaoRequest) -> InterpretacaoResponse:
    """Entrada única: tenta Gemini; fallback mock se configurado."""
    settings = get_settings()

    if gemini_disponivel(settings):
        try:
            return interpretar_gestante_gemini(ctx)
        except GeminiUnavailableError as exc:
            logger.warning("Gemini indisponível: %s", exc)
            if not settings.interpretacao_fallback_mock:
                raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Erro inesperado no Gemini: %s", exc)
            if not settings.interpretacao_fallback_mock:
                raise

    return interpretar_gestante_mock(ctx)
