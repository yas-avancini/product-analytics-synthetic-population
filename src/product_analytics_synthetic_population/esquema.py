"""Modelo interno (uma linha por usuário e mês) e a validação dele.

O export da ferramenta é convertido para este modelo antes de montar a população (`importacao.converter`).
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from datetime import date
from pathlib import Path

FUNIL = ["view_item", "add_to_cart", "begin_checkout", "purchase"]

COLUNAS_GA4 = [
    "user_pseudo_id",
    "mes",  # AAAA-MM
    "primeira_visita",  # AAAA-MM-DD
    "canal",
    "dispositivo",
    "pais",
    "sessoes",
    *FUNIL,
    "receita",
]




def _data(txt: str) -> date | None:
    try:
        return date.fromisoformat(txt.strip())
    except (ValueError, AttributeError):
        return None


def _mes(txt: str) -> tuple[int, int] | None:
    d = _data((txt or "").strip() + "-01")
    return (d.year, d.month) if d else None


def _inteiro(txt: str) -> int | None:
    try:
        v = int(txt)
    except (ValueError, TypeError):
        return None
    return v if v >= 0 else None


def _real(txt: str) -> float | None:
    try:
        v = float(txt)
    except (ValueError, TypeError):
        return None
    return v if v >= 0 and math.isfinite(v) else None


def _problema(codigo: str, detalhe: str, ocorrencias: int = 1, exemplos: list | None = None) -> dict:
    return {"codigo": codigo, "detalhe": detalhe, "ocorrencias": ocorrencias, "exemplos": (exemplos or [])[:5]}


def validar_modelo(caminho: str | Path) -> dict:
    """Confere colunas e linhas do CSV no modelo interno. Problemas são contados por código, nunca omitidos."""
    with open(caminho, newline="", encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        colunas = leitor.fieldnames or []
        faltando = [c for c in COLUNAS_GA4 if c not in colunas]
        funil = [c for c in FUNIL if c in colunas]
        contagem: Counter = Counter()
        exemplos: dict[str, list] = {}
        vistos: set = set()
        usuarios: set = set()
        meses: set = set()
        n = 0

        def marca(codigo, linha):
            contagem[codigo] += 1
            exemplos.setdefault(codigo, []).append(linha)

        for i, l in enumerate(leitor, start=2):  # linha 1 é o cabeçalho
            n += 1
            uid = (l.get("user_pseudo_id") or "").strip()
            if not uid:
                marca("id_vazio", i)
            usuarios.add(uid)
            mes = _mes(l.get("mes", "")) if "mes" in colunas else None
            pv = _data(l.get("primeira_visita", "")) if "primeira_visita" in colunas else None
            if ("mes" in colunas and mes is None) or ("primeira_visita" in colunas and pv is None):
                marca("data_invalida", i)
            if mes and pv and mes < (pv.year, pv.month):
                marca("mes_antes_primeira_visita", i)
            if mes:
                meses.add(mes)
                if (uid, mes) in vistos:
                    marca("linha_duplicada", i)
                vistos.add((uid, mes))
            numeros = {c: _inteiro(l.get(c)) for c in ["sessoes", *funil] if c in colunas}
            if "receita" in colunas:
                numeros["receita"] = _real(l.get("receita"))
            if any(v is None for v in numeros.values()):
                marca("numero_invalido", i)
                continue
            # Só chega a uma etapa quem passou pela anterior.
            for antes, depois in zip(funil, funil[1:]):
                if numeros[depois] > 0 and numeros[antes] == 0:
                    marca("funil_inconsistente", i)
                    break

    problemas = []
    if faltando:
        problemas.append(_problema("coluna_faltando", "Faltam colunas: " + ", ".join(faltando), len(faltando), faltando))
    textos = {
        "id_vazio": "Linhas sem user_pseudo_id",
        "data_invalida": "Datas fora do formato AAAA-MM-DD (primeira_visita) ou AAAA-MM (mes)",
        "mes_antes_primeira_visita": "Mês anterior à primeira visita do usuário",
        "linha_duplicada": "Mais de uma linha para o mesmo usuário e mês",
        "numero_invalido": "Contagens ou receita vazias, negativas ou não numéricas",
        "funil_inconsistente": "Etapa do funil sem a etapa anterior",
    }
    for codigo, qtd in contagem.items():
        problemas.append(_problema(codigo, textos[codigo], qtd, exemplos[codigo]))
    return {
                "ok": not problemas,
        "n_linhas": n,
        "n_usuarios": len(usuarios),
        "meses": sorted(f"{a:04d}-{m:02d}" for a, m in meses),
        "problemas": problemas,
    }
