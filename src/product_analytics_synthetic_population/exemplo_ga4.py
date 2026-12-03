"""Loja de exemplo: usuários fictícios por mês, com segmentos plantados.

Cada usuário pertence a um segmento. Do segmento saem canal, dispositivo, atividade por mês, sessões,
funil e receita. A saída está no modelo interno (uma linha por usuário e mês); `exemplo_exportar`
transforma isso em eventos no formato de uma ferramenta real, para quem quer testar sem dados próprios.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from product_analytics_synthetic_population.esquema import FUNIL


@dataclass
class Usuarios:
    ids: np.ndarray  # str
    segmento: np.ndarray  # índice do segmento
    primeira_visita: np.ndarray  # datetime64[D]
    canal: np.ndarray  # str
    dispositivo: np.ndarray
    pais: np.ndarray
    p_base: np.ndarray  # chance de converter quando exposto a um teste, na versão A
    # Linhas por usuário e mês (só meses ativos):
    linha_usuario: np.ndarray  # índice do usuário
    linha_mes: np.ndarray  # datetime64[M]
    sessoes: np.ndarray
    funil: dict  # etapa -> contagens
    receita: np.ndarray


def _sortear_categoria(rng, dists: list[dict], idx: np.ndarray) -> np.ndarray:
    """Sorteia uma categoria por usuário a partir da distribuição do segmento dele."""
    saida = np.empty(len(idx), dtype=object)
    for s, dist in enumerate(dists):
        sel = np.flatnonzero(idx == s)
        if not len(sel):
            continue
        cats = list(dist)
        p = np.asarray([dist[c] for c in cats], dtype=float)
        saida[sel] = rng.choice(cats, size=len(sel), p=p / p.sum())
    return saida


def _pesos_por_data(segmentos: list[dict], frac_tempo: np.ndarray, deriva: dict | None) -> np.ndarray:
    """Matriz usuários × segmentos de pesos; com deriva, um segmento muda de peso ao longo da janela."""
    pesos = np.tile([s["peso"] for s in segmentos], (len(frac_tempo), 1)).astype(float)
    if deriva:
        alvo = [s["nome"] for s in segmentos].index(deriva["segmento"])
        inicio = segmentos[alvo]["peso"]
        pesos[:, alvo] = inicio + frac_tempo * (deriva["peso_fim"] - inicio)
    return pesos / pesos.sum(axis=1, keepdims=True)


def gerar_usuarios(cfg: dict, rng: np.random.Generator) -> Usuarios:
    segmentos = cfg["segmentos"]
    n = int(cfg["n_usuarios"])
    ini = np.datetime64(cfg["janela"]["inicio"], "D")
    fim = np.datetime64(cfg["janela"]["fim"], "D")
    dias = int((fim - ini).astype(int)) + 1

    offset = rng.integers(0, dias, size=n)
    primeira = ini + offset.astype("timedelta64[D]")
    frac_tempo = offset / max(dias - 1, 1)
    pesos = _pesos_por_data(segmentos, frac_tempo, cfg.get("deriva"))
    acumulado = pesos.cumsum(axis=1)
    segmento = (rng.random((n, 1)) > acumulado).sum(axis=1)

    canal = _sortear_categoria(rng, [s["canal"] for s in segmentos], segmento)
    dispositivo = _sortear_categoria(rng, [s["dispositivo"] for s in segmentos], segmento)
    paises = cfg["paises"]
    p_pais = np.asarray(list(paises.values()), dtype=float)
    pais = rng.choice(list(paises), size=n, p=p_pais / p_pais.sum())

    # Chance de converter num teste: Beta em torno da taxa do segmento (heterogeneidade individual).
    kappa = float(cfg.get("concentracao_individual", 30))
    media = np.asarray([s["conv_teste"] for s in segmentos])[segmento]
    p_base = rng.beta(media * kappa, (1 - media) * kappa)

    epoch = (primeira - np.datetime64("1970-01-01", "D")).astype(int) * 86400
    ids = np.asarray([f"{a}.{t}" for a, t in zip(rng.integers(10**9, 10**10, size=n), epoch)], dtype=object)
    if len(set(ids)) != n:
        raise RuntimeError("ids repetidos; troque a semente")

    # Meses: o primeiro é sempre ativo; os seguintes, com a chance de atividade do segmento.
    m0 = primeira.astype("datetime64[M]")
    m_fim = fim.astype("datetime64[M]")
    k = (m_fim - m0).astype(int) + 1
    usuario = np.repeat(np.arange(n), k)
    passo = np.arange(k.sum()) - np.repeat(k.cumsum() - k, k)
    mes = np.repeat(m0, k) + passo.astype("timedelta64[M]")
    ativo_seg = np.asarray([s["ativo_mes"] for s in segmentos])
    ativo = (passo == 0) | (rng.random(len(usuario)) < ativo_seg[segmento[usuario]])
    usuario, mes = usuario[ativo], mes[ativo]
    seg_l = segmento[usuario]

    mu = np.asarray([s["sessoes_media"] for s in segmentos])[seg_l]
    forma = np.asarray([s["sessoes_forma"] for s in segmentos])[seg_l]
    extra_mu = np.maximum(mu - 1, 1e-6)
    sessoes = 1 + rng.negative_binomial(forma, forma / (forma + extra_mu))

    funil, chegou = {}, np.ones(len(usuario), dtype=bool)
    for etapa in FUNIL:
        p = np.asarray([s["funil"][etapa] for s in segmentos])[seg_l]
        chegou = chegou & (rng.random(len(usuario)) < p)
        funil[etapa] = np.where(chegou, 1 + rng.poisson(0.3 * (sessoes - 1)), 0)
    mediana = np.asarray([s["receita"]["mediana"] for s in segmentos])[seg_l]
    sigma = np.asarray([s["receita"]["sigma"] for s in segmentos])[seg_l]
    receita = np.round(funil["purchase"] * rng.lognormal(np.log(mediana), sigma), 2)

    return Usuarios(ids, segmento, primeira, canal, dispositivo, pais, p_base,
                    usuario, mes, sessoes, funil, receita)


def linhas_csv(u: Usuarios):
    """Linhas no modelo interno, ordenadas por usuário e mês."""
    ordem = np.lexsort((u.linha_mes, u.linha_usuario))
    for i in ordem:
        j = u.linha_usuario[i]
        yield {
            "user_pseudo_id": u.ids[j],
            "mes": str(u.linha_mes[i]),
            "primeira_visita": str(u.primeira_visita[j]),
            "canal": u.canal[j],
            "dispositivo": u.dispositivo[j],
            "pais": u.pais[j],
            "sessoes": int(u.sessoes[i]),
            **{e: int(u.funil[e][i]) for e in FUNIL},
            "receita": f"{u.receita[i]:.2f}",
        }


def para_data(d64) -> date:
    return date.fromisoformat(str(d64))
