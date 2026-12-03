"""Conferência de fidelidade e de privacidade da população sintética.

Fidelidade: a população sintética reproduz os usuários reais? Três eixos, cada um com margem fixada antes
dos dados (spec do plano de teste, seção 5) e veredito em três zonas, pelo intervalo de 90%:
- Equivalente: o intervalo inteiro dentro da margem.
- Diferente: o intervalo inteiro fora da margem.
- Inconclusivo: o intervalo cruza a borda. Não é "igual": é "não sabemos".

A comparação é contra usuários reais que o gerador **não** viu (holdout), para não premiar decoreba.

Privacidade: a população não pode estar mais perto dos usuários usados no treino do que usuários reais
novos estariam. Como muitos usuários reais são idênticos entre si (uma sessão, nada no funil), "nenhum
sintético igual a um real" é impossível; a régua é a comparação com o holdout.
"""

from __future__ import annotations

import math

import numpy as np

from product_analytics_synthetic_population.populacao import CATEGORICAS, COLUNAS, NUMERICAS, tamanho

Z90 = 1.6448536269514722
MARGENS = {"proporcao_pp": 2.0, "ks": 0.05, "correlacao": 0.10}
FOLGA_COPIAS_PP = 2.0  # cópias exatas: sintético pode passar o holdout em no máximo 2 p.p.


def _zona(lo: float, hi: float, margem: float) -> str:
    if -margem <= lo and hi <= margem:
        return "equivalente"
    if lo > margem or hi < -margem:
        return "diferente"
    return "inconclusivo"


def _wilson(x: int, n: int) -> tuple[float, float]:
    p = x / n
    d = 1 + Z90**2 / n
    c = (p + Z90**2 / (2 * n)) / d
    h = Z90 * math.sqrt(p * (1 - p) / n + Z90**2 / (4 * n * n)) / d
    return c - h, c + h


def diferenca_proporcoes(x1: int, n1: int, x2: int, n2: int) -> tuple[float, float, float]:
    """p1 − p2 com IC 90% de Newcombe (escore de Wilson, amostras independentes)."""
    p1, p2 = x1 / n1, x2 / n2
    l1, u1 = _wilson(x1, n1)
    l2, u2 = _wilson(x2, n2)
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def ks(a: np.ndarray, b: np.ndarray) -> float:
    """Distância de Kolmogorov–Smirnov entre duas amostras (maior diferença entre as acumuladas)."""
    a, b = np.sort(a), np.sort(b)
    grade = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grade, "right") / len(a) - np.searchsorted(b, grade, "right") / len(b))))


def _postos(x: np.ndarray) -> np.ndarray:
    """Postos com empates na média (para a correlação de Spearman)."""
    valores, inverso, contagem = np.unique(x, return_inverse=True, return_counts=True)
    fim = np.cumsum(contagem)
    return ((fim - contagem + 1 + fim) / 2)[inverso]


def correlacoes(perfis: dict) -> np.ndarray:
    m = np.column_stack([_postos(np.asarray(perfis[c], dtype=float)) for c in NUMERICAS])
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.corrcoef(m, rowvar=False)
    return np.nan_to_num(r)


def comparar(real: dict, sint: dict, semente: int = 0, n_boot: int = 200, margens: dict = MARGENS) -> dict:
    rng = np.random.default_rng(semente)
    n_r, n_s = tamanho(real), tamanho(sint)

    categorias = []
    for c in CATEGORICAS:
        for cat in np.unique(np.concatenate([real[c], sint[c]])):
            xs, xr = int((sint[c] == cat).sum()), int((real[c] == cat).sum())
            d, lo, hi = diferenca_proporcoes(xs, n_s, xr, n_r)
            categorias.append({
                "coluna": c, "categoria": str(cat), "real": round(xr / n_r, 4), "sintetico": round(xs / n_s, 4),
                "diferenca_pp": round(100 * d, 2), "ic90": [round(100 * lo, 2), round(100 * hi, 2)],
                "zona": _zona(100 * lo, 100 * hi, margens["proporcao_pp"]),
            })

    boot_ks = {c: [] for c in NUMERICAS}
    boot_corr = []
    for _ in range(n_boot):
        ir, is_ = rng.integers(0, n_r, n_r), rng.integers(0, n_s, n_s)
        rb = {c: real[c][ir] for c in NUMERICAS}
        sb = {c: sint[c][is_] for c in NUMERICAS}
        for c in NUMERICAS:
            boot_ks[c].append(ks(rb[c], sb[c]))
        boot_corr.append(correlacoes(sb) - correlacoes(rb))

    numericas = []
    for c in NUMERICAS:
        lo, hi = np.percentile(boot_ks[c], [5, 95])
        d = ks(real[c], sint[c])
        # KS é sempre ≥ 0: equivalente se o limite superior ficar abaixo da margem.
        zona = "equivalente" if hi <= margens["ks"] else ("diferente" if lo > margens["ks"] else "inconclusivo")
        numericas.append({
            "coluna": c, "media_real": round(float(np.mean(real[c])), 3), "media_sintetica": round(float(np.mean(sint[c])), 3),
            "ks": round(d, 4), "ic90": [round(float(lo), 4), round(float(hi), 4)], "zona": zona,
        })

    dif = correlacoes(sint) - correlacoes(real)
    boot = np.asarray(boot_corr)
    pares = []
    for i in range(len(NUMERICAS)):
        for j in range(i + 1, len(NUMERICAS)):
            lo, hi = np.percentile(boot[:, i, j], [5, 95])
            pares.append({
                "par": f"{NUMERICAS[i]} × {NUMERICAS[j]}", "diferenca": round(float(dif[i, j]), 4),
                "ic90": [round(float(lo), 4), round(float(hi), 4)],
                "zona": _zona(float(lo), float(hi), margens["correlacao"]),
            })

    todas = categorias + numericas + pares
    contagem = {z: sum(x["zona"] == z for x in todas) for z in ["equivalente", "inconclusivo", "diferente"]}
    veredito = "fiel" if contagem["equivalente"] == len(todas) else ("infiel" if contagem["diferente"] else "inconclusivo")
    return {
        "veredito": veredito, "contagem": contagem, "margens": margens, "n_real": n_r, "n_sintetico": n_s,
        "n_bootstrap": n_boot, "categorias": categorias, "numericas": numericas, "correlacoes": pares,
    }


def _matriz_distancia(perfis: dict, escala: dict) -> tuple[np.ndarray, np.ndarray]:
    num = np.column_stack([np.log1p(np.asarray(perfis[c], dtype=float)) / escala[c] for c in NUMERICAS])
    cat = np.column_stack([perfis[c] for c in CATEGORICAS])
    return num, cat


def _distancia_minima(origem, destino, lote: int = 500) -> np.ndarray:
    """Para cada linha de origem, a distância à linha mais próxima de destino.

    Distância = euclidiana nas colunas numéricas (log e padronizadas) + 1 por categoria diferente.
    """
    num_o, cat_o = origem
    num_d, cat_d = destino
    saida = np.empty(len(num_o))
    for i in range(0, len(num_o), lote):
        dn = np.sqrt(((num_o[i:i + lote, None, :] - num_d[None, :, :]) ** 2).sum(-1))
        dc = (cat_o[i:i + lote, None, :] != cat_d[None, :, :]).sum(-1)
        saida[i:i + lote] = (dn + dc).min(axis=1)
    return saida


def privacidade(treino: dict, holdout: dict, sint: dict, semente: int = 0, amostra: int = 3000) -> dict:
    """Compara a proximidade sintético→treino com a de reais novos (holdout)→treino.

    Cópias exatas: diferença (sintético − holdout) com IC 90%, em três zonas contra a folga de 2 p.p.
    Distância mediana: o sintético não pode ficar mais perto do treino que 90% da distância do holdout.
    """
    rng = np.random.default_rng(semente)
    escala = {c: (np.std(np.log1p(np.asarray(treino[c], dtype=float))) or 1.0) for c in NUMERICAS}
    m_treino = _matriz_distancia(treino, escala)

    def medir(perfis):
        idx = rng.choice(tamanho(perfis), size=min(amostra, tamanho(perfis)), replace=False)
        num, cat = _matriz_distancia(perfis, escala)
        return _distancia_minima((num[idx], cat[idx]), m_treino)

    ds, dh = medir(sint), medir(holdout)
    cs, ch = int((ds == 0).sum()), int((dh == 0).sum())
    d, lo, hi = diferenca_proporcoes(cs, len(ds), ch, len(dh))
    med_s, med_h = float(np.median(ds)), float(np.median(dh))
    perto_demais = med_s < 0.9 * med_h
    if 100 * lo > FOLGA_COPIAS_PP or perto_demais:
        status = "reprovada"
    elif 100 * hi <= FOLGA_COPIAS_PP:
        status = "ok"
    else:
        status = "inconclusiva"
    return {
        "ok": status == "ok", "status": status,
        "sintetico": {"copias_exatas_pp": round(100 * cs / len(ds), 2), "distancia_mediana": round(med_s, 4)},
        "holdout": {"copias_exatas_pp": round(100 * ch / len(dh), 2), "distancia_mediana": round(med_h, 4)},
        "diferenca_copias_pp": round(100 * d, 2), "ic90_pp": [round(100 * lo, 2), round(100 * hi, 2)],
        "regra": (f"Cópias exatas do treino: sintético − holdout com IC 90% abaixo de +{FOLGA_COPIAS_PP:g} p.p.; "
                  "distância mediana ao treino ≥ 90% da do holdout."),
    }


def resumo_segmentos_md(seg_resumo: dict, linhas: list[dict]) -> str:
    estab = seg_resumo["estabilidade_por_k"].get(str(seg_resumo["k_agrupamento"]))
    texto = [
        "## Segmentos",
        "",
        f"{len(linhas)} grupos: 2 por regra fixa e {seg_resumo['k_agrupamento']} descobertos pelo comportamento"
        + (f" (estabilidade entre reamostragens {estab:.2f}; mínimo {seg_resumo['estabilidade_minima']:g})." if estab else "."),
        "",
        "| Segmento | Reais | Sintéticos | Diferença (p.p.) | IC 90% | Zona |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for l in linhas:
        texto.append(f"| {l['segmento']} | {100 * l['real']:.1f}% | {100 * l['sintetico']:.1f}% | {l['diferenca_pp']} | "
                     f"{l['ic90'][0]} a {l['ic90'][1]} | {l['zona']} |")
    texto += ["", "Regras: " + "; ".join(f"{k}: {v}" for k, v in seg_resumo["regras"].items()) + ".", ""]
    return "\n".join(texto) + "\n"


def resumo_md(fid: dict, priv: dict) -> str:
    """Resumo em linguagem simples, com o tamanho da diferença junto do veredito."""
    titulos = {"fiel": "Fiel", "infiel": "Não fiel", "inconclusivo": "Inconclusivo"}
    c = fid["contagem"]
    linhas = [
        f"# Fidelidade da população sintética: {titulos[fid['veredito']]}",
        "",
        f"Comparada com {fid['n_real']} usuários reais que o gerador não viu. "
        f"{c['equivalente']} comparações equivalentes, {c['inconclusivo']} inconclusivas, {c['diferente']} diferentes.",
        "",
        f"Margens: ±{fid['margens']['proporcao_pp']:g} p.p. por categoria, KS ≤ {fid['margens']['ks']:g}, "
        f"correlação ±{fid['margens']['correlacao']:g}; intervalo de 90%.",
        "",
    ]
    problemas = [x for x in fid["categorias"] + fid["numericas"] + fid["correlacoes"] if x["zona"] != "equivalente"]
    if problemas:
        linhas += ["| Comparação | Diferença | IC 90% | Zona |", "| --- | --- | --- | --- |"]
        for x in problemas:
            nome = x.get("par") or (f"{x['coluna']} = {x['categoria']}" if "categoria" in x else f"{x['coluna']} (KS)")
            valor = x.get("diferenca_pp", x.get("ks", x.get("diferenca")))
            linhas.append(f"| {nome} | {valor} | {x['ic90'][0]} a {x['ic90'][1]} | {x['zona']} |")
        linhas.append("")
    linhas += [
        f"## Privacidade: {priv['status']}",
        "",
        f"Cópias exatas de usuários do treino: {priv['sintetico']['copias_exatas_pp']}% no sintético e "
        f"{priv['holdout']['copias_exatas_pp']}% em usuários reais novos (diferença {priv['diferenca_copias_pp']} p.p., "
        f"IC 90% de {priv['ic90_pp'][0]} a {priv['ic90_pp'][1]}). {priv['regra']}",
        "",
        "Inconclusivo não quer dizer igual: quer dizer que a amostra não basta para afirmar.",
    ]
    return "\n".join(linhas) + "\n"
