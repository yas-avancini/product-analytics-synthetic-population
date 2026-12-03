"""Segmentos de comportamento.

- Dois grupos por regra fixa (PRD): **power users**, definidos por valor (receita no topo), e **uso
  intenso sem compra** (muitas sessões, nenhuma compra).
- O resto é agrupado por comportamento (k-means). O número de grupos é decisão de produto: 5, que com
  as 2 regras dá os 7 grupos do protótipo. Critérios automáticos (silhueta, estabilidade) não
  acompanharam os segmentos plantados nos seeds, então não escolhem k; a estabilidade entre
  reamostragens (ARI ≥ 0,75) só funciona como trava: se 5 não se sustentar, k desce.
- Tudo é ajustado nos usuários **reais** e aplicado igual aos sintéticos, para comparar as proporções.
- Linha de base para comparar depois: cruzamento canal × dispositivo × país.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from product_analytics_synthetic_population.esquema import FUNIL
from product_analytics_synthetic_population.populacao import tamanho

CANAIS_PAGOS = {"Paid Search", "Paid Social", "Display", "Paid Video", "Paid Other", "Cross-network"}
ESTABILIDADE_MINIMA = 0.75
QUANTIL_VALOR = 0.90  # power users: receita no top 10%
QUANTIL_SESSOES = 0.80  # uso intenso: sessões no top 20%, sem compra
NOME_POWER = "Power users"
NOME_INTENSOS = "Usuários intensivos sem compra"
NOME_RESTO = "Demais usuários"


def caracteristicas(perfis: dict) -> np.ndarray:
    """Comportamento por usuário, em contagens (log): frequência, intensidade, funil, valor e entrada
    pelo pago. Contagens recuperaram melhor os segmentos plantados que "chegou ou não" (ARI 0,44 × 0,35)."""
    meses = np.maximum(np.asarray(perfis["meses_ativos"], dtype=float), 1)
    colunas = [
        np.log1p(meses),
        np.log1p(np.asarray(perfis["sessoes"], dtype=float) / meses),
        *[np.log1p(np.asarray(perfis[e], dtype=float)) for e in FUNIL],
        np.log1p(np.asarray(perfis["receita"], dtype=float)),
        np.isin(perfis["canal"], list(CANAIS_PAGOS)).astype(float),
    ]
    return np.column_stack(colunas)


def _perfil_medio(perfis: dict, sel: np.ndarray) -> dict:
    """Perfil médio de um grupo, na escala original, para dar nome a ele."""
    return {
        "meses": float(np.mean(perfis["meses_ativos"][sel])),
        "sessoes_mes": float(np.mean(perfis["sessoes"][sel] / np.maximum(perfis["meses_ativos"][sel], 1))),
        **{e: float(np.mean(np.asarray(perfis[e])[sel] > 0)) for e in FUNIL},
        "pago": float(np.mean(np.isin(perfis["canal"][sel], list(CANAIS_PAGOS)))),
    }


def _nomear(centro: dict) -> str:
    """Nome em linguagem simples a partir do perfil médio do grupo (partes que chegam a cada etapa)."""
    if centro["purchase"] >= 0.5:
        return "Compradores recorrentes" if centro["meses"] >= 1.5 else "Compradores de primeira viagem"
    if centro["begin_checkout"] >= 0.3:
        return "Indecisos de checkout"
    if centro["pago"] >= 0.6:
        return "Entram pelo pago e saem cedo" if centro["meses"] < 2 else "Vêm pelo pago e voltam"
    if centro["meses"] < 1.5 and centro["sessoes_mes"] < 2:
        return "Visitantes de passagem"
    if centro["view_item"] >= 0.5:
        return "Exploradores"
    return "Visitantes ocasionais"


class Segmentacao:
    def __init__(self, semente: int = 0, k: int = 5, n_reamostras: int = 8):
        self.semente, self.k_alvo, self.n_reamostras = semente, k, n_reamostras

    # Regras fixas ---------------------------------------------------------------------------------
    def _regras(self, perfis: dict) -> np.ndarray:
        receita = np.asarray(perfis["receita"], dtype=float)
        sessoes = np.asarray(perfis["sessoes"], dtype=float)
        rotulo = np.full(len(receita), "", dtype=object)
        rotulo[(receita > 0) & (receita >= self.corte_receita)] = NOME_POWER
        intensos = (np.asarray(perfis["purchase"]) == 0) & (sessoes >= self.corte_sessoes) & (rotulo == "")
        rotulo[intensos] = NOME_INTENSOS
        return rotulo

    # Agrupamento ----------------------------------------------------------------------------------
    def _kmeans(self, x: np.ndarray, k: int, semente: int) -> KMeans:
        return KMeans(n_clusters=k, n_init=5, random_state=semente).fit(x)

    def _estabilidade(self, x: np.ndarray, k: int) -> float:
        """Mediana do ARI entre agrupamentos ajustados em duas reamostragens e aplicados a todos."""
        rng = np.random.default_rng(self.semente + k)
        aris = []
        for r in range(self.n_reamostras):
            a = self._kmeans(x[rng.integers(0, len(x), len(x))], k, self.semente + 2 * r)
            b = self._kmeans(x[rng.integers(0, len(x), len(x))], k, self.semente + 2 * r + 1)
            aris.append(adjusted_rand_score(a.predict(x), b.predict(x)))
        return float(np.median(aris))

    def ajustar(self, perfis: dict) -> "Segmentacao":
        receita = np.asarray(perfis["receita"], dtype=float)
        self.corte_receita = float(np.quantile(receita, QUANTIL_VALOR))
        self.corte_sessoes = float(np.quantile(np.asarray(perfis["sessoes"], dtype=float), QUANTIL_SESSOES))
        resto = self._regras(perfis) == ""
        x = caracteristicas(perfis)
        self.media, self.desvio = x[resto].mean(axis=0), x[resto].std(axis=0) + 1e-9
        xr = (x[resto] - self.media) / self.desvio
        if len(xr) > 4000:  # estabilidade numa amostra, para caber no tempo da demo
            xr_est = xr[np.random.default_rng(self.semente).choice(len(xr), 4000, replace=False)]
        else:
            xr_est = xr
        # Trava de estabilidade: começa no k de produto e desce enquanto não se sustentar.
        self.estabilidade = {}
        self.k = 1
        for k in range(self.k_alvo, 1, -1):
            self.estabilidade[k] = self._estabilidade(xr_est, k)
            if self.estabilidade[k] >= ESTABILIDADE_MINIMA:
                self.k = k
                break
        self.modelo = self._kmeans(xr, self.k, self.semente) if self.k > 1 else None

        # Nomes a partir do perfil médio de cada grupo, sem repetir.
        self.nomes = []
        if self.modelo is not None:
            idx_resto = np.flatnonzero(resto)
            for g in range(self.k):
                base = _nomear(_perfil_medio(perfis, idx_resto[self.modelo.labels_ == g]))
                nome, n = base, 2
                while nome in self.nomes:
                    nome, n = f"{base} {n}", n + 1
                self.nomes.append(nome)
        return self

    def aplicar(self, perfis: dict) -> np.ndarray:
        rotulo = self._regras(perfis)
        resto = rotulo == ""
        if resto.any():
            if self.modelo is None:
                rotulo[resto] = NOME_RESTO
            else:
                x = (caracteristicas(perfis)[resto] - self.media) / self.desvio
                rotulo[resto] = np.asarray(self.nomes, dtype=object)[self.modelo.predict(x)]
        return rotulo

    def resumo(self) -> dict:
        return {
            "k_agrupamento": self.k,
            "k_alvo": self.k_alvo,
            "estavel": self.k == self.k_alvo,
            "estabilidade_por_k": {str(k): round(a, 3) for k, a in self.estabilidade.items()},
            "estabilidade_minima": ESTABILIDADE_MINIMA,
            "regras": {
                NOME_POWER: f"receita ≥ {self.corte_receita:.2f} (top {100 * (1 - QUANTIL_VALOR):.0f}% por valor)",
                NOME_INTENSOS: f"sessões ≥ {self.corte_sessoes:.0f} (top {100 * (1 - QUANTIL_SESSOES):.0f}%) e nenhuma compra",
            },
            "grupos_descobertos": self.nomes or [NOME_RESTO],
        }


def segmentos_base(perfis: dict, parte_minima: float = 0.02) -> np.ndarray:
    """Linha de base: canal × dispositivo × país; combinações com menos de 2% viram 'Outros'."""
    combo = np.asarray([f"{c} · {d} · {p}" for c, d, p in zip(perfis["canal"], perfis["dispositivo"], perfis["pais"])],
                       dtype=object)
    valores, contagem = np.unique(combo, return_counts=True)
    pequenos = set(valores[contagem / len(combo) < parte_minima])
    return np.asarray(["Outros" if c in pequenos else c for c in combo], dtype=object)


def comparar_proporcoes(real: np.ndarray, sint: np.ndarray, margem_pp: float = 2.0) -> list[dict]:
    """Parte de cada segmento nos reais × sintéticos, em três zonas (IC 90%)."""
    from product_analytics_synthetic_population.fidelidade import _zona, diferenca_proporcoes

    linhas = []
    for nome in sorted(set(real) | set(sint)):
        xr, xs = int((real == nome).sum()), int((sint == nome).sum())
        d, lo, hi = diferenca_proporcoes(xs, len(sint), xr, len(real))
        linhas.append({
            "segmento": nome, "real": round(xr / len(real), 4), "sintetico": round(xs / len(sint), 4),
            "diferenca_pp": round(100 * d, 2), "ic90": [round(100 * lo, 2), round(100 * hi, 2)],
            "zona": _zona(100 * lo, 100 * hi, margem_pp),
        })
    return sorted(linhas, key=lambda l: -l["real"])


def n_usuarios(perfis: dict) -> int:
    return tamanho(perfis)
