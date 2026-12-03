"""População sintética quantitativa a partir do product analytics.

1. `perfis_de_usuarios` resume o modelo interno (uma linha por usuário e mês) num perfil por usuário,
   usando só meses anteriores a um corte (regra anti-vazamento: para um teste, os meses antes do
   início dele).
2. `GeradorCART` aprende como as colunas do perfil se relacionam e sorteia usuários novos. É o método
   sequencial do synthpop: cada coluna é prevista a partir das anteriores por uma árvore de decisão, e
   o valor sintético é sorteado entre os usuários reais da mesma folha (pelo menos `min_folha` deles).
   Nenhum usuário real é copiado inteiro de propósito; a conferência de privacidade mede isso.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from product_analytics_synthetic_population.esquema import FUNIL

CATEGORICAS = ["canal", "dispositivo", "pais"]
NUMERICAS = ["meses_ativos", "sessoes", *FUNIL, "receita"]
COLUNAS = CATEGORICAS + NUMERICAS


def perfis_de_usuarios(caminho_ga4: str | Path, ate_mes: str | None = None) -> dict[str, np.ndarray]:
    """Um perfil por usuário com os meses estritamente anteriores a `ate_mes` (AAAA-MM).

    Sem `ate_mes`, usa todos os meses. Usuários sem nenhum mês antes do corte ficam de fora.
    """
    soma = defaultdict(lambda: np.zeros(len(NUMERICAS)))
    fixo: dict[str, tuple] = {}
    with open(caminho_ga4, newline="", encoding="utf-8") as f:
        for l in csv.DictReader(f):
            if ate_mes and l["mes"] >= ate_mes:
                continue
            uid = l["user_pseudo_id"]
            fixo.setdefault(uid, (l["canal"], l["dispositivo"], l["pais"]))
            s = soma[uid]
            s[0] += 1  # meses ativos
            s[1] += int(l["sessoes"])
            for k, etapa in enumerate(FUNIL, start=2):
                s[k] += int(l[etapa])
            s[-1] += float(l["receita"])
    ids = sorted(soma)
    perfis: dict[str, np.ndarray] = {"user_pseudo_id": np.asarray(ids, dtype=object)}
    for k, c in enumerate(CATEGORICAS):
        perfis[c] = np.asarray([fixo[u][k] for u in ids], dtype=object)
    matriz = np.asarray([soma[u] for u in ids]) if ids else np.zeros((0, len(NUMERICAS)))
    for k, c in enumerate(NUMERICAS):
        perfis[c] = matriz[:, k] if c == "receita" else matriz[:, k].astype(int)
    return perfis


def tamanho(perfis: dict) -> int:
    return len(perfis[COLUNAS[0]])


def subconjunto(perfis: dict, idx: np.ndarray) -> dict:
    return {c: v[idx] for c, v in perfis.items()}


def folha_minima(n: int) -> int:
    """Doadores mínimos por folha: n ÷ 25, entre 30 e 300.

    Calibrado nos seeds S1 (sementes 21 a 25, com 5 mil e 10 mil usuários de treino): folhas de 5 e 20
    reprovavam a privacidade e 100 oscilava com 10 mil usuários; 300 fixo ficou grosso demais com
    5 mil e quebrou a relação compras × receita. n ÷ 25 passou nos dois volumes.
    """
    return int(np.clip(n // 25, 30, 300))


class GeradorCART:
    """Síntese sequencial por árvores (synthpop). `min_folha` = mínimo de doadores reais por valor."""

    def __init__(self, min_folha: int | None = None, semente: int = 0):
        self.min_folha = min_folha
        self.semente = semente

    def _desenho(self, dados: dict, ate: int) -> np.ndarray:
        """Matriz de preditores com as `ate` primeiras colunas (categóricas em one-hot)."""
        partes = []
        for c in COLUNAS[:ate]:
            if c in CATEGORICAS:
                partes.append((dados[c][:, None] == self.categorias[c][None, :]).astype(float))
            else:
                partes.append(np.asarray(dados[c], dtype=float)[:, None])
        return np.hstack(partes)

    def ajustar(self, perfis: dict) -> "GeradorCART":
        self.folha = self.min_folha or folha_minima(tamanho(perfis))
        if tamanho(perfis) < 2 * self.folha:
            raise ValueError("poucos usuários para gerar uma população")
        self.categorias = {c: np.unique(perfis[c]) for c in CATEGORICAS}
        self.primeira = perfis[COLUNAS[0]].copy()
        self.arvores, self.doadores = {}, {}
        for j, c in enumerate(COLUNAS[1:], start=1):
            x, y = self._desenho(perfis, j), perfis[c]
            classe = DecisionTreeClassifier if c in CATEGORICAS else DecisionTreeRegressor
            arvore = classe(min_samples_leaf=self.folha, random_state=self.semente).fit(x, y)
            folhas = arvore.apply(x)
            ordem = np.argsort(folhas, kind="stable")
            folhas_ord, y_ord = folhas[ordem], y[ordem]
            cortes = np.flatnonzero(np.diff(folhas_ord)) + 1
            self.doadores[c] = dict(zip(folhas_ord[np.r_[0, cortes]], np.split(y_ord, cortes)))
            self.arvores[c] = arvore
        return self

    def gerar(self, n: int, semente: int | None = None) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(self.semente if semente is None else semente)
        sint: dict[str, np.ndarray] = {COLUNAS[0]: rng.choice(self.primeira, size=n)}
        for j, c in enumerate(COLUNAS[1:], start=1):
            folhas = self.arvores[c].apply(self._desenho(sint, j))
            valores = np.empty(n, dtype=self.primeira.dtype if c in CATEGORICAS else float)
            for folha in np.unique(folhas):
                sel = np.flatnonzero(folhas == folha)
                valores[sel] = rng.choice(self.doadores[c][folha], size=len(sel))
            sint[c] = valores if c in CATEGORICAS or c == "receita" else valores.astype(int)
        # Regra lógica: quem não comprou não tem receita.
        sint["receita"] = np.where(sint["purchase"] == 0, 0.0, sint["receita"])
        sint["user_pseudo_id"] = np.asarray([f"sint_{i + 1:06d}" for i in range(n)], dtype=object)
        return sint


class GeradorMarginal:
    """Linha de base ruim de propósito: sorteia cada coluna sozinha e quebra as relações entre elas.

    Serve para provar que a conferência de fidelidade acusa um gerador defeituoso.
    """

    def __init__(self, semente: int = 0):
        self.semente = semente

    def ajustar(self, perfis: dict) -> "GeradorMarginal":
        self.valores = {c: perfis[c].copy() for c in COLUNAS}
        return self

    def gerar(self, n: int, semente: int | None = None) -> dict:
        rng = np.random.default_rng(self.semente if semente is None else semente)
        sint = {c: rng.choice(v, size=n) for c, v in self.valores.items()}
        sint["user_pseudo_id"] = np.asarray([f"sint_{i + 1:06d}" for i in range(n)], dtype=object)
        return sint


class GeradorCopiador:
    """Outro defeito plantado: copia usuários reais inteiros. A conferência de privacidade deve recusar."""

    def __init__(self, semente: int = 0):
        self.semente = semente

    def ajustar(self, perfis: dict) -> "GeradorCopiador":
        self.perfis = perfis
        return self

    def gerar(self, n: int, semente: int | None = None) -> dict:
        rng = np.random.default_rng(self.semente if semente is None else semente)
        idx = rng.integers(0, tamanho(self.perfis), size=n)
        sint = {c: self.perfis[c][idx] for c in COLUNAS}
        sint["user_pseudo_id"] = np.asarray([f"sint_{i + 1:06d}" for i in range(n)], dtype=object)
        return sint


def escrever_csv(perfis: dict, caminho: str | Path) -> None:
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        extra = ["segmento"] if "segmento" in perfis else []
        w.writerow(["user_pseudo_id", *COLUNAS, *extra])
        for i in range(tamanho(perfis)):
            linha = [perfis["user_pseudo_id"][i]]
            for c in COLUNAS:
                v = perfis[c][i]
                linha.append(f"{v:.2f}" if c == "receita" else v)
            w.writerow(linha + [perfis[c][i] for c in extra])


def gerar_populacao(perfis: dict, n: int, semente: int = 0, n_boot: int = 200) -> dict:
    """Etapas 1 e 2: população final, segmentos e conferências.

    A conferência de fidelidade separa 50/50 em treino e holdout; a população final é gerada com o
    gerador ajustado em todos os usuários. Os segmentos são ajustados nos reais e aplicados nos dois.
    """
    from product_analytics_synthetic_population.fidelidade import comparar, privacidade
    from product_analytics_synthetic_population.segmentos import Segmentacao, comparar_proporcoes

    rng = np.random.default_rng(semente)
    idx = rng.permutation(tamanho(perfis))
    meio = len(idx) // 2
    treino, holdout = subconjunto(perfis, idx[:meio]), subconjunto(perfis, idx[meio:])
    teste = GeradorCART(semente=semente).ajustar(treino).gerar(tamanho(holdout))
    fid = comparar(holdout, teste, semente=semente, n_boot=n_boot)
    priv = privacidade(treino, holdout, teste, semente=semente)

    gerador = GeradorCART(semente=semente).ajustar(perfis)
    populacao = gerador.gerar(n)
    seg = Segmentacao(semente=semente).ajustar(perfis)
    reais = seg.aplicar(perfis)
    # Proporções conferidas numa população do tamanho dos reais (com 2.000, o intervalo seria largo demais).
    conferencia = gerador.gerar(tamanho(perfis), semente=semente + 1)
    populacao["segmento"] = seg.aplicar(populacao)
    return {
        "populacao": populacao, "fidelidade": fid, "privacidade": priv, "segmentacao": seg,
        "segmentos": comparar_proporcoes(reais, seg.aplicar(conferencia)),
    }
