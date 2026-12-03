"""perguntar_populacao com um cliente falso (sem custo) e a página local da chave."""

from __future__ import annotations

import json
import threading
from pathlib import Path
import urllib.parse
import urllib.request
from types import SimpleNamespace

import pytest

from product_analytics_synthetic_population import credencial, nucleo, simulacao


class ClienteFalso:
    """Responde como a API: comprador diz 'usaria'; quem nunca comprou, 'não usaria'. Guarda os pedidos."""

    def __init__(self, recusar_segmento: str | None = None):
        self.pedidos = []
        self.trava = threading.Lock()
        self.recusar = recusar_segmento
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **kw):
        with self.trava:
            self.pedidos.append(kw)
        texto_usuario = kw["messages"][0]["content"]
        uso = SimpleNamespace(input_tokens=500, output_tokens=100)
        if self.recusar and f"Grupo: {self.recusar} (" in texto_usuario:
            return SimpleNamespace(stop_reason="refusal", content=[], usage=uso)
        comprou = "comprou 0×" not in texto_usuario
        dados = {"resposta": "usaria" if comprou else "não usaria", "intencao_0a10": 8 if comprou else 2,
                 "motivo": "Já compro aqui." if comprou else "Só olho."}
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=json.dumps(dados))],
                               usage=uso)


@pytest.fixture(scope="module")
def populacao(tmp_path_factory):
    pasta = tmp_path_factory.mktemp("pop")
    arq = nucleo.criar_exemplo(str(pasta), "amplitude", 3000)["arquivo"]
    return nucleo.gerar(arq, n=1500, saida=str(pasta / "saida"))["arquivos"]["populacao"]


OPCOES = ["usaria", "talvez", "não usaria"]


def test_pergunta_com_opcoes_pesa_segmentos_e_grava(populacao):
    cliente = ClienteFalso()
    r = simulacao.perguntar(cliente, populacao, "Você usaria frete grátis na página de produto?",
                            contexto="Frete grátis acima de R$ 150", opcoes=OPCOES, gemeos_por_segmento=4)
    assert r["ok"]
    segs = r["por_segmento"]
    assert len(cliente.pedidos) == 4 * len(segs) and all(s["n_respostas"] == 4 for s in segs)
    assert abs(sum(s["parte"] for s in segs) - 1) < 0.01
    compradores = next(s for s in segs if s["segmento"] == "Compradores recorrentes")
    assert compradores["distribuicao"] == {"usaria": 1.0} and compradores["intencao_media"] == 8
    assert abs(sum(r["total"]["distribuicao"].values()) - 1) < 0.01
    # cada pedido traz o esquema com as opções fechadas e a ordem das opções muda entre gêmeos
    esquemas = [p["output_config"]["format"]["schema"]["properties"]["resposta"]["enum"] for p in cliente.pedidos]
    assert all(sorted(e) == sorted(OPCOES) for e in esquemas) and len({tuple(e) for e in esquemas}) > 1
    assert all(p["fallbacks"] == "default" for p in cliente.pedidos)
    assert "Frete grátis acima de R$ 150" in cliente.pedidos[0]["messages"][0]["content"]
    assert r["custo_usd"] > 0 and "não foi validado" in r["resumo"]
    with open(r["arquivos"]["json"], encoding="utf-8") as f:
        assert json.load(f)["pergunta"].startswith("Você usaria")


def test_resposta_livre_e_recorte_de_segmentos(populacao):
    cliente = ClienteFalso()
    r = simulacao.perguntar(cliente, populacao, "O que te faria comprar mais?", gemeos_por_segmento=2,
                            segmentos=["Power users", "Exploradores"])
    assert r["ok"] and sorted(s["segmento"] for s in r["por_segmento"]) == ["Exploradores", "Power users"]
    assert "enum" not in cliente.pedidos[0]["output_config"]["format"]["schema"]["properties"]["resposta"]
    falhou = simulacao.perguntar(cliente, populacao, "?", segmentos=["Não existe"])
    assert not falhou["ok"] and "Power users" in falhou["segmentos_disponiveis"]


def test_recusa_vira_falha_contada_sem_derrubar(populacao):
    r = simulacao.perguntar(ClienteFalso(recusar_segmento="Exploradores"), populacao, "Usaria?", opcoes=OPCOES,
                            gemeos_por_segmento=3)
    exp = next(s for s in r["por_segmento"] if s["segmento"] == "Exploradores")
    assert exp["n_respostas"] == 0 and exp["falhas"] == ["recusa"] * 3
    assert r["total"]["n_falhas"] == 3 and r["total"]["n_respostas"] > 0


def test_limites(populacao, tmp_path):
    c = ClienteFalso()
    assert not simulacao.perguntar(c, populacao, "  ")["ok"]
    assert not simulacao.perguntar(c, populacao, "Usaria?", opcoes=["só uma"])["ok"]
    assert not simulacao.perguntar(c, populacao, "Usaria?", gemeos_por_segmento=50)["ok"]
    sem_segmento = tmp_path / "x.csv"
    sem_segmento.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):  # não é uma população gerada (falta a coluna segmento)
        simulacao.perguntar(c, str(sem_segmento), "Usaria?")
    assert not c.pedidos


def test_pagina_local_guarda_a_chave_uma_vez():
    recebidas = []
    pagina = credencial.abrir("teste", lambda chave: recebidas.append(chave) or "memoria")
    assert pagina.url.startswith("http://127.0.0.1:")
    assert "Chave da Anthropic" in urllib.request.urlopen(pagina.url).read().decode()
    dados = urllib.parse.urlencode({"chave": "sk-ant-teste"}).encode()
    assert "Pronto" in urllib.request.urlopen(pagina.url, dados).read().decode()
    assert recebidas == ["sk-ant-teste"]
    with pytest.raises(OSError):  # uso único: a página fecha depois do envio
        urllib.request.urlopen(pagina.url, timeout=2)


def test_sem_nenhuma_credencial_pede_a_chave(monkeypatch):
    """Quem chega sem chave nem `ant auth login`: o SDK lança TypeError ao montar o pedido."""
    import anthropic

    class SemCredencial:
        def __init__(self, **kw):
            self.models = SimpleNamespace(retrieve=self._falha)

        def _falha(self, modelo):
            raise TypeError("Could not resolve authentication method.")

    monkeypatch.setattr(credencial, "ler", lambda: None)
    monkeypatch.setattr(anthropic, "Anthropic", SemCredencial)
    assert simulacao.cliente_anthropic() == (None, "sem_chave")


def test_responde_mesmo_sem_privacidade_aprovada(populacao, tmp_path):
    """Decisão de produto: a resposta sai sempre; a privacidade é informação no relatório, não trava."""
    import shutil

    pasta = tmp_path / "copia"
    shutil.copytree(Path(populacao).parent, pasta)
    rel = pasta / "relatorio.json"
    dados = json.loads(rel.read_text(encoding="utf-8"))
    dados["privacidade"]["status"] = "inconclusiva"
    rel.write_text(json.dumps(dados), encoding="utf-8")
    r = simulacao.perguntar(ClienteFalso(), str(pasta / "populacao_sintetica.csv"), "Usaria?", opcoes=OPCOES,
                            gemeos_por_segmento=1)
    assert r["ok"]


def test_linha_de_privacidade_so_alerta_quando_reprova():
    assert "ok" in nucleo._linha_privacidade({"status": "ok"})
    assert "sem amostra suficiente para conclusões" in nucleo._linha_privacidade({"status": "inconclusiva"})
    assert "Atenção" in nucleo._linha_privacidade({"status": "reprovada"})
