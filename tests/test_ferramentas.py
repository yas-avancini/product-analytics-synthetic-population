"""As três ferramentas de ponta a ponta, na loja de exemplo (resposta certa conhecida)."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from product_analytics_synthetic_population import nucleo
from product_analytics_synthetic_population.fidelidade import comparar, privacidade
from product_analytics_synthetic_population.populacao import (
    GeradorCART, GeradorCopiador, GeradorMarginal, perfis_de_usuarios, subconjunto, tamanho,
)

MAPA_ESTRANHO = {
    "usuario": "cliente_ref", "data": "quando", "evento": "acao", "sessao": "visita", "receita": "grana",
    "canal": "origem", "dispositivo": "aparelho", "pais": "local",
    "eventos": {"view_item": ["pdp_hit"], "add_to_cart": ["bag_put"], "begin_checkout": ["chk_go"], "purchase": ["ord_ok"]},
}


@pytest.fixture(scope="module")
def pasta(tmp_path_factory):
    return tmp_path_factory.mktemp("exemplos")


@pytest.mark.parametrize("formato", ["amplitude", "mixpanel", "ga4"])
def test_formatos_comuns_sao_reconhecidos_sem_mapa(pasta, formato):
    arq = nucleo.criar_exemplo(str(pasta), formato, 1000)["arquivo"]
    i = nucleo.inspecionar(arq)
    assert i["pronto_para_gerar"] and i["faltando"] == []
    assert i["mapa_sugerido"]["eventos"]["purchase"]


def test_amostra_para_o_assistente_nao_mostra_ids(pasta):
    arq = nucleo.criar_exemplo(str(pasta), "estranho", 1000)["arquivo"]
    i = nucleo.inspecionar(arq)
    assert not i["pronto_para_gerar"]
    linha = i["amostra_mascarada"][0]
    assert linha["cliente_ref"].startswith("u") and linha["visita"].startswith("u")
    assert "/" in linha["quando"]  # a data continua visível, para o assistente reconhecer o formato
    with open(arq, newline="", encoding="utf-8") as f:
        ids_reais = {l["cliente_ref"] for l in csv.DictReader(f)}
    assert not ids_reais & {str(v) for l in i["amostra_mascarada"] for v in l.values()}


def test_mapa_do_assistente_nao_pode_inventar_coluna_nem_evento(pasta, tmp_path):
    arq = nucleo.criar_exemplo(str(pasta), "estranho", 1000)["arquivo"]
    assert not nucleo.gerar(arq)["ok"]
    mapa = {**MAPA_ESTRANHO, "pais": "coluna_que_nao_existe",
            "eventos": {**MAPA_ESTRANHO["eventos"], "purchase": ["ord_ok", "evento_inventado"]}}
    r = nucleo.gerar(arq, mapa, n=500, saida=str(tmp_path))
    assert r["ok"]
    rel = json.loads((tmp_path / "relatorio.json").read_text(encoding="utf-8"))
    assert rel["mapa"]["pais"] is None and rel["mapa"]["eventos"]["purchase"] == ["ord_ok"]
    assert len(rel["avisos_mapa"]) == 2 and rel["origem_mapa"] == "ide"
    so_inventado = {**MAPA_ESTRANHO, "eventos": {**MAPA_ESTRANHO["eventos"], "purchase": ["evento_inventado"]}}
    assert "evento de compra" in nucleo.gerar(arq, so_inventado)["erro"]


def test_gerar_grava_populacao_e_relatorio(pasta, tmp_path):
    arq = nucleo.criar_exemplo(str(pasta), "amplitude", 3000)["arquivo"]
    r = nucleo.gerar(arq, n=1200, saida=str(tmp_path / "saida"))
    assert r["ok"]
    with open(r["arquivos"]["populacao"], newline="", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    assert len(linhas) == 1200 and linhas[0]["user_pseudo_id"].startswith("sint_")
    assert all(l["segmento"] for l in linhas)
    assert all(float(l["receita"]) == 0 for l in linhas if l["purchase"] == "0")
    rel = json.loads(open(r["arquivos"]["relatorio_json"], encoding="utf-8").read())
    assert rel["n_usuarios_reais"] == 3000 and rel["privacidade"]["status"] == "ok"
    assert rel["fidelidade"]["contagem"]["diferente"] == 0
    assert "Fidelidade" in r["resumo"] and "Privacidade" in r["resumo"]


def test_recusa_arquivo_pequeno_e_n_fora_da_faixa(pasta, tmp_path):
    arq = nucleo.criar_exemplo(str(pasta), "amplitude", 500)["arquivo"]
    pequeno = tmp_path / "pequeno.csv"
    with open(arq, encoding="utf-8") as f:
        pequeno.write_text("".join(f.readlines()[:400]), encoding="utf-8")
    assert "pelo menos" in nucleo.gerar(str(pequeno))["erro"]
    assert not nucleo.gerar(arq, n=10)["ok"]
    with pytest.raises(FileNotFoundError):
        nucleo.gerar(str(tmp_path / "nao_existe.csv"))


@pytest.fixture(scope="module")
def treino_holdout(pasta, tmp_path_factory):
    from product_analytics_synthetic_population.importacao import converter, descobrir_mapa

    arq = nucleo.criar_exemplo(str(pasta), "amplitude", 4000, semente=3)["arquivo"]
    modelo = tmp_path_factory.mktemp("modelo") / "modelo.csv"
    converter(arq, descobrir_mapa(arq)[0], modelo)
    perfis = perfis_de_usuarios(modelo)
    idx = np.random.default_rng(0).permutation(tamanho(perfis))
    meio = len(idx) // 2
    return subconjunto(perfis, idx[:meio]), subconjunto(perfis, idx[meio:])


def test_conferencia_acusa_gerador_que_quebra_relacoes(treino_holdout):
    treino, holdout = treino_holdout
    bom = comparar(holdout, GeradorCART().ajustar(treino).gerar(tamanho(holdout)), n_boot=100)
    ruim = comparar(holdout, GeradorMarginal().ajustar(treino).gerar(tamanho(holdout)), n_boot=100)
    assert bom["contagem"]["diferente"] == 0
    assert ruim["veredito"] == "infiel"


def test_privacidade_recusa_gerador_que_copia_usuarios(treino_holdout):
    treino, holdout = treino_holdout
    assert privacidade(treino, holdout, GeradorCART().ajustar(treino).gerar(tamanho(holdout)))["status"] == "ok"
    assert privacidade(treino, holdout, GeradorCopiador().ajustar(treino).gerar(tamanho(holdout)))["status"] == "reprovada"


def test_exemplo_nunca_sobrescreve_arquivo(tmp_path):
    importante = tmp_path / "importante.csv"
    importante.write_text("não apague", encoding="utf-8")
    r = nucleo.criar_exemplo(str(importante), "amplitude", 500)
    assert not r["ok"] and importante.read_text(encoding="utf-8") == "não apague"
    zshrc = tmp_path / ".zshrc"
    assert not nucleo.criar_exemplo(str(tmp_path / "config.sh"), "amplitude", 500)["ok"]  # só .csv / .jsonl
    assert not nucleo.criar_exemplo(str(tmp_path / "x.csv"), "mixpanel", 500)["ok"]
    assert not zshrc.exists()
    a = nucleo.criar_exemplo(str(tmp_path), "amplitude", 500)["arquivo"]
    b = nucleo.criar_exemplo(str(tmp_path), "amplitude", 500)["arquivo"]
    assert a != b and b.endswith("export_amplitude_exemplo_2.csv")


def test_amostra_mascara_documentos_e_telefones(tmp_path):
    arq = tmp_path / "eventos.csv"
    linhas = ["usuario,evento,data,cpf_cliente,contato,plano,valor"]
    for i in range(30):
        linhas.append(f"u{i},purchase,2025-05-0{i % 9 + 1},123.456.789-{i:02d},+55 11 98765-43{i:02d},basico,{19.9 + i:.2f}")
    arq.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    amostra = nucleo.inspecionar(str(arq))["amostra_mascarada"]
    textos = {str(v) for l in amostra for v in l.values()}
    assert not any("123.456.789" in v or "98765" in v for v in textos)
    assert amostra[0]["plano"] == "basico" and amostra[0]["valor"] == "19.90"  # o resto continua legível


@pytest.mark.parametrize("texto,valor", [
    ("R$ 1.234,56", 1234.56), ("129,90", 129.9), ("129.90", 129.9), ("$1,234.56", 1234.56),
    ("1.234.567", 1234567), ("1,234", 1234), ("R$ 89,9", 89.9), ("", 0), (None, 0), ("abc", 0), ("-5", 0), (42, 42),
])
def test_receita_em_formatos_reais(texto, valor):
    from product_analytics_synthetic_population.importacao import _numero

    assert _numero(texto) == pytest.approx(valor)
