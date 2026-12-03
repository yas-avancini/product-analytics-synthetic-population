"""Chave da Anthropic de quem usa: onde fica e a página local para colá-la.

A chave nunca passa pelo assistente da IDE (não é argumento de ferramenta). Ordem de busca:
1. o cofre do sistema (keyring) ou a memória desta sessão, se a pessoa colou a chave na página;
2. as credenciais do ambiente que o SDK da Anthropic já lê (ANTHROPIC_API_KEY ou `ant auth login`).

A página abre em 127.0.0.1, numa porta aleatória e com um token de uso único no caminho, e fecha
depois do primeiro envio.
"""

from __future__ import annotations

import html
import secrets
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

_ATIVAS: dict[str, "Pagina"] = {}
_FORM = """<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<title>Chave da Anthropic · product-analytics-synthetic-population</title>
<style>body{{font:16px system-ui;max-width:32rem;margin:4rem auto;padding:0 1rem}}
input{{width:100%;padding:.5rem;font:inherit}}button{{margin-top:1rem;padding:.5rem 1rem;font:inherit}}</style>
</head><body><h1>Chave da Anthropic</h1>
<p>Cole a sua API key da Anthropic para os gêmeos estatísticos responderem ({nome}). Ela fica no cofre
do seu sistema (ou só nesta sessão) e não passa pelo assistente da IDE. Dica: crie uma chave só para isso, com
limite de gasto, em console.anthropic.com.</p>
<form method="post"><input type="password" name="chave" autocomplete="off" required autofocus>
<button type="submit">Salvar</button></form></body></html>"""
_OK = """<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><title>Pronto</title></head>
<body style="font:16px system-ui;max-width:32rem;margin:4rem auto">
<h1>Pronto</h1><p>Chave guardada ({onde}). Volte para a IDE e peça a pergunta de novo.</p>
</body></html>"""


class Pagina:
    def __init__(self, nome: str, ao_receber: Callable[[str], str]):
        self.token = secrets.token_urlsafe(24)
        self.id = secrets.token_hex(8)
        self.recebida = threading.Event()
        pagina = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # nunca registra nada
                pass

            def _valida(self) -> bool:
                host_ok = self.headers.get("Host", "") == f"127.0.0.1:{pagina.porta}"  # contra DNS rebinding
                if not host_ok or self.path != f"/{pagina.token}" or pagina.recebida.is_set():
                    self.send_error(404)
                    return False
                return True

            def _responde(self, corpo: str) -> None:
                dados = corpo.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(dados)))
                self.end_headers()
                self.wfile.write(dados)

            def do_GET(self):
                if self._valida():
                    self._responde(_FORM.format(nome=html.escape(nome)))

            def do_POST(self):
                if not self._valida():
                    return
                n = min(int(self.headers.get("Content-Length", 0) or 0), 16_384)
                campos = urllib.parse.parse_qs(self.rfile.read(n).decode("utf-8", "replace"))
                chave = (campos.get("chave") or [""])[0].strip()
                if not chave:
                    self.send_error(400)
                    return
                onde = ao_receber(chave)
                pagina.recebida.set()
                self._responde(_OK.format(onde="no cofre do sistema" if onde == "cofre" else "só nesta sessão"))
                threading.Thread(target=pagina.fechar, daemon=True).start()

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.porta = self._srv.server_address[1]
        self.url = f"http://127.0.0.1:{self.porta}/{self.token}"
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()
        _ATIVAS[self.id] = self

    def fechar(self) -> None:
        _ATIVAS.pop(self.id, None)
        self._srv.shutdown()
        self._srv.server_close()


def abrir(nome: str, ao_receber: Callable[[str], str]) -> Pagina:
    """Fecha páginas anteriores ainda abertas e abre uma nova."""
    for p in list(_ATIVAS.values()):
        p.fechar()
    return Pagina(nome, ao_receber)


SERVICO = "product-analytics-synthetic-population"
VARIAVEL = "ANTHROPIC_API_KEY"
_MEMORIA: dict[str, str] = {}


def ler() -> str | None:
    """A chave colada na página (cofre do sistema ou memória da sessão), se houver."""
    try:
        import keyring

        valor = keyring.get_password(SERVICO, VARIAVEL)
        if valor:
            return valor
    except Exception:  # sem cofre disponível
        pass
    return _MEMORIA.get(VARIAVEL)


def guardar(valor: str) -> str:
    """Guarda no cofre do sistema; sem cofre, só na memória desta sessão. Devolve onde guardou."""
    try:
        import keyring

        keyring.set_password(SERVICO, VARIAVEL, valor)
        return "cofre"
    except Exception:
        _MEMORIA[VARIAVEL] = valor
        return "memoria"
