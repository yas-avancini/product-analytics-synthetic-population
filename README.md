# product-analytics-synthetic-population

Servidor MCP que cria um **gêmeo estatístico da sua base de usuários** a partir do export de eventos do seu product analytics (GA4, Mixpanel, Amplitude, PostHog, Heap…): pessoas que não existem, mas que se comportam como os seus usuários. Depois, um LLM dá voz a esses gêmeos para você ver como cada segmento reagiria a uma situação ou pergunta. Você usa de dentro da IDE (Claude Code, Cursor ou outro cliente MCP), pedindo em linguagem natural.

Ele não tem interface e roda na sua máquina: o arquivo não sai dela. Quando os gêmeos respondem, só os números deles, que são sintéticos, vão para a API da Anthropic. O assistente da IDE vê só uma amostra de 8 linhas com ids e e-mails mascarados e os valores mais comuns das colunas de poucos valores (nomes de evento, canal, país).

É um recorte da Uplift, um projeto de A/B testing com populações sintéticas: aqui está só a etapa de gerar a população.

## O que você pede, o que ele faz

> "Gere uma população sintética a partir de ~/Downloads/export_mixpanel.jsonl"

1. **Lê o export** e reconhece usuário, data, evento, sessão, receita, canal, dispositivo, país e as etapas do funil (ver produto, carrinho, checkout, compra). Se a ferramenta usa nomes próprios, o assistente da IDE completa o mapa; o código só aceita colunas e eventos que existem no arquivo.
2. **Resume cada usuário** (meses ativos, sessões, funil, receita, canal, dispositivo, país).
3. **Gera usuários novos** com síntese sequencial por árvores (método CART do synthpop): cada coluna é prevista pelas anteriores e o valor é sorteado entre pelo menos n ÷ 25 usuários reais parecidos. Ninguém é copiado inteiro de propósito.
4. **Separa em segmentos de comportamento**: 2 por regra (power users; uso intenso sem compra) e até 5 descobertos por k-means, com trava de estabilidade.
5. **Confere** contra usuários reais que o gerador não viu:
   - Fidelidade: proporções por categoria (±2 p.p.), distribuições (KS ≤ 0,05) e correlações (±0,10), com intervalo de 90% e veredito em três zonas (igual, inconclusivo, diferente).
   - Privacidade: confere se algum gêmeo ficou mais perto dos usuários reais do que usuários reais novos ficariam. É informação no relatório, não trava: a resposta sai mesmo com poucos usuários. Com menos de ~20 mil usuários, o normal é "sem amostra suficiente para conclusões".

6. **Dá voz aos gêmeos** (opcional): "você usaria frete grátis na página de produto?". Para cada segmento, alguns gêmeos são sorteados e cada um vira um prompt com o perfil do grupo e os números dele. O LLM responde em primeira pessoa, com intenção de 0 a 10 e o motivo, e o total pesa cada segmento pela parte dele na base.

Saída, numa pasta ao lado do arquivo (`populacao_sintetica_<nome>/`): `populacao_sintetica.csv`, `relatorio.md` e `relatorio.json`.

## Ferramentas

| Ferramenta | O que faz |
| --- | --- |
| `inspecionar_export` | Diz como as colunas e os eventos foram entendidos e o que falta, com a amostra mascarada |
| `gerar_populacao` | Gera a população (100 a 100.000; padrão 2.000), confere fidelidade e privacidade e grava os arquivos |
| `perguntar_populacao` | Faz uma pergunta aos gêmeos (respostas livres ou opções fechadas) e devolve a distribuição por segmento, a intenção média e as falas; grava em `perguntas/` |
| `criar_export_exemplo` | Cria o export de uma loja on-line fictícia (amplitude, mixpanel, ga4 ou estranho), para testar sem dados próprios |

Requisito: pelo menos 500 usuários no arquivo, uma linha por evento, com usuário, data, nome do evento e um evento de compra. Se o export tiver um id para visitante anônimo e outro para cliente logado, use a coluna que junta os dois (no Mixpanel, o `distinct_id` depois do ID merge); senão, a mesma pessoa vira dois usuários. Receita com símbolo de moeda e vírgula decimal ("R$ 1.234,56") é lida normalmente.

## Instalar

Precisa do [uv](https://docs.astral.sh/uv/). Claude Code:

```bash
claude mcp add product-analytics-synthetic-population -- \
  uvx --from git+https://github.com/yas-avancini/product-analytics-synthetic-population@v0.1.2 product-analytics-synthetic-population
```

Cursor (`~/.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "product-analytics-synthetic-population": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/yas-avancini/product-analytics-synthetic-population@v0.1.2",
               "product-analytics-synthetic-population"]
    }
  }
}
```

A instalação aponta para uma versão fixa (`@v0.1.2`): você só recebe código novo quando trocar a versão.

Para testar sem dados: "crie um export de exemplo do Mixpanel em ~/Desktop e gere a população a partir dele".

Desenvolver:

```bash
uv venv && uv pip install -e ".[dev]"
.venv/bin/python -m pytest
```

## Dar voz aos gêmeos: chave e custo

`perguntar_populacao` roda na sua API key da Anthropic (padrão: `claude-opus-5-5`). A chave nunca é pedida no chat: se não houver uma, a ferramenta abre uma página local de uso único (127.0.0.1) para você colar a chave, que fica no cofre do sistema. Também valem `ant auth login` ou a variável `ANTHROPIC_API_KEY`. Com 7 segmentos e 5 gêmeos por segmento são 35 chamadas, alguns centavos por pergunta; o custo vem no resultado.

Quem responde vem dos seus dados. **Como responde vem do LLM**, do que ele sabe sobre pessoas em geral, e isso não é validado aqui: LLMs no papel de usuários tendem a ser otimistas, pouco variados e estereotipados. Use para explorar e priorizar, não para decidir.

## Limites

- Funil de e-commerce (ver produto → carrinho → checkout → compra). Outros funis ainda não.
- Com poucos milhares de usuários, muitas comparações saem **inconclusivas**: não quer dizer igual, quer dizer que a amostra não basta para afirmar.
- A população reproduz o comportamento passado registrado no export. A reação a algo novo vem do LLM, e se ela acerta ainda não está provado (é o que a Uplift está validando contra testes A/B reais).

## Próximo passo

Conectar uma base de pesquisas qualitativas, para que os gêmeos de cada segmento respondam também com os temas e as falas das entrevistas que combinam com aquele comportamento, e medir o quanto as respostas batem com pessoas reais.

## Licença

[PolyForm Noncommercial 1.0.0](LICENSE): você pode instalar, testar e adaptar para uso não comercial (estudo, pesquisa, testes, projetos pessoais). Uso comercial precisa de autorização: fale comigo pelo [GitHub](https://github.com/yas-avancini). As versões até a v0.1.1 foram publicadas sob MIT.
