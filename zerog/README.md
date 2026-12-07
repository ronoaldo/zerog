# zerog

CLI local compatível com o fluxo do `agy`, usando o **Google Antigravity SDK** (`google-antigravity`) conectado ao servidor OpenAI-compatible do `llama.cpp` (`./llama-launcher`).

## Instalação com `pipx`

```bash
pipx install -e ./zerog
```

## Uso rápido

1. Inicie o servidor local no diretório raiz deste repositório:
   ```bash
   ./llama-launcher
   ```
2. Liste os modelos disponíveis:
   ```bash
   zerog models
   ```
3. Inicie uma sessão interativa (REPL):
   ```bash
   zerog --model google-gemma-4-26b-a4b
   ```
4. Ou execute um prompt único em modo print:
   ```bash
   zerog -p "Explique o arquivo llama-launcher"
   ```

## Principais flags

- `-m, --model`: Alias ou nome da seção do modelo (ex: `google-gemma-4-26b-a4b`, `qwen-3.6-35b`). Se omitido, usa o modelo atualmente carregado no servidor ou `google-gemma-4-26b-a4b`.
- `--base-url`: URL da API OpenAI-compatible (padrão: `http://127.0.0.1:1234/v1`, ou `ZEROG_BASE_URL`).
- `-p, --print`: Executa um único prompt não-interativo e encerra.
- `-c, --continue`: Continua a última conversa salva para o diretório atual.
- `-r, --resume, --conversation`: Retoma uma conversa específica pelo `conversation_id`.
- `--add-dir`: Adiciona diretórios extras ao workspace (repetível).
- `--dangerously-skip-permissions` / `--mode auto`: Auto-aprova comandos shell e edições sem pedir confirmação.
- `--show-thoughts`: Exibe o raciocínio (`thoughts`) do modelo antes da resposta final.
- `--search-provider {auto,brave,exa,tavily,searxng,none}`: Seleciona o provedor de busca web (padrão `auto`, detectando `BRAVE_API_KEY`/`BRAVE_SEARCH_API_KEY`, `EXA_API_KEY`, `TAVILY_API_KEY` ou `ZEROG_SEARXNG_URL`). Quando ativo, também habilita `read_url_content`.
- `--image` / `--attach`: Anexa uma ou mais imagens (`.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.bmp`) ou PDFs (`.pdf`) ao prompt (repetível). No REPL também é possível usar `@caminho/arquivo.png` no prompt ou `/attach <arquivos>`.

## Slash commands no modo interativo

- `/help`: Mostra ajuda dos comandos.
- `/model`: Mostra o modelo ativo e a lista de modelos do servidor.
- `/status`: Mostra workspace, modelo, `conversation_id` e modo de permissão.
- `/clear`: Inicia uma nova conversa limpa.
- `/exit` ou `/quit`: Encerra a sessão.
