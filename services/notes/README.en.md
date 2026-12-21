# Cooking AGI · Local search and model integration

[中文](README.md)

Suppose you switch from 32 KV heads to 8. Why didn't total GPU memory fall by a factor of four? Your coding assistant can look up the cache calculation in two notes and compare the assumptions with your code. **Retrieval doesn't need a second model.**

| Task | Command | Where the question goes |
| --- | --- | --- |
| Look up a section in a terminal | `search`, `read` | Local index only |
| Look things up while coding | `mcp` | Local tools; your assistant handles the conversation and results |
| Ask your own model to synthesize | `ask`, `serve --model` or `mcp --model` | Your configured endpoint, only when synthesis runs |

## Quick start for Claude Code and Codex

With Node.js 22.13+, npm and your preferred client installed, run:

```sh
git clone --depth 1 https://github.com/tianyi-zhang-02/cooking-agi.git
cd cooking-agi
node services/notes/setup.mjs claude
```

For **Codex**, use `node services/notes/setup.mjs codex` for the last line. Run both commands if you use both clients. Setup installs pinned dependencies, checks both indexes and registers `cooking-agi` **for your user account** through the client's CLI. It won't replace a server with the same name. For project-only Claude Code registration, see the manual steps below.

Start a new conversation and try three separate turns:

> 1. Use Cooking AGI to compare GQA and MHA. Link the relevant sections.
> 2. In that same example, how many fewer elements do we cache per token?
> 3. New topic: how does RoPE encode relative position?

If the tools don't appear, check the path with `claude mcp get cooking-agi` or `codex mcp get cooking-agi`. Keep the checkout in place. To disconnect, run `claude mcp remove cooking-agi --scope user` or `codex mcp remove cooking-agi`.

### CLI only, updates and local builds

- `node services/notes/setup.mjs prepare` sets up the CLI without registering a client. Unless you already built the site, setup downloads two public indexes into `services/notes/.indexes/`. Subsequent lookups work offline. No API key is required. **A cloud assistant still processes the conversation and tool results.**
- To update, run `git pull --ff-only`, then `node services/notes/setup.mjs prepare --refresh` and restart your client. A complete pair of indexes in `_site/` takes precedence. Rebuild those locally using the steps below.
- A local build is only necessary to search unpublished changes or run the full website with `serve`. CLI and MCP search don't require Python.

## Build the index manually

Run these from the repository root. We recommend Python 3.12. The tools require Node.js 22 or newer.

```sh
python3 -m pip install -r site/requirements.txt
python3 site/build.py
npm ci --prefix services/notes --ignore-scripts
node services/notes/cli.mjs search "GQA" --lang en --limit 2
node services/notes/cli.mjs read "00-foundations/model-families/llama.en.html#gqa-cache"
```

`search` returns excerpts, section IDs and links. Pass an ID to `read` for the indexed prose and code. Open the link for diagrams, interactive labs and formatted equations. Use `--json` in scripts. The JSON for `read` includes adjacent sections and related notes.

```sh
node services/notes/cli.mjs search "How much memory does that save?" --previous "GQA vs MHA?" --json
```

The current query determines the language unless you specify `--lang en` or `--lang zh`. Pass up to three `--previous` questions in order. Leave them out to start a new topic. The tools don't save conversations. Links point to the public notes by default; set `COOKING_NOTES_BASE_URL` to your own site root, including any subdirectory, to change them. Rebuild the site and restart MCP after updating the notes.

## Manual setup for one project or another client

Capture the absolute paths in the repository root. Then switch to the project where you want to use the assistant and pick **one** of the registration methods below. These shell examples are for macOS and Linux.

```sh
NODE_BIN="$(node -p process.execPath)"
NOTES_CLI="$PWD/services/notes/cli.mjs"
```

- [Claude Code](https://code.claude.com/docs/en/mcp): `claude mcp add --transport stdio --scope local cooking-agi -- "$NODE_BIN" "$NOTES_CLI" mcp`
- [Codex](https://developers.openai.com/codex/mcp/): `codex mcp add cooking-agi -- "$NODE_BIN" "$NOTES_CLI" mcp`
- [Antigravity](https://antigravity.google/docs/mcp/): Run `"$NODE_BIN" "$NOTES_CLI" config`. Open the raw configuration in the MCP manager and merge just the `cooking-agi` entry under your existing `mcpServers`. This also works for versions without an `agy mcp` command. The command prints JSON without changing your settings.

After reconnecting, try asking:

> Use Cooking AGI to compare GQA and MHA. Check the examples in the Llama and KV cache notes. Why might total memory not fall fourfold? Link to the exact sections.

The two default tools are read-only: `search_notes` finds evidence and `read_section` reads indexed sections by ID, not arbitrary paths or URLs. The MCP server doesn't call a model by default. A cloud-based assistant may still send questions and tool results to its own provider.

## Optional: bring your own model

Use an existing Chat Completions endpoint such as [vLLM](https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html). Specify the full endpoint and served model name. Remote endpoints require HTTPS; the example uses loopback. The bridge doesn't download weights or start a model server.

```sh
export COOKING_MODEL_URL=http://127.0.0.1:8000/v1/chat/completions
export COOKING_MODEL=your-served-model
node services/notes/cli.mjs ask "GQA vs MHA?"
node services/notes/cli.mjs serve --model
```

- **Browser**: Open <http://127.0.0.1:8780/index.html?lang=en>. For answers with supporting evidence, choose “Synthesize with a model”, check the destination and expand “Review payload” before clicking “Send once”. Confirm each turn separately. Plain `serve` hides this option. Set `--port` to change the port. The server listens only on loopback. Don't expose it as a public API.
- **Terminal**: `ask` explicitly requests synthesis. It accepts the same flags as `search` and skips the request if there are no excerpts.
- **Assistant**: To expose a third tool, `ask_notes`, start MCP with `mcp --model` and supply the environment variables to that process. The assistant can request synthesis without the browser confirmation step. Set the client to ask before each call. Keep the default two tools if you just want the assistant's usual model.

For Bearer authentication, set `COOKING_MODEL_KEY` in the server environment only. Never put credentials in the frontend, repository, URL or shared configuration. Requests include the language, question, up to three previous questions and retrieved excerpts, not reading history, bookmarks or backups. The endpoint must return a JSON string like `{"paragraphs":[{"text":"…","citations":[1]}]}` in the assistant message. Invalid responses or out-of-range references leave the original excerpts available in the browser. Checking the IDs doesn't verify a claim. Check the numbers, assumptions and scope against the notes.

After building, run `npm test --prefix services/notes`. With Playwright and Chromium installed, run `node services/notes/test/browser.cjs` too (set `CHROME_CHANNEL=chrome` for system Chrome). Tests use a mock endpoint.
