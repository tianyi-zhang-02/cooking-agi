# Cooking AGI · 本地检索与模型接入

[English](README.en.md)

比如你在改推理代码，想知道「把 32 个 KV 头换成 8 个，为什么总显存没有变成四分之一？」可以让平时用的助手查这套笔记，再拿缓存的算例对照手头的模型。**不需要为检索再配一个模型。**

| 想做什么 | 用哪个入口 | 问题去哪儿 |
| --- | --- | --- |
| 在终端找一节笔记 | `search`、`read` | 只读本地索引 |
| 边写代码边查笔记 | `mcp` | 工具在本地检索，助手按自己的设置处理对话和工具结果 |
| 让自己的模型归纳 | `ask`、`serve --model` 或 `mcp --model` | 只在调用整理功能时发往你指定的模型服务 |

## 在 Claude Code 或 Codex 里用

装好 Node.js 22.13+、npm 和你要用的客户端。在存放项目的目录里运行：

```sh
git clone --depth 1 https://github.com/tianyi-zhang-02/cooking-agi.git
cd cooking-agi
node services/notes/setup.mjs claude
```

用 **Codex** 的话，最后一行换成 `node services/notes/setup.mjs codex`。两边都用就分别跑一次。脚本会安装锁定的依赖、检查中英文检索，再用客户端自己的命令把 `cooking-agi` 注册到**当前用户**。已有同名配置不会被替换。只想在一个项目里用 Claude Code，见下方手动配置。

新开一次对话，试着分三次问：

> 1. 用 Cooking AGI 查一下 GQA 和 MHA 差在哪，给我小节链接。
> 2. 沿用这个例子，每个 token 能少存多少个数？
> 3. 换个话题，RoPE 为什么能表示相对位置？

要是没找到工具，先跑 `claude mcp get cooking-agi` 或 `codex mcp get cooking-agi`，检查路径和连接状态。别在接好后移动或删除仓库。卸载用 `claude mcp remove cooking-agi --scope user` 或 `codex mcp remove cooking-agi`。

### 不想配置助手，或者想更新笔记？

- `node services/notes/setup.mjs prepare` 只准备命令行检索，不注册助手。没有完整的本地构建时，首次安装从公开站下载中英文索引到 `services/notes/.indexes/`，之后检索不联网。工具本身不需要 API key；**云端助手仍会处理你发给它的对话和检索结果**。
- 更新时运行 `git pull --ff-only`，再跑 `node services/notes/setup.mjs prepare --refresh`，重启助手。如果有本地构建的中英文索引，始终优先读 `_site/`，请按下方步骤重新构建。
- 想搜未发布的改动，或在本机用 `serve` 打开完整网页，就需要自己构建。只用 MCP 或命令行检索，不用装 Python。

## 手动构建索引

在仓库根目录运行。建议 Python 3.12，工具需要 Node.js 22 或更新版本。

```sh
python3 -m pip install -r site/requirements.txt
python3 site/build.py
npm ci --prefix services/notes --ignore-scripts
node services/notes/cli.mjs search "GQA" --lang zh --limit 2
node services/notes/cli.mjs read "00-foundations/model-families/llama.zh.html#gqa-cache"
```

`search` 返回摘录、小节 ID 和原文链接。把 ID 传给 `read`，可以查看索引里的段落和代码。图、交互实验和原始公式排版请点原文。加 `--json` 方便脚本读取；`read --json` 还会给出前后小节和相关笔记。

```sh
node services/notes/cli.mjs search "那显存能省多少？" --previous "GQA 和 MHA 有什么区别？" --json
```

默认按当前问题选择中英文。只输入英文缩写时，可以用 `--lang zh` 查中文。追问可按时间顺序传最多三个 `--previous`，换话题就不传。工具不保存对话。默认链接指向公开站；如果你自己部署了笔记，把 `COOKING_NOTES_BASE_URL` 设成你的站点根地址（含子目录）。更新笔记后重新构建，再重启 MCP 服务。

## 手动接入：项目级配置或其他客户端

先在仓库根目录记下绝对路径，再去你想用助手的项目目录执行对应的注册命令。**选一种就行**。下面是 macOS / Linux 的写法。

```sh
NODE_BIN="$(node -p process.execPath)"
NOTES_CLI="$PWD/services/notes/cli.mjs"
```

- [Claude Code](https://code.claude.com/docs/en/mcp)：`claude mcp add --transport stdio --scope local cooking-agi -- "$NODE_BIN" "$NOTES_CLI" mcp`
- [Codex](https://developers.openai.com/codex/mcp/)：`codex mcp add cooking-agi -- "$NODE_BIN" "$NOTES_CLI" mcp`
- [Antigravity](https://antigravity.google/docs/mcp/)：运行 `"$NODE_BIN" "$NOTES_CLI" config`。在 MCP 管理页打开原始配置，只把输出中的 `cooking-agi` 条目并入已有的 `mcpServers`。这也适用于没有 `agy mcp` 子命令的版本。命令只打印 JSON，不写配置。

重新连接后，可以直接问：

> 用 Cooking AGI 查一下 GQA 和 MHA。先核对 Llama 和 KV cache 两篇的算例，再解释为什么总显存不一定降四倍。给我对应的小节链接。

默认只有两个只读工具：`search_notes` 找出处，`read_section` 读具体小节。后者只认索引里的 ID，不能拿任意文件路径或网址当参数。MCP 服务本身不调用模型；如果助手用的是云端模型，提问和检索结果仍可能发到助手的服务商。

## 可选：接自己的模型

假设你已经有一个兼容 Chat Completions 的服务，例如 [vLLM](https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html)。填完整的请求地址和实际模型名。远程服务用 HTTPS；下面用回环地址示例。这里只是连接已有服务，不会下载权重或启动推理。

```sh
export COOKING_MODEL_URL=http://127.0.0.1:8000/v1/chat/completions
export COOKING_MODEL=your-served-model
node services/notes/cli.mjs ask "GQA 和 MHA 有什么区别？"
node services/notes/cli.mjs serve --model
```

- **网页**：打开 <http://127.0.0.1:8780/index.zh.html>。搜到有出处的回答后，点「用模型整理这次回答」，核对接收地址，展开「查看将发送的内容」，再点「仅发送这一次」。每次都要确认。只运行 `serve` 不会出现模型按钮；用 `--port` 换端口。只监听本机，不是面向公网的 API。
- **终端**：`ask` 本身就是一次明确的模型请求，参数和 `search` 一样。找不到摘录就不发请求。
- **助手**：只有把 MCP 启动参数改成 `mcp --model`，并给该进程提供上述环境变量，才会多出 `ask_notes`。这个工具可由助手发起，不经过网页确认，建议在客户端设为每次询问。只想用助手自带的模型就保留默认配置。

如需鉴权，只在服务进程环境中提供 `COOKING_MODEL_KEY`（Bearer）。不要把密钥放进网页、仓库、URL 或共享配置。请求包含语言、本题、最多三个先前的问题和本次摘录，不带浏览记录、收藏或备份。服务要求模型按段返回文本和来源编号，例如 `{"paragraphs":[{"text":"…","citations":[1]}]}`。编号越界或格式错误时，网页保留原文。编号有效不代表结论一定正确；算例、假设和适用范围仍要核对。

构建后运行 `npm test --prefix services/notes`。如果环境里已有 Playwright 和 Chromium，可再运行 `node services/notes/test/browser.cjs`（系统 Chrome 可设 `CHROME_CHANNEL=chrome`）。测试只用模拟响应。
