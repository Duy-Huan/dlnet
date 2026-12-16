# AI integration (optional): advisor and MCP server

DLNet runs fully without AI. The two mechanisms below are **optional**, for when you want a language model (Claude Code, Codex CLI, Gemini CLI / Google Antigravity, ...) to take part in seed selection and architecture proposals.

| Mechanism | Who is in control | Use when |
|---|---|---|
| **Advisor** (`--advisor`, `--advisor-cmd`) | DLNet calls an AI CLI as an "advisor" at two points: before the search and after each evolution generation | you run `dlnet design` as usual and want AI's opinion added |
| **MCP server** (`dlnet mcp`) | The AI client drives DLNet through tools: look at data, look at candidates, write architectures, run `design`, read results | you work in Claude Code / Codex / Antigravity and want the AI to iterate on the design itself |

## 1. Advisor

```bash
python -m dlnet design --data images.npz --advisor claude --context "medical CT, small lesions"
python -m dlnet design --data images.npz --advisor codex
python -m dlnet design --data images.npz --advisor-cmd "my-ai-tool --prompt-file {prompt_file}"
```

Presets (check the flags against your CLI version):

| `--advisor` | Command run | Notes |
|---|---|---|
| `claude` | `claude -p --output-format text` (prompt via stdin) | Claude Code, non-interactive mode |
| `codex` | `codex exec --skip-git-repo-check -` (prompt via stdin) | Codex CLI; `exec` is read-only by default |
| `gemini` | `gemini -p {prompt}` | Gemini CLI. Antigravity: use `--advisor-cmd` with the non-interactive command of the version you installed |

`{prompt_file}` is replaced by the path of the file containing the prompt; `{prompt}` by the prompt itself; without a placeholder the prompt goes through stdin.

The advisor command runs in an empty temporary folder (never in your current directory) and receives only the data card, the candidate table and validation results: no data rows and no test-fold score. `tests/test_evals.py` checks both rules offline with a fake agent CLI.

**The prompt DLNet sends** (as JSON): the data card, the `--context`, `--objective`, the list of candidates (`c0`, `c1`, ... with family, traits, number of parameters, FLOPs, modules, DLNet's prior score), the catalog of zoo modules valid for the data kind; in an evolution round it also includes the rung-1 validation results.

**The expected answer** (one JSON object, possibly inside a ```json block):

```json
{"ranking": ["c3", "c0", "c7"],
 "proposals": [{"op": "seq", "body": [{"op": "conv_bn_act", "out": 32, "k": 3},
                                      {"op": "basic_block", "out": 64, "s": 2},
                                      {"op": "eca", "k": 0}]}],
 "rationale": "small 28x28 grey digits: shallow CNNs with channel attention"}
```

**How DLNet uses the answer:**
- `ranking` becomes one ranker in the Borda count (`--advisor-weight`, default 1, equal to the prior and meta-learning).
- `proposals` (at most `--advisor-proposals`, default 3) are statically checked with `zoo.check`, costed, and then enter the pool like any candidate (`origin: ai_advisor`). In an evolution round they become children of that generation.
- The answer is **data, not a command**: only ids present in the list and valid specs are read; everything else is dropped and counted (`dropped_ids`, `invalid_proposals`). DLNet does not run code written by the AI.
- If the AI fails, times out (`--advisor-timeout`, default 120 s) or gives an unreadable answer: DLNet logs `[advisor] skipped` and continues.
- `leaderboard.json` has an `ai_advisor` block: the AI's rationale, the number of proposals, the number of dropped parts, and whether top-1 is an architecture proposed by the AI.

**Honesty about effectiveness:** there is no measurement showing the advisor improves results; DLNet's tests use a simulated advisor. The AI's ranking is only one vote in Borda, and every proposal still has to win in real training. To measure it on your data: run with the same `--budget` with and without `--advisor`, several seeds, and compare validation and test.

## 2. MCP server

Since v1.5, DLNet is an MCP server over HTTP (`dlnet serve`): an AI client connects and uses DLNet as a service to generate networks, train, evaluate and predict. It can also run over stdio (`dlnet mcp --stdio`, `dlnet mcp register <client>`). How to run it, configure Claude Code / Codex / Antigravity, the tool list and security: **[mcp-server.md](mcp-server.md)**.
