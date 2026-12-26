# Agents Course 

Hands-on projects for the AI Agents course. Each session has a build journal.

## Sessions

| Session | Topic | Build journal | Status |
|---|---|---|---|
| 1 | What is an agent? | [Project 1 — Basic Agent with Two Tools](docs/basic_tool_call.md) | ✅ Working |
| 2 | Tool use | [Project 2 — MCP Tools, Sandboxed Code, and Routing Tests](docs/tool_use_mcp.md) | ✅ Working |
| 3 | Context & memory | [Project 3 — Measure, Compact, and Remember](docs/memory.md) | ✅ Working |
| 4 | Planning & Sub-Agents | [Project 4 —  Planning, Checking, and Sub-agents](docs/planning.md) | ✅ Working |
| 5 | Environments & evals | [Project 5 —  A Coding Agent and Its Evals](docs/coding.md) | ✅ Working |
| 6 | YOLO Coding Agent | [Agent, sandbox and independent evaluation](docs/yolo_coding.md) | Implemented; Docker required |

---
## Repository layout

```
agents-course/
└── basic-agent/                 # the project (uv package)
    ├── src/basic_agent/
    │   ├── tools.py             # S1: add, get_weather
    │   ├── main.py              # S1: LangChain create_agent
    │   ├── mcp_server.py        # S2: FastMCP server (add, get_weather, run_python)
    │   ├── mcp_main.py          # S2: agent over MultiServerMCPClient
    │   └── routing_smoke.py     # S2: tool-routing smoke test
    ├── docs/
    │   ├── project-1-basic-agent.md
    │   └── project-2-mcp-tools.md
    ├── pyproject.toml
    └── .env                     # never committed
```

---

## Quick start

```bash
cd basic-agent
uv sync
# create .env (see Project 1 journal)
uv run python -m basic_agent.main          # Session 1 agent
uv run python -m basic_agent.mcp_main      # Session 2 agent (MCP + sandbox)
uv run python -m basic_agent.routing_smoke # Session 2 routing tests
```

Prerequisites: `uv`, Docker (for the Session 2 sandbox), and a Groq API key (free tier, OpenAI-compatible).

## YOLO coding agent

The model creates `detect.py` in a fresh copy of `fixtures/yolo-detection`, reads the
supplied tests, and fixes its code using Docker test feedback. Tests and images
remain unchanged. The evaluator reruns the tests independently and saves JSON
reports and tool traces. Existing OpenAI-compatible / 9Router settings are reused.

```powershell
uv sync
docker build -t agent-steps-yolo:latest sandbox/yolo
uv run python -m basic_agent.yolo_agent
uv run python -m basic_agent.yolo_eval --runs 3
uv run python -m pytest -q
```

See [the Persian implementation and run guide](docs/yolo_coding.md) for configuration,
acceptance criteria, report paths, and troubleshooting.
