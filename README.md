# LangGraph ReAct Node FastAPI

This project implements a manual ReAct-style loop with:
- `langgraph` for orchestration
- OpenAI tool-calling to choose and call tools
- FastAPI for HTTP endpoints

## Project Files
- `app.py`: FastAPI app (`/health`, `/chat`) and direct terminal entrypoint
- `core.py`: LangGraph node, tool schemas, tool execution, environment loading
- `requirements.txt`: pip-compatible dependencies
- `pyproject.toml`: uv-compatible project/dependency config
- `.env.example`: environment template

## 1) Setup Environment Variables
Copy `.env.example` to `.env` and fill values:

```bash
cp .env.example .env
```

Required:
- `OPENAI_API_KEY`
- `OPENWEATHER_API_KEY`

Optional:
- `OPENAI_MODEL` (default: `gpt-4o-mini`)
- `HOST` (default: `0.0.0.0`)
- `PORT` (default: `8102`)

If your `.env` is not in this folder, set:
```bash
export ENV_FILE="/absolute/path/to/your/.env"
```

## 2) Run From Terminal (pip + venv)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

`python app.py` starts uvicorn with reload using `HOST`/`PORT`.

## 3) Run With Uvicorn Directly
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload --host 0.0.0.0 --port 8102
```

## 4) Run With uv (recommended)
```bash
uv sync
uv run uvicorn app:app --reload --host 0.0.0.0 --port 8102
```

Alternative:
```bash
uv run python app.py
```

## 5) Use the Web UI
After starting the server, open:

```bash
http://127.0.0.1:8102/
```

You can submit questions from the page and see both the answer and tool calls.

## 6) Test Endpoints
Health:
```bash
curl http://localhost:8102/health
```

Chat:
```bash
curl -X POST http://localhost:8102/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the weather in Charlotte?"}'
```

```bash
curl -X POST http://localhost:8102/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"Tell me a joke about debugging"}'
```
