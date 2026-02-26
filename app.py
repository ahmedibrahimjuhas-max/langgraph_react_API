from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import os

try:
    from .core import graph
except ImportError:
    from core import graph


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)


class ChatResponse(BaseModel):
    method: str = "react"
    answer: str
    tool_calls: list[str]


app = FastAPI(title="LangGraph ReAct Node API", version="1.0.0")


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return """
<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>LangGraph ReAct UI</title>
  <style>
    :root {
      --bg: #f4efe6;
      --panel: #fffaf2;
      --ink: #1b1f24;
      --muted: #5d6773;
      --accent: #0f766e;
      --accent-2: #f97316;
      --border: #d9c9ac;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
      color: var(--ink);
      background: radial-gradient(circle at 10% 10%, #ffe8c7, transparent 35%),
                  radial-gradient(circle at 90% 20%, #cce9e2, transparent 35%),
                  var(--bg);
      display: grid;
      place-items: center;
      padding: 20px;
    }
    .card {
      width: min(760px, 100%);
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 22px;
      box-shadow: 0 14px 34px rgba(0,0,0,0.08);
      animation: fadeUp 260ms ease-out;
    }
    h1 { margin: 0 0 8px; font-size: 1.6rem; }
    p { margin: 0 0 16px; color: var(--muted); }
    textarea {
      width: 100%;
      min-height: 110px;
      resize: vertical;
      padding: 12px 14px;
      border-radius: 12px;
      border: 1px solid var(--border);
      font: inherit;
      background: #fff;
    }
    button {
      margin-top: 12px;
      border: 0;
      border-radius: 12px;
      padding: 10px 14px;
      font-weight: 600;
      color: #fff;
      background: linear-gradient(120deg, var(--accent), var(--accent-2));
      cursor: pointer;
    }
    button:disabled { opacity: 0.7; cursor: wait; }
    .result {
      margin-top: 16px;
      padding: 14px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: #fff;
      white-space: pre-wrap;
      line-height: 1.45;
    }
    .label {
      font-weight: 700;
      margin-bottom: 6px;
      color: #0f172a;
    }
    @keyframes fadeUp {
      from { opacity: 0; transform: translateY(6px); }
      to { opacity: 1; transform: translateY(0); }
    }
  </style>
</head>
<body>
  <main class="card">
    <h1>LangGraph ReAct Playground</h1>
    <p>Ask for weather, jokes, or any question and view the tool calls used.</p>
    <textarea id="question" placeholder="Example: What is the weather in Charlotte?"></textarea>
    <br />
    <button id="askBtn">Ask</button>
    <section class="result" id="result" hidden></section>
  </main>

  <script>
    const askBtn = document.getElementById("askBtn");
    const questionEl = document.getElementById("question");
    const resultEl = document.getElementById("result");

    function render(text) {
      resultEl.hidden = false;
      resultEl.textContent = text;
    }

    askBtn.addEventListener("click", async () => {
      const question = questionEl.value.trim();
      if (!question) {
        render("Please enter a question.");
        return;
      }

      askBtn.disabled = true;
      render("Thinking...");

      try {
        const response = await fetch("/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question })
        });

        if (!response.ok) {
          const err = await response.text();
          render("Request failed: " + err);
          return;
        }

        const data = await response.json();
        const tools = (data.tool_calls && data.tool_calls.length)
          ? data.tool_calls.join(", ")
          : "none";
        render("Answer:\\n" + data.answer + "\\n\\nTool calls: " + tools);
      } catch (error) {
        render("Error: " + error.message);
      } finally {
        askBtn.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    result = graph.invoke({"messages": [{"role": "user", "content": question}]})

    answer = None
    tool_calls: list[str] = []

    for msg in result["messages"]:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for call in msg["tool_calls"]:
                tool_calls.append(call["function"]["name"])

    for msg in reversed(result["messages"]):
        if msg.get("role") == "assistant" and msg.get("content"):
            candidate = str(msg["content"]).strip()
            if candidate:
                answer = candidate
                break

    return ChatResponse(answer=answer or "No answer generated.", tool_calls=tool_calls)


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8102"))
    uvicorn.run("app:app", host=host, port=port, reload=True)
