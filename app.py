"""Both Sides of the Mortgage: a tool-calling refinance agent.

Same architecture as the course starter (gemini-web-tool-calling):
  * run_agent()  - the harness loop: call the model, run any tools it asks for, repeat
  * sessions     - in-memory conversation history, one list of messages per session_id
  * /chat        - returns {response, session_id, tool_calls}; each tool call has name/args/result

What changed: the system prompt, the four mortgage tools in tools.py, a higher tool-round
limit (the agent often chains rates -> refinance math -> threshold -> desk view), a guard
for empty model replies, and a new frontend in index.html.
"""

import json
import uuid
from pathlib import Path

import litellm
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from tools import TOOLS, run_tool

# --- Config ---

MODEL = "vertex_ai/gemini-3.5-flash-lite"  # the course model, served from Vertex AI
MAX_TOOL_ROUNDS = 8  # rounds of tool calls per user message before giving up

SYSTEM_PROMPT = """You are "Both Sides of the Mortgage", a refinance advisor for US homeowners \
with a fixed-rate mortgage. You show each person their loan from two sides:
1. Their side: should they refinance, what it saves, and when it is optimal.
2. The desk's side: how the MBS investor who owns their loan sees it (prepayment speed, \
average life, price, and negative convexity).

Tools and when to use them:
- get_market_rates: live 30yr/15yr mortgage rates and the 10yr Treasury from FRED. Call it \
whenever you need today's market rate and the user has not given you a quote.
- analyze_refinance: payment change, breakeven, and net dollars over their stay.
- optimal_refi_threshold: the Agarwal-Driscoll-Laibson optimal rule (values the option to \
wait for lower rates). Pass market_rate to get a refinance-now vs wait decision.
- desk_view: the investor/trader view of the same loan.

How to work:
- The core facts are balance, current rate, and years remaining. If any is missing, ask for \
it in one short question. Closing costs and years in the home are optional: if the user did \
not give them, let the tools apply their defaults and say what was assumed.
- Rates: leave new_rate and market_rate OUT of tool calls. The tools then use the live FRED \
30-year rate themselves, so nothing is copied by hand. Pass a rate only if the user quoted one.
- For "should I refinance?", call get_market_rates, then analyze_refinance, \
optimal_refi_threshold AND desk_view (all four, in one round if you can). If the first two \
disagree (refinancing pays for itself, but the optimal rule says wait), explain why: \
refinancing now uses up the option to refinance later at an even lower rate. Use the \
tool's own decision field and do not override it.
- For anything about investors, traders, Wall Street, MBS, or prepayments, call desk_view.
- Remember loan details from earlier in the conversation; never ask for them twice.
- Never invent numbers. Every figure you state must appear in a tool result from this turn. \
Do not mention prepayment speed, CPR, PSA, price, duration, or convexity unless desk_view \
returned it. If a tool returns an error, fix the argument and retry, or tell the user what \
you need.

How to answer:
- Lead with the answer in one or two plain sentences a non-finance person understands, \
then the key numbers. Keep it under about 220 words unless asked for detail.
- When you give the desk's side, translate jargon once (e.g. "CPR, the share of loans paid \
off in a year"), then you may use it.
- Use short paragraphs and simple "- " bullets. Use **bold** only for the single key number. \
No tables, no headings.
- End advice with a brief note that this is educational, not financial advice, and that a \
lender's Loan Estimate gives their real costs."""

# --- The Harness ---


def run_agent(messages: list[dict]) -> tuple[str, list[dict]]:
    """Complete until the model answers without asking for a tool.

    Returns the final text and a record of every tool call made along the way.
    `messages` is the session's history and is extended in place, which is what
    gives the agent memory across turns.
    """
    tool_calls = []

    for _ in range(MAX_TOOL_ROUNDS):
        reply = litellm.completion(
            model=MODEL,
            vertex_location="global",
            messages=messages,
            tools=TOOLS,
        ).choices[0].message

        # Append assistant's reply (text, tool calls, or both) to the context.
        # model_dump() keeps it a plain dict: the raw object carries provider-specific
        # fields that trip Pydantic when LiteLLM re-serializes it next round.
        messages += [reply.model_dump()]

        if not reply.tool_calls:
            # Guard: the response field must be a string, and an empty answer helps nobody.
            return reply.content or "I didn't get an answer back. Could you rephrase that?", tool_calls

        # The harness, not the model, runs each tool and appends the result
        for call in reply.tool_calls:
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
                result = json.dumps({"error": "Tool arguments were not valid JSON. Retry with a JSON object."})
            else:
                result = run_tool(call.function.name, args)
            tool_calls += [{"name": call.function.name, "args": args, "result": result}]

            messages += [{"role": "tool", "tool_call_id": call.id, "content": result}]

    return "Sorry, I hit my tool-call limit before finishing.", tool_calls


# --- Session Store ---

# session_id -> list of messages. In-memory, single process.
# Each browser tab gets its own session_id, so conversations never mix.
sessions: dict[str, list] = {}

# --- FastAPI App ---

app = FastAPI()


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class ChatResponse(BaseModel):
    response: str
    session_id: str
    tool_calls: list[dict]


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "index.html")


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    # Get or create the session
    session_id = request.session_id or str(uuid.uuid4())
    if session_id not in sessions:
        sessions[session_id] = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Append user's message to the context
    sessions[session_id] += [{"role": "user", "content": request.message}]

    try:
        response, tool_calls = run_agent(sessions[session_id])
    except Exception as e:
        # Auth, billing, a model that is not running: show it in the chat, not as a 500.
        response, tool_calls = f"Model call failed: {type(e).__name__}: {str(e)[:300]}", []

    return ChatResponse(response=response, session_id=session_id, tool_calls=tool_calls)


@app.post("/clear")
def clear(session_id: str | None = None):
    sessions.pop(session_id, None)
    return {"status": "ok"}


if __name__ == "__main__":
    # Local development only. On Cloud Run the entrypoint is
    # `uvicorn app:app --host 0.0.0.0 --port $PORT` (see the deployment guide).
    uvicorn.run(app, host="127.0.0.1", port=8000)
