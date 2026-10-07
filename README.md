# Both Sides of the Mortgage

A refinance agent that shows a homeowner their mortgage from both sides of the trade:
**theirs** and **the MBS desk's**.

Every US fixed-rate mortgage comes with a free option: you can pay it off and refinance
whenever rates drop. Most homeowners exercise that option on gut feel or a breakeven rule
of thumb. Mortgage-backed-securities (MBS) traders price the same option all day, because
when you refinance, the bond they hold gets paid back early. This agent prices the option
for the homeowner, then flips the screen to show what the investor holding the loan sees.

- **For a homeowner:** "Should I refinance, and if not now, at what rate?"
- **For an MBS trader:** refinance incentive, prepayment speed on an S-curve, WAL,
  effective duration, and negative convexity under rate shocks.
- **For a quant:** a real-options exercise boundary solved in closed form with the
  Lambert W function (Agarwal, Driscoll & Laibson, 2013).

## Sample queries for grading

Run these in order in one conversation (the agent remembers the loan between turns):

1. `I owe $420,000 at 8.0% with 27 years left. Rates have come down. Should I refinance?`
   Expected: calls `get_market_rates`, `analyze_refinance`, `optimal_refi_threshold` and `desk_view`;
   answers in plain English with the payment change, breakeven, and a refinance-now-or-wait call.
2. `Closing costs would be about $6,000 and I might move in 5 years. At what rate does refinancing actually make sense?`
   Expected: reuses the loan from turn 1 (no re-asking), reruns the tools with the new costs
   and 5-year stay, and gives a specific trigger rate.
3. `How would an MBS trader look at my loan?`
   Expected: calls `desk_view`; explains CPR/PSA, average life, and why the loan is
   negatively convex, with the S-curve drawn in the right-hand panel.

Opening a **New conversation** (or a second browser tab) starts a separate session with no
memory of the first.

## The tools

| Tool | Side | What it does |
|---|---|---|
| `get_market_rates` | Market (external data) | Live 30-yr and 15-yr fixed mortgage rates (Freddie Mac PMMS) and the 10-yr Treasury from the official [FRED API](https://fred.stlouisfed.org/docs/api/fred/series_observations.html) (`fred/series/observations`, keyed by `FRED_API_KEY`), falling back to FRED's public CSV download if no key is set or the API fails. Returns the 52-week range, the rate a year ago, and the mortgage-Treasury spread. Cached for an hour; the key is redacted from any error text. |
| `analyze_refinance` | Homeowner | Old vs new payment, breakeven month, and **net dollars over the years you stay** (payment savings + lower balance when you leave - closing costs), accounting for the term reset. |
| `optimal_refi_threshold` | Homeowner (original) | The Agarwal-Driscoll-Laibson closed-form optimal refinancing rule: x* = (1/psi)[phi + W(-e^-phi)]. Returns the optimal rate drop, the trigger rate, the naive breakeven rule for comparison, the value of waiting, the paper's square-root approximation, and a refinance-now-or-wait decision. Lambert W is implemented by hand (no scipy). |
| `desk_view` | MBS desk (original) | Maps the refinance incentive through a prepayment S-curve to CPR, SMM and PSA, then rebuilds the loan's cash flows under -100/0/+100bp rate shocks to show WAL, price, effective duration and convexity, next to the same loan with no prepayment option. |

**Accuracy check.** With the paper's calibration (rho 5%, sigma 1.09%, moving hazard 10%,
inflation 3%, original rate 6%, 25 years left, costs $2,000 + 1 point, tax rate 0),
`optimal_refi_threshold` returns 99 / 108 / 124 / 166 bp for $1M / $500k / $250k / $100k
loans, exactly matching the tax-rate-0% column of Table 2 in the paper.

**Rates are read by the tools, not copied by the model.** `analyze_refinance`,
`optimal_refi_threshold` and `desk_view` take an optional rate. If the user does not quote
one, each tool reads the live FRED 30-year rate itself (from the cached `get_market_rates`
result) and reports it as `new_rate_used_pct` / `market_rate_used_pct`. In testing, the model
once passed a wrong rate between tool calls; reading it inside the tool removed that failure.

**Error handling.** Every tool validates its inputs and returns
`{"error": ..., "how_to_fix": ...}` instead of raising, e.g. a rate passed as `0.071`
returns "looks like a decimal, pass 7.1". If FRED is unreachable the agent is told to ask
the user for their quoted rate. The harness never crashes on a bad tool name, bad
arguments, or invalid JSON.

## How it works

```
browser (index.html)  --POST /chat {message, session_id}-->  FastAPI (app.py)
                                                               |
                                    sessions[session_id] = message history (memory)
                                                               |
                         run_agent(): LiteLLM -> Gemini (vertex_ai/gemini-3.5-flash-lite)
                              ^            | tool_calls
                              |            v
                          results <--- run_tool() -> tools.py (4 tools, FRED over HTTPS)
                                                               |
            <-- {response, session_id, tool_calls: [{name, args, result}, ...]} --
```

The `/chat` response shape is unchanged from the starter. The frontend renders the answer
on the left and each tool call on the right as a card (blue edge: homeowner side, amber:
desk side, green: market data), with the raw arguments and JSON result one click away.

## Run it locally

Requires `uv` and a Google Cloud project with the Agent Platform (Vertex AI) API enabled.

```bash
gcloud auth application-default login   # once, so the app can call Gemini
cp .env.example .env                    # then paste your free FRED key into .env
uv run --env-file .env tools.py         # optional: runs every tool on a sample loan
uv run --env-file .env app.py           # then open http://localhost:8000
```

The FRED key is optional: without it, `get_market_rates` uses FRED's public CSV download.
Get a key at https://fredaccount.stlouisfed.org/apikeys.

## Deploy

Cloud Run with continuous deployment from GitHub (Developer Connect, buildpack).
Entrypoint: `uvicorn app:app --host 0.0.0.0 --port $PORT`. Every push to `main` redeploys.
The FRED key is set on the Cloud Run service as the environment variable `FRED_API_KEY`
(Edit & deploy new revision > Variables & Secrets), never committed to the repo.

## Assumptions and limits

- PMMS is a national average for strong-credit borrowers with 20% down; a real quote can differ.
- If closing costs are not given, 2% of the balance is assumed and the agent says so.
- The optimal rule follows the paper's model (risk-neutral borrower, random-walk rates) and
  takes closing costs as given (it does not tax-adjust points).
- The S-curve is a stylized turnover + logistic refinance curve, not a calibrated vendor
  model. Prices discount the loan's gross cash flows at the market mortgage rate and ignore
  servicing/guarantee fees and OAS. The point is the shape: capped upside, full downside.
- Educational, not financial advice.

## Files

- `app.py`: FastAPI server, session memory, and the tool-calling loop
- `tools.py`: the four tools, their JSON schemas, and `run_tool`
- `index.html`: the two-panel frontend
- `pyproject.toml`, `uv.lock`: dependencies (managed with uv)
- `submission.json`: deploy URL and authors for grading
- `.env.example`: template for your local `.env` holding `FRED_API_KEY` (`.env` itself is git-ignored)
