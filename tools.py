"""The tools the harness can run, and the JSON that describes them to the model.

Four tools, two lenses on the same mortgage:

  Your side (the homeowner)
    analyze_refinance       Payment change, breakeven, and net dollars saved over your stay.
    optimal_refi_threshold  How far rates must fall before refinancing is *optimal*,
                            using the Agarwal-Driscoll-Laibson (2013) closed-form rule.

  The desk's side (the MBS investor holding your loan)
    desk_view               Prepayment speed (CPR/PSA), weighted-average life, and
                            price / effective duration / convexity under rate shocks.

  The market
    get_market_rates        Live mortgage and Treasury rates from FRED (external data):
                            the official FRED API when FRED_API_KEY is set, else FRED's
                            public CSV download.

Conventions used everywhere:
  * Rates go in and come out in PERCENT (6.25 means 6.25%), because that is how
    people and the model talk about them. Internally they are converted to decimals.
  * Every tool returns a JSON string. On bad input or a failed request it returns
    {"error": ..., "how_to_fix": ...} so the model can correct itself or ask the
    user, instead of the harness crashing.
"""

import csv
import io
import json
import math
import os
import time
from datetime import date, timedelta

import requests


class ToolInputError(ValueError):
    """Raised for arguments the model can fix. run_tool turns it into an error JSON."""


# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------


def _num(name: str, value, lo: float, hi: float, hint: str) -> float:
    """Coerce to float and range-check. The message tells the model exactly how to fix it."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ToolInputError(f"{name} must be a number, got {value!r}. {hint}")
    if math.isnan(v) or not lo <= v <= hi:
        raise ToolInputError(f"{name}={v:g} is outside the plausible range [{lo:g}, {hi:g}]. {hint}")
    return v


def _rate(name: str, value) -> float:
    """An annual interest rate in percent. Catches the common 0.065-instead-of-6.5 mistake."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ToolInputError(f"{name} must be a number in percent (e.g. 6.5), got {value!r}.")
    if 0 < v < 0.5:
        raise ToolInputError(
            f"{name}={v} looks like a decimal. Pass the rate in percent instead, "
            f"e.g. {v * 100:g} for {v * 100:g}%."
        )
    return _num(name, v, 0.5, 20, "Pass an annual rate in percent, e.g. 6.5 for 6.5%.")


def _balance(value) -> float:
    return _num("balance", value, 1_000, 50_000_000,
                "Pass the remaining loan balance in dollars, e.g. 420000 (no $ sign or commas).")


def _years(name: str, value, hi: float = 40) -> float:
    return _num(name, value, 0.5, hi, f"Pass {name} as a number of years, e.g. 27.")


# ---------------------------------------------------------------------------
# Mortgage math shared by the tools
# ---------------------------------------------------------------------------


def monthly_payment(balance: float, annual_rate_pct: float, n_months: int) -> float:
    """Standard level-payment (annuity) formula: P = B * i / (1 - (1 + i)^-n)."""
    i = annual_rate_pct / 100 / 12
    if i == 0:
        return balance / n_months
    return balance * i / (1 - (1 + i) ** -n_months)


def balance_after(balance: float, annual_rate_pct: float, n_months: int, k: int) -> float:
    """Remaining balance after k scheduled payments (no prepayments). Zero once paid off."""
    if k >= n_months:
        return 0.0
    i = annual_rate_pct / 100 / 12
    p = monthly_payment(balance, annual_rate_pct, n_months)
    growth = (1 + i) ** k
    return max(0.0, balance * growth - p * (growth - 1) / i)


def pool_cashflows(balance: float, wac_pct: float, n_months: int, cpr_pct: float) -> list[dict]:
    """Monthly cash flows of a level-pay mortgage pool prepaying at a constant CPR.

    Each month: interest on the balance, the scheduled principal from re-amortizing the
    remaining balance over the remaining term, then prepayment of a fraction SMM of what
    is left. SMM (single monthly mortality) is CPR converted to a monthly rate.
    """
    i = wac_pct / 100 / 12
    smm = 1 - (1 - cpr_pct / 100) ** (1 / 12)
    flows, bal = [], balance
    for t in range(1, n_months + 1):
        if bal <= 1e-9:
            break
        interest = bal * i
        sched_pmt = monthly_payment(bal, wac_pct, n_months - t + 1)
        sched_prin = min(bal, sched_pmt - interest)
        prepay = smm * (bal - sched_prin)
        principal = sched_prin + prepay
        flows.append({"t": t, "interest": interest, "principal": principal})
        bal -= principal
    return flows


def weighted_average_life(flows: list[dict]) -> float:
    """WAL in years: average time until each dollar of principal comes back."""
    total = sum(f["principal"] for f in flows)
    return sum(f["t"] * f["principal"] for f in flows) / total / 12


def price_per_100(flows: list[dict], balance: float, yield_pct: float) -> float:
    """Present value of the cash flows per $100 of balance, discounted monthly at yield_pct."""
    y = yield_pct / 100 / 12
    pv = sum((f["interest"] + f["principal"]) / (1 + y) ** f["t"] for f in flows)
    return pv / balance * 100


def lambert_w0(z: float) -> float:
    """Principal branch of the Lambert W function, W(z) * e^W(z) = z, for z >= -1/e.

    Written by hand (Halley's method) so the app needs no scipy dependency.
    Verified against scipy.special.lambertw to ~1e-14 in testing.
    """
    if z < -1 / math.e - 1e-15:
        raise ValueError("Lambert W0 is undefined below -1/e")
    if z == 0:
        return 0.0
    if z < -0.25:
        # Series around the branch point -1/e converges much better there.
        p = math.sqrt(max(0.0, 2 * (math.e * z + 1)))
        w = -1 + p - p * p / 3 + 11 / 72 * p ** 3
    else:
        w = math.log1p(z) if z < 3 else math.log(z) - math.log(math.log(z))
    for _ in range(100):
        ew = math.exp(w)
        f = w * ew - z
        if w == -1:  # exactly at the branch point
            break
        step = f / (ew * (w + 1) - (w + 2) * f / (2 * w + 2))
        w -= step
        if abs(step) < 1e-15 * (1 + abs(w)):
            break
    return w


# ---------------------------------------------------------------------------
# Tool 1: get_market_rates (external data)
# ---------------------------------------------------------------------------

# Two ways to reach FRED, tried in order:
#   1. The official FRED API v1, fred/series/observations, when a FRED_API_KEY environment
#      variable is set. Docs: https://fred.stlouisfed.org/docs/api/fred/series_observations.html
#      Keys are free at https://fredaccount.stlouisfed.org/apikeys (32 lowercase letters/digits).
#   2. FRED's public CSV download endpoint (the one behind each chart's Download button),
#      which needs no key. Used when no key is set or the API call fails.
# Either way the data is the same FRED series, so the tool works with or without a key.
FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_SERIES = {
    "MORTGAGE30US": "30-year fixed mortgage, Freddie Mac PMMS weekly average",
    "MORTGAGE15US": "15-year fixed mortgage, Freddie Mac PMMS weekly average",
    "DGS10": "10-year US Treasury constant-maturity yield, daily",
}
# A browser-style User-Agent; some data sites reject the default python-requests one.
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; both-sides-of-the-mortgage/1.0)"}
_CACHE_SECONDS = 3600  # Rates move weekly (PMMS) or daily (DGS10); an hour of caching is plenty.
_cache: dict = {"at": 0.0, "data": None}


def _fred_api_key() -> str | None:
    """The FRED API key from the environment, or None. Never hard-code a key in the repo."""
    key = os.environ.get("FRED_API_KEY", "").strip()
    return key or None


def _redact(text: str, key: str | None) -> str:
    """Strip the API key out of error text. requests puts the full URL, key included, in its
    exception messages, and those messages are shown to the model and in the browser."""
    return text.replace(key, "***") if key else text


def _fetch_fred_api(series_id: str, start: str, key: str) -> list[tuple[str, float]]:
    """One series from the official API as [(YYYY-MM-DD, value), ...], oldest first."""
    resp = requests.get(
        FRED_API_URL,
        params={
            "series_id": series_id,
            "api_key": key,
            "file_type": "json",  # the API's default is XML
            "observation_start": start,
            "sort_order": "asc",
        },
        headers=_HEADERS,
        timeout=10,
    )
    if resp.status_code != 200:
        # FRED answers errors with JSON like {"error_code": 400, "error_message": "..."}.
        try:
            msg = resp.json().get("error_message", resp.text[:200])
        except ValueError:
            msg = resp.text[:200]
        raise ValueError(f"FRED API returned HTTP {resp.status_code} for {series_id}: {msg}")
    obs = [
        (o["date"], float(o["value"]))
        for o in resp.json().get("observations", [])
        if o.get("value") not in (None, "", ".")  # "." marks a missing day (e.g. a holiday)
    ]
    if not obs:
        raise ValueError(f"FRED API returned no observations for {series_id}")
    return obs


def _fetch_fred_csv(series_id: str, start: str) -> list[tuple[str, float]]:
    """One series from the public CSV endpoint (no key) as [(YYYY-MM-DD, value), ...]."""
    resp = requests.get(
        FRED_CSV_URL,
        params={"id": series_id, "cosd": start},
        headers=_HEADERS,
        timeout=10,
    )
    resp.raise_for_status()
    rows = list(csv.reader(io.StringIO(resp.text)))
    # A valid response has a header like ["observation_date", "MORTGAGE30US"].
    if not rows or len(rows[0]) < 2 or rows[0][1].strip() != series_id:
        raise ValueError(f"FRED returned an unexpected format for {series_id}")
    obs = []
    for row in rows[1:]:
        if len(row) >= 2 and row[1].strip() not in ("", "."):  # "." marks a missing day
            obs.append((row[0].strip(), float(row[1])))
    if not obs:
        raise ValueError(f"FRED returned no observations for {series_id}")
    return obs


def _fetch_fred(series_id: str, start: str) -> tuple[list[tuple[str, float]], str]:
    """Fetch a series, trying the official API first (if keyed), then the public CSV.

    Returns (observations, which_endpoint_worked). Raises ValueError with both failure
    reasons, key redacted, if neither works.
    """
    key = _fred_api_key()
    problems = []
    if key:
        try:
            return _fetch_fred_api(series_id, start, key), "FRED API v1 (fred/series/observations)"
        except (requests.RequestException, ValueError, KeyError) as e:
            problems.append(_redact(f"API: {e}", key))
    try:
        return _fetch_fred_csv(series_id, start), "FRED public CSV download"
    except (requests.RequestException, ValueError) as e:
        problems.append(_redact(f"CSV: {e}", key))
    raise ValueError("; ".join(problems))


def get_market_rates() -> str:
    """Latest US mortgage and Treasury rates, with one-year context and the mortgage spread."""
    if _cache["data"] and time.time() - _cache["at"] < _CACHE_SECONDS:
        return _cache["data"]

    start = (date.today() - timedelta(days=400)).isoformat()  # ~13 months of history
    try:
        m30, endpoint = _fetch_fred("MORTGAGE30US", start)
        m15, _ = _fetch_fred("MORTGAGE15US", start)
        t10, _ = _fetch_fred("DGS10", start)
    except ValueError as e:
        return json.dumps({
            "error": f"Could not reach FRED for live rates: {e}",
            "how_to_fix": "Ask the user for the refinance rate they have been quoted "
                          "(or a rate they want to test) and use that instead.",
        })

    latest_date, latest_30 = m30[-1]
    # The 30y from about a year ago: the weekly print closest to latest - 365 days.
    year_ago_day = date.fromisoformat(latest_date) - timedelta(days=365)
    year_ago_cut = year_ago_day.isoformat()
    year_ago = min(m30, key=lambda o: abs((date.fromisoformat(o[0]) - year_ago_day).days))
    last_52w = [v for d, v in m30 if d > year_ago_cut]
    # Treasury yield on (or just before) the mortgage survey date, for a like-for-like spread.
    t10_same_day = [o for o in t10 if o[0] <= latest_date] or t10

    result = {
        "as_of": latest_date,
        "mortgage_30yr_pct": latest_30,
        "mortgage_15yr_pct": m15[-1][1],
        "treasury_10yr_pct": t10[-1][1],
        "treasury_10yr_as_of": t10[-1][0],
        "mortgage_30yr_one_year_ago_pct": year_ago[1],
        "mortgage_30yr_one_year_ago_date": year_ago[0],
        "mortgage_30yr_52wk_low_pct": min(last_52w),
        "mortgage_30yr_52wk_high_pct": max(last_52w),
        "mortgage_minus_treasury_spread_bp": round((latest_30 - t10_same_day[-1][1]) * 100),
        "spread_context": "The 30yr mortgage minus 10yr Treasury spread averaged roughly "
                          "170bp from 1990 to 2019; wider means mortgages are expensive "
                          "relative to Treasuries.",
        "source": "FRED (Federal Reserve Bank of St. Louis): MORTGAGE30US, MORTGAGE15US, DGS10",
        "fetched_via": endpoint,
        "caveat": "PMMS is a national average for borrowers with strong credit and 20% "
                  "down. An individual quote can differ by credit, points, and loan size.",
    }
    _cache.update(at=time.time(), data=json.dumps(result))
    return _cache["data"]


def _live_mortgage_rate() -> tuple[float, str]:
    """The latest FRED 30-year rate and its date, for tools whose rate argument was omitted.

    Reads the cached get_market_rates() result, so the model never has to copy the rate
    from one tool call into the next. (In testing, Gemini once passed 6.64% to the math
    tools while the live-rates card said 7.28%; reading the rate here removes that failure.)
    """
    data = json.loads(get_market_rates())
    if "error" in data:
        raise ToolInputError(
            f"No rate was given and live rates are unavailable ({data['error']}) "
            "Ask the user for the rate they were quoted and pass it in."
        )
    return data["mortgage_30yr_pct"], data["as_of"]


# ---------------------------------------------------------------------------
# Tool 2: analyze_refinance (homeowner lens)
# ---------------------------------------------------------------------------


def analyze_refinance(
    balance: float,
    current_rate: float,
    years_remaining: float,
    new_rate: float | None = None,
    closing_costs: float | None = None,
    new_term_years: float = 30,
    years_in_home: float | None = None,
) -> str:
    """Compare keeping the current loan against refinancing into a new one."""
    B = _balance(balance)
    assumptions = []
    if new_rate is None:
        # No quoted rate: use today's live 30-year rate, read here rather than copied by the model.
        new_rate, as_of = _live_mortgage_rate()
        assumptions.append(f"new rate not given, so the live FRED 30-year rate of {new_rate}% "
                           f"(week of {as_of}) was used")
    r_old, r_new = _rate("current_rate", current_rate), _rate("new_rate", new_rate)
    n_old = round(_years("years_remaining", years_remaining) * 12)
    n_new = round(_years("new_term_years", new_term_years) * 12)

    if closing_costs is None:
        costs = 0.02 * B
        assumptions.append(f"closing costs assumed at 2% of the balance (${costs:,.0f}); refinance "
                           "costs are commonly 2-5% of the loan, so use the Loan Estimate figure if known")
    else:
        costs = _num("closing_costs", closing_costs, 0, 0.2 * B,
                     "Pass total refinance closing costs in dollars, e.g. 6000.")
    if years_in_home is None:
        stay = min(10.0, n_old / 12)
        assumptions.append(f"assumed you keep the home (or loan) {stay:g} more years")
    else:
        stay = _years("years_in_home", years_in_home, hi=50)
    assumptions.append("closing costs paid in cash at closing, not rolled into the new loan")

    pay_old = monthly_payment(B, r_old, n_old)
    pay_new = monthly_payment(B, r_new, n_new)
    monthly_saving = pay_old - pay_new

    # Net cash benefit over the stay, month by month. Each loan pays only until it is paid off.
    # At the end you sell or refinance again, so the difference in remaining balance counts too.
    horizon = round(stay * 12)
    payments_saved = sum(
        (pay_old if t <= n_old else 0.0) - (pay_new if t <= n_new else 0.0)
        for t in range(1, horizon + 1)
    )
    balance_gap = balance_after(B, r_old, n_old, horizon) - balance_after(B, r_new, n_new, horizon)
    net_benefit = payments_saved + balance_gap - costs

    result = {
        "new_rate_used_pct": r_new,
        "current_monthly_payment": round(pay_old, 2),
        "new_monthly_payment": round(pay_new, 2),
        "monthly_payment_change": round(-monthly_saving, 2),
        "breakeven_months": round(costs / monthly_saving, 1) if monthly_saving > 0 else None,
        "closing_costs_used": round(costs, 2),
        "years_in_home_used": stay,
        "net_benefit_over_stay": round(net_benefit, 2),
        "net_benefit_explained": "payment savings over your stay + lower remaining balance when "
                                 "you leave - closing costs (undiscounted dollars)",
        "total_interest_remaining_current_loan": round(pay_old * n_old - B, 2),
        "total_interest_new_loan": round(pay_new * n_new - B, 2),
        "term_reset_note": (
            f"The new loan runs {n_new / 12:g} years vs {n_old / 12:g} left on the current one, so "
            "a lower payment partly comes from stretching the loan out." if n_new > n_old else None
        ),
        "verdict": ("refinancing comes out ahead over your stay" if net_benefit > 0
                    else "refinancing loses money over your stay"),
        "assumptions": assumptions,
    }
    return json.dumps(result)


# ---------------------------------------------------------------------------
# Tool 3: optimal_refi_threshold (homeowner lens, real-options math)
# ---------------------------------------------------------------------------


def optimal_refi_threshold(
    balance: float,
    current_rate: float,
    years_remaining: float,
    closing_costs: float | None = None,
    years_in_home: float = 10,
    market_rate: float | None = None,
    marginal_tax_rate: float = 0,
    inflation: float = 3.0,
    real_discount_rate: float = 5.0,
    rate_volatility: float = 1.09,
) -> str:
    """Agarwal, Driscoll & Laibson (2013), "Optimal Mortgage Refinancing: A Closed-Form
    Solution", Journal of Money, Credit and Banking 45(4).

    Refinancing is exercising a call option: once you refinance you give up the chance to
    refinance later at an even lower rate. The optimal rule is to refinance when rates have
    fallen by x* below your current rate, where

        x* = (1/psi) * [ phi + W(-exp(-phi)) ]

        psi    = sqrt(2 * (rho + lambda)) / sigma
        phi    = 1 + psi * (rho + lambda) * kappa / (M * (1 - tau))
        lambda = mu + i / (exp(i * Gamma) - 1) + pi

    rho: real discount rate, sigma: annual std. dev. of the mortgage rate, kappa: refinancing
    cost in dollars, M: remaining balance, tau: marginal tax rate, mu: annual probability of
    moving, i: current mortgage rate, Gamma: remaining years, pi: inflation, W: Lambert W.
    lambda is the rate at which the real value of the mortgage disappears (moving, paying
    down principal, inflation), which shortens the life of the option.

    Verified: with the paper's calibration (rho=5%, sigma=1.09%, mu=10%, pi=3%, i=6%,
    Gamma=25, kappa=$2,000 + 1% of M, tau=0) this code returns 99/108/124/166bp for
    M = $1M/$500k/$250k/$100k, exactly the tau=0% column of the paper's Table 2.
    (The paper's tau=28% figures also tax-adjust kappa for deductible points, which this
    tool does not do; it takes closing costs as given.)

    The paper also defines the naive NPV break-even differential, x_NPV = (rho+lambda)*C/M
    with C = kappa/(1-tau): refinance as soon as the interest saved pays for the costs,
    ignoring the value of waiting. The gap x* - x_NPV is the option value in rate terms.
    """
    M = _balance(balance)
    i_pct = _rate("current_rate", current_rate)
    gamma = _years("years_remaining", years_remaining)
    stay = _years("years_in_home", years_in_home, hi=50)
    tau = _num("marginal_tax_rate", marginal_tax_rate, 0, 60,
               "Pass the marginal tax rate in percent (0 if you take the standard deduction).") / 100
    pi = _num("inflation", inflation, -2, 15, "Pass expected inflation in percent, e.g. 3.") / 100
    rho = _num("real_discount_rate", real_discount_rate, 0.5, 20,
               "Pass the real discount rate in percent, e.g. 5.") / 100
    sigma = _num("rate_volatility", rate_volatility, 0.1, 5,
                 "Pass the annual std. dev. of mortgage rates in percentage points, e.g. 1.09.") / 100

    assumptions = []
    if closing_costs is None:
        kappa = 0.02 * M
        assumptions.append(f"refinancing cost assumed at 2% of the balance (${kappa:,.0f})")
    else:
        kappa = _num("closing_costs", closing_costs, 1, 0.2 * M,
                     "Pass total refinance closing costs in dollars, e.g. 6000.")

    i = i_pct / 100
    mu = 1 / stay  # e.g. expecting to stay 10 years -> 10% chance of moving each year
    lam = mu + i / (math.exp(i * gamma) - 1) + pi
    psi = math.sqrt(2 * (rho + lam)) / sigma
    phi = 1 + psi * (rho + lam) * kappa / (M * (1 - tau))
    x_star = (phi + lambert_w0(-math.exp(-phi))) / psi
    # The paper's second-order "square root rule", handy as a sanity check.
    x_sqrt = math.sqrt(sigma * kappa * math.sqrt(2 * (rho + lam)) / (M * (1 - tau)))
    # The naive break-even rule most calculators use (no value placed on waiting).
    x_npv = (rho + lam) * kappa / (M * (1 - tau))

    threshold_pct = x_star * 100
    result = {
        "optimal_threshold_pct_points": round(threshold_pct, 3),
        "optimal_threshold_bp": round(threshold_pct * 100),
        "refinance_when_market_rate_at_or_below_pct": round(i_pct - threshold_pct, 3),
        "square_root_rule_approx_bp": round(x_sqrt * 10_000),
        "naive_breakeven_rule_bp": round(x_npv * 10_000),
        "option_value_of_waiting_bp": round((x_star - x_npv) * 10_000),
        "inputs_used": {
            "balance": M, "current_rate_pct": i_pct, "years_remaining": gamma,
            "closing_costs": round(kappa, 2), "years_in_home": stay,
            "moving_probability_per_year": round(mu, 4), "marginal_tax_rate": tau,
            "inflation": pi, "real_discount_rate": rho, "rate_volatility": sigma,
        },
        "intermediate": {"lambda": round(lam, 5), "psi": round(psi, 3), "phi": round(phi, 5)},
        "intuition": "Waiting has value because rates might fall further, and refinancing "
                     "now uses up that chance. The naive break-even rule ignores this and "
                     "refinances too early. The threshold is wider for smaller loans (costs "
                     "are a bigger share) and for higher rate volatility.",
        "source": "Agarwal, Driscoll & Laibson (2013), JMCB 45(4), closed-form optimal refinancing rule",
        "assumptions": assumptions + [
            "rate volatility default 1.09 pct points/yr is the paper's estimate",
            "tax rate 0 assumes no mortgage-interest deduction (standard deduction)",
        ],
    }
    if market_rate is None:
        try:
            market_rate, as_of = _live_mortgage_rate()
            result["assumptions"].append(f"market rate not given, so the live FRED 30-year rate of "
                                         f"{market_rate}% (week of {as_of}) was used for the decision")
        except ToolInputError:
            pass  # no live rate available: still return the threshold, just without a decision
    if market_rate is not None:
        mkt = _rate("market_rate", market_rate)
        gap_bp = round((i_pct - mkt) * 100)
        result["market_rate_pct"] = mkt
        result["current_rate_gap_bp"] = gap_bp
        if gap_bp >= threshold_pct * 100:
            result["decision"] = "REFINANCE: rates have fallen past the optimal threshold"
        elif gap_bp >= x_npv * 10_000:
            result["decision"] = (f"WAIT: refinancing would already pay for itself (break-even), "
                                  f"but waiting for about {round(threshold_pct * 100 - gap_bp)}bp "
                                  "more is worth more than refinancing now")
        else:
            result["decision"] = (f"WAIT: rates need to fall about "
                                  f"{round(threshold_pct * 100 - gap_bp)}bp more")
    return json.dumps(result)


# ---------------------------------------------------------------------------
# Tool 4: desk_view (MBS investor lens)
# ---------------------------------------------------------------------------


def s_curve_cpr(incentive_bp: float) -> float:
    """Stylized prepayment S-curve: annual CPR (%) as a function of refi incentive (bp).

    CPR = turnover + refi, where
      turnover: ~6% CPR from moving / home sales, falling toward 4% when the loan is far
                out of the money (borrowers are "locked in" to a cheap rate)
      refi:     logistic in incentive, centered at +75bp with a ~55% CPR plateau

    Illustrative shape only, not a calibrated vendor model (no burnout, seasoning, or
    loan-level credit effects).
    """
    turnover = 6.0 if incentive_bp >= 0 else max(4.0, 6.0 + 0.02 * incentive_bp)
    refi = 55.0 / (1 + math.exp(-(incentive_bp - 75) / 25))
    return turnover + refi


def desk_view(
    current_rate: float,
    market_rate: float | None = None,
    years_remaining: float = 30,
    balance: float | None = None,
    loan_age_months: float | None = None,
) -> str:
    """How an MBS investor sees this loan: speed, life, price sensitivity, and convexity."""
    note = _rate("current_rate", current_rate)
    live_note = None
    if market_rate is None:
        market_rate, as_of = _live_mortgage_rate()
        live_note = f"market rate not given, so the live FRED 30-year rate of {market_rate}% (week of {as_of}) was used"
    mkt = _rate("market_rate", market_rate)
    n = round(_years("years_remaining", years_remaining) * 12)
    B = 100.0 if balance is None else _balance(balance)

    incentive = (note - mkt) * 100
    cpr = s_curve_cpr(incentive)
    smm = 1 - (1 - cpr / 100) ** (1 / 12)

    # PSA: 100 PSA ramps 0.2% CPR per month to 6% CPR at month 30, flat after.
    age = 30 if loan_age_months is None else _num(
        "loan_age_months", loan_age_months, 1, 480, "Pass the loan age in months, e.g. 36.")
    psa = 100 * cpr / (6 * min(age, 30) / 30)

    if incentive > 50:
        moneyness = "in the money: the borrower can refinance into a lower rate"
    elif incentive < -50:
        moneyness = "out of the money: the borrower is locked in to a below-market rate"
    else:
        moneyness = "at the money: little incentive either way"

    # Rate shocks: move the market rate, re-read the S-curve, rebuild the cash flows.
    # Price discounts the loan's cash flows at the (shocked) market mortgage rate, so an
    # at-the-money loan prices near par (100).
    scenarios, prices = [], {}
    for shock in (-100, 0, 100):
        m = mkt + shock / 100
        s_cpr = s_curve_cpr((note - m) * 100)
        flows = pool_cashflows(100.0, note, n, s_cpr)
        price = price_per_100(flows, 100.0, m)
        prices[shock] = price
        scenarios.append({
            "rate_shock_bp": shock,
            "market_rate_pct": round(m, 3),
            "cpr_pct": round(s_cpr, 1),
            "wal_years": round(weighted_average_life(flows), 2),
            "price_per_100": round(price, 2),
        })

    # A no-prepayment version of the same loan: an ordinary (non-callable) amortizing bond.
    bond_prices = {s: price_per_100(pool_cashflows(100.0, note, n, 0.0), 100.0, mkt + s / 100)
                   for s in (-100, 0, 100)}

    def eff(p):  # effective duration (years) and convexity from a +/-100bp shock
        dy = 0.01
        return (p[-100] - p[100]) / (2 * p[0] * dy), (p[-100] + p[100] - 2 * p[0]) / (p[0] * dy * dy)

    dur, cvx = eff(prices)
    bond_dur, bond_cvx = eff(bond_prices)

    result = {
        "market_rate_used_pct": mkt,
        "refi_incentive_bp": round(incentive),
        "moneyness": moneyness,
        "projected_cpr_pct": round(cpr, 1),
        "projected_smm_pct": round(smm * 100, 3),
        "projected_psa": round(psa),
        "scenarios": scenarios,
        "effective_duration_years": round(dur, 2),
        "effective_convexity": round(cvx, 1),
        "same_loan_without_prepayment": {
            "price_up_100bp_rally": round(bond_prices[-100] - bond_prices[0], 2),
            "price_down_100bp_selloff": round(bond_prices[100] - bond_prices[0], 2),
            "effective_duration_years": round(bond_dur, 2),
            "effective_convexity": round(bond_cvx, 1),
        },
        "mbs_price_change_rally_vs_selloff": [
            round(prices[-100] - prices[0], 2), round(prices[100] - prices[0], 2)],
        "negative_convexity": cvx < 0,
        "s_curve": [[bp, round(s_curve_cpr(bp), 1)] for bp in range(-200, 301, 25)],
        "assumptions": [
            "stylized S-curve (turnover + logistic refi), not a calibrated prepayment model",
            "price discounts gross loan cash flows at the market mortgage rate; ignores the "
            "servicing/guarantee-fee strip, OAS, and rate-path dependence",
            "constant CPR within each scenario",
        ],
    }
    if live_note:
        result["assumptions"].append(live_note)
    if balance is not None:
        result["expected_principal_prepaid_next_12m"] = round(B * cpr / 100, 0)
    return json.dumps(result)


# ---------------------------------------------------------------------------
# What the model sees: names, descriptions, and argument schemas
# ---------------------------------------------------------------------------

_BAL = {"type": "number", "description": "Remaining loan balance in dollars, e.g. 420000."}
_CUR = {"type": "number", "description": "The loan's current interest rate in percent, e.g. 7.1."}
_YRS = {"type": "number", "description": "Years left on the current loan, e.g. 27."}
_COSTS = {"type": "number",
          "description": "Total refinance closing costs in dollars, e.g. 6000. Omit if unknown "
                         "(the tool assumes 2% of the balance and says so)."}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_market_rates",
            "description": (
                "Fetch live US rates from FRED: the latest 30-year and 15-year fixed mortgage "
                "rates (Freddie Mac weekly survey), the 10-year Treasury yield, the 30-year "
                "rate's 52-week range and level a year ago, and the mortgage-Treasury spread. "
                "Call this whenever you need today's market mortgage rate and the user has not "
                "given you a quoted rate."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_refinance",
            "description": (
                "Homeowner view. Compare keeping the current mortgage vs refinancing at new_rate: "
                "old and new monthly payment, breakeven month, net dollars gained or lost over "
                "the years they stay, and total interest. Use for 'should I refinance', "
                "'how much would I save', or 'what would my payment be'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "balance": _BAL,
                    "current_rate": _CUR,
                    "years_remaining": _YRS,
                    "new_rate": {"type": "number",
                                 "description": "Refinance rate in percent, e.g. 6.1. Pass it ONLY if the user "
                                                "quoted one. Otherwise omit it and the tool uses the live "
                                                "FRED 30-year rate itself."},
                    "closing_costs": _COSTS,
                    "new_term_years": {"type": "number",
                                       "description": "Term of the new loan in years. Default 30; use 15 for a 15-year refinance."},
                    "years_in_home": {"type": "number",
                                      "description": "How many more years they expect to keep the home or loan, e.g. 5."},
                },
                "required": ["balance", "current_rate", "years_remaining"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "optimal_refi_threshold",
            "description": (
                "Homeowner view, option-pricing math. Computes how far market rates must fall "
                "below the current rate before refinancing is optimal, using the Agarwal-"
                "Driscoll-Laibson closed-form rule (it values the option to wait for lower "
                "rates). Pass market_rate to get a refinance-now vs wait decision. Use for "
                "'when should I refinance', 'what rate do I wait for', or 'is now the right time'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "balance": _BAL,
                    "current_rate": _CUR,
                    "years_remaining": _YRS,
                    "closing_costs": _COSTS,
                    "years_in_home": {"type": "number",
                                      "description": "Expected years before moving or paying off. Default 10."},
                    "market_rate": {"type": "number",
                                    "description": "Rate available today in percent, for the decision. Pass it ONLY "
                                                   "if the user quoted one. Otherwise omit it and the tool "
                                                   "uses the live FRED 30-year rate itself."},
                    "marginal_tax_rate": {"type": "number",
                                          "description": "Percent. Default 0 (standard deduction). Only set if the user itemizes."},
                    "inflation": {"type": "number", "description": "Expected inflation in percent. Default 3."},
                    "real_discount_rate": {"type": "number", "description": "Percent. Default 5."},
                    "rate_volatility": {"type": "number",
                                        "description": "Annual std. dev. of mortgage rates in percentage points. Default 1.09."},
                },
                "required": ["balance", "current_rate", "years_remaining"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "desk_view",
            "description": (
                "MBS investor (trading desk) view of the same loan. From the refinance incentive "
                "(loan rate minus market rate) it projects prepayment speed (CPR, SMM, PSA) on an "
                "S-curve, then shows weighted-average life, price, effective duration and "
                "convexity when rates move +/-100bp, compared with the same loan if it could not "
                "prepay. Use when the user asks how investors, traders, or Wall Street see their "
                "loan, about prepayment risk, or about negative convexity."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "current_rate": _CUR,
                    "market_rate": {"type": "number",
                                    "description": "Today's market mortgage rate in percent. Pass it ONLY if the "
                                                   "user quoted one. Otherwise omit it and the tool uses the "
                                                   "live FRED 30-year rate itself."},
                    "years_remaining": _YRS,
                    "balance": _BAL,
                    "loan_age_months": {"type": "number",
                                        "description": "Months since the loan was taken out, for the PSA conversion. Omit if unknown."},
                },
                "required": ["current_rate"],
            },
        },
    },
]

# What the harness runs: tool name -> Python function.
TOOL_MAP = {
    "get_market_rates": get_market_rates,
    "analyze_refinance": analyze_refinance,
    "optimal_refi_threshold": optimal_refi_threshold,
    "desk_view": desk_view,
}


def run_tool(name: str, args: dict) -> str:
    """Run one tool call. Models invent tool names and arguments; never let that crash the loop."""
    if name not in TOOL_MAP:
        return json.dumps({"error": f"Unknown tool '{name}'. Available: {list(TOOL_MAP)}"})
    try:
        return TOOL_MAP[name](**args)
    except TypeError as e:
        # Missing required argument or an argument name that does not exist.
        return json.dumps({"error": f"Bad arguments for {name}: {e}",
                           "how_to_fix": "Check the tool's parameter names and required fields."})
    except ToolInputError as e:
        return json.dumps({"error": str(e), "how_to_fix": "Correct the argument and call again, "
                                                          "or ask the user for the missing value."})
    except Exception as e:  # Last resort: report it to the model instead of a 500.
        return json.dumps({"error": f"{name} failed unexpectedly: {type(e).__name__}: {e}"})


# ---------------------------------------------------------------------------
# Quick manual check: `uv run tools.py` runs each tool on a sample loan.
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    loan = {"balance": 420_000, "current_rate": 7.1, "years_remaining": 27}
    print("analyze_refinance:\n", json.dumps(json.loads(run_tool(
        "analyze_refinance", {**loan, "new_rate": 6.1, "closing_costs": 6000, "years_in_home": 5})), indent=2))
    print("\noptimal_refi_threshold:\n", json.dumps(json.loads(run_tool(
        "optimal_refi_threshold", {**loan, "closing_costs": 6000, "years_in_home": 5, "market_rate": 6.1})), indent=2))
    dv = json.loads(run_tool("desk_view", {"current_rate": 7.1, "market_rate": 6.1, "years_remaining": 27}))
    dv.pop("s_curve")
    print("\ndesk_view:\n", json.dumps(dv, indent=2))
    print("\nget_market_rates (needs internet; uses FRED_API_KEY if set):\n", run_tool("get_market_rates", {}))
