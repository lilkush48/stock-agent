import datetime
import json
import os
import re
import smtplib
import time
from email.message import EmailMessage

import gspread
import pandas as pd
import yfinance as yf
from google import genai
from google.genai import types
from yfinance import EquityQuery

PRIMARY_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
MAX_CANDIDATES = 5


def _extract_margin_trend(ticker: yf.Ticker, info: dict) -> tuple[float | None, float | None, str]:
    """Return (prev_margin_pct, now_margin_pct, metric_label) from statements or info."""
    for stmt in (ticker.income_stmt, ticker.quarterly_income_stmt):
        if stmt is None or stmt.empty or "Total Revenue" not in stmt.index:
            continue

        for metric_row, label in (("Gross Profit", "GM"), ("Operating Income", "OM")):
            if metric_row not in stmt.index:
                continue

            sub = stmt.loc[["Total Revenue", metric_row]].dropna(axis=1)
            if sub.shape[1] < 2:
                continue

            rev_now = float(sub.loc["Total Revenue"].iloc[0])
            rev_prev = float(sub.loc["Total Revenue"].iloc[1])
            val_now = float(sub.loc[metric_row].iloc[0])
            val_prev = float(sub.loc[metric_row].iloc[1])

            if rev_now > 0 and rev_prev > 0:
                return (
                    round((val_prev / rev_prev) * 100, 1),
                    round((val_now / rev_now) * 100, 1),
                    label,
                )

    raw_gm = info.get("grossMargins")
    if raw_gm is not None and raw_gm > 0.20:
        gm_pct = round(float(raw_gm) * 100, 1)
        return gm_pct, gm_pct, "GM (TTM)"

    return None, None, ""


def screen_stocks(max_candidates: int = MAX_CANDIDATES) -> list[dict]:
    """Screen US stocks ($1B-$20B cap, >=20% rev growth, healthy margins & cash/debt)."""
    query = EquityQuery(
        "and",
        [
            EquityQuery("eq", ["region", "us"]),
            EquityQuery("btwn", ["intradaymarketcap", 1_000_000_000, 20_000_000_000]),
            EquityQuery("gte", ["quarterlyrevenuegrowth.quarterly", 20]),
        ],
    )

    response = yf.screen(query, size=250, sortField="intradaymarketcap", sortAsc=False)
    quotes = response.get("quotes", [])
    stats = {
        "quotes": len(quotes),
        "otc_skipped": 0,
        "empty_info": 0,
        "cash_debt": 0,
        "no_stmt": 0,
        "margin": 0,
    }
    candidates = []
    seen_tickers = set()

    for q in quotes:
        if len(candidates) >= max_candidates:
            break

        symbol = q.get("symbol")
        if not symbol or symbol in seen_tickers:
            continue
        if len(symbol) == 5 and symbol.endswith(("F", "Y")):
            stats["otc_skipped"] += 1
            continue
        seen_tickers.add(symbol)

        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info or {}
            if not info:
                stats["empty_info"] += 1
                continue

            total_cash = info.get("totalCash") or 0
            total_debt = info.get("totalDebt") or 0
            if total_cash <= 0:
                stats["cash_debt"] += 1
                continue
            cash_to_debt = round(total_cash / total_debt, 2) if total_debt > 0 else 999.0
            if cash_to_debt < 0.25:
                stats["cash_debt"] += 1
                continue

            gm_prev, gm_now, margin_label = _extract_margin_trend(ticker, info)
            if gm_now is None or gm_prev is None:
                stats["no_stmt"] += 1
                continue

            if margin_label != "GM (TTM)" and gm_now <= gm_prev:
                stats["margin"] += 1
                continue

            price = (
                info.get("currentPrice")
                or info.get("regularMarketPrice")
                or q.get("regularMarketPrice")
            )
            market_cap_b = round((info.get("marketCap") or 0) / 1e9, 2)
            rev_growth_pct = round((info.get("revenueGrowth") or 0.20) * 100, 1)

            candidates.append(
                {
                    "ticker": symbol,
                    "name": info.get("shortName", symbol),
                    "sector": info.get("sector", "Unknown"),
                    "price": round(float(price), 2) if price else 0.0,
                    "market_cap_b": market_cap_b,
                    "rev_growth_pct": rev_growth_pct,
                    "gm_prev_pct": gm_prev,
                    "gm_now_pct": gm_now,
                    "margin_label": margin_label,
                    "cash_to_debt": "No Debt" if cash_to_debt == 999.0 else f"{cash_to_debt}x",
                }
            )
            print(f"[PASS] {symbol} ({info.get('shortName')})", flush=True)

        except Exception as exc:
            print(f"[SKIP] {symbol}: {exc}", flush=True)
        finally:
            time.sleep(0.5)

    print(f"[DEBUG] Screen summary: {stats}", flush=True)
    return candidates


def build_prompt(stock: dict) -> str:
    """Build the research prompt for a qualifying stock."""
    margin_line = (
        f"- Gross Margin (TTM): {stock['gm_now_pct']}%\n"
        if stock.get("margin_label") == "GM (TTM)"
        else f"- {stock.get('margin_label', 'Gross Margin')} Trend: {stock['gm_prev_pct']}% -> {stock['gm_now_pct']}% (expanding)\n"
    )
    return (
        "You are a junior equity research analyst helping a beginner investor learn how to evaluate high-growth stocks.\n"
        f"Analyze {stock['name']} ({stock['ticker']}) in the {stock['sector']} sector.\n\n"
        "Verified metrics from Yahoo Finance:\n"
        f"- Current Price: ${stock['price']}\n"
        f"- Market Cap: ${stock['market_cap_b']}B\n"
        f"- Revenue Growth (YoY): ~{stock['rev_growth_pct']}%\n"
        f"{margin_line}"
        f"- Cash-to-Debt Ratio: {stock['cash_to_debt']}\n\n"
        "Using the verified metrics above and your knowledge of the company and industry, write a concise, plain-English breakdown with these exact 4 sections:\n"
        "1. The Growth Engine: How does this company make money and why is demand accelerating?\n"
        "2. The Catalyst: What upcoming event (product launch, industry tailwind, profitability milestone) could make the stock re-rate higher?\n"
        "3. The Moat: What stops a giant competitor from copying them?\n"
        '4. The "Kill Switch" (Bear Case): What is the #1 reason this stock could drop 50%?\n\n'
        "Keep the total response under 300 words."
    )


def analyze_with_gemini(
    client: genai.Client, stock: dict, retries_per_model: int = 2
) -> dict:
    """Ask Gemini to evaluate a passing ticker with retries, fallback, and status tracking."""
    prompt = build_prompt(stock)
    last_err = None
    warnings = []

    for model_name in [PRIMARY_MODEL, FALLBACK_MODEL]:
        if not model_name:
            continue

        for attempt in range(1, retries_per_model + 1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                used_fallback = model_name != PRIMARY_MODEL
                if used_fallback:
                    print(
                        f"[INFO] {stock['ticker']} analyzed via fallback ({model_name})",
                        flush=True,
                    )
                time.sleep(2)
                return {
                    "analysis": response.text or "",
                    "model_used": model_name,
                    "used_fallback": used_fallback,
                    "warnings": warnings,
                }
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                warnings.append(f"{model_name} (attempt {attempt}/{retries_per_model}): {msg}")
                is_transient = any(
                    code in msg
                    for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")
                )
                print(
                    f"[WARN] {model_name} attempt {attempt}/{retries_per_model} failed for {stock['ticker']}: {exc}",
                    flush=True,
                )
                if not is_transient or attempt == retries_per_model:
                    break
                time.sleep(5 * attempt)

    raise RuntimeError(f"All Gemini models failed for {stock['ticker']}: {last_err}")


def build_top_pick_prompt(results: list[dict]) -> str:
    """Build a single comparison prompt asking Gemini to select the #1 stock."""
    valid_tickers = [item["stock"]["ticker"] for item in results]
    blocks = []
    for item in results:
        s = item["stock"]
        blocks.append(
            f"Ticker: {s['ticker']} | Name: {s['name']} | Sector: {s['sector']} | "
            f"Price: ${s['price']} | Market Cap: ${s['market_cap_b']}B | "
            f"Rev Growth: ~{s['rev_growth_pct']}% | "
            f"Margin ({s.get('margin_label', 'GM')}): {s['gm_prev_pct']}% -> {s['gm_now_pct']}% | "
            f"Cash/Debt: {s['cash_to_debt']}\n"
            f"Analysis:\n{item['analysis']}"
        )

    candidates_text = "\n\n---\n\n".join(blocks)
    return (
        "You are a senior equity research analyst advising a beginner high-growth investor.\n"
        f"Compare ALL {len(results)} qualifying stocks below and select the SINGLE strongest top pick "
        f"from this exact list of tickers: {', '.join(valid_tickers)}.\n\n"
        f"{candidates_text}\n\n"
        "Respond ONLY with valid JSON using these exact keys:\n"
        "{\n"
        '  "top_ticker": "<EXACT_TICKER_FROM_LIST>",\n'
        '  "reason": "<Plain-English explanation (under 200 words) of why this stock beats the other candidates on growth quality, catalyst, moat, and risk/reward.>"\n'
        "}"
    )


def pick_top_choice(
    client: genai.Client, results: list[dict], retries_per_model: int = 2
) -> dict:
    """Make one Gemini request comparing all passing stocks to choose the #1 pick."""
    prompt = build_top_pick_prompt(results)
    valid_tickers = {item["stock"]["ticker"].upper(): item["stock"] for item in results}
    last_err = None
    warnings = []

    for model_name in [PRIMARY_MODEL, FALLBACK_MODEL]:
        if not model_name:
            continue

        for attempt in range(1, retries_per_model + 1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                    ),
                )
                raw_text = (response.text or "").strip()
                cleaned = re.sub(
                    r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.IGNORECASE
                ).strip()
                parsed = json.loads(cleaned)

                chosen = str(parsed.get("top_ticker", "")).strip().upper()
                reason = str(parsed.get("reason", "")).strip()

                if chosen not in valid_tickers:
                    matched = next(
                        (
                            t
                            for t in valid_tickers
                            if re.search(rf"\b{re.escape(t)}\b", raw_text.upper())
                        ),
                        None,
                    )
                    chosen = matched or results[0]["stock"]["ticker"].upper()
                if not reason:
                    reason = raw_text

                used_fallback = model_name != PRIMARY_MODEL
                if used_fallback:
                    print(
                        f"[INFO] Top pick selected via fallback ({model_name})",
                        flush=True,
                    )
                print(
                    f"[TOP PICK] {chosen} ({valid_tickers[chosen]['name']})",
                    flush=True,
                )
                time.sleep(2)
                return {
                    "ticker": chosen,
                    "stock": valid_tickers[chosen],
                    "reason": reason,
                    "model_used": model_name,
                    "used_fallback": used_fallback,
                    "warnings": warnings,
                }
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                warnings.append(
                    f"{model_name} (attempt {attempt}/{retries_per_model}): {msg}"
                )
                is_transient = any(
                    code in msg
                    for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")
                )
                print(
                    f"[WARN] Top pick {model_name} attempt {attempt}/{retries_per_model} failed: {exc}",
                    flush=True,
                )
                if not is_transient or attempt == retries_per_model:
                    break
                time.sleep(5 * attempt)

    raise RuntimeError(f"All Gemini models failed when selecting top pick: {last_err}")


def log_to_sheet(results: list[dict], top_pick: dict | None = None) -> None:
    """Append each pick to Google Sheets and highlight Gemini's top choice in yellow."""
    creds_dict = json.loads(os.environ["GCP_SERVICE_ACCOUNT_JSON"])
    gc = gspread.service_account_from_dict(creds_dict)
    sheet = gc.open_by_key(os.environ["GOOGLE_SHEET_ID"]).sheet1

    headers = sheet.row_values(1)
    if len(headers) < 10:
        sheet.update(
            range_name="I1:J1",
            values=[["Top Pick", "Top Pick Reason"]],
        )

    today = datetime.date.today().isoformat()
    top_ticker = (top_pick or {}).get("ticker", "").upper()
    top_reason = (top_pick or {}).get("reason", "")

    for item in results:
        stock = item["stock"]
        is_top = stock["ticker"].upper() == top_ticker

        resp = sheet.append_row(
            [
                today,
                stock["ticker"],
                stock["name"],
                stock["price"],
                stock["market_cap_b"],
                f"{stock['gm_prev_pct']}% -> {stock['gm_now_pct']}%",
                stock["cash_to_debt"],
                item["analysis"],
                "TOP PICK" if is_top else "",
                top_reason if is_top else "",
            ]
        )

        updated_range = resp.get("updates", {}).get("updatedRange", "")
        cell_range = updated_range.split("!")[-1]
        match = re.search(r"[A-Z]+(\d+)", cell_range)
        row_num = int(match.group(1)) if match else len(sheet.get_all_values())

        bg_color = (
            {"red": 1.0, "green": 0.95, "blue": 0.6}
            if is_top
            else {"red": 1.0, "green": 1.0, "blue": 1.0}
        )
        sheet.format(
            f"A{row_num}:J{row_num}",
            {"backgroundColor": bg_color},
        )


def send_email(results: list[dict], top_pick: dict | None = None) -> None:
    """Send the formatted digest via Gmail SMTP, including run summary and Gemini's top pick."""
    sender = os.environ["EMAIL_USER"]
    password = os.environ["EMAIL_APP_PASSWORD"]
    recipient = os.environ["EMAIL_TO"]

    today = datetime.date.today().strftime("%B %d, %Y")
    total_count = len(results)
    fallback_count = sum(1 for item in results if item.get("used_fallback"))
    warning_count = sum(len(item.get("warnings", [])) for item in results)
    if top_pick:
        warning_count += len(top_pick.get("warnings", []))

    ticker_lines = []
    for item in results:
        ticker = item["stock"]["ticker"]
        model_used = item.get("model_used", PRIMARY_MODEL)
        status_tag = "FALLBACK" if item.get("used_fallback") else "PRIMARY"
        warn_note = (
            f" ({len(item['warnings'])} warning(s))" if item.get("warnings") else ""
        )
        ticker_lines.append(f"  - {ticker}: {status_tag} [{model_used}]{warn_note}")

    if top_pick:
        tp_status = "FALLBACK" if top_pick.get("used_fallback") else "PRIMARY"
        tp_model = top_pick.get("model_used", PRIMARY_MODEL)
        tp_warn = (
            f" ({len(top_pick['warnings'])} warning(s))"
            if top_pick.get("warnings")
            else ""
        )
        ticker_lines.append(
            f"  - TOP PICK ({top_pick['ticker']}): {tp_status} [{tp_model}]{tp_warn}"
        )

    summary_block = (
        "=== RUN SUMMARY ===\n"
        f"Candidates Analyzed: {total_count}\n"
        f"Primary Model ({PRIMARY_MODEL}): {total_count - fallback_count}/{total_count}\n"
        f"Fallback Used ({FALLBACK_MODEL}): {fallback_count}/{total_count}\n"
        f"Total API Warnings/Retries: {warning_count}\n"
        + "\n".join(ticker_lines)
    )

    top_pick_block = ""
    top_ticker = ""
    if top_pick:
        ts = top_pick["stock"]
        top_ticker = top_pick["ticker"].upper()
        top_pick_block = (
            "\n\n=== GEMINI'S TOP PICK THIS WEEK ===\n"
            f"Winner: {ts['name']} ({ts['ticker']}) | ${ts['price']} | "
            f"Cap: ${ts['market_cap_b']}B | GM: {ts['gm_prev_pct']}% -> {ts['gm_now_pct']}% | "
            f"Cash/Debt: {ts['cash_to_debt']}\n\n"
            f"Why {ts['ticker']} Stands Out:\n"
            f"{top_pick['reason']}"
        )

    sections = []
    for item in results:
        s = item["stock"]
        star_tag = " ★ TOP PICK ★" if s["ticker"].upper() == top_ticker else ""
        header = (
            f"=== {s['name']} ({s['ticker']}){star_tag} | ${s['price']} | "
            f"Cap: ${s['market_cap_b']}B | GM: {s['gm_prev_pct']}% -> {s['gm_now_pct']}% | "
            f"Cash/Debt: {s['cash_to_debt']} | Model: {item.get('model_used', PRIMARY_MODEL)} ==="
        )
        sections.append(f"{header}\n\n{item['analysis']}")

    body = (
        f"Weekly High-Growth Stock Learning Brief ({today})\n"
        f"Remember: Verify all numbers on your brokerage app before making any trade.\n\n"
        f"{summary_block}"
        f"{top_pick_block}\n\n"
        + ("-" * 60)
        + "\n\n".join([""] + sections)
    )

    msg = EmailMessage()
    msg["Subject"] = f"Weekly High-Growth Stock Brief — {today}"
    msg["From"] = sender
    msg["To"] = recipient
    msg.set_content(body)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(sender, password)
        smtp.send_message(msg)


def main() -> None:
    print("Stage 1: Screening stocks with yfinance...", flush=True)
    candidates = screen_stocks()
    if not candidates:
        print("No stocks passed all filters this week.", flush=True)
        return

    print(
        f"Stage 2: Analyzing {len(candidates)} candidates with Gemini ({PRIMARY_MODEL})...",
        flush=True,
    )
    api_key = os.environ["GEMINI_API_KEY"].strip()
    client = genai.Client(api_key=api_key)

    results = []
    for stock in candidates:
        res = analyze_with_gemini(client, stock)
        results.append(
            {
                "stock": stock,
                "analysis": res["analysis"],
                "model_used": res["model_used"],
                "used_fallback": res["used_fallback"],
                "warnings": res["warnings"],
            }
        )

    print("Stage 2B: Selecting Gemini's top pick across all candidates...", flush=True)
    top_pick = pick_top_choice(client, results)

    print("Stage 3: Logging to Google Sheets and sending email...", flush=True)
    log_to_sheet(results, top_pick)
    send_email(results, top_pick)
    print("Done!", flush=True)


if __name__ == "__main__":
    main()
