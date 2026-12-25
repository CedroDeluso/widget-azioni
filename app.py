from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import yfinance as yf
from fastapi import FastAPI, Query

Signal = Literal["COMPRA", "VENDI", "MANTIENI"]
DataSource = Literal["live", "cache_fresh", "cache_fallback", "unavailable"]

TICKERS = ["AAPL", "MSFT", "NVDA", "MC.PA", "RACE.MI"]
OUTPUT_FILE = Path("signals.json")
CACHE_FILE = Path("cache_store.json")
CACHE_TTL_MINUTES = int(os.getenv("CACHE_TTL_MINUTES", "60"))


@dataclass
class StockRecommendation:
    ticker: str
    price: float | None
    change_pct: float | None
    rsi_14: float | None
    analyst_rating: str | None
    target_mean_price: float | None
    upside_pct: float | None
    trailing_pe: float | None
    forward_pe: float | None
    score: int
    signal: Signal
    reason: str
    source: DataSource
    is_stale: bool
    updated_at: str


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def load_cache() -> dict[str, dict[str, Any]]:
    if not CACHE_FILE.exists():
        return {}
    try:
        raw = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def save_cache(cache: dict[str, dict[str, Any]]) -> None:
    tmp_file = CACHE_FILE.with_suffix(".tmp")
    tmp_file.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_file.replace(CACHE_FILE)


def compute_rsi(close: pd.Series, period: int = 14) -> float | None:
    if len(close) < period + 1:
        return None
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    value = rsi.iloc[-1]
    return round(float(value), 2) if pd.notna(value) else None


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        num = float(val)
        return num if np.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def fetch_fundamentals_and_consensus(tkr: yf.Ticker) -> dict[str, Any]:
    info: dict[str, Any] = {}
    try:
        getter = getattr(tkr, "get_info", None)
        data = getter() if callable(getter) else tkr.info
        if isinstance(data, dict):
            info = data
    except Exception:
        info = {}

    rating = info.get("recommendationKey")
    target_mean = _safe_float(info.get("targetMeanPrice"))
    trailing_pe = _safe_float(info.get("trailingPE"))
    forward_pe = _safe_float(info.get("forwardPE"))

    if target_mean is None:
        try:
            targets = tkr.analyst_price_targets
            if isinstance(targets, dict):
                target_mean = _safe_float(targets.get("mean"))
        except Exception:
            pass

    return {
        "analyst_rating": str(rating).lower() if rating else None,
        "target_mean_price": round(target_mean, 2) if target_mean is not None else None,
        "trailing_pe": round(trailing_pe, 2) if trailing_pe is not None else None,
        "forward_pe": round(forward_pe, 2) if forward_pe is not None else None,
    }


def analyze_ticker(
    ticker: str,
    cache: dict[str, dict[str, Any]],
    force_refresh: bool = False,
) -> StockRecommendation:
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    cached_entry = cache.get(ticker)
    cached_dt = _parse_iso(cached_entry.get("updated_at") if cached_entry else None)

    if (
        not force_refresh
        and cached_entry is not None
        and cached_dt is not None
        and (now - cached_dt) < timedelta(minutes=CACHE_TTL_MINUTES)
    ):
        return StockRecommendation(
            **{
                **cached_entry,
                "source": "cache_fresh",
                "is_stale": False,
            }
        )

    try:
        tkr = yf.Ticker(ticker)
        hist = tkr.history(period="1y", interval="1d", auto_adjust=True)
        if hist.empty or "Close" not in hist or len(hist) < 50:
            raise ValueError("Storico insufficiente")

        close = hist["Close"].dropna()
        last_price = float(close.iloc[-1])
        prev_price = float(close.iloc[-2]) if len(close) > 1 else last_price
        change_pct = ((last_price - prev_price) / prev_price * 100) if prev_price else 0.0

        rsi_14 = compute_rsi(close, 14)
        sma_50 = float(close.rolling(50).mean().iloc[-1])
        sma_200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None

        fund = fetch_fundamentals_and_consensus(tkr)
        target_mean = fund["target_mean_price"]
        upside_pct = (
            round(((target_mean - last_price) / last_price) * 100, 2)
            if target_mean is not None and last_price > 0
            else None
        )

        score = 0
        reasons: list[str] = []

        if rsi_14 is not None:
            if rsi_14 < 30:
                score += 2
                reasons.append(f"RSI ipervenduto ({rsi_14})")
            elif rsi_14 > 70:
                score -= 2
                reasons.append(f"RSI ipercomprato ({rsi_14})")
            else:
                reasons.append(f"RSI {rsi_14}")

        if sma_200 is not None:
            if sma_50 > sma_200 and last_price > sma_50:
                score += 1
                reasons.append("trend rialzista")
            elif sma_50 < sma_200 and last_price < sma_50:
                score -= 1
                reasons.append("trend ribassista")

        rating = fund["analyst_rating"]
        if rating in {"strong_buy", "buy"}:
            score += 1
            reasons.append(f"consenso {rating.replace('_', ' ')}")
        elif rating in {"sell", "strong_sell"}:
            score -= 1
            reasons.append(f"consenso {rating.replace('_', ' ')}")

        if upside_pct is not None:
            if upside_pct >= 15:
                score += 1
                reasons.append(f"upside +{upside_pct}%")
            elif upside_pct <= -15:
                score -= 1
                reasons.append(f"sopra target ({upside_pct}%)")

        fwd_pe = fund["forward_pe"]
        if fwd_pe is not None and fwd_pe > 45:
            reasons.append(f"P/E fwd elevato ({fwd_pe})")

        if score >= 2:
            signal: Signal = "COMPRA"
        elif score <= -2:
            signal = "VENDI"
        else:
            signal = "MANTIENI"

        rec = StockRecommendation(
            ticker=ticker,
            price=round(last_price, 2),
            change_pct=round(change_pct, 2),
            rsi_14=rsi_14,
            analyst_rating=rating,
            target_mean_price=target_mean,
            upside_pct=upside_pct,
            trailing_pe=fund["trailing_pe"],
            forward_pe=fwd_pe,
            score=score,
            signal=signal,
            reason="; ".join(reasons).capitalize() + "." if reasons else "Segnale neutro.",
            source="live",
            is_stale=False,
            updated_at=now_iso,
        )
        cache[ticker] = asdict(rec)
        return rec

    except Exception as exc:
        if cached_entry is not None:
            fallback_reason = cached_entry.get("reason", "")
            return StockRecommendation(
                **{
                    **cached_entry,
                    "reason": f"[Cache] {fallback_reason}".strip(),
                    "source": "cache_fallback",
                    "is_stale": True,
                }
            )
        return StockRecommendation(
            ticker=ticker,
            price=None,
            change_pct=None,
            rsi_14=None,
            analyst_rating=None,
            target_mean_price=None,
            upside_pct=None,
            trailing_pe=None,
            forward_pe=None,
            score=0,
            signal="MANTIENI",
            reason=f"Dati non disponibili ({type(exc).__name__}).",
            source="unavailable",
            is_stale=True,
            updated_at=now_iso,
        )


def build_report(
    tickers: list[str] = TICKERS,
    force_refresh: bool = False,
) -> dict[str, Any]:
    cache = load_cache()
    items = [asdict(analyze_ticker(t, cache=cache, force_refresh=force_refresh)) for t in tickers]
    save_cache(cache)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cache_ttl_minutes": CACHE_TTL_MINUTES,
        "disclaimer": "Solo scopo informativo/didattico, non consulenza finanziaria.",
        "items": items,
    }
    OUTPUT_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


app = FastAPI(title="Stock Widget Backend")


@app.get("/signals")
def get_signals(force: bool = Query(default=False)) -> dict[str, Any]:
    return build_report(force_refresh=force)


if __name__ == "__main__":
    build_report()
    print(f"Salvato {OUTPUT_FILE.resolve()} e aggiornata {CACHE_FILE.resolve()}")
