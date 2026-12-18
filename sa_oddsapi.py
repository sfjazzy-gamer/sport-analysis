"""
sa_oddsapi.py - sharp reference prices from The Odds API (free key: 500 credits a month)

Pinnacle and the Betfair exchange are the most accurate prices in the world. Once a day (to stay inside the free
plan) their 1X2 and Over/Under 2.5 prices are fetched for the major leagues; the tracker then uses them as its
"market" view for those matches instead of the average of the Nigerian bookmakers, and measures value against them.
"""
from __future__ import annotations

import os
import time

from sa_core import DATA, log, name_sim, norm_team, now_utc, read_json, write_json, _session

KEY = os.getenv("ODDS_API_KEY", "")
BASE = "https://api.the-odds-api.com/v4"
CACHE = DATA / "oddsapi_cache.json"
SHARP_BOOKS = "pinnacle,betfair_ex_eu,matchbook"
WANT = ["soccer_epl", "soccer_spain_la_liga", "soccer_italy_serie_a", "soccer_germany_bundesliga",
        "soccer_france_ligue_one", "soccer_uefa_champs_league", "soccer_efl_champ"]
MIN_LEFT = 40              # keep a safety margin of credits each month
REFRESH_H = float(os.getenv("ODDSAPI_REFRESH_HOURS", "24"))


def _fair(prices: list) -> list | None:
    if not prices or any(not p or p <= 1 for p in prices):
        return None
    inv = [1 / p for p in prices]
    s = sum(inv)
    return [x / s for x in inv]


def fetch() -> list:
    """Sharp prices for upcoming matches (cached; refreshed once a day within the free credits)."""
    cache = read_json(CACHE, {}) or {}
    if not KEY:
        return cache.get("events", [])
    if cache.get("ts") and time.time() - cache["ts"] < REFRESH_H * 3600:
        return cache.get("events", [])
    left = cache.get("remaining")
    try:
        r = _session.get(f"{BASE}/sports", params={"apiKey": KEY}, timeout=30)      # free call: which leagues are on
        if r.status_code != 200:
            log.warning("Odds API HTTP %s: %s", r.status_code, r.text[:150])
            return cache.get("events", [])
        active = {s["key"] for s in r.json() if s.get("active")}
    except Exception as exc:
        log.warning("Odds API unavailable: %s", exc)
        return cache.get("events", [])
    events = []
    for sport in [k for k in WANT if k in active]:
        if left is not None and int(left) < MIN_LEFT:
            log.info("Odds API: only %s credits left this month - pausing until it resets", left)
            break
        try:
            r = _session.get(f"{BASE}/sports/{sport}/odds", timeout=30,
                             params={"apiKey": KEY, "bookmakers": SHARP_BOOKS, "markets": "h2h,totals",
                                     "oddsFormat": "decimal", "dateFormat": "unix"})
        except Exception as exc:
            log.warning("Odds API %s failed: %s", sport, exc)
            continue
        left = r.headers.get("x-requests-remaining", left)
        if r.status_code != 200:
            log.warning("Odds API %s HTTP %s: %s", sport, r.status_code, r.text[:150])
            continue
        for ev in r.json():
            home, away = ev.get("home_team", ""), ev.get("away_team", "")
            best = None
            for bk in ev.get("bookmakers", []):          # Pinnacle first, then the exchanges
                h2h = next((m for m in bk.get("markets", []) if m["key"] == "h2h"), None)
                if not h2h:
                    continue
                pr = {o["name"]: o["price"] for o in h2h.get("outcomes", [])}
                fair = _fair([pr.get(home), pr.get("Draw"), pr.get(away)])
                if not fair:
                    continue
                tot = next((m for m in bk.get("markets", []) if m["key"] == "totals"), None)
                o25 = None
                if tot:
                    ou = {o["name"]: o["price"] for o in tot.get("outcomes", []) if abs(float(o.get("point", 0)) - 2.5) < 0.01}
                    f2 = _fair([ou.get("Over"), ou.get("Under")])
                    o25 = f2[0] if f2 else None
                cand = {"book": bk.get("title", bk.get("key")), "p1": fair[0], "px": fair[1], "p2": fair[2], "o25": o25,
                        "odds": [pr.get(home), pr.get("Draw"), pr.get(away)]}
                if best is None or bk.get("key") == "pinnacle":
                    best = cand
                if bk.get("key") == "pinnacle":
                    break
            if best:
                events.append({"home": home, "away": away, "kickoff": int(ev.get("commence_time", 0)), "league": sport, **best})
    write_json(CACHE, {"ts": time.time(), "remaining": left, "events": events,
                       "updated": now_utc().isoformat(timespec="minutes")})
    log.info("Odds API: %d matches with sharp prices (%s credits left this month)", len(events), left)
    return events


def match(events: list, home: str, away: str, kickoff: int) -> dict | None:
    nh, na = norm_team(home), norm_team(away)
    best, bs = None, 0.0
    for e in events:
        if abs(e["kickoff"] - kickoff) > 3 * 3600:
            continue
        s = min(name_sim(nh, norm_team(e["home"])), name_sim(na, norm_team(e["away"])))
        if s > bs:
            best, bs = e, s
    return best if bs >= 0.8 else None
