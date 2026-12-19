#!/usr/bin/env python3
"""
hourly_runner.py - runs every hour in GitHub Actions (Africa/Lagos time)

 1. Odds: fetches upcoming football 1X2 odds from SportyBet, Bet9ja, BetKing and Betano.
    A new eventId inside the 3-day window gets its first price stored as the OPENING odd
    (so the 12:00 AM WAT baseline never depends on the exact run time). Kicked-off matches are pruned.
 2. Matches the same fixture across bookmakers and computes % drops vs opening (sharp drop >= 5 %).
 3. Stats: Elo, Last 5 / Last 10 form, shots on target, Over 2.5 %, GG %, H2H (football-data.co.uk) + ClubElo.
 4. AI: calibrated XGBoost + online river model -> probabilities for 1X2, Over 2.5 and GG; value edge vs best price.
 5. Learning: finished matches (API-Football, or football-data as a fallback) are fed to the online
    model with learn_one(); rolling accuracy / Brier score go to model_stats.json.
 6. Top 10 movers/value gaps: injuries (API-Football) + news (Tavily search) + Claude summary -> analysis.json.
 7. Writes deploy/odds.json, deploy/analysis.json, deploy/model_stats.json (+ index.html) for FTP upload.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import pickle
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sa_espn import combined_history, frame_for_model, lineups_for, update_history
from sa_pitch import attach_xg, update_history as pitch_history
import sa_oddsapi
from sa_core import LEARNED_FILE, load_learned, rescue_match
from sa_core import (DATA, DEPLOY, FEATURES, MODELS, ROOT, UTC, WAT, OnlineLearner, build_state, clean_num, devig,
                     download_football_data, fetch_clubelo, http_get, is_special_side, log, match_fixture_to_teams,
                     name_sim, norm_team, now_utc, read_json, team_key, to_online, write_json, _session)

# ---------------------------------------------------------------------------
# Settings (override with environment variables in pipeline.yml)
# ---------------------------------------------------------------------------
DAYS = int(os.getenv("DAYS_IN_WINDOW", "3"))
DROP_THRESHOLD = float(os.getenv("DROP_THRESHOLD_PCT", "5"))
MIN_EVENTS = int(os.getenv("MIN_EVENTS", "15"))
TOP_N = int(os.getenv("TOP_N_INSIGHTS", "10"))
INSIGHT_TTL_H = float(os.getenv("INSIGHT_TTL_HOURS", "6"))
NEWS_TTL_H = float(os.getenv("NEWS_TTL_HOURS", "12"))
API_FOOTBALL_BUDGET = int(os.getenv("API_FOOTBALL_DAILY_BUDGET", "90"))   # free plan = 100 requests/day
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
API_FOOTBALL_KEY = os.getenv("API_FOOTBALL_KEY", "").strip()
SEARCH_API_KEY = os.getenv("SEARCH_API_KEY", "").strip()                 # Tavily (https://tavily.com)
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()           # free key from aistudio.google.com
GEMINI_MODELS = [m.strip() for m in os.getenv("GEMINI_MODEL", "gemini-flash-latest,gemini-3.5-flash,gemini-flash-lite-latest,gemini-3.5-flash-lite").split(",") if m.strip()]
AI_ON = bool(ANTHROPIC_API_KEY or GEMINI_API_KEY)
BETKING_LEAGUES = [int(x) for x in os.getenv(
    "BETKING_LEAGUES", "20000841,20000863,20000909,20000939,20001007,20001025,20001108,20001104,20001179,20003775"
).split(",") if x.strip()]

BOOKS = {"sportybet": "SportyBet", "bet9ja": "Bet9ja", "betking": "BetKing", "betano": "Betano"}
BOOK_DIR = DATA / "books"
BOOK_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_FILE = DATA / "history_log.csv"
STATS_FILE = DATA / "model_stats.json"
INSIGHTS_FILE = DATA / "insights_cache.json"
NEWS_FILE = DATA / "news_cache.json"
INJ_FILE = DATA / "injuries_cache.json"
BW = {"1x2": 0.5, "o25": 0.5, "btts": 0.5}
APIF_FILE = DATA / "api_football_cache.json"
BUDGET_FILE = DATA / "api_budget.json"
STATUS_FILE = DATA / "book_status.json"

UNREAL = re.compile(r"\b(srl|esoccer|e-?football|esports?|virtual|simulated|cyber|\(v\))\b", re.I)


def fmt_wat(dt: datetime, f: str = "%Y-%m-%d %H:%M") -> str:
    return dt.astimezone(WAT).strftime(f)


def window(now: datetime):
    start = now.astimezone(WAT).replace(hour=0, minute=0, second=0, microsecond=0)
    dates = [(start + timedelta(days=i)).date().isoformat() for i in range(DAYS)]
    return dates, (start + timedelta(days=DAYS)).astimezone(UTC)


def price(v):
    try:
        p = round(float(v), 2)
    except (TypeError, ValueError):
        return None
    return p if 1.01 <= p <= 1000 else None


EXTRA_KEYS = ("1X", "12", "X2", "O25", "U25", "GG", "NG",
              "O15", "U15", "O35", "U35", "O45", "U45", "HO05", "HU05", "HO15", "HU15", "HO25", "HU25",
              "AO05", "AU05", "AO15", "AU15", "AO25", "AU25", "H-1.5", "A+1.5", "A-1.5", "H+1.5", "ODD", "EVEN")
# SportyBet market ids -> tracker keys (totals by line, team totals, Asian handicap +-1.5, odd/even)
SB_TOTAL_LINES = {"total=1.5": "15", "total=2.5": "25", "total=3.5": "35", "total=4.5": "45"}
SB_TEAM_LINES = {"total=0.5": "05", "total=1.5": "15", "total=2.5": "25"}


def event(eid, home, away, league, country, kickoff: datetime, o1, ox, o2, extra: dict | None = None):
    o = (price(o1), price(ox), price(o2))
    if None in o or not home or not away or UNREAL.search(f"{home} {away} {league}"):
        return None
    ex = {k: price(v) for k, v in (extra or {}).items() if k in EXTRA_KEYS and price(v)}
    return {"id": str(eid), "home": str(home).strip(), "away": str(away).strip(), "league": str(league or "Other"),
            "country": str(country or ""), "kickoff": int(kickoff.timestamp()), "odds": {"1": o[0], "x": o[1], "2": o[2]},
            "extra": ex}


def split_name(name: str):
    for sep in (" - ", " vs ", " v ", " – "):
        parts = str(name).split(sep)
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            return parts[0].strip(), parts[1].strip()
    return None


def parse_time(v) -> datetime | None:
    if v is None or v == "":
        return None
    try:
        if isinstance(v, (int, float)) or (isinstance(v, str) and v.isdigit()):
            n = int(v)
            n = n // 1000 if n > 10 ** 11 else n
            return datetime.fromtimestamp(n, UTC)
        s = str(v).replace("Z", "+00:00")
        d = datetime.fromisoformat(s.replace(" ", "T")) if "T" in s or " " in s else datetime.fromisoformat(s)
        return d if d.tzinfo else d.replace(tzinfo=UTC)
    except (ValueError, OverflowError):
        return None


# ---------------------------------------------------------------------------
# 1. Bookmaker fetchers
# ---------------------------------------------------------------------------
def fetch_sportybet() -> list:
    out, total = [], None
    base = ("https://www.sportybet.com/api/ng/factsCenter/pcUpcomingEvents?sportId=sr%3Asport%3A1"
            "&marketId=1%2C18%2C10%2C29%2C19%2C20%2C16%2C26&pageSize=100&todayGames=false")
    hdr = {"Referer": "https://www.sportybet.com/ng/sport/football", "Accept": "application/json"}
    for page in range(1, 31):
        r = http_get(f"{base}&pageNum={page}&_t={int(time.time() * 1000)}", headers=hdr)
        if r is None or r.status_code != 200:
            if page == 1:
                raise RuntimeError(f"SportyBet HTTP {getattr(r, 'status_code', 'no answer')}")
            break
        j = r.json()
        if j.get("bizCode") != 10000:
            # 19411 = "too many requests for now": wait and ask again once before giving up
            time.sleep(20)
            r = http_get(f"{base}&pageNum={page}&_t={int(time.time() * 1000)}", headers=hdr)
            j = r.json() if r is not None and r.status_code == 200 else {}
            if j.get("bizCode") != 10000:
                if page > 1 and out:
                    break                     # keep the pages already read
                raise RuntimeError(f"SportyBet answered bizCode {j.get('bizCode')}")
        total = total or j.get("data", {}).get("totalNum", 0)
        found = 0
        for t in j.get("data", {}).get("tournaments", []) or []:
            for e in t.get("events", []) or []:
                found += 1
                if (e.get("sport") or {}).get("id", "sr:sport:1") != "sr:sport:1":
                    continue
                odds, extra = {}, {}
                for m in e.get("markets", []) or []:
                    mid, spec = str(m.get("id")), m.get("specifier") or ""
                    for oc in m.get("outcomes", []) or []:
                        oid = str(oc.get("id"))
                        if mid == "1" and not spec:
                            odds[{"1": "1", "2": "x", "3": "2"}.get(oid, "?")] = oc.get("odds")
                        elif mid == "10":
                            k = {"9": "1X", "10": "12", "11": "X2"}.get(oid)
                            if k:
                                extra[k] = oc.get("odds")
                        elif mid == "18" and spec in SB_TOTAL_LINES:
                            k = {"12": "O", "13": "U"}.get(oid)
                            if k:
                                extra[k + SB_TOTAL_LINES[spec]] = oc.get("odds")
                        elif mid in ("19", "20") and spec in SB_TEAM_LINES:
                            k = {"12": "O", "13": "U"}.get(oid)
                            if k:
                                extra[("H" if mid == "19" else "A") + k + SB_TEAM_LINES[spec]] = oc.get("odds")
                        elif mid == "16" and spec in ("hcp=-1.5", "hcp=1.5"):
                            # outcome 1714 = home with the handicap, 1715 = away with the opposite handicap
                            if spec == "hcp=-1.5":
                                k = {"1714": "H-1.5", "1715": "A+1.5"}.get(oid)
                            else:
                                k = {"1714": "H+1.5", "1715": "A-1.5"}.get(oid)
                            if k:
                                extra[k] = oc.get("odds")
                        elif mid == "26":
                            k = {"70": "ODD", "72": "EVEN"}.get(oid)
                            if k:
                                extra[k] = oc.get("odds")
                        elif mid == "29":
                            k = {"74": "GG", "76": "NG"}.get(oid)
                            if k:
                                extra[k] = oc.get("odds")
                ko = parse_time(e.get("estimateStartTime"))
                cat = ((e.get("sport") or {}).get("category") or {})
                ev = ko and event(e.get("eventId"), e.get("homeTeamName"), e.get("awayTeamName"),
                                  (cat.get("tournament") or {}).get("name") or t.get("name"), cat.get("name") or t.get("categoryName"),
                                  ko, odds.get("1"), odds.get("x"), odds.get("2"), extra)
                if ev:
                    out.append(ev)
        if found == 0 or (total and page * 100 >= total):
            break
        time.sleep(0.3)
    return out


def bet9ja_extra(o: dict) -> dict:
    ex = {"1X": o.get("S_DC_1X"), "12": o.get("S_DC_12"), "X2": o.get("S_DC_X2"),
          "O25": o.get("S_OU@2.5_O"), "U25": o.get("S_OU@2.5_U")}
    for k, v in o.items():           # GG/NG key names vary (e.g. S_GGNG_Y / S_GGNG_N)
        ku = k.upper()
        if "GG" in ku and "@" not in ku and "HT" not in ku:
            if ku.endswith(("_Y", "_GG", "_YES")):
                ex["GG"] = v
            elif ku.endswith(("_N", "_NG", "_NO")):
                ex["NG"] = v
    return ex


def bet9ja_from_host_feed() -> list:
    """Bet9ja odds collected by bet9ja_feed.php on your own hosting (downloaded by the workflow)."""
    feed = read_json(DATA / "feeds" / "bet9ja.json", None)
    if not feed or time.time() - feed.get("ts", 0) > 3 * 3600:
        raise RuntimeError("Bet9ja refuses GitHub's servers and no recent feed from your hosting was found")
    out = []
    for e in feed.get("events", []):
        ko = parse_time(e.get("kickoff"))
        ev = ko and event(e.get("id"), e.get("home"), e.get("away"), e.get("league"), e.get("country"), ko,
                          e.get("o1"), e.get("ox"), e.get("o2"), e.get("extra"))
        if ev:
            out.append(ev)
    log.info("Bet9ja: using the feed from your hosting (%s)", feed.get("updated", "?"))
    return out


def fetch_bet9ja(window_end: datetime) -> list:
    try:
        return _fetch_bet9ja_direct(window_end)
    except RuntimeError as exc:
        log.info("Bet9ja direct: %s - trying the hosting feed", exc)
        return bet9ja_from_host_feed()


def _fetch_bet9ja_direct(window_end: datetime) -> list:
    hdr = {"Referer": "https://sports.bet9ja.com/", "Accept": "application/json"}
    r = http_get("https://sports.bet9ja.com/desktop/feapi/PalimpsestAjax/GetSports?DISP=0", headers=hdr)
    if r is None or r.status_code != 200 or r.json().get("R") != "OK":
        raise RuntimeError(f"Bet9ja league list HTTP {getattr(r, 'status_code', 'no answer')}")
    pal = r.json()["D"]["PAL"]
    soccer = pal.get("1") or next((s for s in pal.values() if str(s.get("S_DESC", "")).lower() == "soccer"), None)
    if not soccer:
        raise RuntimeError("Bet9ja: football not found")
    end = window_end.strftime("%Y-%m-%d %H:%M:%S")
    groups = [gid for sg in (soccer.get("SG") or {}).values() for gid, g in (sg.get("G") or {}).items()
              if int(g.get("V_I", 0)) == 0 and (not g.get("D") or g["D"] <= end)]

    def one(gid):
        rr = http_get("https://sports.bet9ja.com/desktop/feapi/PalimpsestAjax/GetEventsInGroupV2",
                      headers=hdr, params={"GROUPID": gid, "DISP": 0, "GROUPMARKETID": 1, "matches": "true"}, retries=1)
        res = []
        if rr is None or rr.status_code != 200:
            return res
        d = (rr.json() or {}).get("D") or {}
        for e in d.get("E", []) or []:
            teams = split_name(e.get("DS", ""))
            o = e.get("O") or {}
            ko = parse_time(e.get("STARTDATEUTC") or e.get("STARTDATE"))
            ev = teams and ko and event(e.get("ID"), teams[0], teams[1], e.get("GN") or d.get("GN"),
                                        (e.get("SG") or d.get("SG") or "").strip(), ko,
                                        o.get("S_1X2_1"), o.get("S_1X2_X"), o.get("S_1X2_2"), bet9ja_extra(o))
            if ev:
                res.append(ev)
        return res

    out = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(one, groups):
            out.extend(res)
    log.info("Bet9ja: %d leagues read", len(groups))
    return out


def _betking_items(node, acc):
    if isinstance(node, list):
        for n in node:
            _betking_items(n, acc)
    elif isinstance(node, dict):
        if "ItemName" in node and "OddsCollection" in node:
            acc.append(node)
            return
        for v in node.values():
            if isinstance(v, (list, dict)):
                _betking_items(v, acc)


def fetch_betking() -> list:
    hdr = {"Referer": "https://www.betking.com/", "Origin": "https://www.betking.com", "Accept": "application/json"}
    urls = ["https://sportsapicdn-desktop.betking.com/api/feeds/prematch/mostpopularsports/en/1/5/15/"]
    urls += [f"https://sportsapicdn-desktop.betking.com/api/feeds/prematch/en/4/{lid}/0/0" for lid in BETKING_LEAGUES]
    items, fails = [], []
    for u in urls:
        r = http_get(u, headers=hdr, timeout=45, retries=1)
        if r is None or r.status_code != 200:
            fails.append(getattr(r, "status_code", "no answer"))
            continue
        _betking_items(r.json(), items)
        time.sleep(0.3)
    if not items:
        raise RuntimeError(f"BetKing: no data (answers: {fails[:3]})")
    out = []
    for it in items:
        teams = split_name(it.get("ItemName", ""))
        ko = parse_time(it.get("ItemDate"))
        odds, extra = {}, {}
        for oc in it.get("OddsCollection") or []:
            tname = ((oc.get("OddsType") or {}).get("OddsTypeName") or "").strip().upper()
            for mo in oc.get("MatchOdds") or []:
                nm = str((mo.get("OddAttribute") or {}).get("OddName", "")).strip().upper()
                val = (mo.get("Outcome") or {}).get("OddOutcome")
                if tname == "1X2" and nm in ("1", "X", "2"):
                    odds[nm.lower()] = val
                elif tname == "DOUBLE CHANCE" and nm in ("1X", "12", "X2"):
                    extra[nm] = val
                elif tname == "TOTAL GOALS 2.5" and nm in ("OVER", "UNDER"):
                    extra["O25" if nm == "OVER" else "U25"] = val
                elif tname == "GG/NG" and nm in ("GG", "NG"):
                    extra[nm] = val
        ev = teams and ko and event(it.get("ItemID"), teams[0], teams[1], it.get("TournamentName"),
                                    it.get("CategoryName"), ko, odds.get("1"), odds.get("x"), odds.get("2"), extra)
        if ev:
            out.append(ev)
    return out


def _generic_events(node, acc, depth=0):
    """Fallback finder: dicts that look like a football event with a 3-way market."""
    if depth > 14:
        return
    if isinstance(node, list):
        for n in node:
            _generic_events(n, acc, depth + 1)
        return
    if not isinstance(node, dict):
        return
    teams = None
    parts = node.get("participants")
    if isinstance(parts, list) and len(parts) == 2 and all(isinstance(p, dict) for p in parts):
        teams = (parts[0].get("name"), parts[1].get("name"))
    elif isinstance(node.get("name"), str):
        teams = split_name(node["name"])
    ko = parse_time(node.get("startTime") or node.get("start_time") or node.get("startDate"))
    markets = node.get("markets")
    if teams and ko and isinstance(markets, list):
        for m in markets:
            if not isinstance(m, dict):
                continue
            mname = str(m.get("name") or m.get("type") or "").lower()
            if mname in ("final result", "match result", "1x2", "full time result", "mrs") or m.get("type") == "MRES":
                sel = m.get("selections") or m.get("outcomes") or []
                if len(sel) == 3:
                    o = [s.get("price") or s.get("odds") for s in sel]
                    ev = event(node.get("id"), teams[0], teams[1], node.get("leagueName") or node.get("league") or "",
                               node.get("regionName") or node.get("region") or "", ko, *o)
                    if ev:
                        acc.append(ev)
                        return
    for v in node.values():
        if isinstance(v, (list, dict)):
            _generic_events(v, acc, depth + 1)


def fetch_betano() -> list:
    """Experimental: Betano embeds its match data in the page as window['initial_state']."""
    last = "no answer"
    for url in ("https://www.betano.com.ng/sport/futbol/proximas-24-horas/", "https://www.betano.com.ng/sport/futbol/"):
        r = http_get(url, headers={"Accept": "text/html,application/xhtml+xml"}, retries=1)
        if r is None or r.status_code != 200:
            last = f"HTTP {getattr(r, 'status_code', 'no answer')}"
            continue
        m = re.search(r"window\[[\"']initial_state[\"']\]\s*=\s*(\{.*?\})\s*;?\s*</script>", r.text, re.S)
        if not m:
            last = "page loaded but no match data found"
            continue
        try:
            data = json.loads(m.group(1))
        except json.JSONDecodeError:
            last = "match data could not be read"
            continue
        acc = []
        _generic_events(data, acc)
        if acc:
            return acc
        last = "no football odds in the page data"
    raise RuntimeError(f"Betano (experimental): {last}")


# ---------------------------------------------------------------------------
# 2. Opening / current odds per bookmaker
# ---------------------------------------------------------------------------
def pct_drop(o, c):
    return round((o - c) / o * 100, 1) if o and c else 0.0


def merge_book(book: str, fetched: list, now: datetime) -> dict:
    path = BOOK_DIR / f"{book}.json"
    old = read_json(path, {"meta": {}, "matches": []}) or {"meta": {}, "matches": []}
    dates, wend = window(now)
    ts_now = int(now.timestamp())
    stamp = fmt_wat(now) + " WAT"
    merged = {}
    for m in old.get("matches", []):
        if ts_now < m.get("kickoff", 0) < wend.timestamp():
            m["seen"] = False
            merged[m["id"]] = m
    new = 0
    for e in fetched:
        if not (ts_now < e["kickoff"] < wend.timestamp()):
            continue
        m = merged.get(e["id"])
        if m is None:
            m = {"id": e["id"], "open": dict(e["odds"]), "opened_at": stamp}
            merged[e["id"]] = m
            new += 1
        m.update({"home": e["home"], "away": e["away"], "league": e["league"], "country": e["country"],
                  "kickoff": e["kickoff"], "curr": dict(e["odds"]), "extra": e.get("extra", {}),
                  "checked": stamp, "seen": True})
    for m in merged.values():
        m["drop"] = {k: pct_drop(m["open"].get(k), m["curr"].get(k)) for k in ("1", "x", "2")}
        m["max_drop"] = max(0.0, max(m["drop"].values()))
    write_json(path, {"meta": {"book": book, "updated": stamp, "baseline_date": dates[0]},
                      "matches": sorted(merged.values(), key=lambda x: x["kickoff"])})
    return {"total": len(merged), "new": new, "dropping": sum(1 for m in merged.values() if m["max_drop"] >= DROP_THRESHOLD)}


def run_bookmakers(now: datetime) -> dict:
    status = read_json(STATUS_FILE, {}) or {}
    _, wend = window(now)
    fetchers = {"sportybet": fetch_sportybet, "bet9ja": lambda: fetch_bet9ja(wend),
                "betking": fetch_betking, "betano": fetch_betano}
    for book, fn in fetchers.items():
        s = status.get(book, {})
        s["name"] = BOOKS[book]
        s["last_attempt"] = fmt_wat(now) + " WAT"
        t = time.time()
        try:
            evs = fn()
            inwin = [e for e in evs if now.timestamp() < e["kickoff"] < wend.timestamp()]
            if len(inwin) < MIN_EVENTS:
                raise RuntimeError(f"only {len(inwin)} matches in the window - previous data kept")
            res = merge_book(book, inwin, now)
            s.update({"status": "ok", "message": "", "last_success": fmt_wat(now) + " WAT", **res})
            log.info("%s: %d matches (%d new, %d dropping) in %.0fs", BOOKS[book], res["total"], res["new"], res["dropping"], time.time() - t)
        except Exception as exc:  # one bookmaker failing never stops the others
            s.update({"status": "error", "message": str(exc)[:300]})
            log.warning("%s FAILED: %s", BOOKS[book], exc)
            merge_book(book, [], now)  # still prune kicked-off matches
        status[book] = s
    write_json(STATUS_FILE, status, compact=False)
    return status


# ---------------------------------------------------------------------------
# 3. One fixture across bookmakers
# ---------------------------------------------------------------------------
def cluster_fixtures(now: datetime) -> list:
    items = []
    for book in BOOKS:
        for m in (read_json(BOOK_DIR / f"{book}.json", {}) or {}).get("matches", []):
            if m.get("kickoff", 0) > now.timestamp() and m.get("curr"):
                m = dict(m, book=book, nh=norm_team(m["home"]), na=norm_team(m["away"]))
                items.append(m)
    items.sort(key=lambda m: m["kickoff"])
    clusters, open_idx = [], []
    for m in items:
        open_idx = [i for i in open_idx if m["kickoff"] - clusters[i]["kickoff"] <= 1800]
        best, best_s = None, 0.0
        for i in open_idx:
            c = clusters[i]
            if m["book"] in c["books"]:
                continue
            sh, sa = name_sim(m["nh"], c["nh"]), name_sim(m["na"], c["na"])
            s = (sh + sa) / 2
            if min(sh, sa) >= 0.5 and s >= 0.72 and s > best_s:
                best, best_s = i, s
        if best is None:
            clusters.append({"kickoff": m["kickoff"], "home": m["home"], "away": m["away"], "nh": m["nh"], "na": m["na"],
                             "league": m["league"], "country": m.get("country", ""), "books": {}})
            best = len(clusters) - 1
            open_idx.append(best)
        clusters[best]["books"][m["book"]] = m
    for c in clusters:
        day = datetime.fromtimestamp(c["kickoff"], WAT).date().isoformat()
        c["id"] = hashlib.md5(f"{c['nh']}|{c['na']}|{day}".encode()).hexdigest()[:12]
    return clusters


# ---------------------------------------------------------------------------
# 4. Models
# ---------------------------------------------------------------------------
def load_models():
    bundle = joblib.load(MODELS / "trained_model.joblib") if (MODELS / "trained_model.joblib").exists() else None
    online = None
    if (MODELS / "online_model.pkl").exists():
        with open(MODELS / "online_model.pkl", "rb") as fh:
            online = pickle.load(fh)
    return bundle, online


def online_weight(stats: dict) -> float:
    """The online learner only influences predictions after it has beaten XGBoost on >= 100 finished matches."""
    live = (stats.get("live") or {}).get("last_200") or {}
    n = live.get("n", 0)
    if n < 100 or live.get("brier_online") is None or live.get("brier_xgb") is None:
        return 0.0
    return 0.3 if live["brier_online"] < live["brier_xgb"] else 0.0


def score_matrix(lh: float, la: float, rho: float, maxg: int = 10) -> np.ndarray:
    from scipy.stats import poisson
    g = np.arange(maxg + 1)
    m = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    m[0, 0] *= max(0.0, 1 - lh * la * rho)
    m[0, 1] *= max(0.0, 1 + lh * rho)
    m[1, 0] *= max(0.0, 1 + la * rho)
    m[1, 1] *= max(0.0, 1 - rho)
    return m / m.sum()


def predict(bundle, online, x: dict, w_online: float) -> dict:
    out = {}
    if bundle:
        feats = bundle.get("features") or FEATURES
        by = bundle.get("features_by_market") or {}

        def frame_for(fl):
            return pd.DataFrame([[x.get(k, np.nan) for k in fl]], columns=fl, dtype="float64")
        df = frame_for(feats)
        p = bundle["models"]["1x2"].predict_proba(frame_for(by.get("1x2", feats)))[0]
        out["xgb"] = {"p1": float(p[0]), "px": float(p[1]), "p2": float(p[2]),
                      "o25": float(bundle["models"]["o25"].predict_proba(frame_for(by.get("o25", feats)))[0][1]),
                      "btts": float(bundle["models"]["btts"].predict_proba(frame_for(by.get("btts", feats)))[0][1])}
        g = bundle.get("goals")
        if g:
            lh, la = float(g["home"].predict(df)[0]), float(g["away"].predict(df)[0])
            m = score_matrix(lh, la, g["rho"])
            tot = np.add.outer(np.arange(m.shape[0]), np.arange(m.shape[1]))
            gp = {"p1": float(np.tril(m, -1).sum()), "px": float(np.trace(m)), "p2": float(np.triu(m, 1).sum()),
                  "o25": float(m[tot >= 3].sum()), "btts": float(m[1:, 1:].sum())}
            w = g.get("weights", {})
            for k in ("p1", "px", "p2"):
                out["xgb"][k] = (1 - w.get("1x2", 0)) * out["xgb"][k] + w.get("1x2", 0) * gp[k]
            out["xgb"]["o25"] = (1 - w.get("o25", 0)) * out["xgb"]["o25"] + w.get("o25", 0) * gp["o25"]
            out["xgb"]["btts"] = (1 - w.get("btts", 0)) * out["xgb"]["btts"] + w.get("btts", 0) * gp["btts"]
            flat = sorted(((m[i, j], f"{i}-{j}") for i in range(6) for j in range(6)), reverse=True)[:3]
            out["goals"] = {"xg_home": round(lh, 2), "xg_away": round(la, 2),
                            "scores": [{"score": s_, "p": round(float(v), 3)} for v, s_ in flat]}
    if online and bundle:
        out["online"] = online.predict(to_online(x, bundle["medians"]))
    if "xgb" in out and "online" in out:
        w = w_online
        out["blend"] = {k: (1 - w) * out["xgb"][k] + w * out["online"][k] for k in ("p1", "px", "p2", "o25", "btts")}
        s = out["blend"]["p1"] + out["blend"]["px"] + out["blend"]["p2"]
        for k in ("p1", "px", "p2"):
            out["blend"][k] /= s
    elif "xgb" in out:
        out["blend"] = dict(out["xgb"])
    return out


# ---------------------------------------------------------------------------
# 5. Results + online learning
# ---------------------------------------------------------------------------
HIST_COLS = ["fixture_id", "kickoff", "home", "away", "league", "status", "x_json", "pred_json", "market_json",
             "result", "goals_h", "goals_a", "resolved_at", "source"]


def load_history() -> dict:
    rows = {}
    if HISTORY_FILE.exists():
        with open(HISTORY_FILE, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                rows[r["fixture_id"]] = r
    return rows


def save_history(rows: dict, now: datetime):
    keep_after = now.timestamp() - 120 * 86400        # keep 120 days
    with open(HISTORY_FILE, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=HIST_COLS)
        w.writeheader()
        for r in sorted(rows.values(), key=lambda r: int(r["kickoff"])):
            if int(r["kickoff"]) >= keep_after:
                w.writerow({k: r.get(k, "") for k in HIST_COLS})


def api_football(path: str, params: dict) -> list | None:
    if not API_FOOTBALL_KEY:
        return None
    budget = read_json(BUDGET_FILE, {}) or {}
    day = now_utc().strftime("%Y-%m-%d")
    used = budget.get(day, 0)
    if used >= API_FOOTBALL_BUDGET:
        log.info("API-Football daily budget reached (%d)", used)
        return None
    r = http_get(f"https://v3.football.api-sports.io/{path}", params=params,
                 headers={"x-apisports-key": API_FOOTBALL_KEY}, retries=1)
    write_json(BUDGET_FILE, {day: used + 1})
    if r is None or r.status_code != 200:
        return None
    j = r.json()
    if j.get("errors"):
        log.warning("API-Football: %s", j["errors"])
        return None
    return j.get("response", [])


def apif_date_ok(date: str) -> bool:
    """The free API-Football plan only answers for yesterday, today and tomorrow."""
    today = now_utc().date()
    return (today - timedelta(days=1)).isoformat() <= date <= (today + timedelta(days=1)).isoformat()


def apif_fixtures(date: str, max_age_h: float) -> list:
    cache = read_json(APIF_FILE, {}) or {}
    ent = cache.get(date)
    if not apif_date_ok(date):
        return ent["items"] if ent else []
    if ent and time.time() - ent["ts"] < max_age_h * 3600:
        return ent["items"]
    resp = api_football("fixtures", {"date": date, "timezone": "Africa/Lagos"})
    if resp is None:
        return ent["items"] if ent else []
    items = [{"id": f["fixture"]["id"], "ts": f["fixture"].get("timestamp"), "status": f["fixture"]["status"]["short"],
              "home": f["teams"]["home"]["name"], "away": f["teams"]["away"]["name"],
              "gh": (f.get("score") or {}).get("fulltime", {}).get("home", f["goals"]["home"]),
              "ga": (f.get("score") or {}).get("fulltime", {}).get("away", f["goals"]["away"]),
              "league": f["league"]["name"], "country": f["league"]["country"]} for f in resp]
    cache[date] = {"ts": time.time(), "items": items}
    cutoff = (now_utc() - timedelta(days=5)).strftime("%Y-%m-%d")
    write_json(APIF_FILE, {d: v for d, v in cache.items() if d >= cutoff})
    return items


def find_apif(items: list, home: str, away: str, kickoff: int) -> dict | None:
    nh, na = norm_team(home), norm_team(away)
    best, bs = None, 0.0
    for it in items:
        if it.get("ts") and abs(int(it["ts"]) - kickoff) > 3 * 3600:
            continue
        s = min(name_sim(nh, norm_team(it["home"])), name_sim(na, norm_team(it["away"])))
        if s > bs:
            best, bs = it, s
    return best if bs >= 0.75 else None


def resolve_and_learn(history: dict, online: OnlineLearner | None, fd: pd.DataFrame, now: datetime, stats: dict) -> int:
    pending = [r for r in history.values() if r["status"] == "pending" and int(r["kickoff"]) < now.timestamp() - 2.25 * 3600]
    if not pending:
        return 0
    learned = 0
    live = stats.setdefault("live", {})
    records = live.setdefault("records", [])
    for r in pending:
        ko = int(r["kickoff"])
        res = None
        day = datetime.fromtimestamp(ko, WAT).date().isoformat()
        if API_FOOTBALL_KEY:
            age_h = (now.timestamp() - ko) / 3600
            it = find_apif(apif_fixtures(day, 1 if age_h < 30 else 12), r["home"], r["away"], ko)
            if it and it["status"] in ("FT", "AET", "PEN") and it["gh"] is not None:
                res = (int(it["gh"]), int(it["ga"]), "api-football")
            elif it and it["status"] in ("PST", "CANC", "ABD", "AWD", "WO"):
                r["status"] = "void"
                continue
        if res is None and fd is not None and not fd.empty:
            d0 = pd.Timestamp(datetime.fromtimestamp(ko, UTC).date())
            cand = fd[(fd["date"] >= d0 - pd.Timedelta(days=1)) & (fd["date"] <= d0 + pd.Timedelta(days=1))]
            nh, na = norm_team(r["home"]), norm_team(r["away"])
            for c in cand.itertuples(index=False):
                if min(name_sim(nh, norm_team(c.home)), name_sim(na, norm_team(c.away))) >= 0.82:
                    res = (int(c.hg), int(c.ag), "football-data")
                    break
        if res is None:
            if now.timestamp() - ko > 6 * 86400:
                r["status"] = "void"
            continue
        gh, ga, src = res
        y = 0 if gh > ga else 1 if gh == ga else 2
        yo, yb = int(gh + ga >= 3), int(gh > 0 and ga > 0)
        x = json.loads(r["x_json"]) if r.get("x_json") else None
        pred = json.loads(r["pred_json"]) if r.get("pred_json") else {}
        mkt = json.loads(r["market_json"]) if r.get("market_json") else None
        if online is not None and x:
            online.learn(x, y, yo, yb, live=True, when=now.isoformat(timespec="minutes"))
            learned += 1
        onehot = np.eye(3)[y]

        def b3(p):
            return None if not p else float(np.sum((np.array([p["p1"], p["px"], p["p2"]]) - onehot) ** 2))
        rec = {"t": ko, "y": y,
               "brier_blend": b3(pred.get("blend")), "brier_xgb": b3(pred.get("xgb")),
               "brier_online": b3(pred.get("online")), "brier_market": b3(mkt),
               "hit_blend": int(np.argmax([pred["blend"]["p1"], pred["blend"]["px"], pred["blend"]["p2"]]) == y) if pred.get("blend") else None,
               "hit_market": int(np.argmax([mkt["p1"], mkt["px"], mkt["p2"]]) == y) if mkt else None,
               "brier_o25": (pred["blend"]["o25"] - yo) ** 2 if pred.get("blend") else None,
               "brier_btts": (pred["blend"]["btts"] - yb) ** 2 if pred.get("blend") else None}
        records.append(rec)
        r.update({"status": "resolved", "result": "HDA"[y], "goals_h": gh, "goals_a": ga,
                  "resolved_at": now.isoformat(timespec="minutes"), "source": src})
    live["records"] = records[-2000:]
    return learned


def summarise_live(stats: dict, online: OnlineLearner | None, learned_now: int, now: datetime):
    live = stats.setdefault("live", {})
    recs = live.get("records", [])

    def agg(rs):
        def mean(k):
            v = [r[k] for r in rs if r.get(k) is not None]
            return round(float(np.mean(v)), 4) if v else None
        return {"n": len(rs), "accuracy": mean("hit_blend"), "market_accuracy": mean("hit_market"),
                "brier_blend": mean("brier_blend"), "brier_xgb": mean("brier_xgb"), "brier_online": mean("brier_online"),
                "brier_market": mean("brier_market"), "brier_o25": mean("brier_o25"), "brier_btts": mean("brier_btts")}
    live["last_50"] = agg(recs[-50:])
    live["last_200"] = agg(recs[-200:])
    live["all_time"] = agg(recs)
    if online is not None:
        live["online_examples_total"] = online.n_learned
        live["online_examples_live"] = online.n_live
        live["drift_events"] = online.drift_events[-10:]
        live["drift_count"] = len(online.drift_events)
    if learned_now:
        live["last_learned_at"] = fmt_wat(now) + " WAT"
    live["learned_last_run"] = learned_now
    # daily accuracy curve for the header sparkline
    by_day = {}
    for r in recs:
        d = datetime.fromtimestamp(r["t"], WAT).date().isoformat()
        by_day.setdefault(d, []).append(r)
    live["daily"] = [{"date": d, "n": len(rs),
                      "accuracy": round(float(np.mean([x["hit_blend"] for x in rs if x.get("hit_blend") is not None] or [0])), 3)}
                     for d, rs in sorted(by_day.items())[-30:]]


# ---------------------------------------------------------------------------
# 6. News, injuries and Claude insights
# ---------------------------------------------------------------------------
MIN_SOURCES = int(os.getenv("NEWS_MIN_SOURCES", "3"))   # team news counts only when this many different websites agree


def domain_of(url: str) -> str:
    host = re.sub(r"^https?://", "", url or "").split("/")[0].lower()
    host = re.sub(r"^(www|m|amp|mobile)\.", "", host)
    parts = host.split(".")
    # bbc.co.uk / goal.com.ng -> keep the registrable part
    return ".".join(parts[-3:]) if len(parts) >= 3 and parts[-2] in ("co", "com", "org", "net") else ".".join(parts[-2:])


TAVILY_DAILY = int(os.getenv("TAVILY_DAILY_LIMIT", "24"))   # free plan = 1,000 searches a month, shared with the chat


def tavily_news(query: str, max_results: int = 8) -> list:
    if not SEARCH_API_KEY:
        return []
    bud_file = DATA / "tavily_budget.json"
    bud = read_json(bud_file, {}) or {}
    day = now_utc().strftime("%Y-%m-%d")
    if bud.get("day") != day:
        bud = {"day": day, "used": 0}
    if bud["used"] >= TAVILY_DAILY:
        return []
    bud["used"] += 1
    write_json(bud_file, bud)
    try:
        r = _session.post("https://api.tavily.com/search", timeout=30,
                          headers={"Authorization": f"Bearer {SEARCH_API_KEY}", "Content-Type": "application/json"},
                          json={"api_key": SEARCH_API_KEY, "query": query, "topic": "news", "days": 4,
                                "max_results": max_results, "search_depth": "basic"})
        if r.status_code != 200:
            log.warning("Search API HTTP %s", r.status_code)
            return []
        return [{"title": x.get("title", "")[:160], "url": x.get("url", ""), "snippet": (x.get("content") or "")[:400],
                 "date": x.get("published_date", ""), "site": domain_of(x.get("url", ""))} for x in r.json().get("results", [])]
    except Exception as exc:
        log.warning("Search API failed: %s", exc)
        return []


def apif_injuries(date: str) -> list:
    """All injured / suspended players for one day (one API call per day, refreshed every 6 hours)."""
    cache = read_json(INJ_FILE, {}) or {}
    ent = cache.get(date)
    if (ent and time.time() - ent["ts"] < 6 * 3600) or not apif_date_ok(date):
        return ent["items"] if ent else []
    resp = api_football("injuries", {"date": date, "timezone": "Africa/Lagos"})
    if resp is None:
        return ent["items"] if ent else []
    items = [{"team": (p.get("team") or {}).get("name", ""), "fixture": (p.get("fixture") or {}).get("id"),
              "ts": (p.get("fixture") or {}).get("timestamp"), "name": (p.get("player") or {}).get("name"),
              "type": (p.get("player") or {}).get("type"), "reason": (p.get("player") or {}).get("reason")} for p in resp]
    cache[date] = {"ts": time.time(), "items": items}
    cutoff = (now_utc() - timedelta(days=2)).strftime("%Y-%m-%d")
    write_json(INJ_FILE, {d: v for d, v in cache.items() if d >= cutoff})
    return items


def injuries_for(fx: dict) -> dict:
    """{'home': [...], 'away': [...]} of players listed as missing/doubtful by API-Football."""
    if not API_FOOTBALL_KEY:
        return {}
    day = datetime.fromtimestamp(fx["kickoff"], WAT).date().isoformat()
    nh, na = norm_team(fx["home"]), norm_team(fx["away"])
    out = {"home": [], "away": []}
    for p in apif_injuries(day):
        if p.get("ts") and abs(int(p["ts"]) - fx["kickoff"]) > 3 * 3600:
            continue
        nt = norm_team(p["team"])
        side = "home" if name_sim(nt, nh) >= 0.85 else "away" if name_sim(nt, na) >= 0.85 else None
        if side:
            out[side].append({"name": p["name"], "type": p["type"], "reason": p["reason"]})
    return out if (out["home"] or out["away"]) else {}


def lineup_adjust(probs: dict, lu: dict | None) -> tuple[dict, str | None]:
    """Confirmed line-up: each regular starter left out trims that side's win chance by 3 % (max 15 %)."""
    if not probs or not lu or not lu.get("announced"):
        return probs, None
    mh, ma = len(lu.get("home_missing_regulars") or []), len(lu.get("away_missing_regulars") or [])
    if not mh and not ma:
        return probs, None
    p1, px, p2 = probs["p1"], probs["px"], probs["p2"]
    d1, d2 = p1 * min(0.15, 0.03 * mh), p2 * min(0.15, 0.03 * ma)
    p1, p2, px = p1 - d1 + d2 * 0.6, p2 - d2 + d1 * 0.6, px + (d1 + d2) * 0.4
    s_ = p1 + px + p2
    return dict(probs, p1=p1 / s_, px=px / s_, p2=p2 / s_), f"{mh} home and {ma} away regular starters left out"


OUT_WORDS = ("injur", " out", "miss", "doubt", "suspend", " ban", "ruled", "knock", "sideline", "absent", "unavailable", "fitness", "strain", "surgery")
BACK_WORDS = ("return", " fit", " back", "available", "recover", "boost")


def verify_claims(claims, items: list, inj: dict, fx: dict) -> tuple[list, list]:
    """Check every team-news claim the AI made against the actual articles: a claim is CONFIRMED only when
    at least MIN_SOURCES different websites mention that player (API-Football's injury list counts as one source).
    The AI's own count is never trusted."""
    confirmed, unconfirmed = [], []
    api_names = {side: {norm_team(p.get("name") or "") for p in (inj or {}).get(side, [])} for side in ("home", "away")}
    for c in claims if isinstance(claims, list) else []:
        if not isinstance(c, dict) or not c.get("player"):
            continue
        player = str(c["player"]).strip()
        last = norm_team(player).split(" ")[-1] if norm_team(player) else ""
        if len(last) < 3:
            continue
        kind = str(c.get("type") or c.get("status") or "").lower()
        words = BACK_WORDS if kind in ("back", "fit", "available", "returns") else OUT_WORDS
        sites = set()
        # an article counts only if it names the player AND talks about that kind of news (injury/ban or return)
        for it in items:
            text = norm_team(f"{it.get('title', '')} {it.get('snippet', '')}")
            if last in text.split(" ") and any(w in text for w in words):
                sites.add(it.get("site") or domain_of(it.get("url", "")))
        side = c.get("team") if c.get("team") in ("home", "away") else None
        if side and any(last in n.split(" ") for n in api_names.get(side, set())):
            sites.add("api-football (injury list)")
        row = {"player": player, "team": fx["home"] if side == "home" else fx["away"] if side == "away" else c.get("team"),
               "side": side, "status": c.get("type") or c.get("status") or "", "claim": str(c.get("claim", ""))[:200],
               "sources": sorted(sites), "n_sources": len(sites)}
        (confirmed if len(sites) >= MIN_SOURCES else unconfirmed).append(row)
    return confirmed, unconfirmed


def news_adjust_confirmed(probs: dict, confirmed: list) -> tuple[dict, str | None]:
    """Only CONFIRMED absences (3+ different sources) move the chances: 2.5 % of that side's win chance each, max 12 %."""
    out = [c for c in confirmed if str(c.get("status", "")).lower() in ("out", "missing", "injured", "suspended", "ruled out")]
    mh = sum(1 for c in out if c["side"] == "home")
    ma = sum(1 for c in out if c["side"] == "away")
    if not probs or (not mh and not ma):
        return probs, None
    p1, px, p2 = probs["p1"], probs["px"], probs["p2"]
    d1, d2 = p1 * min(0.12, 0.025 * mh), p2 * min(0.12, 0.025 * ma)
    p1, p2, px = p1 - d1 + d2 * 0.6, p2 - d2 + d1 * 0.6, px + (d1 + d2) * 0.4
    s_ = p1 + px + p2
    return dict(probs, p1=p1 / s_, px=px / s_, p2=p2 / s_), f"{mh} home and {ma} away absences confirmed by {MIN_SOURCES}+ sources"


def news_adjust(probs: dict, inj: dict) -> tuple[dict, str | None]:
    """Simple, transparent adjustment: each confirmed absentee trims that side's win chance by 2.5 % (max 12 %)."""
    if not probs or not inj:
        return probs, None
    mh = sum(1 for p in inj.get("home", []) if (p.get("type") or "").lower().startswith("missing"))
    ma = sum(1 for p in inj.get("away", []) if (p.get("type") or "").lower().startswith("missing"))
    if not mh and not ma:
        return probs, None
    p1, px, p2 = probs["p1"], probs["px"], probs["p2"]
    cut_h, cut_a = min(0.12, 0.025 * mh), min(0.12, 0.025 * ma)
    d1, d2 = p1 * cut_h, p2 * cut_a
    p1, p2 = p1 - d1 + d2 * 0.6, p2 - d2 + d1 * 0.6
    px = px + (d1 + d2) * 0.4
    s = p1 + px + p2
    adj = dict(probs, p1=p1 / s, px=px / s, p2=p2 / s)
    return adj, f"{mh} home and {ma} away players listed as missing"


def gemini_json(prompt: str, max_tokens: int = 1500) -> dict | None:
    """Free alternative: Google Gemini (free API key, no card). Research comes from the news search results in the prompt."""
    for model in GEMINI_MODELS:
        for attempt in range(2):
            try:
                r = _session.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                                  params={"key": GEMINI_API_KEY}, timeout=60,
                                  json={"contents": [{"role": "user", "parts": [{"text": prompt + "\n\nReturn ONLY valid, complete JSON."}]}],
                                        "generationConfig": {"maxOutputTokens": 8192, "temperature": 0.3,
                                                             "responseMimeType": "application/json"}})
            except Exception as exc:
                log.warning("Gemini call failed: %s", exc)
                continue
            if r.status_code in (500, 502, 503, 504) and attempt == 0:   # busy - wait a moment and retry once
                time.sleep(5)
                continue
            if r.status_code in (404, 429, 403, 500, 502, 503, 504):   # not usable / still busy - try the next model
                log.info("Gemini %s not usable (HTTP %s), trying next model", model, r.status_code)
                break
            if r.status_code != 200:
                log.warning("Gemini %s HTTP %s: %s", model, r.status_code, r.text[:200])
                return None
            parts = (r.json().get("candidates") or [{}])[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            m = re.search(r"\{.*\}", text, re.S)
            if m:
                try:
                    return json.loads(m.group(0))
                except json.JSONDecodeError:
                    log.info("Gemini returned incomplete JSON (attempt %d)", attempt + 1)
    return None


def claude_json(prompt: str, web_uses: int = 0, max_tokens: int = 1200) -> dict | None:
    """Ask the AI for a JSON answer. Claude (if a key is set) researches the web itself; otherwise free Gemini."""
    if not ANTHROPIC_API_KEY:
        if GEMINI_API_KEY:
            return gemini_json(prompt, max_tokens=max(max_tokens, 1500))
        return None
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        kw = {}
        if web_uses:
            kw["tools"] = [{"type": "web_search_20260318", "name": "web_search", "max_uses": web_uses}]
        msg = client.messages.create(model=ANTHROPIC_MODEL, max_tokens=max_tokens,
                                     messages=[{"role": "user", "content": prompt}], **kw)
        text, sources = "", []
        for b in msg.content:
            if getattr(b, "type", "") == "text":
                text += b.text
                for c in getattr(b, "citations", None) or []:
                    url = getattr(c, "url", None)
                    if url and url not in [x["url"] for x in sources]:
                        sources.append({"title": getattr(c, "title", "") or url, "url": url})
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        out = json.loads(m.group(0))
        if sources:
            out["sources"] = sources[:8]
        return out
    except Exception as exc:
        log.warning("Claude call failed: %s", exc)
        return None


def claude_insight(facts: dict) -> dict | None:
    research = "" if SEARCH_API_KEY else (
        "First search the web for the latest team news, injuries, suspensions and lineup news for this match, "
        "then use what you find together with the facts. ")
    prompt = (
        "You are a careful football betting-market analyst. " + research +
        "Write a short risk and market-movement summary. Do not invent injuries, results or statistics; "
        "list every player absence or return you read about in news_claims, citing the numbered NEWS items that say it; "
        "if you found nothing reliable, say so. Never promise an outcome.\n\n"
        "Reply with JSON only, no other text, using exactly these keys:\n"
        '{"headline": "max 12 words", "market_movement": "1-2 sentences", '
        '"team_news": "1-2 sentences, or \\"No confirmed team news.\\"", '
        '"news_claims": [{"player": "name", "team": "home|away", "type": "out|doubtful|suspended|back", '
        '"claim": "short", "sources": [numbers of the NEWS items that say it]}], '
        '"model_view": "1-2 sentences comparing the model with the market", '
        '"risks": ["2-4 short risk points"], "risk_level": "low|medium|high", '
        '"confidence": "low|medium|high"}\n\nFACTS:\n' + json.dumps(facts, ensure_ascii=False, default=str)
    )
    web = 0 if SEARCH_API_KEY or os.getenv("INSIGHT_WEB_SEARCH", "1") == "0" else 2
    return claude_json(prompt, web_uses=web, max_tokens=900)


def rule_insight(fx: dict) -> dict:
    """Used when no ANTHROPIC_API_KEY is set (or the call fails)."""
    drops = sorted(((v, k) for k, v in fx["max_drop_by_outcome"].items()), reverse=True)
    lbl = {"1": "home win", "x": "draw", "2": "away win"}
    mv = (f"The {lbl[drops[0][1]]} price has shortened by up to {drops[0][0]:.1f}% since opening."
          if drops and drops[0][0] >= 1 else "Prices are broadly stable since opening.")
    mp = fx.get("model") or {}
    view = (f"Model: home {mp['p1']*100:.0f}% / draw {mp['px']*100:.0f}% / away {mp['p2']*100:.0f}% vs market "
            f"{fx['market']['p1']*100:.0f}/{fx['market']['px']*100:.0f}/{fx['market']['p2']*100:.0f}."
            if mp.get("p1") is not None else "No statistical model for this league; market prices only.")
    risk = "high" if fx["book_count"] < 2 or not mp else "medium"
    return {"headline": f"{fx['home']} vs {fx['away']}: odds movement check", "market_movement": mv,
            "team_news": "No confirmed team news (news check not configured).", "model_view": view,
            "risks": ["Bookmaker prices can move quickly before kickoff.", "Statistical estimates are not certainties."],
            "risk_level": risk, "confidence": "low", "source": "rules"}


def build_insights(fixtures: list, now: datetime) -> dict:
    cache = read_json(INSIGHTS_FILE, {}) or {}
    news_cache = read_json(NEWS_FILE, {}) or {}
    live_ids = {f["id"] for f in fixtures}
    cache = {k: v for k, v in cache.items() if k in live_ids}
    ranked = sorted(fixtures, key=lambda f: f["max_drop"] + 100 * max(0.0, f.get("value_edge") or 0.0), reverse=True)
    for fx in ranked[:TOP_N]:
        prev = cache.get(fx["id"])
        moved = prev and abs((prev.get("snapshot_drop") or 0) - fx["max_drop"]) >= 2
        if prev and not moved and time.time() - prev.get("ts", 0) < INSIGHT_TTL_H * 3600:
            continue
        inj = injuries_for(fx)
        nkey = fx["id"]
        news = news_cache.get(nkey)
        if not news or time.time() - news.get("ts", 0) > NEWS_TTL_H * 3600:
            items = tavily_news(f"{fx['home']} vs {fx['away']} team news injuries suspensions")
            seen = {i["url"] for i in items}
            for extra in (tavily_news(f"{fx['home']} injury news", 6) + tavily_news(f"{fx['away']} injury news", 6)):
                if extra["url"] not in seen:
                    seen.add(extra["url"])
                    items.append(extra)
            news = {"ts": time.time(), "items": items[:20]}
            news_cache[nkey] = news
        adj, adj_note = news_adjust(fx.get("model"), inj)
        facts = {
            "match": f"{fx['home']} vs {fx['away']}", "league": fx["league"], "kickoff_wat": fx["kickoff_wat"],
            "odds_by_bookmaker": {b: {"opening": o["open"], "current": o["curr"], "drop_pct": o["drop"]} for b, o in fx["books"].items()},
            "market_fair_probabilities": fx["market"], "model_probabilities": fx.get("model"),
            "news_adjusted_probabilities": adj if adj_note else None, "adjustment_reason": adj_note,
            "value_edge_best_price": fx.get("value_edge"), "value_pick": fx.get("value_pick"),
            "clubelo": fx.get("clubelo"), "elo_model": fx.get("elo"), "form": fx.get("stats"),
            "injuries_api_football": inj or "not available",
            "NEWS": [{"n": i + 1, "site": n.get("site") or domain_of(n.get("url", "")), "title": n["title"],
                      "snippet": n["snippet"], "date": n["date"]} for i, n in enumerate(news["items"])],
        }
        facts.pop("news_adjusted_probabilities", None)
        facts.pop("adjustment_reason", None)
        ins = claude_insight(facts) or rule_insight(fx)
        confirmed, unconfirmed = verify_claims(ins.pop("news_claims", None), news["items"], inj, fx)
        adj, adj_note = news_adjust_confirmed(fx.get("model"), confirmed)
        if confirmed or unconfirmed:
            parts = []
            if confirmed:
                parts.append("Confirmed by " + str(MIN_SOURCES) + "+ sources: " + "; ".join(
                    f"{c['player']} ({c['team']}) {c['status']}".strip() for c in confirmed) + ".")
            if unconfirmed:
                parts.append("Unconfirmed, not used: " + "; ".join(
                    f"{c['player']} ({c['team']}) {c['status']} – {c['n_sources']} source{'s' if c['n_sources'] != 1 else ''}".strip()
                    for c in unconfirmed) + ".")
            ins["team_news"] = " ".join(parts)
        elif ins.get("source") != "rules":
            ins["team_news"] = "No team news confirmed by " + str(MIN_SOURCES) + " or more different sources."
        ins.setdefault("source", "claude" if ANTHROPIC_API_KEY else ("gemini" if GEMINI_API_KEY else "rules"))
        cache[fx["id"]] = {"ts": time.time(), "generated_wat": fmt_wat(now) + " WAT", "snapshot_drop": fx["max_drop"],
                           "insight": ins, "injuries": inj or None,
                           "news_confirmed": confirmed, "news_unconfirmed": unconfirmed,
                           "news": [{"title": n["title"], "url": n["url"], "date": n["date"],
                                     "site": n.get("site") or domain_of(n.get("url", ""))} for n in news["items"]],
                           "news_adjusted": {k: clean_num(v) for k, v in adj.items()} if adj_note else None,
                           "adjustment_reason": adj_note}
        log.info("Insight: %s vs %s (%s)", fx["home"], fx["away"], ins.get("source"))
    cutoff = time.time() - 3 * 86400
    write_json(NEWS_FILE, {k: v for k, v in news_cache.items() if v.get("ts", 0) > cutoff})
    write_json(INSIGHTS_FILE, cache)
    return cache


def _matrix(lh: float, la: float, rho: float = -0.06, maxg: int = 10) -> np.ndarray:
    return score_matrix(lh, la, rho, maxg)


def extra_market_probs(goals: dict, fin: dict, books: dict, w_model: float) -> dict:
    """Chances for the extra markets (other goal lines, team goals, +-1.5 handicaps, odd/even).
    The AI's expected score is first scaled so its Over 2.5 chance equals the final Over 2.5 chance, then each market
    is read off the score grid and blended with the bookmakers' fair price for that market (when both sides are listed)."""
    lh, la = float(goals["xg_home"]), float(goals["xg_away"])
    if lh <= 0 or la <= 0:
        return {}
    target = fin.get("o25")
    tot = np.add.outer(np.arange(11), np.arange(11))
    k = 1.0
    if target:
        lo, hi = 0.3, 3.0
        for _ in range(30):                   # find the scale that reproduces the final Over 2.5 chance
            k = (lo + hi) / 2
            if _matrix(lh * k, la * k)[tot >= 3].sum() < target:
                lo = k
            else:
                hi = k
    m = _matrix(lh * k, la * k)
    h = np.arange(11)[:, None] + np.zeros((1, 11), dtype=int)
    a = np.zeros((11, 1), dtype=int) + np.arange(11)[None, :]
    P = lambda mask: float(m[mask].sum())
    mp = {"O15": P(tot >= 2), "O35": P(tot >= 4), "O45": P(tot >= 5),
          "HO05": P(h >= 1), "HO15": P(h >= 2), "HO25": P(h >= 3), "AO05": P(a >= 1), "AO15": P(a >= 2), "AO25": P(a >= 3),
          "H-1.5": P(h - a >= 2), "A-1.5": P(a - h >= 2), "ODD": P(tot % 2 == 1)}
    pairs = {"O15": "U15", "O35": "U35", "O45": "U45", "HO05": "HU05", "HO15": "HU15", "HO25": "HU25", "AO05": "AU05",
             "AO15": "AU15", "AO25": "AU25", "H-1.5": "A+1.5", "A-1.5": "H+1.5", "ODD": "EVEN"}
    out = {}
    for a_key, b_key in pairs.items():
        pm = mp[a_key]
        fair = []
        for bk in books.values():
            ex = bk.get("extra") or {}
            if ex.get(a_key) and ex.get(b_key):
                fair.append((1 / ex[a_key]) / (1 / ex[a_key] + 1 / ex[b_key]))
        p = w_model * pm + (1 - w_model) * (sum(fair) / len(fair)) if fair else pm
        p = min(0.995, max(0.005, p))
        out["x_" + a_key], out["x_" + b_key] = round(p, 4), round(1 - p, 4)
    return out


BLEND_FILE = DATA / "blend_weights.json"
BLEND_MIN_MATCHES = 300


def learn_blend_weights(history: dict) -> dict:
    """How much to trust the AI versus the bookmakers, learned from the AI's own live results.
    Starts at 50/50; once 300+ tracked matches have finished, the share that would have given the lowest error
    is used (moved gradually, at most 0.1 per update, and never below 0.2 or above 0.8)."""
    cur = read_json(BLEND_FILE, {}) or {}
    w = {k: float(cur.get(k, 0.5)) for k in ("1x2", "o25", "btts")}
    rows = []
    for r in history.values():
        if r.get("status") != "resolved" or not r.get("pred_json") or not r.get("market_json"):
            continue
        try:
            pr = (json.loads(r["pred_json"]) or {}).get("blend")
            mk = json.loads(r["market_json"]) or {}
            gh, ga = int(r["goals_h"]), int(r["goals_a"])
        except (ValueError, TypeError):
            continue
        if pr and mk.get("p1") is not None:
            rows.append((pr, mk, gh, ga))
    info = {"n": len(rows), "weights": w}
    if len(rows) >= BLEND_MIN_MATCHES:
        grid = [i / 10 for i in range(2, 9)]
        for key in ("1x2", "o25", "btts"):
            best, bb = None, None
            for g in grid:
                errs = []
                for pr, mk, gh, ga in rows:
                    if key == "1x2":
                        y = [gh > ga, gh == ga, gh < ga]
                        p = [g * pr[k] + (1 - g) * mk[k] for k in ("p1", "px", "p2")]
                        errs.append(sum((pi - yi) ** 2 for pi, yi in zip(p, y)))
                    else:
                        if mk.get(key) is None:
                            continue
                        y = (gh + ga >= 3) if key == "o25" else (gh > 0 and ga > 0)
                        errs.append((g * pr[key] + (1 - g) * mk[key] - y) ** 2)
                if len(errs) >= BLEND_MIN_MATCHES and (bb is None or sum(errs) / len(errs) < bb):
                    best, bb = g, sum(errs) / len(errs)
            if best is not None:
                w[key] = round(max(0.2, min(0.8, w[key] + max(-0.1, min(0.1, best - w[key])))), 2)
        info["weights"] = w
        log.info("Blend weights learned from %d live matches: %s", len(rows), w)
    write_json(BLEND_FILE, info["weights"])
    return w


def write_live_base(fixtures: list, now: datetime) -> None:
    """Pre-match AI numbers for matches starting in the next 30 hours, kept until 4 hours after kickoff,
    so live.php on your hosting can follow them in play (the bookmaker lists drop a match once it starts)."""
    f_ = DATA / "live_base.json"
    base = read_json(f_, {}) or {}
    ts = now.timestamp()
    base = {k: v for k, v in base.items() if v.get("kickoff", 0) > ts - 4 * 3600}
    for fx in fixtures:
        if fx["kickoff"] > ts + 30 * 3600:
            continue
        mo = fx.get("model") or {}
        base[fx["id"]] = {"id": fx["id"], "home": fx["home"], "away": fx["away"], "league": fx.get("league"),
                          "country": fx.get("country"), "kickoff": fx["kickoff"], "kickoff_wat": fx.get("kickoff_wat"),
                          "model": {k: mo.get(k) for k in ("p1", "px", "p2", "o25", "btts")} if mo else None,
                          "market": fx.get("market"), "goals": fx.get("goals"),
                          "market_goals": fx.get("market_goals")}
    write_json(f_, base)
    write_json(DEPLOY / "live_base.json", {"updated": now.isoformat(timespec="minutes"), "fixtures": list(base.values())})


def write_manifest():
    """List of files (with checksums) that update.php on your hosting downloads from the 'site' branch."""
    files = {}
    for p in sorted(DEPLOY.rglob("*")):
        if p.is_file() and p.name not in ("manifest.json", "chat-config.php"):
            files[p.relative_to(DEPLOY).as_posix()] = hashlib.sha1(p.read_bytes()).hexdigest()
    write_json(DEPLOY / "manifest.json", {"generated": now_utc().isoformat(timespec="seconds"), "files": files})


def write_chat_files():
    """Copies the analyst chat (and the Bet9ja hosting reader) into deploy/; the API key goes only into
    chat-config.php on your hosting - it is never committed to GitHub."""
    for name in ("chat.php", "bet9ja_feed.php", "ticket.php", "ticket_lib.php", "live.php"):
        src = ROOT / "host" / name
        if src.exists():
            (DEPLOY / name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    pw = os.getenv("CHAT_PASSWORD", "").strip()
    if (ANTHROPIC_API_KEY or GEMINI_API_KEY) and pw:
        def q(v):
            return "'" + str(v).replace("\\", "\\\\").replace("'", "\\'") + "'"
        cfg = ("<?php\n// Written automatically by the GitHub workflow. Do not share.\nreturn [\n"
               f"  'api_key' => {q(ANTHROPIC_API_KEY)},\n  'gemini_key' => {q(GEMINI_API_KEY)},\n"
               f"  'gemini_models' => {q(','.join(GEMINI_MODELS))},\n  'search_key' => {q(SEARCH_API_KEY)},\n"
        f"  'pitch_key' => {q(os.getenv('PITCHAPI_KEY', ''))},\n"
               f"  'password' => {q(pw)},\n  'model' => {q(os.getenv('CHAT_MODEL', ANTHROPIC_MODEL))},\n];\n")
        (DEPLOY / "chat-config.php").write_text(cfg, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    now = now_utc()
    dates, wend = window(now)
    log.info("Run at %s WAT - window %s", fmt_wat(now), ", ".join(dates))

    status = run_bookmakers(now)
    if not any(s.get("status") == "ok" for s in status.values()):
        log.error("No bookmaker could be read this hour.")

    clusters = cluster_fixtures(now)
    log.info("Fixtures across bookmakers: %d", len(clusters))

    # statistics + models
    try:
        fd = download_football_data(seasons=2, refresh_hours=12)
        try:
            espn = update_history(max_days=20, budget_s=150)
            settle = pd.concat([fd, frame_for_model(espn, fd, all_leagues=True)], ignore_index=True)
            fd = combined_history(fd, espn)
        except Exception as exc:
            log.warning("ESPN history unavailable: %s", exc)
            espn, settle = pd.DataFrame(), fd
        try:
            fd = attach_xg(fd, pitch_history(budget_s=150))
        except Exception as exc:
            log.warning("PitchAPI xG unavailable: %s", exc)
        fb = build_state(fd)
    except Exception as exc:
        log.warning("Team statistics unavailable this run: %s", exc)
        fd, fb, espn, settle = pd.DataFrame(), None, pd.DataFrame(), pd.DataFrame()
    clubelo = fetch_clubelo()
    clubelo_norm = {norm_team(k): (k, v) for k, v in clubelo.items() if not k.startswith("_")}
    bundle, online = load_models()
    if bundle is None:
        log.warning("No trained model yet - run cloud_train.py (the workflow does this automatically).")
    stats = read_json(STATS_FILE, {}) or {}
    w_online = online_weight(stats)
    history = load_history()
    active_after = pd.Timestamp((now - timedelta(days=400)).replace(tzinfo=None))

    try:
        lineups = lineups_for(clusters, espn, now) if fb is not None else {}
    except Exception as exc:
        log.warning("Line-up check failed: %s", exc)
        lineups = {}

    global BW
    BW = learn_blend_weights(history)
    try:
        sharp_events = sa_oddsapi.fetch()
    except Exception as exc:
        log.warning("Sharp prices unavailable: %s", exc)
        sharp_events = []

    # which competition each club played in most recently (used to rescue near-miss names)
    team_comp, learned, n_rescued, unmatched = {}, load_learned(), 0, []
    if fb is not None and not fd.empty:
        for c_, h_, a_, code_ in zip(fd["country"], fd["home"], fd["away"], fd["code"]):
            team_comp[(c_, h_)] = code_
            team_comp[(c_, a_)] = code_
    match_fixture_to_teams._learned = learned

    fixtures = []
    for c in clusters:
        books, market = {}, np.zeros(3)
        over_sum, best = 0.0, {}
        for b, m in c["books"].items():
            (p1, px, p2), over = devig(m["curr"]["1"], m["curr"]["x"], m["curr"]["2"])
            market += (p1, px, p2)
            over_sum += over
            books[b] = {"open": m["open"], "curr": m["curr"], "drop": m["drop"], "max_drop": m["max_drop"],
                        "extra": m.get("extra", {}), "eid": m.get("id")}
            for k in ("1", "x", "2"):
                if k not in best or m["curr"][k] > best[k]["odd"]:
                    best[k] = {"odd": m["curr"][k], "book": b}
        n = len(c["books"])
        market /= n
        mkt = {"p1": float(market[0]), "px": float(market[1]), "p2": float(market[2])}
        max_by_out = {k: max(bk["drop"][k] for bk in books.values()) for k in ("1", "x", "2")}
        ko_dt = datetime.fromtimestamp(c["kickoff"], UTC)
        fx = {"id": c["id"], "home": c["home"], "away": c["away"], "league": c["league"], "country": c["country"],
              "kickoff": c["kickoff"], "kickoff_wat": fmt_wat(ko_dt), "date_wat": ko_dt.astimezone(WAT).date().isoformat(),
              "time_wat": fmt_wat(ko_dt, "%H:%M"), "books": books, "book_count": n, "best": best,
              "market": {k: round(v, 4) for k, v in mkt.items()}, "max_drop_by_outcome": max_by_out,
              "max_drop": max(0.0, max(max_by_out.values())),
              "sharp_books": sum(1 for bk in books.values() if bk["max_drop"] >= DROP_THRESHOLD)}
        fx["has_drop"] = fx["max_drop"] >= DROP_THRESHOLD

        # ClubElo (display + LLM context)
        ce = {}
        for side in ("home", "away"):
            nm = norm_team(fx[side])
            hit = clubelo_norm.get(nm)
            if not hit and not is_special_side(fx[side]):
                cand = max(clubelo_norm.items(), key=lambda kv: name_sim(nm, kv[0]), default=None)
                if cand and name_sim(nm, cand[0]) >= 0.9:
                    hit = cand[1]
            ce[side] = hit[1]["elo"] if hit else None
        fx["clubelo"] = ce if any(ce.values()) else None

        def pair_prob(a, b):
            vals = []
            for bk in books.values():
                ex = bk.get("extra") or {}
                if ex.get(a) and ex.get(b):
                    vals.append((1 / ex[a]) / (1 / ex[a] + 1 / ex[b]))
            return sum(vals) / len(vals) if vals else None
        mo25, mgg = pair_prob("O25", "U25"), pair_prob("GG", "NG")

        # statistics + model
        special = is_special_side(f"{fx['league']} {fx['country']}")   # women / youth / reserve competitions
        match = match_fixture_to_teams(fb, fx["home"], fx["away"], active_after, fx.get("country")) if fb and not special else None
        if not match and fb and not special:
            match = rescue_match(fb, fx["home"], fx["away"], team_comp, learned, active_after, fx.get("country"))
            if match:
                n_rescued += 1
        if not match and fb and not special and len(unmatched) < 300:
            unmatched.append(f"{fx['home']} vs {fx['away']} ({fx.get('country')} · {fx['league']})")
        if match:
            hk, ak = team_key(match["country"], match["home"]), team_key(match["country"], match["away"])
            x = fb.features(hk, ak, code=team_comp.get((match["country"], match["home"])),
                            when=pd.Timestamp(datetime.fromtimestamp(fx["kickoff"], WAT).date()))
            x.update({"mkt_p1": mkt["p1"], "mkt_px": mkt["px"], "mkt_p2": mkt["p2"], "mkt_overround": over_sum / n,
                      "mkt_o25": mo25 if mo25 is not None else np.nan})
            preds = predict(bundle, online, x, w_online) if bundle else {}
            l10h, l10a = list(fb.last10[hk]), list(fb.last10[ak])
            fx["stats"] = {
                "matched_as": f"{match['home']} vs {match['away']} ({match['country']})",
                "home_form": fb.form(hk), "away_form": fb.form(ak),
                "home_gf5": clean_num(x["h_gf5"], 2), "home_ga5": clean_num(x["h_ga5"], 2),
                "home_gf10": clean_num(x["h_gf10"], 2), "home_ga10": clean_num(x["h_ga10"], 2),
                "home_home_gf5": clean_num(x["h_home_gf5"], 2), "home_home_ga5": clean_num(x["h_home_ga5"], 2),
                "away_gf5": clean_num(x["a_gf5"], 2), "away_ga5": clean_num(x["a_ga5"], 2),
                "away_gf10": clean_num(x["a_gf10"], 2), "away_ga10": clean_num(x["a_ga10"], 2),
                "away_away_gf5": clean_num(x["a_away_gf5"], 2), "away_away_ga5": clean_num(x["a_away_ga5"], 2),
                "home_sot_ratio": clean_num(x["h_sot_ratio10"], 2), "away_sot_ratio": clean_num(x["a_sot_ratio10"], 2),
                "home_o25": clean_num(x["h_o25_10"], 2), "away_o25": clean_num(x["a_o25_10"], 2),
                "home_btts": clean_num(x["h_btts10"], 2), "away_btts": clean_num(x["a_btts10"], 2),
                "h2h": fb.h2h_summary(hk, ak), "games_home": len(l10h), "games_away": len(l10a),
            }
            fx["elo"] = {"home": round(x["elo_home"]), "away": round(x["elo_away"])}
            fx["stats"].update({"home_xg10": clean_num(x.get("h_xg10"), 2), "home_xga10": clean_num(x.get("h_xga10"), 2),
                                "away_xg10": clean_num(x.get("a_xg10"), 2), "away_xga10": clean_num(x.get("a_xga10"), 2)})
            if preds.get("goals"):
                fx["goals"] = preds["goals"]
            if preds.get("blend"):
                fx["model"] = {k: round(v, 4) for k, v in preds["blend"].items()}
                fx["model_parts"] = {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in preds.items()
                                     if k in ("xgb", "online")}
                # pending row for learning (last pre-kickoff snapshot wins)
                history[c["id"]] = {
                    "fixture_id": c["id"], "kickoff": c["kickoff"], "home": fx["home"], "away": fx["away"],
                    "league": fx["league"], "status": "pending",
                    "x_json": json.dumps(to_online(x, bundle["medians"])),
                    "pred_json": json.dumps(preds), "market_json": json.dumps(dict(mkt, o25=mo25, btts=mgg))}
        if not fx.get("model"):
            fx["model"] = None
            fx["model_source"] = "market-only"
        else:
            fx["model_source"] = "xgboost+online"
        # Final probabilities = 50 % model + 50 % bookmakers' fair prices (for every market that has prices).
        # This keeps picks realistic where the model is badly calibrated (e.g. goals in very one-sided games).
        if fx["model"]:
            fx["market_goals"] = {"o25": clean_num(mo25, 4), "btts": clean_num(mgg, 4)}
            mdl = fx["model"]
            w1, wo, wb = BW["1x2"], BW["o25"], BW["btts"]      # share given to the AI (rest = bookmakers)
            # where a sharp bookmaker (Pinnacle / Betfair exchange) prices the match, its view replaces the
            # average of the Nigerian bookmakers as the "market" half - it is the most accurate price available
            sh = sa_oddsapi.match(sharp_events, fx["home"], fx["away"], fx["kickoff"]) if sharp_events else None
            ref = mkt
            if sh:
                fx["sharp"] = {"book": sh["book"], "p1": round(sh["p1"], 4), "px": round(sh["px"], 4), "p2": round(sh["p2"], 4),
                               "o25": round(sh["o25"], 4) if sh.get("o25") else None, "odds": sh["odds"]}
                ref = {"p1": sh["p1"], "px": sh["px"], "p2": sh["p2"]}
                if sh.get("o25"):
                    mo25 = sh["o25"]
            fin = {k: w1 * mdl[k] + (1 - w1) * ref[k] for k in ("p1", "px", "p2")}
            fin["o25"] = wo * mdl["o25"] + (1 - wo) * mo25 if mo25 is not None else mdl["o25"]
            fin["btts"] = wb * mdl["btts"] + (1 - wb) * mgg if mgg is not None else mdl["btts"]
            fx["model_only"] = mdl
            lu = lineups.get(c["id"])
            if lu:
                fx["lineup"] = lu
                fin, note = lineup_adjust(fin, lu)
                if note:
                    fx["lineup_note"] = note
            fx["model"] = {k: round(v, 4) for k, v in fin.items()}
            if fx.get("goals"):
                try:
                    fx["model"].update(extra_market_probs(fx["goals"], fin, books, BW["o25"]))
                except Exception as exc:
                    log.debug("extra markets failed: %s", exc)
        # value edge vs best available price
        probs = fx["model"] or {"p1": mkt["p1"], "px": mkt["px"], "p2": mkt["p2"]}
        edges = {k: probs[pk] * best[k]["odd"] - 1 for k, pk in (("1", "p1"), ("x", "px"), ("2", "p2"))}
        vk = max(edges, key=edges.get)
        fx["edges"] = {k: round(v, 4) for k, v in edges.items()}
        fx["value_edge"] = round(edges[vk], 4) if fx["model"] else None
        fx["value_pick"] = vk if fx["model"] and edges[vk] >= 0.03 and probs[{"1": "p1", "x": "px", "2": "p2"}[vk]] >= 0.2 else None
        if c["id"] in lineups and "lineup" not in fx:
            fx["lineup"] = lineups[c["id"]]
        fixtures.append(fx)

    write_json(LEARNED_FILE, learned)
    write_json(DATA / "unmatched_fixtures.json", {"updated": now.isoformat(timespec="minutes"), "rescued_now": n_rescued,
                                                  "learned_names": len(learned), "unmatched": unmatched})
    write_json(DEPLOY / "name_check.json", {"rescued_now": n_rescued, "learned_names": len(learned), "unmatched_count": len(unmatched),
                                           "unmatched": unmatched[:60]})
    log.info("Team names: %d rescued by competition, %d learned names, %d fixtures without stats", n_rescued, len(learned), len(unmatched))

    # learning from finished matches
    learned = resolve_and_learn(history, online, settle, now, stats)
    if online is not None:
        with open(MODELS / "online_model.pkl", "wb") as fh:
            pickle.dump(online, fh)
    save_history(history, now)
    summarise_live(stats, online, learned, now)
    stats["online_weight"] = w_online
    stats["updated_wat"] = fmt_wat(now) + " WAT"
    write_json(STATS_FILE, stats, compact=False)
    log.info("Online learning: %d finished matches learned this run", learned)

    insights = build_insights(fixtures, now)

    # Best picks, tickets, AI briefing (with its own web research) and track record
    import tickets as tk
    def briefing_fn(prompt):
        if ANTHROPIC_API_KEY:
            return claude_json(
                "Before answering, research the web yourself: latest news, injuries and form for the matches named in the "
                "facts (and any notable fixtures in the next 3 days). Use what you find. " + prompt, web_uses=5, max_tokens=1800)
        # Gemini: the research is done here with the news search API, then given to the AI to read
        research = []
        if SEARCH_API_KEY:
            ranked = sorted([f for f in fixtures if f.get("model")], key=lambda f: -(f["max_drop"] + 100 * max(0, f.get("value_edge") or 0)))
            for f in ranked[:5]:
                items = tavily_news(f"{f['home']} vs {f['away']} team news injuries preview")
                research.append({"match": f"{f['home']} vs {f['away']}", "news": items[:4]})
        out = claude_json("Recent news found by web research (use it, quote nothing you cannot see here): "
                          + json.dumps(research, ensure_ascii=False) + "\n\n" + prompt, max_tokens=1800)
        if out and research:
            out["sources"] = [{"title": n["title"], "url": n["url"]} for r in research for n in r["news"]][:8]
        return out
    briefing_fn = briefing_fn if AI_ON else None
    tickets_out, track = tk.build_all(fixtures, history, stats, now, briefing_fn,
                                      (lambda pr: claude_json(pr, max_tokens=1200)) if AI_ON else None)

    # ---- deploy files ----
    fixtures.sort(key=lambda f: f["kickoff"])
    meta = {"last_updated_wat": fmt_wat(now) + " WAT", "last_updated_utc": now.isoformat(timespec="seconds"), "blend": BW,
            "window_dates": dates, "drop_threshold_pct": DROP_THRESHOLD, "books": BOOKS, "book_status": status,
            "fixtures": len(fixtures), "with_model": sum(1 for f in fixtures if f["model"]),
            "dropping": sum(1 for f in fixtures if f["has_drop"])}
    write_json(DEPLOY / "odds.json", {"meta": meta, "fixtures": fixtures})
    write_live_base(fixtures, now)
    write_json(DEPLOY / "analysis.json", {"meta": {"last_updated_wat": meta["last_updated_wat"], "model": ANTHROPIC_MODEL if ANTHROPIC_API_KEY else ("gemini" if GEMINI_API_KEY else "rules"),
                                                   "news": bool(SEARCH_API_KEY), "injuries": bool(API_FOOTBALL_KEY)},
                                          "insights": {k: {kk: vv for kk, vv in v.items() if kk not in ("ts", "snapshot_drop")} for k, v in insights.items()}})
    write_json(DEPLOY / "tickets.json", dict(tickets_out, meta={"last_updated_wat": meta["last_updated_wat"],
                                                                "books": BOOKS}))
    write_json(DEPLOY / "track_record.json", dict(track, meta={"last_updated_wat": meta["last_updated_wat"]}))
    write_chat_files()
    perf = read_json(DATA / "market_perf.json", {}) or {}
    write_json(DEPLOY / "market_perf_public.json", {"markets": perf.get("markets", {}), "updated": perf.get("updated")})
    public_stats = {k: v for k, v in stats.items() if k != "live"}
    public_stats["live"] = {k: v for k, v in (stats.get("live") or {}).items() if k != "records"}
    write_json(DEPLOY / "model_stats.json", public_stats)
    if (ROOT / "index.html").exists():
        (DEPLOY / "index.html").write_text((ROOT / "index.html").read_text(encoding="utf-8"), encoding="utf-8")
    (DEPLOY / ".htaccess").write_text(
        "# Serve fresh data files (no caching)\n"
        "DirectoryIndex index.html\n"
        "<FilesMatch \"^(chat-memory\\.json|chat-config\\.php|\\.update-state\\.json)$\">\n"
        "  <IfModule mod_authz_core.c>\n    Require all denied\n  </IfModule>\n"
        "</FilesMatch>\n"
        "<IfModule mod_headers.c>\n"
        "  <FilesMatch \"\\.(json|html)$\">\n"
        "    Header set Cache-Control \"no-cache, no-store, must-revalidate\"\n"
        "  </FilesMatch>\n"
        "</IfModule>\n", encoding="utf-8")
    write_manifest()
    log.info("Done: %d fixtures (%d with model, %d dropping)", meta["fixtures"], meta["with_model"], meta["dropping"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
