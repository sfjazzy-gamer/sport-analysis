"""
tickets.py - Best Picks, multi-selection tickets (about 2.00 and about 10.00 total odds per bookmaker),
an AI briefing, and the track record (every logged ticket and prediction checked against real results).

Probabilities come from the AI model (XGBoost + online learner). Ticket win chance = product of the
leg probabilities (legs are always from different matches). Every number is an estimate.
"""

from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime

from sa_core import DATA, WAT, log, read_json, write_json

TICKETS_LOG = DATA / "tickets_log.json"
BRIEFING_FILE = DATA / "briefing_cache.json"

MARKETS = {
    # key: (label, probability from model dict, how to settle from goals)
    "1": ("Home win", lambda m: m["p1"], lambda h, a: h > a),
    "x": ("Draw", lambda m: m["px"], lambda h, a: h == a),
    "2": ("Away win", lambda m: m["p2"], lambda h, a: a > h),
    "1X": ("Home or draw (1X)", lambda m: m["p1"] + m["px"], lambda h, a: h >= a),
    "X2": ("Draw or away (X2)", lambda m: m["px"] + m["p2"], lambda h, a: a >= h),
    "12": ("Home or away (12)", lambda m: m["p1"] + m["p2"], lambda h, a: h != a),
    "O25": ("Over 2.5 goals", lambda m: m["o25"], lambda h, a: h + a >= 3),
    "U25": ("Under 2.5 goals", lambda m: 1 - m["o25"], lambda h, a: h + a <= 2),
    "GG": ("Both teams score (GG)", lambda m: m["btts"], lambda h, a: h > 0 and a > 0),
    "NG": ("Not both score (NG)", lambda m: 1 - m["btts"], lambda h, a: h == 0 or a == 0),
}
TARGETS = {"2": {"lo": 1.85, "hi": 2.30, "min_p": 0.55, "legs": (2, 4), "reuse": 2},
           "10": {"lo": 8.5, "hi": 12.5, "min_p": 0.42, "legs": (3, 7), "reuse": 3}}
BOOKS_ORDER = ["sportybet", "bet9ja", "betking", "betano"]


def book_odds(bk: dict, mk: str):
    if mk in ("1", "x", "2"):
        return bk["curr"].get(mk)
    return (bk.get("extra") or {}).get(mk)


def selections(fixtures: list, book: str, now: float, min_p: float) -> list:
    out = []
    for f in fixtures:
        m, bk = f.get("model"), f["books"].get(book)
        if not m or not bk or f["kickoff"] < now + 30 * 60:
            continue
        per = []
        for mk, (label, pf, _) in MARKETS.items():
            o = book_odds(bk, mk)
            if not o or not (1.12 <= o <= 4.0):
                continue
            p = pf(m)
            if p < min_p:
                continue
            ev = p * o - 1
            if ev < -0.06:                    # far worse than fair - skip
                continue
            drop = (bk.get("drop") or {}).get(mk, 0) if mk in ("1", "x", "2") else 0
            per.append({"fixture_id": f["id"], "match": f"{f['home']} vs {f['away']}", "league": f["league"],
                        "kickoff": f["kickoff"], "kickoff_wat": f["kickoff_wat"], "market": mk, "label": label,
                        "odds": o, "prob": round(p, 4), "ev": round(ev, 4), "drop": drop})
        per.sort(key=lambda s: (s["ev"], s["prob"]), reverse=True)
        out.extend(per[:2])                   # at most the 2 best options per match
    out.sort(key=lambda s: (s["ev"] + 0.3 * s["prob"]), reverse=True)
    return out[:70]


def build_for_target(cands: list, cfg: dict, n: int = 10) -> list:
    lo, hi = math.log(cfg["lo"]), math.log(cfg["hi"])
    min_legs, max_legs = cfg["legs"]
    beam = [((), 0.0, 0.0, frozenset())]     # (indexes, sum log odds, sum log(p*o), fixtures)
    done = []
    for depth in range(1, max_legs + 1):
        nxt = []
        for idx, lo_sum, ev_sum, used in beam:
            start = idx[-1] + 1 if idx else 0
            for j in range(start, len(cands)):
                c = cands[j]
                if c["fixture_id"] in used:
                    continue
                lo2 = lo_sum + math.log(c["odds"])
                if lo2 > hi:
                    continue
                st = (idx + (j,), lo2, ev_sum + math.log(c["prob"] * c["odds"]), used | {c["fixture_id"]})
                if lo2 >= lo and depth >= min_legs:
                    done.append(st)
                elif depth < max_legs:
                    nxt.append(st)
        nxt.sort(key=lambda s: s[2] + 0.15 * s[1], reverse=True)
        beam = nxt[:300]
        if not beam:
            break
    done.sort(key=lambda s: (s[2], -len(s[0])), reverse=True)
    picked, use = [], {}
    for idx, lo_sum, ev_sum, used in done:
        if any(use.get(fid, 0) >= cfg["reuse"] for fid in used):
            continue
        if any(len(used & set(p["fixtures"])) > len(used) / 2 for p in picked):
            continue
        legs = [cands[i] for i in idx]
        win = math.prod(l["prob"] for l in legs)
        total = math.prod(l["odds"] for l in legs)
        picked.append({"legs": legs, "total_odds": round(total, 2), "win_prob": round(win, 4),
                       "ev": round(win * total - 1, 4), "fixtures": sorted(used),
                       "first_kickoff_wat": min(l["kickoff_wat"] for l in legs)})
        for fid in used:
            use[fid] = use.get(fid, 0) + 1
        if len(picked) >= n:
            break
    for p in picked:
        p.pop("fixtures")
    return picked


def best_picks(fixtures: list, now: float, n: int = 10) -> list:
    """Strongest single selections across all bookmakers (best available price)."""
    rows = []
    for f in fixtures:
        m = f.get("model")
        if not m or f["kickoff"] < now + 30 * 60:
            continue
        opts = []
        for mk, (label, pf, _) in MARKETS.items():
            prices = [(book_odds(bk, mk), b) for b, bk in f["books"].items() if book_odds(bk, mk)]
            if not prices:
                continue
            o, b = max(prices)
            p = pf(m)
            if p < 0.55 or o < 1.2:
                continue
            opts.append((p * o - 1, p, mk, label, o, b))
        if not opts:
            continue
        ev, p, mk, label, o, b = max(opts, key=lambda t: t[0] + 0.5 * t[1])
        if ev < -0.02:
            continue
        st = f.get("stats") or {}
        why = []
        if st.get("home_form"):
            why.append(f"form {st['home_form']} vs {st['away_form']}")
        if st.get("h2h"):
            h = st["h2h"]
            why.append(f"H2H {h['home_w']}W-{h['draw']}D-{h['away_w']}L, {h['avg_goals']} goals avg")
        if mk in ("O25", "GG") and st.get("home_o25") is not None:
            why.append(f"recent O2.5 {round((st['home_o25'] or 0) * 100)}% / {round((st['away_o25'] or 0) * 100)}%")
        if f.get("has_drop"):
            why.append(f"odds dropping {f['max_drop']:.1f}% at {f['sharp_books']} bookmaker(s)")
        rows.append({"fixture_id": f["id"], "match": f"{f['home']} vs {f['away']}", "league": f["league"],
                     "kickoff_wat": f["kickoff_wat"], "market": mk, "label": label, "prob": round(p, 4),
                     "best_odds": o, "book": b, "ev": round(ev, 4), "fair_odds": round(1 / p, 2),
                     "reason": "; ".join(why) or "model and market agree"})
    rows.sort(key=lambda r: (r["ev"] + 0.5 * r["prob"]), reverse=True)
    return rows[:n]


# ---------------------------------------------------------------------------
# Track record
# ---------------------------------------------------------------------------
def settle_leg(leg: dict, results: dict):
    r = results.get(leg["fixture_id"])
    if not r:
        return None
    return bool(MARKETS[leg["market"]][2](r[0], r[1]))


def update_track_record(tickets_now: dict, history: dict, now: datetime) -> dict:
    results = {fid: (int(r["goals_h"]), int(r["goals_a"])) for fid, r in history.items()
               if r.get("status") == "resolved" and str(r.get("goals_h", "")).strip() != ""}
    voided = {fid for fid, r in history.items() if r.get("status") == "void"}
    logd = read_json(TICKETS_LOG, {"days": {}}) or {"days": {}}
    today = now.astimezone(WAT).date().isoformat()
    if today not in logd["days"] and tickets_now:
        # the first slate of each day is the one that is tracked
        logd["days"][today] = {"logged_at": now.isoformat(timespec="minutes"), "tickets": tickets_now}
    summary = {}
    for day, entry in logd["days"].items():
        for book, by_t in entry["tickets"].items():
            for target, tlist in by_t.items():
                for t in tlist:
                    if t.get("status") in ("won", "lost", "void"):
                        pass
                    else:
                        states = []
                        for leg in t["legs"]:
                            if leg["fixture_id"] in voided:
                                states.append("void")
                            else:
                                s = settle_leg(leg, results)
                                states.append("pending" if s is None else ("won" if s else "lost"))
                        if "lost" in states:
                            t["status"] = "lost"
                        elif all(s == "won" for s in states):
                            t["status"] = "won"
                        elif all(s in ("won", "void") for s in states) and "void" in states:
                            t["status"] = "void"
                        else:
                            t["status"] = "pending"
                        t["leg_states"] = states
                    key = f"{book}|{target}"
                    s = summary.setdefault(key, {"book": book, "target": target, "settled": 0, "won": 0,
                                                 "profit_units": 0.0, "expected_wins": 0.0})
                    if t["status"] in ("won", "lost"):
                        s["settled"] += 1
                        s["expected_wins"] += t["win_prob"]
                        if t["status"] == "won":
                            s["won"] += 1
                            s["profit_units"] += t["total_odds"] - 1
                        else:
                            s["profit_units"] -= 1
    for s in summary.values():
        s["hit_rate"] = round(s["won"] / s["settled"], 3) if s["settled"] else None
        s["roi"] = round(s["profit_units"] / s["settled"], 3) if s["settled"] else None
        s["expected_wins"] = round(s["expected_wins"], 2)
        s["profit_units"] = round(s["profit_units"], 2)
    # keep 60 days
    days = sorted(logd["days"])[-60:]
    logd["days"] = {d: logd["days"][d] for d in days}
    write_json(TICKETS_LOG, logd)

    preds = []
    for fid, r in sorted(history.items(), key=lambda kv: -int(kv[1]["kickoff"])):
        if r.get("status") != "resolved":
            continue
        pred = json.loads(r["pred_json"]).get("blend") if r.get("pred_json") else None
        if not pred:
            continue
        gh, ga = int(r["goals_h"]), int(r["goals_a"])
        pick = max((("1", pred["p1"]), ("X", pred["px"]), ("2", pred["p2"])), key=lambda t: t[1])
        actual = "1" if gh > ga else "X" if gh == ga else "2"
        preds.append({"date": datetime.fromtimestamp(int(r["kickoff"]), WAT).strftime("%d %b"),
                      "match": f"{r['home']} vs {r['away']}", "score": f"{gh}-{ga}",
                      "pick": pick[0], "prob": round(pick[1], 3), "correct": pick[0] == actual,
                      "o25_prob": round(pred["o25"], 3), "o25_hit": (pred["o25"] >= 0.5) == (gh + ga >= 3),
                      "gg_prob": round(pred["btts"], 3), "gg_hit": (pred["btts"] >= 0.5) == (gh > 0 and ga > 0)})
        if len(preds) >= 100:
            break
    recent_days = []
    for d in sorted(logd["days"], reverse=True)[:14]:
        row = {"date": d, "books": {}}
        for book, by_t in logd["days"][d]["tickets"].items():
            row["books"][book] = {t: {"won": sum(1 for x in tl if x.get("status") == "won"),
                                      "lost": sum(1 for x in tl if x.get("status") == "lost"),
                                      "pending": sum(1 for x in tl if x.get("status") == "pending")}
                                  for t, tl in by_t.items()}
        recent_days.append(row)
    return {"tickets_summary": sorted(summary.values(), key=lambda s: (s["book"], s["target"])),
            "recent_days": recent_days, "predictions": preds}


# ---------------------------------------------------------------------------
# AI briefing
# ---------------------------------------------------------------------------
def rule_briefing(picks: list, tickets: dict) -> dict:
    top = picks[:3]
    return {
        "summary": ("Strongest single selections right now: " + "; ".join(
            f"{p['match']} – {p['label']} ({round(p['prob'] * 100)}%, best {p['best_odds']} at {p['book']})" for p in top))
        if top else "No strong selections at the moment.",
        "advice": ["Singles and short tickets (about 2.00) carry far less risk than 10-odds accumulators.",
                   "Use small, equal stakes and never chase losses.",
                   "Re-check odds and team news shortly before kickoff – prices move."],
        "avoid": ["Matches without team statistics (market-only).", "Legs from leagues you cannot follow."],
        "source": "rules"}


def ai_briefing(picks: list, tickets: dict, movers: list, stats: dict, claude_fn) -> dict:
    cache = read_json(BRIEFING_FILE, {}) or {}
    every_h = float(os.getenv("BRIEFING_EVERY_HOURS", "3"))
    stale_rules = claude_fn is not None and (cache.get("briefing") or {}).get("source") == "rules"
    if cache.get("briefing") and not stale_rules and time.time() - cache.get("ts", 0) < every_h * 3600:
        return cache["briefing"]
    facts = {"best_single_picks": picks[:8],
             "sample_tickets": {b: {t: tl[:2] for t, tl in by_t.items()} for b, by_t in tickets.items()},
             "biggest_odds_drops": movers[:6],
             "model_track_record": (stats.get("live") or {}).get("last_200"),
             "model_backtest": ((stats.get("baseline") or {}).get("holdout") or {}).get("1x2")}
    prompt = ("You are an experienced, honest football betting analyst advising one person in Nigeria. "
              "Using ONLY the JSON facts below, write today's briefing. Be practical and specific, but never "
              "promise wins; mention that accumulators multiply risk. Reply with JSON only: "
              '{"summary": "3-4 sentences", "top_picks": [{"match": "", "selection": "", "why": ""}] (max 5), '
              '"advice": ["3-5 short points incl. staking"], "avoid": ["2-4 short points"]}\n\nFACTS:\n'
              + json.dumps(facts, ensure_ascii=False, default=str))
    out = claude_fn(prompt) if claude_fn else None
    if out:
        out["source"] = "claude"
    else:
        out = rule_briefing(picks, tickets)
    write_json(BRIEFING_FILE, {"ts": time.time(), "briefing": out})
    return out


def build_all(fixtures: list, history: dict, stats: dict, now: datetime, claude_fn=None) -> tuple[dict, dict]:
    ts = now.timestamp()
    tickets = {}
    for book in BOOKS_ORDER:
        by_t = {}
        for t, cfg in TARGETS.items():
            cands = selections(fixtures, book, ts, cfg["min_p"])
            by_t[t] = build_for_target(cands, cfg) if cands else []
        if any(by_t.values()):
            tickets[book] = by_t
    picks = best_picks(fixtures, ts)
    movers = [{"match": f"{f['home']} vs {f['away']}", "max_drop": f["max_drop"], "books": f["sharp_books"]}
              for f in sorted(fixtures, key=lambda f: -f["max_drop"])[:8] if f["max_drop"] >= 3]
    briefing = ai_briefing(picks, tickets, movers, stats, claude_fn)
    track = update_track_record(tickets, history, now)
    n = sum(len(tl) for by_t in tickets.values() for tl in by_t.values())
    log.info("Tickets: %d built across %d bookmakers; %d best picks", n, len(tickets), len(picks))
    return ({"tickets": tickets, "best_picks": picks, "briefing": briefing, "targets": TARGETS}, track)
