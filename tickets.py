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

from sa_core import DATA, DEPLOY, WAT, log, read_json, write_json

TICKETS_LOG = DATA / "tickets_log.json"
PICKS_LOG = DATA / "picks_log.json"          # every selection the AI recommended, with its price then and at kickoff
PERF_FILE = DATA / "market_perf.json"
RESULTS_FILE = DATA / "ticket_results.json"  # every 2-odds / 10-odds ticket shown, kept until 24 h after its last game
KEEP_AFTER_S = 24 * 3600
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


def _px(key):
    return lambda m: m.get("x_" + key)


# extra markets priced from the AI's expected score (see hourly_runner.extra_market_probs)
EXTRA_MARKETS = {
    "O15": ("Over 1.5 goals", lambda h, a: h + a >= 2), "U15": ("Under 1.5 goals", lambda h, a: h + a <= 1),
    "O35": ("Over 3.5 goals", lambda h, a: h + a >= 4), "U35": ("Under 3.5 goals", lambda h, a: h + a <= 3),
    "O45": ("Over 4.5 goals", lambda h, a: h + a >= 5), "U45": ("Under 4.5 goals", lambda h, a: h + a <= 4),
    "HO05": ("Home team over 0.5 goals", lambda h, a: h >= 1), "HU05": ("Home team under 0.5 goals", lambda h, a: h == 0),
    "HO15": ("Home team over 1.5 goals", lambda h, a: h >= 2), "HU15": ("Home team under 1.5 goals", lambda h, a: h <= 1),
    "HO25": ("Home team over 2.5 goals", lambda h, a: h >= 3), "HU25": ("Home team under 2.5 goals", lambda h, a: h <= 2),
    "AO05": ("Away team over 0.5 goals", lambda h, a: a >= 1), "AU05": ("Away team under 0.5 goals", lambda h, a: a == 0),
    "AO15": ("Away team over 1.5 goals", lambda h, a: a >= 2), "AU15": ("Away team under 1.5 goals", lambda h, a: a <= 1),
    "AO25": ("Away team over 2.5 goals", lambda h, a: a >= 3), "AU25": ("Away team under 2.5 goals", lambda h, a: a <= 2),
    "H-1.5": ("Home win by 2+ (handicap -1.5)", lambda h, a: h - a >= 2), "A+1.5": ("Away +1.5 handicap", lambda h, a: h - a <= 1),
    "A-1.5": ("Away win by 2+ (handicap -1.5)", lambda h, a: a - h >= 2), "H+1.5": ("Home +1.5 handicap", lambda h, a: a - h <= 1),
    "ODD": ("Odd number of goals", lambda h, a: (h + a) % 2 == 1), "EVEN": ("Even number of goals", lambda h, a: (h + a) % 2 == 0),
}
for _k, (_lab, _settle) in EXTRA_MARKETS.items():
    MARKETS[_k] = (_lab, _px(_k), _settle)
TARGETS = {"2": {"lo": 1.85, "hi": 2.30, "min_p": 0.55, "legs": (2, 4), "reuse": 2},
           "10": {"lo": 8.5, "hi": 12.5, "min_p": 0.42, "legs": (3, 7), "reuse": 3}}
BOOKS_ORDER = ["sportybet", "bet9ja", "betking", "betano"]


def book_odds(bk: dict, mk: str):
    if mk in ("1", "x", "2"):
        return bk["curr"].get(mk)
    return (bk.get("extra") or {}).get(mk)


SUSPICIOUS_EDGE = 0.30        # a price 30 %+ above the AI's fair value is almost always an error, a trap or about to move
OUTLIER_RATIO = 1.15          # one bookmaker paying 15 %+ more than the others for the same selection


def suspicious(f: dict, mk: str, o: float, p: float) -> str | None:
    """Prices that look too good to be true are left out of picks and tickets:
    - far above what the selection is worth (often a mistake the bookmaker later voids, or a lure)
    - far above every other bookmaker's price for the same selection
    - far above the sharp (Pinnacle / Betfair) price where one is known."""
    if p * o - 1 >= SUSPICIOUS_EDGE:
        return "price far above its real chance - likely an error or a lure"
    others = [book_odds(bk, mk) for bk in f["books"].values()]
    others = sorted(x for x in others if x)
    if len(others) >= 2 and o > others[-2] * OUTLIER_RATIO:
        return "one bookmaker pays far more than the others"
    sh = f.get("sharp") or {}
    sp = {"1": sh.get("p1"), "x": sh.get("px"), "2": sh.get("p2")}.get(mk)
    if sp and o * sp - 1 >= 0.20:
        return "far above the sharp bookmaker's price"
    return None


def league_status() -> dict:
    """League -> 'avoid' (25+ settled, losing 20 %+, prices drifting against the AI) or 'strong' (25+ settled, in profit)."""
    perf = read_json(PERF_FILE, {}) or {}
    out = {}
    for lg, r in (perf.get("leagues") or {}).items():
        if r.get("n", 0) < 25:
            continue
        if (r.get("roi") or 0) < -0.20 and (r.get("avg_clv") or 0) < 0:
            out[lg] = "avoid"
        elif (r.get("roi") or 0) > 0.05:
            out[lg] = "strong"
    return out


def blocked_markets() -> set:
    """Markets the track record shows the AI is bad at (enough results, clear losses, prices drifting against it)."""
    perf = read_json(PERF_FILE, {}) or {}
    return {mk for mk, r in (perf.get("markets") or {}).items() if r.get("blocked")}


def selections(fixtures: list, book: str, now: float, min_p: float) -> list:
    out = []
    blocked = blocked_markets()
    for f in fixtures:
        m, bk = f.get("model"), f["books"].get(book)
        if not m or not bk or f["kickoff"] < now + 30 * 60 or LEAGUES.get(f.get("league")) == "avoid":
            continue
        per = []
        for mk, (label, pf, _) in MARKETS.items():
            if mk in blocked:
                continue
            o = book_odds(bk, mk)
            if not o or not (1.12 <= o <= 4.0):
                continue
            p = pf(m)
            if p is None:
                continue
            if o and suspicious(f, mk, o, p):
                continue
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
    blocked = blocked_markets()
    for f in fixtures:
        m = f.get("model")
        if LEAGUES.get(f.get("league")) == "avoid":
            continue
        if not m or f["kickoff"] < now + 30 * 60:
            continue
        opts = []
        for mk, (label, pf, _) in MARKETS.items():
            if mk in blocked:
                continue
            prices = [(book_odds(bk, mk), b) for b, bk in f["books"].items() if book_odds(bk, mk)]
            if not prices:
                continue
            o, b = max(prices)
            p = pf(m)
            if p is None:
                continue
            if o and suspicious(f, mk, o, p):
                continue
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
        g = f.get("goals")
        if g and mk in ("O25", "U25", "GG", "NG"):
            why.append(f"AI expects {g['xg_home']}-{g['xg_away']} goals")
        if f.get("lineup_note"):
            why.append(f.get("lineup_note"))
        rows.append({"fixture_id": f["id"], "match": f"{f['home']} vs {f['away']}", "league": f["league"],
                     "kickoff_wat": f["kickoff_wat"], "market": mk, "label": label, "prob": round(p, 4),
                     "best_odds": o, "book": b, "ev": round(ev, 4), "fair_odds": round(1 / p, 2),
                     "reason": "; ".join(why) or "model and market agree"})
    rows.sort(key=lambda r: (r["ev"] + 0.5 * r["prob"]), reverse=True)
    # variety: at most 2 picks of the same market type (otherwise near-certain "Under 4.5" fills the list)
    out, per = [], {}
    for r in rows:
        if per.get(r["market"], 0) >= 2:
            continue
        per[r["market"]] = per.get(r["market"], 0) + 1
        out.append(r)
        if len(out) >= n:
            break
    return out


def recommended(fixtures: list, now: float) -> list:
    """Every match worth considering: its SAFEST selection (high chance, fair price) and/or its best VALUE selection
    (AI chance clearly above what the price implies). One row per match and type, newest kickoff first in the page."""
    rows = []
    blocked = blocked_markets()
    for f in fixtures:
        m = f.get("model")
        if LEAGUES.get(f.get("league")) == "avoid":
            continue
        if not m or f["kickoff"] < now + 15 * 60:
            continue
        opts = []
        for mk, (label, pf, _) in MARKETS.items():
            if mk in blocked:
                continue
            prices = {b: book_odds(bk, mk) for b, bk in f["books"].items() if book_odds(bk, mk)}
            if not prices:
                continue
            b, o = max(prices.items(), key=lambda kv: kv[1])
            p = pf(m)
            if p is None:
                continue
            if o and suspicious(f, mk, o, p):
                continue
            opts.append({"mk": mk, "label": label, "p": p, "o": o, "b": b, "ev": p * o - 1, "prices": prices})
        # only outcomes the AI rates as LIKELY (70%+), at a price that is not clearly worse than fair,
        # and not so short that it is worthless on a ticket
        safe = [x for x in opts if x["p"] >= 0.70 and x["ev"] >= -0.05 and x["o"] >= 1.12]
        if not safe:
            continue
        picked = [("safe", max(safe, key=lambda x: x["p"] + 0.5 * x["ev"]))]
        mo, mk_ = f.get("model_only") or {}, f.get("market") or {}
        agree = abs((mo.get("p1") or 0) - (mk_.get("p1") or 0)) < 0.08 if mo and mk_ else False
        st = f.get("stats") or {}
        for kind, x in picked:
            score = (2 if x["p"] >= 0.75 else 1 if x["p"] >= 0.6 else 0) + (1 if agree else 0) + (1 if x["ev"] >= 0.03 else 0) \
                - (1 if f.get("lineup_note") else 0) - (1 if f.get("book_count", 1) < 2 else 0) \
                + (1 if LEAGUES.get(f.get("league")) == "strong" else 0)
            conf = "high" if score >= 3 else "medium" if score >= 2 else "low"
            why = []
            if st.get("home_form"):
                why.append(f"form {st['home_form']} vs {st['away_form']}")
            if st.get("h2h"):
                h = st["h2h"]
                why.append(f"H2H {h['home_w']}W-{h['draw']}D-{h['away_w']}L")
            g = f.get("goals")
            if g:
                why.append(f"AI expects {g['xg_home']}-{g['xg_away']}")
            if f.get("has_drop"):
                why.append(f"odds dropping {f['max_drop']:.1f}%")
            if agree:
                why.append("statistics and bookmakers agree")
            if LEAGUES.get(f.get("league")) == "strong":
                why.append("a league where the AI's picks have been profitable")
            if f.get("lineup_note"):
                why.append(f["lineup_note"])
            rows.append({"fixture_id": f["id"], "match": f"{f['home']} vs {f['away']}", "league": f["league"],
                         "country": f.get("country"), "kickoff": f["kickoff"], "kickoff_wat": f["kickoff_wat"],
                         "type": kind, "market": x["mk"], "label": x["label"], "prob": round(x["p"], 4),
                         "best_odds": x["o"], "book": x["b"], "odds_by_book": x["prices"], "fair_odds": round(1 / x["p"], 2),
                         "ev": round(x["ev"], 4), "confidence": conf, "reason": "; ".join(why)})
    rows.sort(key=lambda r: -r["prob"])
    return rows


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
# Results of every ticket the page has shown (kept 24 hours after its last game)
# ---------------------------------------------------------------------------
def update_ticket_results(tickets_now: dict, history: dict, now: datetime) -> dict:
    ts = now.timestamp()
    stamp = now.astimezone(WAT).strftime("%d %b %H:%M")
    store = read_json(RESULTS_FILE, {"items": {}}) or {"items": {}}
    items = store["items"]
    for book, by_t in tickets_now.items():
        for target, tlist in by_t.items():
            for rank, t in enumerate(tlist, 1):
                sig = f"{book}|{target}|" + ",".join(sorted(f"{l['fixture_id']}:{l['market']}" for l in t["legs"]))
                if sig in items:
                    items[sig]["last_shown"] = stamp
                    continue
                items[sig] = {"book": book, "target": target, "rank": rank, "first_shown": stamp, "first_ts": ts,
                              "last_shown": stamp, "total_odds": t["total_odds"], "win_prob": t["win_prob"],
                              "ev": t.get("ev"), "first_kickoff_wat": t.get("first_kickoff_wat"),
                              "legs": [{k: l.get(k) for k in ("fixture_id", "match", "league", "kickoff", "kickoff_wat",
                                                              "market", "label", "odds", "prob")} for l in t["legs"]]}
    for it in items.values():
        states = []
        for l in it["legs"]:
            r = history.get(l["fixture_id"]) or {}
            if r.get("status") == "void":
                l["state"] = "void"
            elif r.get("status") == "resolved" and str(r.get("goals_h", "")).strip() != "":
                h, a = int(r["goals_h"]), int(r["goals_a"])
                l["score"] = f"{h}-{a}"
                l["state"] = "won" if MARKETS[l["market"]][2](h, a) else "lost"
            elif l.get("kickoff") and l["kickoff"] <= ts:
                l["state"] = "playing" if ts - l["kickoff"] < 2.5 * 3600 else "awaiting"
            else:
                l["state"] = "pending"
            states.append(l["state"])
        if "lost" in states:
            it["status"] = "lost"
        elif all(s_ == "won" for s_ in states):
            it["status"] = "won"
        elif all(s_ in ("won", "void") for s_ in states):
            it["status"] = "won" if any(s_ == "won" for s_ in states) else "void"
        else:
            it["status"] = "pending"
        if it["status"] == "won":
            it["paid_odds"] = round(math.prod(l["odds"] for l in it["legs"] if l["state"] == "won"), 2)
    # clear a ticket 24 hours after its last game kicked off
    store["items"] = {k: v for k, v in items.items()
                      if max((l.get("kickoff") or v["first_ts"]) for l in v["legs"]) + KEEP_AFTER_S > ts}
    write_json(RESULTS_FILE, store)
    out = sorted(store["items"].values(), key=lambda v: (-v["first_ts"], v["rank"]))
    summary = {}
    for v in out:
        s_ = summary.setdefault(f"{v['book']}|{v['target']}", {"won": 0, "lost": 0, "pending": 0, "void": 0})
        s_[v["status"]] += 1
    public = {"updated": stamp, "summary": summary,
              "tickets": [{k: v[k] for k in v if k != "first_ts"} for v in out]}
    DEPLOY.mkdir(exist_ok=True)
    write_json(DEPLOY / "ticket_results.json", public)
    return public


# ---------------------------------------------------------------------------
# Odds movement after each pick (closing-line value) and per-market performance
# ---------------------------------------------------------------------------
def _price_now(f: dict, book: str, mk: str):
    bk = f["books"].get(book)
    return book_odds(bk, mk) if bk else None


def update_picks_log(picks: list, tickets: dict, fixtures: list, history: dict, now: datetime) -> dict:
    """Log each recommended selection once (price when picked), keep updating its price until kickoff
    (the last price seen = closing price), then settle it. Positive 'clv' = the price shortened after the pick,
    the best sign that the AI spotted something before the market did."""
    logd = read_json(PICKS_LOG, {"items": {}}) or {"items": {}}
    items = logd["items"]
    ts = now.timestamp()
    stamp = now.isoformat(timespec="minutes")
    entries = [(p["fixture_id"], p["market"], p["book"], p["best_odds"], p["prob"], p["match"], p["league"], "pick") for p in picks]
    for book, by_t in tickets.items():
        for tl in by_t.values():
            for t in tl:
                for l in t["legs"]:
                    entries.append((l["fixture_id"], l["market"], book, l["odds"], l["prob"], l["match"], l["league"], "ticket"))
    fx_by_id = {f["id"]: f for f in fixtures}
    for fid, mk, book, odds, prob, match, league, src in entries:
        key = f"{fid}|{mk}|{book}"
        if key not in items:
            f = fx_by_id.get(fid) or {}
            items[key] = {"fixture_id": fid, "market": mk, "book": book, "odds": odds, "prob": prob, "match": match,
                          "league": league, "src": src, "picked_at": stamp, "kickoff": f.get("kickoff"),
                          "last_odds": odds, "status": "pending"}
    results = {fid: (int(r["goals_h"]), int(r["goals_a"])) for fid, r in history.items()
               if r.get("status") == "resolved" and str(r.get("goals_h", "")).strip() != ""}
    voided = {fid for fid, r in history.items() if r.get("status") == "void"}
    for it in items.values():
        f = fx_by_id.get(it["fixture_id"])
        if f and f["kickoff"] > ts:
            o = _price_now(f, it["book"], it["market"])
            if o:
                it["last_odds"] = o
        if it["status"] == "pending":
            if it["fixture_id"] in voided:
                it["status"] = "void"
            elif it["fixture_id"] in results:
                h, a = results[it["fixture_id"]]
                it["status"] = "won" if MARKETS[it["market"]][2](h, a) else "lost"
                it["score"] = f"{h}-{a}"
            elif it.get("kickoff") and ts - it["kickoff"] > 7 * 86400:
                it["status"] = "void"
        if it.get("last_odds") and it.get("odds"):
            it["clv"] = round(it["odds"] / it["last_odds"] - 1, 4)
    cutoff = ts - 90 * 86400
    logd["items"] = {k: v for k, v in items.items() if (v.get("kickoff") or ts) > cutoff}
    write_json(PICKS_LOG, logd)

    def agg(rows):
        settled = [r for r in rows if r["status"] in ("won", "lost")]
        n = len(settled)
        clvs = [r["clv"] for r in rows if r.get("clv") is not None and (r.get("kickoff") or 0) < ts]
        won = sum(1 for r in settled if r["status"] == "won")
        profit = sum((r["odds"] - 1) if r["status"] == "won" else -1 for r in settled)
        return {"n": n, "won": won, "hit_rate": round(won / n, 3) if n else None,
                "expected_hit_rate": round(sum(r["prob"] for r in settled) / n, 3) if n else None,
                "roi": round(profit / n, 3) if n else None, "profit_units": round(profit, 2),
                "clv_n": len(clvs), "avg_clv": round(sum(clvs) / len(clvs), 4) if clvs else None,
                "beat_close": round(sum(1 for c in clvs if c > 0) / len(clvs), 3) if clvs else None}
    rows = list(logd["items"].values())
    markets = {}
    for mk in MARKETS:
        r = agg([x for x in rows if x["market"] == mk])
        # stop recommending a market only on clear evidence: 40+ results, losing 15 %+ and prices drifting against us
        r["blocked"] = bool(r["n"] >= 40 and (r["roi"] or 0) < -0.15 and (r["avg_clv"] or 0) < 0)
        r["label"] = MARKETS[mk][0]
        markets[mk] = r
    leagues = {}
    for lg in {x["league"] for x in rows}:
        r = agg([x for x in rows if x["league"] == lg])
        if r["n"] >= 5:
            leagues[lg] = r
    perf = {"updated": stamp, "all": agg(rows), "picks_only": agg([x for x in rows if x["src"] == "pick"]),
            "markets": markets, "leagues": leagues,
            "best_leagues": sorted(({"league": k, **v} for k, v in leagues.items()), key=lambda r: -(r["roi"] or -9))[:8],
            "worst_leagues": sorted(({"league": k, **v} for k, v in leagues.items()), key=lambda r: (r["roi"] or 9))[:8],
            "recent": sorted(rows, key=lambda r: -(r.get("kickoff") or 0))[:60]}
    write_json(PERF_FILE, perf)
    return perf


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
             "pick_performance": {k: v for k, v in (read_json(PERF_FILE, {}) or {}).items() if k in ("all", "markets")},
             "model_backtest": ((stats.get("baseline") or {}).get("holdout") or {}).get("1x2")}
    prompt = ("You are an experienced, honest football betting analyst advising one person in Nigeria. "
              "Using ONLY the JSON facts below, write today's briefing. Be practical and specific, but never "
              "promise wins; mention that accumulators multiply risk. Reply with JSON only: "
              '{"summary": "3-4 sentences", "top_picks": [{"match": "", "selection": "", "why": ""}] (max 5), '
              '"advice": ["3-5 short points incl. staking"], "avoid": ["2-4 short points"]}\n\nFACTS:\n'
              + json.dumps(facts, ensure_ascii=False, default=str))
    out = claude_fn(prompt) if claude_fn else None
    if out:
        out["source"] = "ai"
    else:
        out = rule_briefing(picks, tickets)
    write_json(BRIEFING_FILE, {"ts": time.time(), "briefing": out})
    return out


LEAGUES: dict = {}
ROLL_FILE = DATA / "rollover.json"
ROLL_START, ROLL_TARGET, ROLL_DAYS = 10_000, 1_000_000, 10
ROLL_LO, ROLL_HI = 1.85, 2.30          # each day's step is a ~2-odds ticket (7 wins in a row reach the target)


def _roll_cands(fixtures: list, ts: float, day: str) -> list:
    """Every SportyBet selection on that day with a fair-or-better price (all markets, filters applied)."""
    out, blocked = [], blocked_markets()
    for f in fixtures:
        m, bk = f.get("model"), f["books"].get("sportybet")
        if not m or not bk or f["kickoff_wat"][:10] != day or f["kickoff"] < ts + 30 * 60 or LEAGUES.get(f.get("league")) == "avoid":
            continue
        for mk, (label, pf, _) in MARKETS.items():
            o = book_odds(bk, mk)
            p = pf(m) if o else None
            if mk in blocked or not o or p is None or p < 0.55 or o < 1.1 or p * o - 1 < -0.06 or suspicious(f, mk, o, p):
                continue
            out.append({"fixture_id": f["id"], "match": f"{f['home']} vs {f['away']}", "league": f["league"],
                        "kickoff": f["kickoff"], "kickoff_wat": f["kickoff_wat"], "market": mk, "label": label,
                        "odds": o, "prob": round(p, 4)})
    return out


def _roll_step(fixtures: list, now: datetime, exclude: set | None = None) -> dict | None:
    """Today's rollover step: the single or double (SportyBet prices) with the HIGHEST AI chance of winning,
    paying 1.50-1.75, games kicking off today, no suspicious prices, no avoided leagues or markets."""
    ts = now.timestamp()
    today = now.astimezone(WAT).date().isoformat()
    exclude = exclude or set()
    cands = [c for c in _roll_cands(fixtures, ts, today) if c["fixture_id"] not in exclude]
    if len(cands) < 6:                  # late at night: use tomorrow's games
        cands += [c for c in _roll_cands(fixtures, ts, datetime.fromtimestamp(ts + 86400, WAT).date().isoformat())
                  if c["fixture_id"] not in exclude]
    # search 1-4 games (one selection per match) paying 1.85-2.30 with the HIGHEST combined chance.
    # Selections are ranked by how little chance they cost per unit of odds (log p / log odds), so the search
    # combines e.g. three 80 % games at ~1.25 instead of stopping at near-certain 1.05 picks that can never reach 2.00.
    pool = [c for c in cands if 1.15 <= c["odds"] <= ROLL_HI and c["prob"] >= 0.5]
    pool.sort(key=lambda c: math.log(c["prob"]) / math.log(c["odds"]), reverse=True)
    pool = pool[:80]
    best = None
    beam = [((), 1.0, 1.0, frozenset())]
    for _depth in range(4):
        nxt = []
        for legs, o, p, used in beam:
            for c in pool:
                if c["fixture_id"] in used or o * c["odds"] > ROLL_HI:
                    continue
                o2, p2 = o * c["odds"], p * c["prob"]
                cand = (legs + (c,), o2, p2, used | {c["fixture_id"]})
                if o2 >= ROLL_LO:
                    if best is None or p2 > best["prob"]:
                        best = {"legs": list(cand[0]), "odds": round(o2, 2), "prob": p2}
                else:
                    nxt.append(cand)
        nxt.sort(key=lambda x: math.log(x[2]) / max(1e-9, math.log(x[1])) if x[1] > 1 else 0, reverse=True)
        beam = nxt[:150]
        if not beam:
            break
    if best:
        best["legs"] = [{k: l.get(k) for k in ("fixture_id", "match", "league", "kickoff", "kickoff_wat", "market", "label", "odds", "prob")}
                        for l in best["legs"]]
        best["odds"], best["prob"] = round(best["odds"], 2), round(best["prob"], 4)
    return best


ROLL_CHAIN_STAKE, ROLL_CHAINS, ROLL_SPLIT, ROLL_MIN = 1_000, 10, 3, 100


def _roll_slate(fixtures: list, now: datetime) -> list:
    """3 separate ~2-odds tickets, each the safest available, with no game used twice."""
    slate, used = [], set()
    for _ in range(ROLL_SPLIT):
        t = _roll_step(fixtures, now, used)
        if not t:
            break
        slate.append(t)
        used |= {l["fixture_id"] for l in t["legs"]}
    return slate


def _settle_ticket(t: dict, history: dict) -> None:
    states = []
    for l in t["legs"]:
        r = history.get(l["fixture_id"]) or {}
        if r.get("status") == "void":
            l["state"] = "void"
        elif r.get("status") == "resolved" and str(r.get("goals_h", "")).strip() != "":
            h, a = int(r["goals_h"]), int(r["goals_a"])
            l["score"], l["state"] = f"{h}-{a}", ("won" if MARKETS[l["market"]][2](h, a) else "lost")
        else:
            l["state"] = "pending"
        states.append(l["state"])
    if "lost" in states:
        t["status"] = "lost"
    elif all(x in ("won", "void") for x in states):
        t["status"] = "won"
        t["paid"] = round(math.prod(l["odds"] for l in t["legs"] if l["state"] == "won"), 2)
    else:
        t["status"] = "pending"


def rollover_update(fixtures: list, history: dict, now: datetime) -> dict:
    """10-day plan: 10,000 split into ten 1,000 rollovers, one started each day. Every step of every rollover is
    spread across 3 separate very safe ~2-odds tickets (stake split in three); whatever the winning tickets return
    rolls into the next step, until the rollover reaches 1,000,000 or runs out."""
    st = read_json(ROLL_FILE, {}) or {}
    today = now.astimezone(WAT).date().isoformat()
    if not st.get("chains"):
        st = {"plan_start": today, "chains": []}
    chains = st["chains"]
    # settle steps
    for c in chains:
        for step in c["steps"]:
            if step["status"] != "pending":
                continue
            for t in step["tickets"]:
                _settle_ticket(t, history)
            if all(t["status"] != "pending" for t in step["tickets"]):
                step["amount_out"] = round(sum(t["stake"] * t.get("paid", 0) for t in step["tickets"] if t["status"] == "won")
                                           + sum(t["stake"] for t in step["tickets"] if t["status"] == "void"))
                step["status"] = "settled"
                c["amount"] = step["amount_out"]
                if c["amount"] >= ROLL_TARGET:
                    c["status"] = "target reached"
                elif c["amount"] < ROLL_MIN:
                    c["status"] = "ended"
    # one new 1,000 rollover each day, and a lost rollover is replaced straight away by a fresh 1,000 one,
    # until all ten 1,000 stakes (the 10,000) have been used
    def start():
        chains.append({"n": len(chains) + 1, "started": today, "amount": ROLL_CHAIN_STAKE, "status": "running", "steps": []})
    if len(chains) < ROLL_CHAINS and not any(c["started"] == today and not c.get("replacement") for c in chains):
        start()
    for c in list(chains):
        if c["status"] == "ended" and not c.get("replaced") and len(chains) < ROLL_CHAINS:
            c["replaced"] = True
            start()
            chains[-1]["replacement"] = c["n"]
    # new steps for rollovers waiting for one (all share the current safest slate)
    slate = None
    for c in chains:
        if c["status"] != "running" or any(sp["status"] == "pending" for sp in c["steps"]):
            continue
        if slate is None:
            slate = _roll_slate(fixtures, now)
        if len(slate) < ROLL_SPLIT:
            break
        stake_each = round(c["amount"] / ROLL_SPLIT, 2)
        c["steps"].append({"n": len(c["steps"]) + 1, "date": today, "amount_in": c["amount"], "status": "pending",
                           "tickets": [dict(json.loads(json.dumps(t)), stake=stake_each, status="pending") for t in slate]})
    write_json(ROLL_FILE, st)
    running = [c for c in chains if c["status"] == "running"]
    out = {"plan_start": st["plan_start"], "target": ROLL_TARGET, "chain_stake": ROLL_CHAIN_STAKE, "chains_total": ROLL_CHAINS,
           "split": ROLL_SPLIT, "started": len(chains), "running": len(running),
           "reached": sum(1 for c in chains if c["status"] == "target reached"),
           "ended": sum(1 for c in chains if c["status"] == "ended"),
           "staked": ROLL_CHAIN_STAKE * len(chains), "value_now": round(sum(c["amount"] for c in running)),
           "best": max((c["amount"] for c in chains), default=0), "chains": chains}
    write_json(DEPLOY / "rollover.json", out)
    return out


WEEKLY_FILE = DATA / "weekly_report.json"


def weekly_report(now: datetime, stats: dict, writer_fn=None) -> dict:
    """The last 7 days in plain language: what the AI got right, what it got wrong and what it changed.
    Numbers are recomputed every hour; the written summary is refreshed once a week (or when missing)."""
    ts = now.timestamp()
    logd = read_json(PICKS_LOG, {"items": {}}) or {"items": {}}
    rows = [r for r in logd["items"].values() if r.get("kickoff") and ts - 7 * 86400 <= r["kickoff"] <= ts]
    settled = [r for r in rows if r["status"] in ("won", "lost")]
    won = sum(1 for r in settled if r["status"] == "won")
    profit = sum((r["odds"] - 1) if r["status"] == "won" else -1 for r in settled)
    clv = [r["clv"] for r in rows if r.get("clv") is not None]
    by_mk = {}
    for r in settled:
        d = by_mk.setdefault(r["market"], {"label": MARKETS[r["market"]][0], "n": 0, "won": 0, "profit": 0.0})
        d["n"] += 1
        d["won"] += r["status"] == "won"
        d["profit"] += (r["odds"] - 1) if r["status"] == "won" else -1
    mk_rows = sorted(({"market": k, **v, "profit": round(v["profit"], 2)} for k, v in by_mk.items() if v["n"] >= 3),
                     key=lambda x: -x["profit"])
    perf = read_json(PERF_FILE, {}) or {}
    base = (stats.get("baseline") or {})
    ho = (base.get("holdout") or {})
    changes = []
    if base.get("trained_at"):
        changes.append(f"Last full retrain {base['trained_at'][:10]}: configuration '{ho.get('feature_set')}'"
                       + (f", specialists per market {ho.get('per_market')}" if ho.get("per_market") else ""))
    off = [v.get("label", k) for k, v in (perf.get("markets") or {}).items() if v.get("blocked")]
    if off:
        changes.append("Markets switched off for poor results: " + ", ".join(off))
    av = [k for k, v in LEAGUES.items() if v == "avoid"]
    st = [k for k, v in LEAGUES.items() if v == "strong"]
    if av:
        changes.append("Leagues avoided: " + ", ".join(av[:8]))
    if st:
        changes.append("Leagues favoured: " + ", ".join(st[:8]))
    bw = read_json(DATA / "blend_weights.json", {}) or {}
    if bw:
        changes.append(f"Trust in the AI vs bookmakers: 1X2 {round(bw.get('1x2', .5) * 100)}%, "
                       f"Over 2.5 {round(bw.get('o25', .5) * 100)}%, GG {round(bw.get('btts', .5) * 100)}%")
    rep = {"period": f"{datetime.fromtimestamp(ts - 7 * 86400, WAT).strftime('%d %b')} – {now.astimezone(WAT).strftime('%d %b %Y')}",
           "selections": len(rows), "settled": len(settled), "won": won,
           "hit_rate": round(won / len(settled), 3) if settled else None,
           "expected_hit_rate": round(sum(r["prob"] for r in settled) / len(settled), 3) if settled else None,
           "profit_per_100": round(profit / len(settled) * 100) if settled else None,
           "beat_close": round(sum(1 for c in clv if c > 0) / len(clv), 3) if clv else None,
           "best_markets": mk_rows[:3], "worst_markets": mk_rows[-3:][::-1] if len(mk_rows) > 3 else [],
           "changes": changes}
    cache = read_json(WEEKLY_FILE, {}) or {}
    summary = cache.get("summary")
    if writer_fn and settled and (not summary or ts - cache.get("ts", 0) > 7 * 86400):
        out = writer_fn("You are reporting to the owner of a football betting-analysis AI. Using ONLY these numbers, write a short, "
                        "honest weekly report in plain English: what went well, what went badly, what the system changed, and one "
                        "practical suggestion. No hype, no promises. Reply with JSON only: {\"summary\": \"4-8 sentences\"}\n\n"
                        + json.dumps(rep, ensure_ascii=False))
        if out and out.get("summary"):
            summary = out["summary"]
            write_json(WEEKLY_FILE, {"ts": ts, "summary": summary})
    rep["summary"] = summary
    return rep



def build_all(fixtures: list, history: dict, stats: dict, now: datetime, claude_fn=None, writer_fn=None) -> tuple[dict, dict]:
    global LEAGUES
    LEAGUES = league_status()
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
    try:
        recs = recommended(fixtures, ts)
    except Exception as exc:
        log.warning("Recommended list failed: %s", exc)
        recs = []
    movers = [{"match": f"{f['home']} vs {f['away']}", "max_drop": f["max_drop"], "books": f["sharp_books"]}
              for f in sorted(fixtures, key=lambda f: -f["max_drop"])[:8] if f["max_drop"] >= 3]
    briefing = ai_briefing(picks, tickets, movers, stats, claude_fn)
    track = update_track_record(tickets, history, now)
    try:
        update_ticket_results(tickets, history, now)
    except Exception as exc:
        log.warning("Ticket results failed: %s", exc)
    try:
        perf = update_picks_log(picks, tickets, fixtures, history, now)
        track["performance"] = {k: v for k, v in perf.items() if k != "recent"}
        track["recent_picks"] = [{k: r.get(k) for k in ("match", "market", "book", "odds", "last_odds", "clv", "status", "score", "prob")}
                                 for r in perf["recent"][:40]]
    except Exception as exc:
        log.warning("Pick performance failed: %s", exc)
    try:
        rollover_update(fixtures, history, now)
    except Exception as exc:
        log.warning("Rollover failed: %s", exc)
    try:
        track["weekly"] = weekly_report(now, stats, writer_fn)
    except Exception as exc:
        log.warning("Weekly report failed: %s", exc)
    n = sum(len(tl) for by_t in tickets.values() for tl in by_t.values())
    log.info("Tickets: %d built across %d bookmakers; %d best picks", n, len(tickets), len(picks))
    return ({"tickets": tickets, "best_picks": picks, "recommended": recs, "briefing": briefing, "targets": TARGETS}, track)
