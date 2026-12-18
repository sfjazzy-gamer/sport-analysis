"""
sa_pitch.py - real expected goals (xG) from PitchAPI (free key, 15,000 requests a day)

* every finished match: xG, shots, shots on target, big chances, possession  -> data/pitch_results.csv.gz
* the history grows a few weeks per run (current + previous season) within a daily request budget
* attach_xg() puts the real xG onto the football-data / ESPN history (same date, same teams), and adds matches
  from leagues the other sources do not have
"""
from __future__ import annotations

import gzip
import io
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import numpy as np
import pandas as pd

from sa_core import DATA, log, name_sim, norm_team, now_utc, read_json, write_json, _session

KEY = os.getenv("PITCHAPI_KEY", "")
BASE = "https://api.pitchapi.dev/v1"
RESULTS_FILE = DATA / "pitch_results.csv.gz"
DAYS_FILE = DATA / "pitch_days.json"
BUDGET_FILE = DATA / "pitch_budget.json"
DAILY_LIMIT = int(os.getenv("PITCHAPI_DAILY_LIMIT", "12000"))   # free plan: 15,000 a day
BACK_DAYS = int(os.getenv("PITCHAPI_BACK_DAYS", "540"))           # free plan: current + previous season

COUNTRY = {"ENG": "England", "SCO": "Scotland", "GER": "Germany", "ITA": "Italy", "ESP": "Spain", "FRA": "France",
           "NED": "Netherlands", "BEL": "Belgium", "POR": "Portugal", "TUR": "Turkey", "GRE": "Greece", "ARG": "Argentina",
           "AUT": "Austria", "BRA": "Brazil", "CHN": "China", "DEN": "Denmark", "FIN": "Finland", "IRL": "Ireland",
           "JPN": "Japan", "MEX": "Mexico", "NOR": "Norway", "POL": "Poland", "ROU": "Romania", "SWE": "Sweden",
           "SUI": "Switzerland", "USA": "USA", "RUS": "Russia", "AUS": "Australia", "COL": "Colombia", "PER": "Peru",
           "ECU": "Ecuador", "BOL": "Bolivia", "CHI": "Chile", "PAR": "Paraguay", "VEN": "Venezuela", "IND": "India",
           "KSA": "Saudi Arabia", "KOR": "South Korea", "THA": "Thailand", "RSA": "South Africa", "EGY": "Egypt",
           "ISR": "Israel", "CZE": "Czech Republic", "SVK": "Slovakia", "SRB": "Serbia", "CRO": "Croatia",
           "UAE": "United Arab Emirates", "QAT": "Qatar", "CAN": "Canada", "ISL": "Iceland", "LVA": "Latvia"}


class Budget:
    def __init__(self):
        b = read_json(BUDGET_FILE, {}) or {}
        day = now_utc().strftime("%Y-%m-%d")
        self.b = b if b.get("day") == day else {"day": day, "used": 0}

    def take(self, n: int = 1) -> bool:
        if self.b["used"] + n > DAILY_LIMIT:
            return False
        self.b["used"] += n
        return True

    def save(self):
        write_json(BUDGET_FILE, self.b)


def _get(path: str, params: dict | None = None, timeout: int = 30) -> dict | None:
    for attempt in range(3):
        try:
            r = _session.get(BASE + path, params=params or {}, timeout=timeout, headers={"X-API-KEY": KEY})
        except Exception as exc:
            log.debug("PitchAPI %s: %s", path, exc)
            time.sleep(1 + attempt)
            continue
        if r.status_code == 429:
            time.sleep(min(30, int(r.headers.get("Retry-After", "5") or 5)))
            continue
        if r.status_code != 200:
            log.debug("PitchAPI %s HTTP %s", path, r.status_code)
            return None
        try:
            return r.json().get("data")
        except ValueError:
            return None
    return None


def _num(v) -> float:
    if v is None:
        return np.nan
    try:
        return float(str(v).split(" ")[0].replace("%", ""))
    except ValueError:
        return np.nan


def parse_stats(data: dict) -> dict:
    """Full-match statistics -> flat dict (home/away)."""
    want = {"expected_goals": "xg", "total_shots": "shots", "ShotsOnTarget": "sot", "big_chance": "bigch",
            "BallPossesion": "poss", "corners": "corners", "red_cards": "reds"}
    out = {}
    for per in (data or {}).get("periods") or []:
        if per.get("period") not in ("All", None):
            continue
        for g in per.get("groups") or []:
            for it in g.get("items") or []:
                k = want.get(it.get("key"))
                if k and f"{k}_h" not in out:
                    out[f"{k}_h"], out[f"{k}_a"] = _num(it.get("home")), _num(it.get("away"))
    return out


def _match_row(m: dict) -> dict:
    lg = m.get("league") or {}
    return {"pitch_id": m["id"], "date": (m.get("time_utc") or m.get("date") or "")[:10], "time_utc": m.get("time_utc"),
            "league": lg.get("name", ""), "league_id": lg.get("id", ""),
            "home": (m.get("home_team") or {}).get("name", ""), "away": (m.get("away_team") or {}).get("name", ""),
            "hg": m.get("score_home"), "ag": m.get("score_away"), "status": m.get("status")}


def update_history(budget_s: float = 200) -> pd.DataFrame:
    if not KEY:
        return pd.read_csv(RESULTS_FILE) if RESULTS_FILE.exists() else pd.DataFrame()
    t0 = time.time()
    bud = Budget()
    leagues_cc = read_json(DATA / "pitch_leagues.json", {}) or {}
    if not leagues_cc or time.time() - leagues_cc.get("_ts", 0) > 7 * 86400:
        lg = _get("/leagues") if bud.take() else None
        if lg:
            leagues_cc = {l["id"]: l.get("country_code", "") for l in lg.get("leagues", [])}
            leagues_cc["_ts"] = time.time()
            write_json(DATA / "pitch_leagues.json", leagues_cc)
    days = read_json(DAYS_FILE, {}) or {}
    old = pd.read_csv(RESULTS_FILE) if RESULTS_FILE.exists() else pd.DataFrame()
    have = set(old["pitch_id"]) if not old.empty else set()
    today = now_utc().date()
    want = [(today - timedelta(days=i)).isoformat() for i in range(1, BACK_DAYS + 1)]
    todo = want[:3] + [d for d in want[3:] if d not in days]
    rows = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for d in todo:
            if time.time() - t0 > budget_s or not bud.take():
                break
            lst = _get(f"/date/{d}")
            if lst is None:
                continue
            ms = [_match_row(m) for m in lst.get("matches", []) if m.get("status") == "finished"]
            ms = [m for m in ms if m["pitch_id"] not in have]
            if not bud.take(len(ms)):
                break
            stats = list(pool.map(lambda m: _get(f"/matches/{m['pitch_id']}/stats"), ms))
            for m, st in zip(ms, stats):
                if st:
                    m.update(parse_stats(st))
                m["country"] = COUNTRY.get(leagues_cc.get(m["league_id"], ""), leagues_cc.get(m["league_id"], ""))
                rows.append(m)
            days[d] = len(ms)
    bud.save()
    if rows:
        new = pd.DataFrame(rows)
        allr = pd.concat([old, new], ignore_index=True) if not old.empty else new
        allr = allr.drop_duplicates(subset=["pitch_id"], keep="last")
        cutoff = (today - timedelta(days=BACK_DAYS + 5)).isoformat()
        allr = allr[allr["date"].astype(str) >= cutoff]
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
            gz.write(allr.to_csv(index=False).encode("utf-8"))
        RESULTS_FILE.write_bytes(buf.getvalue())
        old = allr
    write_json(DAYS_FILE, {d: n for d, n in days.items() if d >= want[-1]})
    n_xg = int(old["xg_h"].notna().sum()) if not old.empty and "xg_h" in old else 0
    log.info("PitchAPI: %d days stored, %d matches (%d with real xG), %d requests used today",
             len(days), len(old), n_xg, bud.b["used"])
    return old


def attach_xg(hist: pd.DataFrame, pitch: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add real xG columns (xg_h, xg_a) to the history, and append matches from leagues it does not have."""
    if pitch is None:
        pitch = pd.read_csv(RESULTS_FILE) if RESULTS_FILE.exists() else pd.DataFrame()
    if pitch.empty or hist.empty:
        return hist
    p = pitch.dropna(subset=["hg", "ag"]).copy()
    p = p[p["xg_h"].notna()] if "xg_h" in p else p.iloc[0:0]
    if p.empty:
        return hist
    p["d"] = pd.to_datetime(p["date"], errors="coerce").dt.normalize()
    h = hist.copy()
    h["d"] = pd.to_datetime(h["date"], errors="coerce").dt.normalize()
    if "xg_h" not in h:
        h["xg_h"], h["xg_a"] = np.nan, np.nan
    # 1) map each PitchAPI team onto a history team of the same country (one identity per club)
    pools = {}
    for c, grp in h.groupby("country"):
        pools[c] = {norm_team(str(t)) for t in pd.unique(pd.concat([grp["home"], grp["away"]]))}
    mapping = {}
    for c, grp in p.groupby("country"):
        pool = pools.get(c, set())
        for t in pd.unique(pd.concat([grp["home"], grp["away"]])):
            nt = norm_team(str(t))
            if nt in pool:
                mapping[(c, t)] = nt
            elif pool:
                best = max(pool, key=lambda q: name_sim(nt, q))
                mapping[(c, t)] = best if name_sim(nt, best) >= 0.86 else None
            else:
                mapping[(c, t)] = None
    # 2) index the history by (day, home, away)
    idx = {}
    for i, (d, hn, an) in enumerate(zip(h["d"], h["home"], h["away"])):
        if not pd.isna(d):
            idx[(d, norm_team(str(hn)), norm_team(str(an)))] = i
    xh, xa = h["xg_h"].to_numpy(dtype=float, copy=True), h["xg_a"].to_numpy(dtype=float, copy=True)
    extra, matched = [], 0
    for r in p.itertuples(index=False):
        mh, ma = mapping.get((r.country, r.home)), mapping.get((r.country, r.away))
        hit = None
        if mh and ma:
            for d in (r.d, r.d - pd.Timedelta(days=1), r.d + pd.Timedelta(days=1)):
                hit = idx.get((d, mh, ma))
                if hit is not None:
                    break
        if hit is not None:
            xh[hit], xa[hit] = r.xg_h, r.xg_a
            matched += 1
        elif mh is None and ma is None and isinstance(r.country, str) and r.country and "women" not in str(r.league).lower():
            # both clubs unknown to the other sources -> a league they do not cover: add the match
            extra.append({"date": r.d, "home": r.home, "away": r.away, "hg": r.hg, "ag": r.ag,
                          "hs": getattr(r, "shots_h", np.nan), "as_": getattr(r, "shots_a", np.nan),
                          "hst": getattr(r, "sot_h", np.nan), "ast": getattr(r, "sot_a", np.nan),
                          "odds_h": np.nan, "odds_d": np.nan, "odds_a": np.nan, "code": "pitch:" + str(r.league),
                          "country": r.country, "league": r.league, "xg_h": r.xg_h, "xg_a": r.xg_a})
    h["xg_h"], h["xg_a"] = xh, xa
    h = h.drop(columns=["d"])
    if extra:
        h = pd.concat([h, pd.DataFrame(extra)], ignore_index=True).sort_values("date", kind="stable").reset_index(drop=True)
    log.info("Real xG attached to %d matches; %d extra matches from PitchAPI-only leagues", matched, len(extra))
    return h
