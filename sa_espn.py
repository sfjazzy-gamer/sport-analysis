"""
sa_espn.py - free ESPN data (no key needed)

* results with shots / shots on target for ~100 leagues that football-data.co.uk does not cover
  (Australia, Colombia, Ecuador, India, Saudi Arabia, Central America, lower divisions, cups ...)
* today's / tomorrow's events, used to find confirmed starting line-ups about an hour before kickoff

History is kept in data/espn_results.csv.gz and grows a few weeks per run until ~400 days are stored.
"""
from __future__ import annotations

import gzip
import io
import json
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from sa_core import DATA, SPECIAL_SIDE, http_get, is_special_side, log, name_sim, norm_team, now_utc, read_json, write_json

BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
RESULTS_FILE = DATA / "espn_results.csv.gz"
DAYS_FILE = DATA / "espn_days.json"
SUMMARY_CACHE = DATA / "espn_lineups.json"
BACK_DAYS = 400

COUNTRY = {
    "eng": "England", "sco": "Scotland", "ger": "Germany", "ita": "Italy", "esp": "Spain", "fra": "France",
    "ned": "Netherlands", "bel": "Belgium", "por": "Portugal", "tur": "Turkey", "gre": "Greece", "arg": "Argentina",
    "aut": "Austria", "bra": "Brazil", "chn": "China", "den": "Denmark", "fin": "Finland", "irl": "Ireland",
    "jpn": "Japan", "mex": "Mexico", "nor": "Norway", "pol": "Poland", "rou": "Romania", "swe": "Sweden",
    "sui": "Switzerland", "usa": "USA", "rus": "Russia", "aus": "Australia", "col": "Colombia", "per": "Peru",
    "ecu": "Ecuador", "bol": "Bolivia", "chi": "Chile", "uru": "Uruguay", "par": "Paraguay", "ven": "Venezuela",
    "hon": "Honduras", "crc": "Costa Rica", "gua": "Guatemala", "slv": "El Salvador", "ind": "India",
    "ksa": "Saudi Arabia", "kor": "South Korea", "tha": "Thailand", "mys": "Malaysia", "idn": "Indonesia",
    "rsa": "South Africa", "nga": "Nigeria", "gha": "Ghana", "egy": "Egypt", "mar": "Morocco", "tun": "Tunisia",
    "isr": "Israel", "cyp": "Cyprus", "cze": "Czech Republic", "svk": "Slovakia", "hun": "Hungary", "srb": "Serbia",
    "cro": "Croatia", "bul": "Bulgaria", "ukr": "Ukraine", "uae": "United Arab Emirates", "qat": "Qatar",
    "can": "Canada", "nzl": "New Zealand", "wal": "Wales", "nir": "Northern Ireland", "isl": "Iceland",
}
# leagues already covered (with odds) by football-data.co.uk - never double count them
FD_COVERED = {"eng.1", "eng.2", "eng.3", "eng.4", "eng.5", "sco.1", "sco.2", "sco.3", "sco.4", "ger.1", "ger.2",
              "ita.1", "ita.2", "esp.1", "esp.2", "fra.1", "fra.2", "ned.1", "bel.1", "por.1", "tur.1", "gre.1",
              "arg.1", "aut.1", "bra.1", "chn.1", "den.1", "fin.1", "irl.1", "jpn.1", "mex.1", "nor.1", "pol.1",
              "rou.1", "swe.1", "sui.1", "usa.1", "rus.1"}
SKIP_PARTS = (".w.", "ncaa", "u17", "u19", "u20", "u21", "u23", "youth", "friendly", "olympic")


def _stat(comp: dict, name: str):
    for s in comp.get("statistics") or []:
        if s.get("name") == name:
            try:
                return float(s.get("displayValue"))
            except (TypeError, ValueError):
                return np.nan
    return np.nan


def fetch_day(day: str) -> tuple[list, list] | None:
    """day = YYYYMMDD -> (finished matches, all events incl. upcoming). None if ESPN did not answer."""
    r = http_get(f"{BASE}/scorepanel", params={"dates": day}, timeout=40, retries=1)
    if r is None or r.status_code != 200:
        return None
    try:
        blocks = r.json().get("scores", [])
    except ValueError:
        return None
    done, events = [], []
    for blk in blocks:
        lg = (blk.get("leagues") or [{}])[0]
        slug, lname = lg.get("slug", ""), lg.get("name", "")
        for ev in blk.get("events", []):
            comp = (ev.get("competitions") or [{}])[0]
            teams = {c.get("homeAway"): c for c in comp.get("competitors", [])}
            if "home" not in teams or "away" not in teams:
                continue
            h, a = teams["home"], teams["away"]
            st = (comp.get("status") or ev.get("status") or {}).get("type", {})
            row = {"espn_id": ev.get("id"), "slug": slug, "league_name": lname, "date": ev.get("date"),
                   "home": h["team"].get("displayName", ""), "away": a["team"].get("displayName", ""),
                   "state": st.get("state"), "completed": bool(st.get("completed")), "status": st.get("name", "")}
            events.append(row)
            if row["completed"] and st.get("name") in ("STATUS_FULL_TIME", "STATUS_FINAL", "STATUS_FINAL_AET", "STATUS_FINAL_PEN",
                                                       "STATUS_END_OF_EXTRATIME", "STATUS_FINAL_ET"):
                try:
                    hg, ag = int(h.get("score")), int(a.get("score"))
                except (TypeError, ValueError):
                    continue
                if st.get("name") in ("STATUS_FINAL_PEN",):
                    pass   # score is the result after extra time; fine for goals statistics
                done.append(dict(row, hg=hg, ag=ag, hs=_stat(h, "totalShots"), as_=_stat(a, "totalShots"),
                                 hst=_stat(h, "shotsOnTarget"), ast=_stat(a, "shotsOnTarget")))
    return done, events


def update_history(max_days: int = 40, budget_s: float = 240) -> pd.DataFrame:
    """Refresh the last 3 days and backfill older days until ~400 days are stored."""
    days = read_json(DAYS_FILE, {}) or {}
    old = pd.read_csv(RESULTS_FILE, dtype={"espn_id": str}) if RESULTS_FILE.exists() else pd.DataFrame()
    today = now_utc().date()
    want = [(today - timedelta(days=i)).strftime("%Y%m%d") for i in range(1, BACK_DAYS + 1)]
    todo = want[:3] + [d for d in want[3:] if d not in days]
    t0, rows, fetched = time.time(), [], 0
    for d in todo[:max_days]:
        if time.time() - t0 > budget_s:
            break
        got = fetch_day(d)
        if got is None:
            continue
        rows.extend(got[0])
        days[d] = len(got[0])
        fetched += 1
    if rows:
        new = pd.DataFrame(rows)
        allr = pd.concat([old, new], ignore_index=True) if not old.empty else new
        allr = allr.drop_duplicates(subset=["espn_id"], keep="last")
        cutoff = (pd.Timestamp(today) - pd.Timedelta(days=BACK_DAYS + 5)).isoformat()
        allr = allr[allr["date"].astype(str) >= cutoff[:10]]
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
            gz.write(allr.to_csv(index=False).encode("utf-8"))
        RESULTS_FILE.write_bytes(buf.getvalue())
        old = allr
    write_json(DAYS_FILE, {d: n for d, n in days.items() if d >= want[-1]})
    log.info("ESPN: %d days fetched now, %d days stored, %d results", fetched, len(days), len(old))
    return old


def frame_for_model(espn: pd.DataFrame, fd: pd.DataFrame, all_leagues: bool = False) -> pd.DataFrame:
    """ESPN results in the football-data schema, for leagues football-data does not have.
    Team names are mapped to football-data names in the same country, so cup games connect the leagues."""
    if espn is None or espn.empty:
        return pd.DataFrame()
    e = espn.copy()
    e["prefix"] = e["slug"].astype(str).str.split(".").str[0]
    keep = (~e["slug"].isin(FD_COVERED) & e["prefix"].isin(COUNTRY.keys())
            & ~e["slug"].astype(str).apply(lambda s: any(p in s for p in SKIP_PARTS))
            & ~e["league_name"].astype(str).apply(lambda s: bool(SPECIAL_SIDE.search(s))))
    if all_leagues:                              # used only to settle finished matches
        keep = pd.Series(True, index=e.index)
    e = e[keep]
    if e.empty:
        return pd.DataFrame()
    e["country"] = e["prefix"].map(COUNTRY).fillna(e["prefix"])
    # map ESPN team names onto football-data names (same country) so each club has one identity
    if fd is not None and not fd.empty:
        pools = {}
        for c, grp in fd.groupby("country"):
            pools[c] = {norm_team(t): t for t in pd.unique(pd.concat([grp["home"], grp["away"]]))}
        mapping = {}
        for c, grp in e.groupby("country"):
            pool = pools.get(c)
            if not pool:
                continue
            for t in pd.unique(pd.concat([grp["home"], grp["away"]])):
                nt = norm_team(t)
                if nt in pool:
                    mapping[(c, t)] = pool[nt]
                    continue
                best = max(pool, key=lambda p: name_sim(nt, p))
                if name_sim(nt, best) >= 0.9:
                    mapping[(c, t)] = pool[best]
        if mapping:
            e["home"] = [mapping.get((c, t), t) for c, t in zip(e["country"], e["home"])]
            e["away"] = [mapping.get((c, t), t) for c, t in zip(e["country"], e["away"])]
    out = pd.DataFrame({
        "date": pd.to_datetime(e["date"], utc=True, errors="coerce").dt.tz_localize(None).dt.normalize(),
        "home": e["home"].astype(str), "away": e["away"].astype(str),
        "hg": pd.to_numeric(e["hg"], errors="coerce"), "ag": pd.to_numeric(e["ag"], errors="coerce"),
        "hs": pd.to_numeric(e["hs"], errors="coerce"), "as_": pd.to_numeric(e["as_"], errors="coerce"),
        "hst": pd.to_numeric(e["hst"], errors="coerce"), "ast": pd.to_numeric(e["ast"], errors="coerce"),
        "odds_h": np.nan, "odds_d": np.nan, "odds_a": np.nan,
        "code": "espn:" + e["slug"].astype(str), "country": e["country"], "league": e["league_name"].astype(str),
    }).dropna(subset=["date", "hg", "ag"])
    return out


def combined_history(fd: pd.DataFrame, espn: pd.DataFrame | None = None) -> pd.DataFrame:
    if espn is None:
        espn = pd.read_csv(RESULTS_FILE, dtype={"espn_id": str}) if RESULTS_FILE.exists() else pd.DataFrame()
    extra = frame_for_model(espn, fd)
    if extra.empty:
        return fd
    allm = pd.concat([fd, extra], ignore_index=True)
    allm = allm.drop_duplicates(subset=["date", "home", "away"]).sort_values("date", kind="stable").reset_index(drop=True)
    log.info("History: %d football-data + %d ESPN matches (%d extra leagues)", len(fd), len(extra), extra["code"].nunique())
    return allm


# ---------------------------------------------------------------------------
# Confirmed starting line-ups (about 60 minutes before kickoff)
# ---------------------------------------------------------------------------
def _summary(slug: str, eid: str) -> dict | None:
    r = http_get(f"{BASE}/{slug}/summary", params={"event": eid}, timeout=30, retries=1)
    if r is None or r.status_code != 200:
        return None
    try:
        return r.json()
    except ValueError:
        return None


def _starters(js: dict) -> dict:
    out = {}
    for ro in js.get("rosters") or []:
        side = ro.get("homeAway") or ""
        names = [p.get("athlete", {}).get("displayName", "") for p in ro.get("roster", []) if p.get("starter")]
        if names:
            out[side or ro.get("team", {}).get("displayName", "")] = names
    return out


def _team_recent_events(results: pd.DataFrame, slug_country: str, team: str, before: str, n: int = 3) -> list:
    if results is None or results.empty:
        return []
    nt = norm_team(team)
    r = results[(results["date"].astype(str) < before)]
    r = r[r["slug"].astype(str).str.startswith(slug_country + ".")]
    hit = r[(r["home"].map(lambda t: name_sim(norm_team(t), nt) >= 0.9)) | (r["away"].map(lambda t: name_sim(norm_team(t), nt) >= 0.9))]
    hit = hit.sort_values("date").tail(n)
    return [(row.slug, str(row.espn_id), row.home, row.away) for row in hit.itertuples(index=False)]


def lineups_for(fixtures: list, results: pd.DataFrame, now: datetime, max_calls: int = 60) -> dict:
    """For fixtures starting within 90 minutes: confirmed XI and regular starters who are missing."""
    cache = read_json(SUMMARY_CACHE, {}) or {}
    soon = [f for f in fixtures if 0 < f["kickoff"] - now.timestamp() <= 90 * 60]
    if not soon:
        return {}
    days = sorted({datetime.fromtimestamp(f["kickoff"], tz=now.tzinfo).strftime("%Y%m%d") for f in soon})
    events = []
    for d in days:
        got = fetch_day(d)
        if got:
            events.extend(got[1])
    calls, out = 0, {}
    for fx in soon:
        nh, na = norm_team(fx["home"]), norm_team(fx["away"])
        best, bs = None, 0.0
        for ev in events:
            try:
                ets = datetime.fromisoformat(ev["date"].replace("Z", "+00:00")).timestamp()
            except (ValueError, AttributeError):
                continue
            if abs(ets - fx["kickoff"]) > 3 * 3600:
                continue
            s = min(name_sim(nh, norm_team(ev["home"])), name_sim(na, norm_team(ev["away"])))
            if s > bs:
                best, bs = ev, s
        if not best or bs < 0.8 or calls >= max_calls:
            continue
        js = _summary(best["slug"], best["espn_id"])
        calls += 1
        if not js:
            continue
        xi = _starters(js)
        if not xi.get("home") or not xi.get("away"):
            out[fx["id"]] = {"announced": False}
            continue
        res = {"announced": True, "home_xi": xi["home"], "away_xi": xi["away"]}
        prefix = best["slug"].split(".")[0]
        for side, team in (("home", best["home"]), ("away", best["away"])):
            usual = {}
            for slug, eid, h, a in _team_recent_events(results, prefix, team, best["date"][:10]):
                key = f"{slug}:{eid}"
                if key not in cache and calls < max_calls:
                    sj = _summary(slug, eid)
                    calls += 1
                    if sj:
                        st = _starters(sj)
                        cache[key] = {"home": st.get("home", []), "away": st.get("away", []), "h": h, "a": a, "ts": time.time()}
                ent = cache.get(key)
                if not ent:
                    continue
                mine = ent["home"] if name_sim(norm_team(ent["h"]), norm_team(team)) >= 0.9 else ent["away"]
                for p in mine:
                    usual[p] = usual.get(p, 0) + 1
            regulars = [p for p, c in usual.items() if c >= 2]
            res[f"{side}_missing_regulars"] = [p for p in regulars if p not in xi[side]]
            res[f"{side}_regulars_known"] = len(regulars)
        out[fx["id"]] = res
    cutoff = time.time() - 30 * 86400
    write_json(SUMMARY_CACHE, {k: v for k, v in cache.items() if v.get("ts", 0) > cutoff})
    if out:
        log.info("Line-ups: %d fixtures checked, %d announced (%d ESPN calls)", len(out),
                 sum(1 for v in out.values() if v.get("announced")), calls)
    return out
