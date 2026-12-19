"""
sa_core.py - shared code for cloud_train.py and hourly_runner.py

* Paths, logging, HTTP with retries
* football-data.co.uk downloader (results, shots, odds) with an on-disk cache
* ClubElo daily ratings
* Team-name normalisation and fuzzy matching (bookmaker names <-> football-data names)
* FeatureBuilder: chronological Elo, rolling Last-5 / Last-10 form, shots, O2.5 %, GG %, H2H
  (the SAME code builds training rows and live pre-kickoff features, so they always match)
"""

from __future__ import annotations

import io
import json
import logging
import math
import os
import re
import time
import unicodedata
from functools import lru_cache
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from rapidfuzz import fuzz

# ---------------------------------------------------------------------------
# Paths & logging
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"            # committed state (opening odds, logs, API caches)
MODELS = ROOT / "models"        # committed models
CACHE = ROOT / ".cache"         # downloaded CSVs (GitHub Actions cache, not committed)
DEPLOY = ROOT / "deploy"        # files uploaded to Whogohost by FTP
for _d in (DATA, MODELS, CACHE, DEPLOY):
    _d.mkdir(parents=True, exist_ok=True)

WAT = ZoneInfo("Africa/Lagos")
UTC = timezone.utc

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("sport-analysis")

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")

_session = requests.Session()
_session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "en-GB,en;q=0.9"})


def http_get(url: str, *, headers: dict | None = None, params: dict | None = None,
             timeout: int = 30, retries: int = 2, pause: float = 1.5) -> requests.Response | None:
    """GET with a couple of polite retries. Returns None when the site cannot be reached."""
    for attempt in range(retries + 1):
        try:
            r = _session.get(url, headers=headers, params=params, timeout=timeout)
            if r.status_code in (429, 502, 503, 504) and attempt < retries:
                time.sleep(pause * (attempt + 1) * 2)
                continue
            return r
        except requests.RequestException as exc:
            if attempt >= retries:
                log.warning("GET failed %s: %s", url[:120], exc)
                return None
            time.sleep(pause * (attempt + 1))
    return None


def now_utc() -> datetime:
    return datetime.now(UTC)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def write_json(path: Path, data, compact: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":") if compact else None,
                      indent=None if compact else 1, default=_json_default)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (datetime, pd.Timestamp)):
        return o.isoformat()
    return str(o)


def clean_num(v, nd=3):
    """Float rounded for JSON; NaN/None -> None."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, nd)


# ---------------------------------------------------------------------------
# Leagues on football-data.co.uk
# ---------------------------------------------------------------------------
# code: (country pool for Elo/team identity, display name)
MAIN_LEAGUES = {
    "E0": ("England", "Premier League"), "E1": ("England", "Championship"), "E2": ("England", "League One"),
    "E3": ("England", "League Two"), "EC": ("England", "National League"),
    "SC0": ("Scotland", "Premiership"), "SC1": ("Scotland", "Championship"),
    "SC2": ("Scotland", "League One"), "SC3": ("Scotland", "League Two"),
    "D1": ("Germany", "Bundesliga"), "D2": ("Germany", "2. Bundesliga"),
    "I1": ("Italy", "Serie A"), "I2": ("Italy", "Serie B"),
    "SP1": ("Spain", "LaLiga"), "SP2": ("Spain", "Segunda"),
    "F1": ("France", "Ligue 1"), "F2": ("France", "Ligue 2"),
    "N1": ("Netherlands", "Eredivisie"), "B1": ("Belgium", "Pro League"),
    "P1": ("Portugal", "Primeira Liga"), "T1": ("Turkey", "Super Lig"), "G1": ("Greece", "Super League"),
}
EXTRA_LEAGUES = {
    "ARG": ("Argentina", "Primera Division"), "AUT": ("Austria", "Bundesliga"), "BRA": ("Brazil", "Serie A"),
    "CHN": ("China", "Super League"), "DNK": ("Denmark", "Superliga"), "FIN": ("Finland", "Veikkausliiga"),
    "IRL": ("Ireland", "Premier Division"), "JPN": ("Japan", "J1 League"), "MEX": ("Mexico", "Liga MX"),
    "NOR": ("Norway", "Eliteserien"), "POL": ("Poland", "Ekstraklasa"), "ROU": ("Romania", "Liga I"),
    "SWE": ("Sweden", "Allsvenskan"), "SWZ": ("Switzerland", "Super League"), "USA": ("USA", "MLS"),
}
FD_BASE = "https://www.football-data.co.uk"


def season_code(dt: datetime, back: int = 0) -> str:
    start = (dt.year if dt.month >= 7 else dt.year - 1) - back
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def _first(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """First non-empty numeric column among `cols` (row-wise fallback)."""
    out = pd.Series(np.nan, index=df.index, dtype="float64")
    for c in cols:
        if c in df.columns:
            out = out.fillna(pd.to_numeric(df[c], errors="coerce"))
    return out


def parse_fd_csv(text: str, code: str) -> pd.DataFrame:
    """Normalise a football-data CSV (main or 'new' league format) to one schema."""
    try:
        raw = pd.read_csv(io.StringIO(text), on_bad_lines="skip", low_memory=False)
    except Exception:
        return pd.DataFrame()
    raw.columns = [str(c).strip().lstrip("\ufeff") for c in raw.columns]
    if "HomeTeam" in raw.columns:
        home, away, hg, ag = "HomeTeam", "AwayTeam", "FTHG", "FTAG"
    elif "Home" in raw.columns:
        home, away, hg, ag = "Home", "Away", "HG", "AG"
    else:
        return pd.DataFrame()
    if "Date" not in raw.columns:
        return pd.DataFrame()
    df = pd.DataFrame({
        "date": pd.to_datetime(raw["Date"].astype(str).str.strip(), dayfirst=True, errors="coerce", format="mixed"),
        "home": raw[home].astype(str).str.strip(),
        "away": raw[away].astype(str).str.strip(),
        "hg": pd.to_numeric(raw[hg], errors="coerce"),
        "ag": pd.to_numeric(raw[ag], errors="coerce"),
        "hs": _first(raw, ["HS"]), "as_": _first(raw, ["AS"]),
        "hst": _first(raw, ["HST"]), "ast": _first(raw, ["AST"]),
        # pre-match average odds first, then Pinnacle / Bet365, then closing as a last resort
        "odds_h": _first(raw, ["AvgH", "BbAvH", "PSH", "B365H", "AvgCH", "PSCH", "B365CH"]),
        "odds_d": _first(raw, ["AvgD", "BbAvD", "PSD", "B365D", "AvgCD", "PSCD", "B365CD"]),
        "odds_a": _first(raw, ["AvgA", "BbAvA", "PSA", "B365A", "AvgCA", "PSCA", "B365CA"]),
        "odds_ch": _first(raw, ["PSCH", "AvgCH", "B365CH"]),
        "odds_cd": _first(raw, ["PSCD", "AvgCD", "B365CD"]),
        "odds_ca": _first(raw, ["PSCA", "AvgCA", "B365CA"]),
        "odds_o25": _first(raw, ["Avg>2.5", "BbAv>2.5", "P>2.5", "B365>2.5", "AvgC>2.5", "PC>2.5"]),
        "odds_u25": _first(raw, ["Avg<2.5", "BbAv<2.5", "P<2.5", "B365<2.5", "AvgC<2.5", "PC<2.5"]),
    })
    country, league = (MAIN_LEAGUES.get(code) or EXTRA_LEAGUES.get(code) or ("Other", code))
    df["code"] = code
    df["country"] = country
    df["league"] = league
    df = df.dropna(subset=["date", "hg", "ag"])
    df = df[(df["home"] != "nan") & (df["away"] != "nan")]
    df["date"] = df["date"].dt.tz_localize(None)
    return df


def download_football_data(seasons: int = 5, refresh_hours: float = 12, include_extra: bool = True) -> pd.DataFrame:
    """Download (or reuse cached) football-data CSVs and return one tidy DataFrame of finished matches."""
    fd_dir = CACHE / "football-data"
    fd_dir.mkdir(parents=True, exist_ok=True)
    now = now_utc()
    jobs = []
    for code in MAIN_LEAGUES:
        for back in range(seasons):
            s = season_code(now, back)
            jobs.append((code, f"{FD_BASE}/mmz4281/{s}/{code}.csv", fd_dir / f"{code}_{s}.csv", back == 0))
    if include_extra:
        for code in EXTRA_LEAGUES:
            jobs.append((code, f"{FD_BASE}/new/{code}.csv", fd_dir / f"{code}_all.csv", True))

    frames, downloaded = [], 0
    for code, url, path, is_current in jobs:
        fresh = path.exists() and (not is_current or (time.time() - path.stat().st_mtime) < refresh_hours * 3600)
        if not fresh:
            r = http_get(url, timeout=40)
            if r is not None and r.status_code == 200 and len(r.content) > 300:
                path.write_bytes(r.content)
                downloaded += 1
                time.sleep(0.3)
        if path.exists():
            text = path.read_bytes().decode("utf-8", errors="replace")
            df = parse_fd_csv(text, code)
            if not df.empty:
                frames.append(df)
    if not frames:
        raise RuntimeError("No football-data.co.uk files could be downloaded or read.")
    data = pd.concat(frames, ignore_index=True)
    data = data[data["date"] >= pd.Timestamp(now.replace(tzinfo=None)) - pd.Timedelta(days=365 * seasons + 60)]
    data = data.drop_duplicates(subset=["date", "home", "away"]).sort_values("date").reset_index(drop=True)
    log.info("football-data: %d matches from %d files (%d downloaded now)", len(data), len(frames), downloaded)
    return data


# ---------------------------------------------------------------------------
# ClubElo (http://clubelo.com) - one CSV with every club's current rating
# ---------------------------------------------------------------------------
def fetch_clubelo(max_age_hours: float = 20) -> dict:
    path = CACHE / "clubelo.json"
    cached = read_json(path, {})
    if cached and time.time() - cached.get("_ts", 0) < max_age_hours * 3600:
        return cached
    day = now_utc().strftime("%Y-%m-%d")
    r = http_get(f"http://api.clubelo.com/{day}", timeout=12, retries=0)
    if r is None or r.status_code != 200 or "Club" not in r.text[:200]:
        log.warning("ClubElo not reachable - keeping previous ratings (%d clubs)", len(cached) - 1 if cached else 0)
        return cached or {}
    df = pd.read_csv(io.StringIO(r.text))
    out = {"_ts": time.time()}
    for _, row in df.iterrows():
        out[str(row["Club"])] = {"elo": round(float(row["Elo"])), "country": str(row.get("Country", "")),
                                 "rank": None if pd.isna(row.get("Rank")) else int(row["Rank"])}
    write_json(path, out)
    log.info("ClubElo: %d clubs", len(out) - 1)
    return out


# ---------------------------------------------------------------------------
# Team names
# ---------------------------------------------------------------------------
ALIASES = {
    "man united": "manchester united", "man utd": "manchester united", "man city": "manchester city",
    "nott'm forest": "nottingham forest", "nottm forest": "nottingham forest", "forest": "nottingham forest",
    "wolves": "wolverhampton", "sheffield weds": "sheffield wednesday", "sheff wed": "sheffield wednesday",
    "sheffield utd": "sheffield united", "west brom": "west bromwich", "qpr": "queens park rangers",
    "ath madrid": "atletico madrid", "atletico": "atletico madrid", "ath bilbao": "athletic bilbao",
    "sociedad": "real sociedad", "betis": "real betis", "celta": "celta vigo", "espanol": "espanyol",
    "vallecano": "rayo vallecano", "m'gladbach": "borussia monchengladbach", "gladbach": "borussia monchengladbach",
    "ein frankfurt": "eintracht frankfurt", "frankfurt": "eintracht frankfurt", "fc koln": "koln",
    "paris sg": "paris saint germain", "psg": "paris saint germain", "st etienne": "saint etienne",
    "inter": "inter milan", "internazionale": "inter milan", "milan": "ac milan", "leverkusen": "bayer leverkusen",
    "dortmund": "borussia dortmund", "spurs": "tottenham", "tottenham hotspur": "tottenham",
    "sp lisbon": "sporting lisbon", "sporting cp": "sporting lisbon", "sp braga": "braga",
    "st gilloise": "union saint gilloise", "bayern munich": "bayern munchen", "bayern": "bayern munchen",
}
_STOP = re.compile(r"\b(fc|afc|cf|sc|ac|cd|sd|ud|club|calcio|ssc|vfb|vfl|tsg|fsv|sv|fk|nk|sk|bk|if|the|de|da|do|1)\b")


@lru_cache(maxsize=200000)
def norm_team(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower().strip()
    s = s.replace("&", " and ")
    s = ALIASES.get(s, s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\butd\b", "united", s)
    s = _STOP.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return ALIASES.get(s, s)


SPECIAL_SIDE = re.compile(r"\b(u\s?1[5-9]|u\s?2[0-3]|women|woman|ladies|\(w\)|reserves?|ii|youth|amateur)\b", re.I)


def is_special_side(name: str) -> bool:
    """Youth, women and reserve sides must never borrow senior-team statistics."""
    return bool(SPECIAL_SIDE.search(name)) or bool(re.search(r"\s(b|w)$", name.strip(), re.I))


def name_sim(a: str, b: str) -> float:
    """Similarity of two already-normalised names, 0..1."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    ta, tb = a.split(), b.split()
    short, long_ = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    if set(short) <= set(long_) and len("".join(short)) >= 4:
        return 0.92
    return fuzz.ratio(a, b) / 100.0


# ---------------------------------------------------------------------------
# Market helpers
# ---------------------------------------------------------------------------
def fair_pair(oa, ob) -> float:
    """Two-way odds (e.g. Over/Under 2.5) -> fair probability of the first outcome."""
    try:
        oa, ob = float(oa), float(ob)
        if min(oa, ob) <= 1.0 or math.isnan(oa) or math.isnan(ob):
            return np.nan
    except (TypeError, ValueError):
        return np.nan
    return (1 / oa) / (1 / oa + 1 / ob)


def devig(o1, ox, o2):
    """Bookmaker odds -> fair probabilities (margin removed) and the overround."""
    try:
        o1, ox, o2 = float(o1), float(ox), float(o2)
        if min(o1, ox, o2) <= 1.0:
            raise ValueError
    except (TypeError, ValueError):
        return (np.nan, np.nan, np.nan), np.nan
    inv = np.array([1 / o1, 1 / ox, 1 / o2])
    s = inv.sum()
    p = inv / s
    return (float(p[0]), float(p[1]), float(p[2])), float(s - 1)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
FEATURES = [
    "elo_home", "elo_away", "elo_diff",
    "h_gf5", "h_ga5", "h_gf10", "h_ga10", "h_pts10", "h_home_gf5", "h_home_ga5",
    "h_sot10", "h_sot_ratio10", "h_o25_10", "h_btts10",
    "a_gf5", "a_ga5", "a_gf10", "a_ga10", "a_pts10", "a_away_gf5", "a_away_ga5",
    "a_sot10", "a_sot_ratio10", "a_o25_10", "a_btts10",
    "h2h_n", "h2h_home_w", "h2h_draw", "h2h_away_w", "h2h_avg_goals",
    "mkt_p1", "mkt_px", "mkt_p2", "mkt_overround",
    "n_hist_home", "n_hist_away",
]
# v2 additions: shot-based expected goals (for and against) and the bookmakers' Over 2.5 price
FEATURES_V2 = FEATURES + ["h_xg10", "h_xga10", "a_xg10", "a_xga10", "h_xg_home5", "a_xg_away5", "xg_sum", "mkt_o25"]
# v3: how each competition behaves (home advantage, draws, goals) - leagues differ a lot
FEATURES_V3 = FEATURES_V2 + ["lg_hw", "lg_dr", "lg_goals"]
# v4: fixture congestion - rest days and games played in the last 14 days (tired teams concede more)
FEATURES_V4 = FEATURES_V3 + ["h_rest", "a_rest", "h_n14", "a_n14", "rest_diff"]


def xg_estimate(shots, sot) -> float:
    """Shot-based expected goals (no free xG feed reaches GitHub): ~0.30 per shot on target, ~0.035 per other shot."""
    try:
        sot = float(sot)
    except (TypeError, ValueError):
        return np.nan
    if math.isnan(sot):
        return np.nan
    try:
        shots = float(shots)
    except (TypeError, ValueError):
        shots = np.nan
    off = max(0.0, shots - sot) if not math.isnan(shots) else sot * 1.6
    return 0.30 * sot + 0.035 * off
ELO_START, ELO_HOME_ADV, ELO_K = 1500.0, 60.0, 20.0


class FeatureBuilder:
    """
    Walk matches in date order. features() is called BEFORE update(), so every feature
    only uses information available before kickoff (no leakage).
    Teams are identified by (country pool, football-data name).
    """

    def __init__(self):
        self.elo: dict = defaultdict(lambda: ELO_START)
        self.last10: dict = defaultdict(lambda: deque(maxlen=10))   # all matches
        self.home5: dict = defaultdict(lambda: deque(maxlen=5))     # home matches only
        self.away5: dict = defaultdict(lambda: deque(maxlen=5))     # away matches only
        self.h2h: dict = defaultdict(lambda: deque(maxlen=5))
        self.count: dict = defaultdict(int)
        self.last_seen: dict = {}
        self.pool_teams: dict = defaultdict(set)                    # country -> team names
        self.league: dict = defaultdict(lambda: deque(maxlen=400))  # competition -> recent (result, goals)
        self.dates: dict = defaultdict(lambda: deque(maxlen=8))     # team -> recent match dates (fixture congestion)

    @staticmethod
    def _avg(seq, idx):
        vals = [m[idx] for m in seq if m[idx] is not None and not (isinstance(m[idx], float) and math.isnan(m[idx]))]
        return float(np.mean(vals)) if vals else np.nan

    def team_block(self, key, prefix: str, venue: str) -> dict:
        l10 = list(self.last10[key])
        l5 = l10[-5:]
        venue_q = self.home5[key] if venue == "home" else self.away5[key]
        # record = (gf, ga, pts, shots, sot, o25, btts, result_letter, xg_for, xg_against)
        shots = self._avg(l10, 3)
        sot = self._avg(l10, 4)
        return {
            f"{prefix}_xg10": self._avg(l10, 8), f"{prefix}_xga10": self._avg(l10, 9),
            f"{prefix}_xg_{venue}5": self._avg(venue_q, 8),
            f"{prefix}_gf5": self._avg(l5, 0), f"{prefix}_ga5": self._avg(l5, 1),
            f"{prefix}_gf10": self._avg(l10, 0), f"{prefix}_ga10": self._avg(l10, 1),
            f"{prefix}_pts10": self._avg(l10, 2),
            f"{prefix}_{venue}_gf5": self._avg(venue_q, 0), f"{prefix}_{venue}_ga5": self._avg(venue_q, 1),
            f"{prefix}_sot10": sot,
            f"{prefix}_sot_ratio10": (sot / shots) if shots and not math.isnan(shots) and shots > 0 and not math.isnan(sot) else np.nan,
            f"{prefix}_o25_10": self._avg(l10, 5), f"{prefix}_btts10": self._avg(l10, 6),
        }

    def league_block(self, code) -> dict:
        """How this competition behaves: home-win rate, draw rate and goals per match (last 400 matches)."""
        lg = self.league.get(code) if code is not None else None
        if not lg or len(lg) < 40:
            return {"lg_hw": np.nan, "lg_dr": np.nan, "lg_goals": np.nan}
        n = len(lg)
        return {"lg_hw": sum(1 for r, _ in lg if r == 0) / n, "lg_dr": sum(1 for r, _ in lg if r == 1) / n,
                "lg_goals": sum(g for _, g in lg) / n}

    def congestion(self, key, when) -> tuple[float, float]:
        """Days since the team's last match (capped at 21) and matches played in the 14 days before this one."""
        ds = self.dates.get(key)
        if when is None or not ds:
            return np.nan, np.nan
        w = pd.Timestamp(when).normalize()
        past = [d for d in ds if d < w]
        if not past:
            return np.nan, np.nan
        return float(min(21, (w - past[-1]).days)), float(sum(1 for d in past if (w - d).days <= 14))

    def features(self, hkey, akey, odds=(np.nan, np.nan, np.nan), o25_odds=(np.nan, np.nan), code=None, when=None) -> dict:
        f = {"elo_home": self.elo[hkey], "elo_away": self.elo[akey]}
        f.update(self.league_block(code))
        hr, hn = self.congestion(hkey, when)
        ar, an = self.congestion(akey, when)
        f.update({"h_rest": hr, "a_rest": ar, "h_n14": hn, "a_n14": an,
                  "rest_diff": hr - ar if not (math.isnan(hr) or math.isnan(ar)) else np.nan})
        f["elo_diff"] = f["elo_home"] + ELO_HOME_ADV - f["elo_away"]
        f.update(self.team_block(hkey, "h", "home"))
        f.update(self.team_block(akey, "a", "away"))
        meets = list(self.h2h[frozenset((hkey, akey))])
        if meets:
            hw = sum(1 for (hk, hg, ag) in meets if (hg > ag and hk == hkey) or (ag > hg and hk != hkey))
            dr = sum(1 for (_, hg, ag) in meets if hg == ag)
            f.update({"h2h_n": len(meets), "h2h_home_w": hw / len(meets), "h2h_draw": dr / len(meets),
                      "h2h_away_w": (len(meets) - hw - dr) / len(meets),
                      "h2h_avg_goals": float(np.mean([hg + ag for (_, hg, ag) in meets]))})
        else:
            f.update({"h2h_n": 0, "h2h_home_w": np.nan, "h2h_draw": np.nan, "h2h_away_w": np.nan, "h2h_avg_goals": np.nan})
        (p1, px, p2), over = devig(*odds)
        f.update({"mkt_p1": p1, "mkt_px": px, "mkt_p2": p2, "mkt_overround": over,
                  "n_hist_home": self.count[hkey], "n_hist_away": self.count[akey]})
        f["mkt_o25"] = fair_pair(*o25_odds)
        parts = [f.get("h_xg10"), f.get("a_xga10"), f.get("a_xg10"), f.get("h_xga10")]
        f["xg_sum"] = (np.nanmean([parts[0], parts[1]]) + np.nanmean([parts[2], parts[3]])
                       if not all(v is None or math.isnan(v) for v in parts) else np.nan)
        return f

    def update(self, hkey, akey, hg, ag, hs=np.nan, as_=np.nan, hst=np.nan, ast=np.nan, date=None, xgh=np.nan, xga=np.nan,
               code=None):
        hg, ag = int(hg), int(ag)
        if code is not None:
            self.league[code].append((0 if hg > ag else 1 if hg == ag else 2, hg + ag))
        # Elo with goal-difference multiplier
        exp_h = 1 / (1 + 10 ** (-(self.elo[hkey] + ELO_HOME_ADV - self.elo[akey]) / 400))
        res_h = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        mult = math.log(abs(hg - ag) + 1) + 1
        delta = ELO_K * mult * (res_h - exp_h)
        self.elo[hkey] += delta
        self.elo[akey] -= delta
        o25, btts = float(hg + ag >= 3), float(hg > 0 and ag > 0)
        pts_h = 3 if hg > ag else 1 if hg == ag else 0
        pts_a = 3 if ag > hg else 1 if hg == ag else 0
        # real xG (PitchAPI) when available, otherwise the shot-based estimate
        xh = float(xgh) if xgh is not None and not pd.isna(xgh) else xg_estimate(hs, hst)
        xa = float(xga) if xga is not None and not pd.isna(xga) else xg_estimate(as_, ast)
        rec_h = (hg, ag, pts_h, hs, hst, o25, btts, "W" if pts_h == 3 else "D" if pts_h == 1 else "L", xh, xa)
        rec_a = (ag, hg, pts_a, as_, ast, o25, btts, "W" if pts_a == 3 else "D" if pts_a == 1 else "L", xa, xh)
        self.last10[hkey].append(rec_h)
        self.last10[akey].append(rec_a)
        self.home5[hkey].append(rec_h)
        self.away5[akey].append(rec_a)
        self.h2h[frozenset((hkey, akey))].append((hkey, hg, ag))
        self.count[hkey] += 1
        self.count[akey] += 1
        if date is not None:
            self.last_seen[hkey] = date
            self.last_seen[akey] = date
            d0 = pd.Timestamp(date).normalize()
            self.dates[hkey].append(d0)
            self.dates[akey].append(d0)
        self.pool_teams[hkey[0]].add(hkey[1])
        self.pool_teams[akey[0]].add(akey[1])

    # ---- display helpers used by the runner ----
    def form(self, key, n=5) -> str:
        return "".join(m[7] for m in list(self.last10[key])[-n:])

    def h2h_summary(self, hkey, akey) -> dict | None:
        meets = list(self.h2h[frozenset((hkey, akey))])
        if not meets:
            return None
        hw = sum(1 for (hk, hg, ag) in meets if (hg > ag and hk == hkey) or (ag > hg and hk != hkey))
        dr = sum(1 for (_, hg, ag) in meets if hg == ag)
        return {"n": len(meets), "home_w": hw, "draw": dr, "away_w": len(meets) - hw - dr,
                "avg_goals": round(float(np.mean([hg + ag for (_, hg, ag) in meets])), 2)}


def team_key(row_country: str, name: str) -> tuple:
    return (row_country, name)


def build_training_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, FeatureBuilder]:
    """Chronological pass over all matches -> one feature row per match (pre-kickoff) + targets."""
    fb = FeatureBuilder()
    rows = []
    for r in df.itertuples(index=False):
        hk, ak = team_key(r.country, r.home), team_key(r.country, r.away)
        f = fb.features(hk, ak, (r.odds_h, r.odds_d, r.odds_a), (getattr(r, "odds_o25", np.nan), getattr(r, "odds_u25", np.nan)),
                        code=r.code, when=r.date)
        (c1, cx, c2), _ = devig(getattr(r, "odds_ch", np.nan), getattr(r, "odds_cd", np.nan), getattr(r, "odds_ca", np.nan))
        f.update({"close_p1": c1, "close_px": cx, "close_p2": c2})
        f.update({"date": r.date, "code": r.code, "home": r.home, "away": r.away, "hg": r.hg, "ag": r.ag,
                  "y_1x2": 0 if r.hg > r.ag else 1 if r.hg == r.ag else 2,
                  "y_o25": int(r.hg + r.ag >= 3), "y_btts": int(r.hg > 0 and r.ag > 0)})
        rows.append(f)
        fb.update(hk, ak, r.hg, r.ag, r.hs, r.as_, r.hst, r.ast, r.date, getattr(r, "xg_h", np.nan), getattr(r, "xg_a", np.nan),
                  code=r.code)
    return pd.DataFrame(rows), fb


def build_state(df: pd.DataFrame) -> FeatureBuilder:
    fb = FeatureBuilder()
    for r in df.itertuples(index=False):
        fb.update(team_key(r.country, r.home), team_key(r.country, r.away), r.hg, r.ag, r.hs, r.as_, r.hst, r.ast, r.date,
                  getattr(r, "xg_h", np.nan), getattr(r, "xg_a", np.nan), code=r.code)
    return fb


LEARNED_FILE = DATA / "learned_aliases.json"


def load_learned() -> dict:
    return read_json(LEARNED_FILE, {}) or {}


def rescue_match(fb, home: str, away: str, team_comp: dict, learned: dict, active_after=None, country=None) -> dict | None:
    """Second chance for a fixture whose names did not match cleanly (e.g. 'Wolves' vs 'Wolverhampton Wanderers').
    One team must match strongly and without doubt; the other is then searched ONLY among the clubs that play in the
    SAME competition as that team, where a short or different spelling is no longer ambiguous. Accepted pairs are
    remembered (data/learned_aliases.json) so next time they match directly."""
    if is_special_side(home) or is_special_side(away):
        return None
    nh, na = norm_team(home), norm_team(away)
    only = _pool_for(country, fb.pool_teams.keys())
    for pool, teams in fb.pool_teams.items():
        if only and pool != only:
            continue
        live = [t for t in teams if not (active_after is not None and fb.last_seen.get((pool, t)) is not None
                                         and fb.last_seen[(pool, t)] < active_after)]
        for side, anchor_name, other_name in (("home", nh, na), ("away", na, nh)):
            scored = sorted(((name_sim(anchor_name, norm_team(t)), t) for t in live), reverse=True)
            if not scored or scored[0][0] < 0.9 or (len(scored) > 1 and scored[1][0] >= scored[0][0] - 0.03):
                continue
            anchor = scored[0][1]
            comp = team_comp.get((pool, anchor))
            if not comp:
                continue
            mates = [t for t in live if t != anchor and team_comp.get((pool, t)) == comp]
            cand = sorted(((name_sim(other_name, norm_team(t)), t) for t in mates), reverse=True)
            if not cand or cand[0][0] < 0.65 or (len(cand) > 1 and cand[1][0] >= cand[0][0] - 0.12):
                continue
            other = cand[0][1]
            h_, a_ = (anchor, other) if side == "home" else (other, anchor)
            learned[f"{pool}|{other_name}"] = other
            return {"score": round(min(scored[0][0], cand[0][0]), 3), "country": pool, "home": h_, "away": a_, "rescued": True}
    return None


COUNTRY_ALIASES = {"united states": "USA", "usa": "USA", "korea republic": "South Korea", "republic of korea": "South Korea",
                   "czechia": "Czech Republic", "turkiye": "Turkey", "uae": "United Arab Emirates", "holland": "Netherlands"}


def _pool_for(country: str | None, pools) -> str | None:
    if not country:
        return None
    c = re.sub(r"\s+amateur$", "", str(country).strip(), flags=re.I)     # 'England Amateur' -> England
    c = COUNTRY_ALIASES.get(c.lower(), c)
    for p in pools:
        if p.lower() == c.lower():
            return p
    return None


def match_fixture_to_teams(fb: FeatureBuilder, home: str, away: str, active_after=None, country: str | None = None) -> dict | None:
    """Find the history identities of a bookmaker fixture. Safeguards against clubs with similar names:
    * a club is identified by country + name, and both teams must be found in the SAME country
    * if the bookmaker says which country the match is in, only that country's clubs are considered
    * both names must be at least 82 % similar, and the two teams must be different clubs
    * if another club in that country is almost as close a match as the best one (e.g. 'Sporting' vs 'Sporting Gijon'),
      the match is treated as uncertain and no statistics are used - better 'no stats' than the wrong team's stats
    * women's, youth, reserve and B teams are never matched to the senior side"""
    if is_special_side(home) or is_special_side(away):
        return None
    nh, na = norm_team(home), norm_team(away)
    only = _pool_for(country, fb.pool_teams.keys())
    learned = load_learned() if not hasattr(match_fixture_to_teams, "_learned") else match_fixture_to_teams._learned
    best = None
    for pool, teams in fb.pool_teams.items():
        if only and pool != only:
            continue
        # names learned earlier (see rescue_match) match directly
        lh, la = learned.get(f"{pool}|{nh}"), learned.get(f"{pool}|{na}")
        if lh or la:
            th = lh if lh in teams else None
            ta = la if la in teams else None
            if not th:
                th = max(teams, key=lambda t: name_sim(nh, norm_team(t)), default=None)
                th = th if th and name_sim(nh, norm_team(th)) >= 0.9 else None
            if not ta:
                ta = max(teams, key=lambda t: name_sim(na, norm_team(t)), default=None)
                ta = ta if ta and name_sim(na, norm_team(ta)) >= 0.9 else None
            if th and ta and th != ta:
                return {"score": 0.95, "country": pool, "home": th, "away": ta, "learned": True}
        cands_h, cands_a = [], []
        for t in teams:
            if active_after is not None and fb.last_seen.get((pool, t)) is not None and fb.last_seen[(pool, t)] < active_after:
                continue
            nt = norm_team(t)
            cands_h.append((name_sim(nh, nt), nt == nh, t))
            cands_a.append((name_sim(na, nt), nt == na, t))
        if not cands_h:
            continue
        cands_h.sort(key=lambda x: (x[0], x[1]), reverse=True)
        cands_a.sort(key=lambda x: (x[0], x[1]), reverse=True)
        (sh, exh, th), (sa, exa, ta) = cands_h[0], cands_a[0]
        if not th or not ta or th == ta or min(sh, sa) < 0.82:
            continue

        def ambiguous(c, exact):
            return (not exact) and len(c) > 1 and c[1][0] >= c[0][0] - 0.03 and c[1][2] != c[0][2]
        if ambiguous(cands_h, exh) or ambiguous(cands_a, exa):
            log.debug("Ambiguous team names skipped: %s vs %s", home, away)
            continue
        score = min(sh, sa)
        if best is None or score > best["score"]:
            best = {"score": round(score, 3), "country": pool, "home": th, "away": ta}
    return best


# ---------------------------------------------------------------------------
# Online-model inputs (river needs plain numbers, no NaN)
# ---------------------------------------------------------------------------
def to_online(x: dict, medians: dict) -> dict:
    out = {}
    for k in FEATURES:
        v = x.get(k)
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = np.nan
        if math.isnan(v):
            v = float(medians.get(k, 0.0))
        out[k] = v
    return out


# ---------------------------------------------------------------------------
# Online learner (river) with ADWIN concept-drift detection
# Lives here (not in a script) so pickle can reload it from any script.
# ---------------------------------------------------------------------------
from river import compose, drift, linear_model, optim, preprocessing  # noqa: E402


def _new_multiclass():
    return compose.Pipeline(preprocessing.StandardScaler(),
                            linear_model.SoftmaxRegression(optimizer=optim.SGD(0.01), l2=1e-4))


def _new_binary():
    return compose.Pipeline(preprocessing.StandardScaler(),
                            linear_model.LogisticRegression(optimizer=optim.SGD(0.01), l2=1e-4))


class OnlineLearner:
    """
    Three incremental models (1X2, Over 2.5, GG) updated one finished match at a time with learn_one().
    Each model's prequential error (predict first, then learn) feeds an ADWIN detector; when ADWIN
    detects drift the model is rebuilt and re-trained on the most recent examples only.
    """

    REPLAY = 300

    def __init__(self):
        self.models = {"1x2": _new_multiclass(), "o25": _new_binary(), "btts": _new_binary()}
        self.adwin = {k: drift.ADWIN(delta=0.002) for k in self.models}
        self.buffer = deque(maxlen=500)
        self.n_learned = 0
        self.n_live = 0
        self.drift_events: list = []

    def predict(self, x: dict) -> dict:
        p = self.models["1x2"].predict_proba_one(x) or {}
        tot = sum(p.get(k, 0.0) for k in (0, 1, 2))
        if tot <= 0:
            probs = [1 / 3, 1 / 3, 1 / 3]
        else:
            probs = [p.get(k, 0.0) / tot for k in (0, 1, 2)]
        o = self.models["o25"].predict_proba_one(x) or {}
        b = self.models["btts"].predict_proba_one(x) or {}
        return {"p1": probs[0], "px": probs[1], "p2": probs[2],
                "o25": float(o.get(True, 0.5)), "btts": float(b.get(True, 0.5))}

    def learn(self, x: dict, y1x2: int, yo25: int, ybtts: int, live: bool = True, when: str | None = None) -> dict:
        pre = self.predict(x)
        errs = {
            "1x2": 0.0 if int(np.argmax([pre["p1"], pre["px"], pre["p2"]])) == y1x2 else 1.0,
            "o25": 0.0 if (pre["o25"] >= 0.5) == bool(yo25) else 1.0,
            "btts": 0.0 if (pre["btts"] >= 0.5) == bool(ybtts) else 1.0,
        }
        self.models["1x2"].learn_one(x, int(y1x2))
        self.models["o25"].learn_one(x, bool(yo25))
        self.models["btts"].learn_one(x, bool(ybtts))
        self.buffer.append((x, int(y1x2), int(yo25), int(ybtts)))
        self.n_learned += 1
        if live:
            self.n_live += 1
        drifted = []
        for k, e in errs.items():
            self.adwin[k].update(e)
            if live and self.adwin[k].drift_detected:
                drifted.append(k)
        for k in drifted:
            self._rebuild(k)
            self.drift_events.append({"model": k, "at": when or now_utc().isoformat(timespec="minutes")})
            self.drift_events = self.drift_events[-50:]
        return pre

    def _rebuild(self, k: str):
        self.models[k] = _new_multiclass() if k == "1x2" else _new_binary()
        self.adwin[k] = drift.ADWIN(delta=0.002)
        for x, y1, yo, yb in list(self.buffer)[-self.REPLAY:]:
            self.models[k].learn_one(x, {"1x2": y1, "o25": bool(yo), "btts": bool(yb)}[k])
        log.info("ADWIN drift on %s model - rebuilt from the last %d matches", k, self.REPLAY)
