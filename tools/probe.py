import os, json, requests
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131 Safari/537.36"}
def t(name, url, n=250, **kw):
    try:
        r = requests.get(url, headers={**H, **kw.pop("headers", {})}, timeout=25, **kw)
        print(f"## {name}: HTTP {r.status_code} len={len(r.content)} :: {r.text[:n].replace(chr(10),' ')}")
        return r
    except Exception as e:
        print(f"## {name}: ERROR {e}")
r = t("espn eng.1 one date", "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard?dates=20261213")
try:
    ev = r.json()["events"]; print("events", len(ev));
    if ev:
        eid = ev[0]["id"]; s = t("espn summary", f"https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/summary?event={eid}", n=80)
        j = s.json(); print("summary keys", list(j)); ro = j.get("rosters") or []
        print("rosters", len(ro), [ (x.get("team",{}).get("displayName"), len(x.get("roster",[]))) for x in ro])
        bs = j.get("boxscore",{}).get("teams",[])
        print("box stats", [ [st.get("name") for st in b.get("statistics",[])][:30] for b in bs][:1])
except Exception as e: print("espn parse", e)
t("espn aus.1 one date", "https://site.api.espn.com/apis/site/v2/sports/soccer/aus.1/scoreboard?dates=20261213")
t("espn no date", "https://site.api.espn.com/apis/site/v2/sports/soccer/aus.1/scoreboard")
t("understat root", "https://understat.com/", n=200)
t("fotmob leagues", "https://www.fotmob.com/api/leagues?id=47", n=200)
t("fixturedownload epl-2026", "https://fixturedownload.com/feed/json/epl-2026", n=150)
t("fixturedownload epl-2025", "https://fixturedownload.com/feed/json/epl-2025", n=150)
t("fixturedownload index", "https://fixturedownload.com/", n=100)
t("clubelo", "http://api.clubelo.com/2026-12-17", n=150)
k = os.environ.get("API_FOOTBALL_KEY", "")
for name, path in [("apif date today", "fixtures?date=2026-12-17"), ("apif injuries", "injuries?date=2026-12-18")]:
    r = t(name, f"https://v3.football.api-sports.io/{path}", n=300, headers={"x-apisports-key": k})
