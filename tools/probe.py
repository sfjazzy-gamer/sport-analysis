"""One-off check of which free data sources GitHub's servers can reach (no keys printed)."""
import os, json, requests
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131 Safari/537.36"}
def t(name, url, **kw):
    try:
        r = requests.get(url, headers={**H, **kw.pop("headers", {})}, timeout=25, **kw)
        body = r.text[:300].replace("\n", " ")
        print(f"## {name}: HTTP {r.status_code} len={len(r.content)} :: {body}")
        return r
    except Exception as e:
        print(f"## {name}: ERROR {e}")
t("espn aus.1 scoreboard", "https://site.api.espn.com/apis/site/v2/sports/soccer/aus.1/scoreboard?dates=20251001-20251218&limit=500")
r = t("espn eng.1 scoreboard", "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard?dates=20251201-20251217&limit=200")
try:
    ev = r.json()["events"][0]; print("espn event keys", list(ev)[:15]); eid = ev["id"]
    s = t("espn summary", f"https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/summary?event={eid}")
    print("summary keys", list(s.json())[:25])
except Exception as e: print("espn parse", e)
t("espn leagues list", "https://site.api.espn.com/apis/site/v2/sports/soccer/leagues")
t("understat league page", "https://understat.com/league/EPL/2025")
t("understat getLeagueData", "https://understat.com/getLeagueData/EPL/2025", headers={"X-Requested-With": "XMLHttpRequest", "Referer": "https://understat.com/league/EPL/2025"})
t("fd new RUS", "https://www.football-data.co.uk/new/RUS.csv")
t("fixturedownload", "https://fixturedownload.com/feed/json/aleague-men-2025")
k = os.environ.get("API_FOOTBALL_KEY", "")
if k:
    for name, path in [("apif status", "status"), ("apif aleague 2025", "fixtures?league=188&season=2025&status=FT"),
                       ("apif aleague 2024", "fixtures?league=188&season=2024&status=FT"), ("apif lineups", "fixtures/lineups?fixture=1208021")]:
        r = t(name, f"https://v3.football.api-sports.io/{path}", headers={"x-apisports-key": k})
        try:
            j = r.json(); print("   errors:", j.get("errors"), "results:", j.get("results"),
                               "plan:", (j.get("response") or {}).get("subscription") if isinstance(j.get("response"), dict) else "")
        except Exception: pass
else:
    print("no API_FOOTBALL_KEY")
