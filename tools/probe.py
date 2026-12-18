"""Save small samples of free data sources (for building parsers)."""
import json, os, requests, pathlib
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131 Safari/537.36"}
out = pathlib.Path("samples"); out.mkdir(exist_ok=True)
def save(name, url, **kw):
    try:
        r = requests.get(url, headers={**H, **kw.pop("headers", {})}, timeout=40, **kw)
        (out / name).write_bytes(r.content); print(name, r.status_code, len(r.content))
    except Exception as e: print(name, "ERR", e)
save("scorepanel_20261213.json", "https://site.api.espn.com/apis/site/v2/sports/soccer/scorepanel?dates=20261213")
save("scorepanel_20261218.json", "https://site.api.espn.com/apis/site/v2/sports/soccer/scorepanel?dates=20261218")
save("summary_past.json", "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/summary?event=401878746")
save("aus_scoreboard.json", "https://site.api.espn.com/apis/site/v2/sports/soccer/aus.1/scoreboard?dates=20261213")
save("fd_rus.csv", "https://www.football-data.co.uk/new/RUS.csv")
k = os.environ.get("API_FOOTBALL_KEY", "")
save("apif_injuries.json", "https://v3.football.api-sports.io/injuries?date=2026-12-19", headers={"x-apisports-key": k})
# a real SportyBet booking code from the public feed? try the 'popular' share endpoint shapes
save("sporty_bad.json", "https://www.sportybet.com/api/ng/orders/share/ABC123")
