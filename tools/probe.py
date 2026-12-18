import os, json, requests
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131 Safari/537.36"}
def t(name, url, n=300, **kw):
    try:
        r = requests.get(url, headers={**H, **kw.pop("headers", {})}, timeout=25, **kw)
        print(f"## {name}: HTTP {r.status_code} len={len(r.content)} :: {r.text[:n].replace(chr(10),' ')}")
        return r
    except Exception as e:
        print(f"## {name}: ERROR {e}")
r = t("espn all one date", "https://site.api.espn.com/apis/site/v2/sports/soccer/all/scoreboard?dates=20261213&limit=1000", n=120)
try:
    j = r.json(); ev = j.get("events", []); print("all events", len(ev))
    lg = {}
    for e in ev:
        c = e["competitions"][0]; s = e.get("season",{}).get("slug","")
        lg[e.get("league",{}).get("slug") if isinstance(e.get("league"),dict) else c.get("league",{}).get("slug","?")] = 1
    print("event0 keys", list(ev[0])); c = ev[0]["competitions"][0]; print("comp keys", list(c)); print("competitor0", json.dumps(c["competitors"][0])[:700])
    print("uid samples", [e.get("uid") for e in ev[:5]])
except Exception as e: print("all parse", e)
r = t("espn eng.1 range", "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard?dates=20261201-20261215", n=80)
try: print("range events", len(r.json().get("events",[])))
except Exception as e: print(e)
r = t("espn eng.1 future", "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard?dates=20261220", n=80)
try:
    eid = r.json()["events"][0]["id"]; s = requests.get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/summary?event={eid}", headers=H, timeout=25).json()
    print("future rosters", [(x.get("team",{}).get("displayName"), len(x.get("roster",[]))) for x in s.get("rosters",[])])
except Exception as e: print("future", e)
r = t("espn summary past roster detail", "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard?dates=20261213", n=10)
try:
    eid = r.json()["events"][0]["id"]; s = requests.get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/summary?event={eid}", headers=H, timeout=25).json()
    print("roster entry", json.dumps(s["rosters"][0]["roster"][0])[:600])
except Exception as e: print(e)
t("sportybet share bad code", "https://www.sportybet.com/api/ng/orders/share/ABC123")
t("espn leagues config", "https://site.api.espn.com/apis/site/v2/sports/soccer/scorepanel?dates=20261213", n=200)
