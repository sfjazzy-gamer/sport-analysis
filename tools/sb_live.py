import requests, json
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131 Safari/537.36",
     "Referer": "https://www.sportybet.com/ng/sport/football/live_list", "Accept": "application/json"}
for u in ["https://www.sportybet.com/api/ng/factsCenter/liveOrPrematchEvents?sportId=sr%3Asport%3A1",
          "https://www.sportybet.com/api/ng/factsCenter/liveOrPrematchEvents?sportId=sr%3Asport%3A1&_t=1"]:
    r = requests.get(u, headers=H, timeout=30)
    print("## HTTP", r.status_code, len(r.content))
    try:
        j = r.json(); print("## bizCode", j.get("bizCode"))
        d = j.get("data")
        ts = d if isinstance(d, list) else (d or {}).get("tournaments", [])
        n = 0
        for t in ts:
            for e in t.get("events", []):
                n += 1
                if n <= 3:
                    print("## EVENT", json.dumps({k: e.get(k) for k in ("eventId", "homeTeamName", "awayTeamName", "setScore", "gameScore", "playedSeconds", "matchStatus", "status", "period", "estimateStartTime")}))
        print("## events", n)
    except Exception as ex:
        print("## parse", ex, r.text[:300])
    break
