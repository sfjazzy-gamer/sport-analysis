import requests, json
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131 Safari/537.36",
     "Referer": "https://www.sportybet.com/ng/sport/football/live_list", "Accept": "application/json"}
B = "https://www.sportybet.com/api/ng/factsCenter/"
for q in ["liveOrPrematchEvents?sportId=sr%3Asport%3A1&marketId=1%2C18&option=1",
          "liveOrPrematchEvents?sportId=sr%3Asport%3A1&marketId=1&group=Live",
          "pcLiveEvents?sportId=sr%3Asport%3A1&marketId=1",
          "wapLiveEvents?sportId=sr%3Asport%3A1&marketId=1",
          "liveEvents?sportId=sr%3Asport%3A1&marketId=1"]:
    try:
        r = requests.get(B + q, headers=H, timeout=30)
        t = r.text
        print("##", q.split("?")[0], "HTTP", r.status_code, "len", len(t), "::", t[:160].replace("\n", " "))
        j = r.json(); d = j.get("data")
        ts = d if isinstance(d, list) else (d or {}).get("tournaments", []) if isinstance(d, dict) else []
        evs = [e for t_ in ts for e in (t_.get("events") or [])]
        if evs:
            e = evs[0]
            print("## KEYS", sorted(e.keys()))
            print("## EVENT", json.dumps({k: e.get(k) for k in ("eventId", "homeTeamName", "awayTeamName", "setScore", "gameScore", "playedSeconds", "matchStatus", "status", "period", "estimateStartTime")}))
            print("## n", len(evs))
    except Exception as ex:
        print("## err", q, ex)
