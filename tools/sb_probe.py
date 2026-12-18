import requests, json, collections
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131 Safari/537.36",
     "Referer": "https://www.sportybet.com/ng/sport/football", "Accept": "application/json"}
u = ("https://www.sportybet.com/api/ng/factsCenter/pcUpcomingEvents?sportId=sr%3Asport%3A1"
     "&marketId=1%2C10%2C11%2C14%2C16%2C18%2C19%2C20%2C26%2C29%2C60%2C68&pageSize=50&todayGames=false&pageNum=1")
j = requests.get(u, headers=H, timeout=30).json()
print("bizCode", j.get("bizCode"))
seen = collections.defaultdict(set); desc = {}
n = 0
for t in j["data"]["tournaments"]:
    for e in t["events"]:
        n += 1
        for m in e.get("markets", []):
            seen[str(m.get("id"))].add(m.get("specifier") or "")
            for oc in m.get("outcomes", []):
                desc[(str(m.get("id")), str(oc.get("id")))] = oc.get("desc")
print("events", n)
for mid, specs in sorted(seen.items(), key=lambda x: int(x[0])):
    print("## market", mid, "specifiers:", sorted(specs)[:12], "outcomes:", {k[1]: v for k, v in desc.items() if k[0] == mid})
