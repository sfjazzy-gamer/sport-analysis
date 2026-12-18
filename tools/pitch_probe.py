import json, os, pathlib, requests
k = os.environ.get("PITCHAPI_KEY", "")
print("key present:", bool(k), "prefix ok:", k.startswith("pk_"))
B = "https://api.pitchapi.dev"
H = {"X-API-KEY": k, "User-Agent": "sport-analysis/1.0"}
out = pathlib.Path("samples"); out.mkdir(exist_ok=True)
def get(name, path, **params):
    try:
        r = requests.get(B + path, headers=H, params=params, timeout=40)
        (out / (name + ".json")).write_bytes(r.content)
        print(f"## {name} {path} HTTP {r.status_code} len={len(r.content)} :: {r.text[:200]}")
        return r.json() if r.headers.get("content-type", "").startswith("application/json") else None
    except Exception as e:
        print(f"## {name} ERR {e}")
for n, p in [("openapi", "/openapi.json"), ("openapi_v1", "/v1/openapi.json"), ("leagues", "/v1/leagues")]:
    get(n, p)
d = get("date_past", "/v1/date/2026-12-13")
get("date_today_all", "/v1/date/2026-12-18", status="all")
get("date_tomorrow", "/v1/date/2026-12-19", status="upcoming")
try:
    ms = d["data"]["matches"]; mid = ms[0]["id"]
    print("first match:", json.dumps(ms[0])[:600])
    for n, p in [("match", f"/v1/matches/{mid}"), ("shots", f"/v1/matches/{mid}/shots"), ("live", f"/v1/matches/{mid}/live"),
                 ("stats", f"/v1/matches/{mid}/stats"), ("team_stats", f"/v1/matches/{mid}/team-stats"), ("lineups", f"/v1/matches/{mid}/lineups"),
                 ("summary", f"/v1/matches/{mid}/summary"), ("momentum", f"/v1/matches/{mid}/momentum"), ("events", f"/v1/matches/{mid}/events")]:
        get(n, p)
except Exception as e:
    print("parse", e)
