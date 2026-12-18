import requests
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131 Safari/537.36", "Accept": "text/html,application/json"}
sites = {
 "MSport": "https://www.msport.com/ng/web",
 "Betway NG": "https://www.betway.com.ng/",
 "1xBet NG": "https://1xbet.ng/en",
 "Nairabet": "https://www.nairabet.com/",
 "Merrybet": "https://www.merrybet.com/",
 "BangBet": "https://www.bangbet.com/ng/",
 "Paripesa": "https://paripesa.ng/",
 "22Bet": "https://22bet.ng/",
 "Melbet": "https://melbet.ng/",
 "AccessBet": "https://www.accessbet.com/",
 "LiveScore Bet": "https://www.livescorebet.com/ng/",
 "Football.com": "https://www.football.com/ng/",
 "Betano NG": "https://www.betano.ng/",
 "Pinnacle (guest)": "https://guest.api.arcadia.pinnacle.com/0.1/sports/29/leagues?all=false",
 "The Odds API": "https://api.the-odds-api.com/v4/sports/?apiKey=test",
}
for n, u in sites.items():
    try:
        r = requests.get(u, headers=H, timeout=20)
        t = r.text[:150].replace("\n", " ")
        flag = "BLOCK?" if any(w in r.text[:3000].lower() for w in ("cloudflare", "captcha", "access denied", "just a moment", "verify you are human")) else ""
        print(f"## {n}: HTTP {r.status_code} len={len(r.content)} {flag} :: {t}")
    except Exception as e:
        print(f"## {n}: ERROR {type(e).__name__}: {str(e)[:120]}")
