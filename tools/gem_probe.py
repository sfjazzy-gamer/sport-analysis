import os, time, requests
k = os.environ["GEMINI_API_KEY"]
sys_txt = "You are a football betting analyst. " + ("Fixture data line. " * 1500)
for m in ["gemini-3.5-flash", "gemini-flash-latest", "gemini-3-flash", "gemini-flash-lite-latest", "gemini-3.5-flash-lite"]:
    t = time.time()
    try:
        r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent", params={"key": k}, timeout=90,
                          json={"systemInstruction": {"parts": [{"text": sys_txt}]}, "contents": [{"role": "user", "parts": [{"text": "Hi, what are your 3 best picks today?"}]}],
                                "generationConfig": {"maxOutputTokens": 2500, "temperature": 0.4}})
        j = r.json(); txt = "".join(p.get("text", "") for p in ((j.get("candidates") or [{}])[0].get("content", {}).get("parts", [])))
        print(f"## {m}: HTTP {r.status_code} in {time.time()-t:.1f}s, {len(txt)} chars, err={str(j.get('error',{}).get('message',''))[:120]}")
    except Exception as e:
        print(f"## {m}: ERROR after {time.time()-t:.1f}s {e}")
