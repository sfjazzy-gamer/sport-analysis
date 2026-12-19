set +e
echo "## DNS sunchargev.com.ng:"; getent hosts sunchargev.com.ng || echo "no DNS answer"
echo "## DNS www:"; getent hosts www.sunchargev.com.ng || echo "no DNS answer"
echo "## DNS da17.host-ww.net:"; getent hosts da17.host-ww.net || echo "no DNS answer"
dig +short NS sunchargev.com.ng 2>/dev/null | sed 's/^/## NS /'
for u in https://sunchargev.com.ng/ https://sunchargev.com.ng/sport-ai/ http://sunchargev.com.ng/ https://da17.host-ww.net:2222/; do
  echo "## $u -> $(curl -s -o /tmp/b -w '%{http_code} %{time_total}s %{remote_ip}' --max-time 25 "$u" 2>&1) :: $(head -c 160 /tmp/b 2>/dev/null | tr '\n' ' ')"
done
echo "## port 443:"; timeout 10 bash -c 'cat < /dev/null > /dev/tcp/sunchargev.com.ng/443' && echo open || echo "closed/timeout"
echo "## port 21:"; timeout 10 bash -c 'cat < /dev/null > /dev/tcp/da17.host-ww.net/21' && echo open || echo "closed/timeout"
whois sunchargev.com.ng 2>/dev/null | grep -iE "expir|status|registrar" | head -5 | sed 's/^/## WHOIS /'
