<?php
/**
 * Ask the Analyst - chat endpoint on your Whogohost hosting.
 * The page (index.html) sends your question here; this file adds the tracker's live data
 * (odds, drops, model probabilities, form, H2H, tickets, track record), lets Claude research
 * the web itself, and returns the answer. The API key lives only in chat-config.php on the server.
 */
header('Content-Type: application/json; charset=utf-8');
header('Cache-Control: no-store');
@set_time_limit(150);

function out($arr, $code = 200) { http_response_code($code); echo json_encode($arr); exit; }

$cfgFile = __DIR__ . '/chat-config.php';
if (!is_file($cfgFile)) {
    out(['error' => 'The analyst is not set up yet: add the ANTHROPIC_API_KEY and CHAT_PASSWORD secrets on GitHub, then wait for the next hourly run.'], 503);
}
$cfg = require $cfgFile;
if ($_SERVER['REQUEST_METHOD'] !== 'POST') {
    out(['error' => 'POST only'], 405);
}
$in = json_decode(file_get_contents('php://input'), true) ?: [];
if (!hash_equals((string) $cfg['password'], (string) ($in['password'] ?? ''))) {
    sleep(2);
    out(['error' => 'Wrong password.'], 401);
}

// simple limit: 60 questions per hour
$rl = sys_get_temp_dir() . '/sa_chat_' . md5(__DIR__) . '.json';
$hits = is_file($rl) ? (json_decode((string) file_get_contents($rl), true) ?: []) : [];
$hits = array_values(array_filter($hits, fn($t) => $t > time() - 3600));
if (count($hits) >= 60) {
    out(['error' => 'Hourly question limit reached (60). Please try again later.'], 429);
}
$hits[] = time();
@file_put_contents($rl, json_encode($hits));

$messages = [];
foreach (array_slice($in['messages'] ?? [], -12) as $m) {
    $role = ($m['role'] ?? '') === 'assistant' ? 'assistant' : 'user';
    $text = trim(mb_substr((string) ($m['content'] ?? ''), 0, 4000));
    if ($text !== '') {
        $messages[] = ['role' => $role, 'content' => $text];
    }
}
if (!$messages || end($messages)['role'] !== 'user') {
    out(['error' => 'Empty question.'], 400);
}
$question = mb_strtolower(end($messages)['content']);

// ---- live data from the tracker ----
function load($f) { $p = __DIR__ . "/$f"; return is_file($p) ? (json_decode((string) file_get_contents($p), true) ?: []) : []; }
$odds = load('odds.json');
$ana = load('analysis.json');
$tix = load('tickets.json');
$track = load('track_record.json');
$stats = load('model_stats.json');

function slim($f, $ins) {
    $books = [];
    foreach ($f['books'] ?? [] as $b => $o) {
        $books[$b] = ['open' => $o['open'], 'now' => $o['curr'], 'drop_pct' => $o['drop'], 'other_markets' => $o['extra'] ?? []];
    }
    return [
        'match' => $f['home'] . ' vs ' . $f['away'], 'league' => trim(($f['country'] ?? '') . ' ' . ($f['league'] ?? '')),
        'kickoff_wat' => $f['kickoff_wat'], 'odds' => $books, 'market_probabilities' => $f['market'] ?? null,
        'model_probabilities' => $f['model'] ?? null, 'value_edges' => $f['edges'] ?? null,
        'stats' => $f['stats'] ?? null, 'elo' => $f['elo'] ?? null, 'clubelo' => $f['clubelo'] ?? null,
        'ai_insight' => $ins[$f['id']]['insight'] ?? null, 'injuries' => $ins[$f['id']]['injuries'] ?? null,
    ];
}
$ins = $ana['insights'] ?? [];
$matched = [];
$words = array_filter(preg_split('/[^a-z0-9]+/u', $question), fn($w) => mb_strlen($w) >= 4);
foreach ($odds['fixtures'] ?? [] as $f) {
    $name = mb_strtolower($f['home'] . ' ' . $f['away'] . ' ' . ($f['league'] ?? ''));
    $score = 0;
    foreach ($words as $w) {
        if (mb_strpos($name, $w) !== false) { $score++; }
    }
    if ($score) { $matched[] = [$score, $f]; }
}
usort($matched, fn($a, $b) => $b[0] <=> $a[0]);
$focus = array_map(fn($x) => slim($x[1], $ins), array_slice($matched, 0, 8));
$movers = $odds['fixtures'] ?? [];
usort($movers, fn($a, $b) => ($b['max_drop'] ?? 0) <=> ($a['max_drop'] ?? 0));
$context = [
    'now_wat' => (new DateTime('now', new DateTimeZone('Africa/Lagos')))->format('D d M Y H:i'),
    'data_updated' => $odds['meta']['last_updated_wat'] ?? null,
    'bookmakers_status' => array_map(fn($s) => ($s['status'] ?? '') . ' ' . ($s['message'] ?? ''), $odds['meta']['book_status'] ?? []),
    'matches_mentioned_in_question' => $focus,
    'biggest_odds_drops' => array_map(fn($f) => slim($f, $ins), array_slice($movers, 0, 6)),
    'best_single_picks' => array_slice($tix['best_picks'] ?? [], 0, 10),
    'tickets_2_odds' => array_map(fn($b) => array_slice($b['2'] ?? [], 0, 3), $tix['tickets'] ?? []),
    'tickets_10_odds' => array_map(fn($b) => array_slice($b['10'] ?? [], 0, 3), $tix['tickets'] ?? []),
    'todays_briefing' => $tix['briefing'] ?? null,
    'model_live_record' => $stats['live']['last_200'] ?? null,
    'model_backtest' => $stats['baseline']['holdout'] ?? null,
    'ticket_track_record' => $track['tickets_summary'] ?? null,
];

$system = "You are the user's personal expert football betting analyst inside their 'Sport Analysis' tracker. "
    . "The user is in Nigeria and bets on SportyBet, Bet9ja, BetKing and Betano. "
    . "You receive the tracker's LIVE DATA (JSON) below: bookmaker odds (opening and now), drops, the AI model's "
    . "probabilities (1X2, Over 2.5, GG), form, head-to-head, Elo, injuries, best picks, tickets and track record. "
    . "Research on your own with web search whenever news, injuries, lineups, motivation, weather or recent results could matter, "
    . "and say what you found with sources. Give clear, practical advice: which selections look strongest and why, what to avoid, "
    . "and sensible staking (small, equal stakes; accumulators multiply risk). Use the data's numbers; do not invent statistics. "
    . "Be honest about uncertainty: probabilities are estimates, the model is roughly level with the bookmakers, and no pick is guaranteed. "
    . "If the user seems to be chasing losses or betting more than they can afford, gently say so. "
    . "Write in plain English with short sections or bullet points.\n\nLIVE DATA:\n"
    . json_encode($context, JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES);

function http_json(string $url, array $headers, array $body, int $timeout = 120): array
{
    $ch = curl_init($url);
    curl_setopt_array($ch, [CURLOPT_POST => true, CURLOPT_RETURNTRANSFER => true, CURLOPT_TIMEOUT => $timeout,
        CURLOPT_HTTPHEADER => array_merge(['content-type: application/json'], $headers), CURLOPT_POSTFIELDS => json_encode($body)]);
    $resp = curl_exec($ch);
    $code = (int) curl_getinfo($ch, CURLINFO_RESPONSE_CODE);
    $err = curl_error($ch);
    curl_close($ch);
    return [$code, $resp === false ? null : json_decode($resp, true), $err];
}

// ---------- Free option: Google Gemini + news search (Tavily) ----------
if (empty($cfg['api_key']) && !empty($cfg['gemini_key'])) {
    $sources = [];
    $research = '';
    if (!empty($cfg['search_key'])) {
        $names = implode(' ', array_map(fn($x) => $x[1]['home'] . ' vs ' . $x[1]['away'], array_slice($matched, 0, 2)));
        [$c, $j] = http_json('https://api.tavily.com/search', ['Authorization: Bearer ' . $cfg['search_key']],
            ['api_key' => $cfg['search_key'], 'query' => mb_substr(trim($names . ' ' . end($messages)['content']), 0, 380) . ' football news',
             'topic' => 'news', 'days' => 5, 'max_results' => 6], 40);
        if ($c === 200) {
            foreach ($j['results'] ?? [] as $r) {
                $research .= "- " . ($r['title'] ?? '') . " (" . ($r['published_date'] ?? '') . "): " . mb_substr((string) ($r['content'] ?? ''), 0, 500) . "\n";
                if (!empty($r['url'])) { $sources[] = ['url' => $r['url'], 'title' => $r['title'] ?? $r['url']]; }
            }
        }
    }
    $sys = $system . "\n\nWEB RESEARCH (news search results for this question):\n" . ($research ?: "No search results available – say so if news matters.");
    $contents = array_map(fn($m) => ['role' => $m['role'] === 'assistant' ? 'model' : 'user', 'parts' => [['text' => $m['content']]]], $messages);
    foreach (explode(',', (string) ($cfg['gemini_models'] ?? 'gemini-3.5-flash')) as $model) {
        $model = trim($model);
        [$c, $j, $err] = http_json('https://generativelanguage.googleapis.com/v1beta/models/' . rawurlencode($model) . ':generateContent?key=' . rawurlencode($cfg['gemini_key']), [],
            ['systemInstruction' => ['parts' => [['text' => $sys]]], 'contents' => $contents,
             'generationConfig' => ['maxOutputTokens' => 1500, 'temperature' => 0.5]]);
        if (in_array($c, [404, 429, 403], true)) { $lastErr = $j['error']['message'] ?? "HTTP $c"; continue; }
        if ($c !== 200) { out(['error' => 'AI service error: ' . ($j['error']['message'] ?? ("HTTP $c " . $err))], 502); }
        $text = '';
        foreach ($j['candidates'][0]['content']['parts'] ?? [] as $p) { $text .= $p['text'] ?? ''; }
        out(['reply' => trim($text) ?: 'No answer was returned, please try again.', 'sources' => array_slice($sources, 0, 6)]);
    }
    out(['error' => 'The free AI is busy or unavailable right now (' . ($lastErr ?? '') . '). Please try again in a minute.'], 502);
}

$body = [
    'model' => $cfg['model'] ?? 'claude-sonnet-5-5',
    'max_tokens' => 1500,
    'system' => $system,
    'messages' => $messages,
    'tools' => [['type' => 'web_search_20260318', 'name' => 'web_search', 'max_uses' => 3]],
];
$ch = curl_init('https://api.anthropic.com/v1/messages');
curl_setopt_array($ch, [
    CURLOPT_POST => true,
    CURLOPT_RETURNTRANSFER => true,
    CURLOPT_TIMEOUT => 140,
    CURLOPT_HTTPHEADER => [
        'content-type: application/json',
        'x-api-key: ' . $cfg['api_key'],
        'anthropic-version: 2023-06-01',
    ],
    CURLOPT_POSTFIELDS => json_encode($body),
]);
$resp = curl_exec($ch);
$code = (int) curl_getinfo($ch, CURLINFO_RESPONSE_CODE);
$err = curl_error($ch);
curl_close($ch);
if ($resp === false) {
    out(['error' => 'Could not reach the AI service: ' . $err], 502);
}
$j = json_decode($resp, true);
if ($code !== 200) {
    out(['error' => 'AI service error: ' . ($j['error']['message'] ?? ("HTTP $code"))], 502);
}
$text = '';
$sources = [];
foreach ($j['content'] ?? [] as $blk) {
    if (($blk['type'] ?? '') === 'text') {
        $text .= $blk['text'];
        foreach ($blk['citations'] ?? [] as $c) {
            if (!empty($c['url'])) {
                $sources[$c['url']] = $c['title'] ?? $c['url'];
            }
        }
    }
}
$list = [];
foreach ($sources as $u => $t) {
    $list[] = ['url' => $u, 'title' => $t];
}
out(['reply' => trim($text), 'sources' => array_slice($list, 0, 8)]);
