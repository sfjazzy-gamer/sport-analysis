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
@ignore_user_abort(true);
$T0 = microtime(true);
const BUDGET_S = 95;                      // always answer (or explain) within ~1.5 minutes
function left(): float { global $T0; return BUDGET_S - (microtime(true) - $T0); }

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
$merged = [];
foreach ($messages as $m) {                // an unanswered question left in the history -> join it to the next one
    if ($merged && end($merged)['role'] === $m['role']) {
        $merged[count($merged) - 1]['content'] .= "\n\n" . $m['content'];
    } else {
        $merged[] = $m;
    }
}
while ($merged && $merged[0]['role'] !== 'user') { array_shift($merged); }
$messages = $merged;
if (!$messages || end($messages)['role'] !== 'user') {
    out(['error' => 'Empty question.'], 400);
}
$question = mb_strtolower(end($messages)['content']);
// words from the last few user messages too, so follow-up questions ("and the draw?") keep their match
$recentUser = mb_strtolower(implode(' ', array_map(fn($m) => $m['content'], array_slice(array_filter($messages, fn($m) => $m['role'] === 'user'), -3))));
require __DIR__ . '/ticket_lib.php';

// ---- the analyst's notebook: short notes of earlier conversations (kept on your hosting only) ----
$memFile = __DIR__ . '/chat-memory.json';
$memory = is_file($memFile) ? (json_decode((string) file_get_contents($memFile), true) ?: []) : [];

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
        'ai_expected_goals_and_likely_scores' => $f['goals'] ?? null, 'confirmed_lineup' => $f['lineup'] ?? null,
        'lineup_adjustment' => $f['lineup_note'] ?? null, 'model_alone' => $f['model_only'] ?? null,
        'bookmakers_goal_probabilities' => $f['market_goals'] ?? null,
    ];
}
$ins = $ana['insights'] ?? [];
$matched = [];
$stop = ['what', 'which', 'when', 'will', 'this', 'that', 'there', 'their', 'about', 'should', 'would', 'could', 'today',
         'tomorrow', 'match', 'game', 'games', 'odds', 'with', 'from', 'have', 'your', 'best', 'pick', 'picks', 'ticket',
         'win', 'draw', 'over', 'under', 'goals', 'think', 'tell', 'give', 'league', 'united', 'city', 'town'];
$words = array_filter(preg_split('/[^a-z0-9]+/u', $question), fn($w) => mb_strlen($w) >= 4 && !in_array($w, $stop, true));
$older = array_filter(preg_split('/[^a-z0-9]+/u', $recentUser), fn($w) => mb_strlen($w) >= 4 && !in_array($w, $stop, true));
foreach ($odds['fixtures'] ?? [] as $f) {
    $name = mb_strtolower($f['home'] . ' ' . $f['away'] . ' ' . ($f['league'] ?? '') . ' ' . ($f['country'] ?? ''));
    $score = 0;
    foreach ($words as $w) {
        if (mb_strpos($name, $w) !== false) { $score += 2; }
    }
    foreach ($older as $w) {
        if (mb_strpos($name, $w) !== false) { $score += 1; }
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
    'pick_performance_by_market' => $track['performance']['markets'] ?? null,
    'pick_performance_overall' => $track['performance']['all'] ?? null,
    'leagues_where_ai_does_best' => $track['performance']['best_leagues'] ?? null,
    'leagues_where_ai_does_worst' => $track['performance']['worst_leagues'] ?? null,
    'notes_from_earlier_conversations' => array_slice($memory, -10),
];
// a SportyBet booking code in the question -> analyse that ticket
if (preg_match('/\b(code|booking|ticket|slip)\b/i', $question) && preg_match('/\b([A-Z0-9]{5,9})\b/', strtoupper(end($messages)['content']), $cm)
    && preg_match('/[0-9]/', $cm[1]) && preg_match('/[A-Z]/', $cm[1])) {
    $got = tl_sporty_code($cm[1]);
    $context['ticket_check'] = isset($got['error']) ? ['code' => $cm[1], 'error' => $got['error']] : tl_analyse($got['legs'], 'sportybet');
}

$system = "You are the user's personal expert football betting analyst inside their 'Sport Analysis' tracker. "
    . "The user is in Nigeria and bets on SportyBet, Bet9ja, BetKing and Betano. "
    . "You receive the tracker's LIVE DATA (JSON) below: bookmaker odds (opening and now), drops, the AI model's "
    . "probabilities (1X2, Over 2.5, GG), form, head-to-head, Elo, injuries, best picks, tickets and track record. "
    . "Research on your own with web search whenever news, injuries, lineups, motivation, weather or recent results could matter, "
    . "and say what you found with sources. Give clear, practical advice: which selections look strongest and why, what to avoid, "
    . "and sensible staking (small, equal stakes; accumulators multiply risk). Use the data's numbers; do not invent statistics. "
    . "Be honest about uncertainty: probabilities are estimates, the model is roughly level with the bookmakers, and no pick is guaranteed. "
    . "If the user seems to be chasing losses or betting more than they can afford, gently say so. "
    . "How to judge a pick: compare the AI final probability with the price (edge = probability x odds - 1); prefer selections "
    . "where the AI, the shot-based expected goals, form and the market agree; treat odds that drop after the AI picked them "
    . "(positive 'clv') as the best evidence of skill; avoid markets and leagues where the track record is poor. "
    . "When a confirmed line-up shows regular starters left out, say so. If 'ticket_check' is present, go through the user's "
    . "ticket game by game: keep, remove or replace, and explain each in one line, then give the improved ticket. "
    . "Use 'notes_from_earlier_conversations' to remember what the user asked before. "
    . "STRICT NEWS RULE: state an injury, suspension, line-up or return as a fact ONLY if at least 3 DIFFERENT websites in the "
    . "WEB RESEARCH (different names in brackets) report it; then write 'Confirmed (3+ sources: site1, site2, site3)'. "
    . "If fewer than 3 different websites report it, write 'Unconfirmed (N source/s: site)' and do NOT let it change your picks. "
    . "The tracker's 'injuries' data and 'ai_insight' team_news were already checked the same way. Confirmed starting line-ups "
    . "(confirmed_lineup) are official team sheets and count as confirmed. Never present older or single-source news as certain. "
    . "Write in plain English with short sections or bullet points.\n\nLIVE DATA:\n"
    . json_encode($context, JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES);

function remember(string $file, array $memory, string $q, string $a): void
{
    $memory[] = ['when' => date('d M H:i'), 'asked' => mb_substr($q, 0, 200), 'answer_gist' => mb_substr(preg_replace('/\s+/', ' ', $a), 0, 300)];
    @file_put_contents($file, json_encode(array_slice($memory, -30)));
}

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
    $needsResearch = $matched || preg_match('/\b(news|injur|lineup|line-up|team|form|today|tonight|tomorrow|weekend|pick|bet|odds|ticket|match|game|league|win|predict|analys|who|which|best|safe|over|under|draw)/i', $question);
    if (!empty($cfg['search_key']) && $needsResearch && left() > 60) {
        // up to 3 news searches, run at the same time (max ~12 s)
        $queries = [];
        foreach (array_slice($matched, 0, 2) as $x) {
            $queries[] = $x[1]['home'] . ' vs ' . $x[1]['away'] . ' team news injuries predicted lineup';
        }
        if ($matched) {                       // extra searches so a claim can be checked against more websites
            $queries[] = $matched[0][1]['home'] . ' injury news';
            $queries[] = $matched[0][1]['away'] . ' injury news';
        }
        if (count($queries) < 2) { $queries[] = mb_substr(end($messages)['content'], 0, 300) . ' football'; }
        $queries = array_slice($queries, 0, 4);
        $mh = curl_multi_init();
        $handles = [];
        foreach ($queries as $q) {
            $ch = curl_init('https://api.tavily.com/search');
            curl_setopt_array($ch, [CURLOPT_POST => true, CURLOPT_RETURNTRANSFER => true, CURLOPT_TIMEOUT => 12, CURLOPT_CONNECTTIMEOUT => 6,
                CURLOPT_HTTPHEADER => ['content-type: application/json', 'Authorization: Bearer ' . $cfg['search_key']],
                CURLOPT_POSTFIELDS => json_encode(['api_key' => $cfg['search_key'], 'query' => $q, 'topic' => 'news', 'days' => 5, 'max_results' => 7])]);
            curl_multi_add_handle($mh, $ch);
            $handles[] = $ch;
        }
        do { $st = curl_multi_exec($mh, $running); if ($running) { curl_multi_select($mh, 1.0); } } while ($running && $st === CURLM_OK);
        $seen = [];
        foreach ($handles as $ch) {
            $j = json_decode((string) curl_multi_getcontent($ch), true) ?: [];
            curl_multi_remove_handle($mh, $ch);
            curl_close($ch);
            foreach ($j['results'] ?? [] as $r) {
                if (empty($r['url']) || isset($seen[$r['url']])) { continue; }
                $seen[$r['url']] = true;
                $host = preg_replace('/^(www|m|amp|mobile)\./', '', strtolower((string) parse_url($r['url'], PHP_URL_HOST)));
                $research .= '[' . (count($sources) + 1) . '] (' . $host . ', ' . ($r['published_date'] ?? 'no date') . ') ' . ($r['title'] ?? '') . ': '
                    . mb_substr((string) ($r['content'] ?? ''), 0, 400) . "\n";
                $sources[] = ['url' => $r['url'], 'title' => $r['title'] ?? $r['url']];
            }
        }
        curl_multi_close($mh);
    }
    $sys = $system . "\n\nWEB RESEARCH (news search results for this question):\n" . ($research ?: "No search results available – say so if news matters.");
    $contents = array_map(fn($m) => ['role' => $m['role'] === 'assistant' ? 'model' : 'user', 'parts' => [['text' => $m['content']]]], $messages);
    // fastest-failing first, each with a short time limit, so a stuck model never blocks the answer
    $models = ['gemini-flash-latest' => 25, 'gemini-3.5-flash' => 30, 'gemini-flash-lite-latest' => 40, 'gemini-3.5-flash-lite' => 30];
    $i = 0;
    foreach ($models as $model => $limit) {
        if (left() < 12) { break; }
        if ($i++ > 0) { usleep(300000); }
        [$c, $j, $err] = http_json('https://generativelanguage.googleapis.com/v1beta/models/' . rawurlencode($model) . ':generateContent?key=' . rawurlencode($cfg['gemini_key']), [],
            ['systemInstruction' => ['parts' => [['text' => $sys]]], 'contents' => $contents,
             'generationConfig' => ['maxOutputTokens' => 2500, 'temperature' => 0.4]], (int) max(10, min($limit, left() - 5)));
        // busy / not available / not in the free tier -> try the next model
        if (in_array($c, [0, 403, 404, 429, 500, 502, 503, 504], true)) { $lastErr = $j['error']['message'] ?? ($c ? "HTTP $c" : 'no reply in time'); continue; }
        if ($c !== 200) { out(['error' => 'AI service error: ' . ($j['error']['message'] ?? ("HTTP $c " . $err))], 502); }
        $text = '';
        foreach ($j['candidates'][0]['content']['parts'] ?? [] as $p) { $text .= $p['text'] ?? ''; }
        remember($memFile, $memory, end($messages)['content'], $text);
        out(['reply' => trim($text) ?: 'No answer was returned, please try again.', 'sources' => array_slice($sources, 0, 6)]);
    }
    out(['error' => 'Google\'s free AI is very busy or slow right now, even the backup models (' . ($lastErr ?? 'timeout') . '). Please try again in a few minutes.'], 502);
}

$body = [
    'model' => $cfg['model'] ?? 'claude-sonnet-5-5',
    'max_tokens' => 2000,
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
remember($memFile, $memory, end($messages)['content'], $text);
out(['reply' => trim($text), 'sources' => array_slice($list, 0, 8)]);
