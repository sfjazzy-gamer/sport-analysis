<?php
/**
 * Live matches - follows games in play and updates the AI's chances every minute.
 * Scores, minute and red cards come from ESPN's free scoreboard; the AI's pre-match expected goals come from
 * live_base.json (written every hour by the tracker). Results are cached for 45 seconds.
 *
 * In-play model: the goals still to come follow a Poisson distribution with the pre-match scoring rates scaled by
 * the time left; a red card lowers that team's rate (x0.67) and raises the opponent's (x1.25).
 */
header('Content-Type: application/json; charset=utf-8');
header('Cache-Control: no-store');
@set_time_limit(60);

if (!function_exists('str_contains')) {
    function str_contains(string $h, string $n): bool { return $n === '' || strpos($h, $n) !== false; }
}
const CACHE_S = 45;
const MAXG = 10;
$cacheFile = __DIR__ . '/live-cache.json';
if (is_file($cacheFile) && time() - filemtime($cacheFile) < CACHE_S && empty($_GET['fresh'])) {
    readfile($cacheFile);
    exit;
}

function jload(string $f): array
{
    $p = __DIR__ . "/$f";
    return is_file($p) ? (json_decode((string) file_get_contents($p), true) ?: []) : [];
}

function lnorm(string $s): string
{
    $s = strtolower(iconv('UTF-8', 'ASCII//TRANSLIT//IGNORE', $s) ?: $s);
    $s = preg_replace('/\b(fc|afc|cf|sc|ac|cd|club|the|de|fk|sk|sv|vfl|vfb|ud|cd|rc|as|ss|us)\b/', ' ', $s);
    return trim(preg_replace('/[^a-z0-9]+/', ' ', $s));
}

function lsim(string $a, string $b): float
{
    $a = lnorm($a);
    $b = lnorm($b);
    if ($a === '' || $b === '') { return 0.0; }
    if ($a === $b) { return 1.0; }
    if (str_contains($a, $b) || str_contains($b, $a)) { return 0.9; }
    similar_text($a, $b, $pct);
    return $pct / 100;
}

function pois(float $lam): array
{
    $p = [exp(-$lam)];
    for ($k = 1; $k <= MAXG; $k++) { $p[$k] = $p[$k - 1] * $lam / $k; }
    return $p;
}

/** Final-score probabilities: P[i][j] = chance that the FINAL score is i-j. */
function final_matrix(int $hg, int $ag, float $lh, float $la): array
{
    $ph = pois($lh);
    $pa = pois($la);
    $m = [];
    for ($i = 0; $i <= MAXG; $i++) {
        for ($j = 0; $j <= MAXG; $j++) {
            $m[$hg + $i][$ag + $j] = ($m[$hg + $i][$ag + $j] ?? 0) + $ph[$i] * $pa[$j];
        }
    }
    return $m;
}

function market_probs(array $m): array
{
    $r = ['p1' => 0, 'px' => 0, 'p2' => 0, 'o15' => 0, 'o25' => 0, 'o35' => 0, 'btts' => 0];
    foreach ($m as $i => $row) {
        foreach ($row as $j => $p) {
            if ($i > $j) { $r['p1'] += $p; } elseif ($i === $j) { $r['px'] += $p; } else { $r['p2'] += $p; }
            if ($i + $j >= 2) { $r['o15'] += $p; }
            if ($i + $j >= 3) { $r['o25'] += $p; }
            if ($i + $j >= 4) { $r['o35'] += $p; }
            if ($i > 0 && $j > 0) { $r['btts'] += $p; }
        }
    }
    return array_map(fn($v) => round($v, 4), $r);
}

/** Pre-match scoring rates: the AI's expected goals, or rates fitted to its 1X2 / Over 2.5 chances. */
function base_rates(array $fx): ?array
{
    if (!empty($fx['goals']['xg_home'])) { return [(float) $fx['goals']['xg_home'], (float) $fx['goals']['xg_away']]; }
    $p = $fx['model'] ?: $fx['market'];
    if (!$p || !isset($p['p1'])) { return null; }
    $o25 = $p['o25'] ?? ($fx['market_goals']['o25'] ?? null);
    $best = null;
    $be = 1e9;
    for ($h = 0.2; $h <= 3.6; $h += 0.1) {
        for ($a = 0.2; $a <= 3.6; $a += 0.1) {
            $r = market_probs(final_matrix(0, 0, $h, $a));
            $e = ($r['p1'] - $p['p1']) ** 2 + ($r['px'] - $p['px']) ** 2 + ($r['p2'] - $p['p2']) ** 2
                + ($o25 !== null ? ($r['o25'] - $o25) ** 2 : 0);
            if ($e < $be) { $be = $e; $best = [$h, $a]; }
        }
    }
    return $best;
}

function espn_day(string $day): array
{
    if (getenv('LIVE_TEST_FILE')) { $body = file_get_contents(getenv('LIVE_TEST_FILE')); $code = 200; goto parse; }
    $ch = curl_init('https://site.api.espn.com/apis/site/v2/sports/soccer/scorepanel?dates=' . $day);
    curl_setopt_array($ch, [CURLOPT_RETURNTRANSFER => true, CURLOPT_TIMEOUT => 20, CURLOPT_CONNECTTIMEOUT => 8,
        CURLOPT_USERAGENT => 'Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 Chrome/131 Mobile Safari/537.36']);
    $body = curl_exec($ch);
    $code = (int) curl_getinfo($ch, CURLINFO_RESPONSE_CODE);
    curl_close($ch);
    parse:
    if ($code !== 200 || !$body) { return ['error' => "ESPN HTTP $code"]; }
    $j = json_decode($body, true) ?: [];
    $out = [];
    foreach ($j['scores'] ?? [] as $blk) {
        $lg = $blk['leagues'][0]['name'] ?? '';
        foreach ($blk['events'] ?? [] as $ev) {
            $c = $ev['competitions'][0] ?? [];
            $teams = [];
            foreach ($c['competitors'] ?? [] as $t) { $teams[$t['homeAway'] ?? ''] = $t; }
            if (empty($teams['home']) || empty($teams['away'])) { continue; }
            $st = $c['status'] ?? ($ev['status'] ?? []);
            $state = $st['type']['state'] ?? 'pre';
            if ($state === 'pre') { continue; }
            $hid = $teams['home']['team']['id'] ?? '';
            $reds = ['home' => 0, 'away' => 0];
            $events = [];
            foreach ($c['details'] ?? [] as $d) {
                $side = (($d['team']['id'] ?? '') === $hid) ? 'home' : 'away';
                if (!empty($d['redCard'])) { $reds[$side]++; }
                if (!empty($d['scoringPlay']) || !empty($d['redCard'])) {
                    $events[] = ['min' => $d['clock']['displayValue'] ?? '', 'side' => $side,
                                 'type' => !empty($d['redCard']) ? 'red' : (!empty($d['ownGoal']) ? 'own goal' : (!empty($d['penaltyKick']) ? 'penalty' : 'goal'))];
                }
            }
            $out[] = ['espn_id' => $ev['id'], 'league' => $lg, 'date' => $ev['date'] ?? '',
                      'home' => $teams['home']['team']['displayName'] ?? '', 'away' => $teams['away']['team']['displayName'] ?? '',
                      'hg' => (int) ($teams['home']['score'] ?? 0), 'ag' => (int) ($teams['away']['score'] ?? 0),
                      'state' => $state, 'clock' => (float) ($st['clock'] ?? 0), 'display' => $st['displayClock'] ?? '',
                      'period' => (int) ($st['period'] ?? 0), 'detail' => $st['type']['shortDetail'] ?? '',
                      'status_name' => $st['type']['name'] ?? '', 'reds' => $reds, 'events' => $events];
        }
    }
    return $out;
}

$cfg = is_file(__DIR__ . '/chat-config.php') ? (require __DIR__ . '/chat-config.php') : [];
$pkey = $cfg['pitch_key'] ?? '';

function pitch_get(string $path, string $key): ?array
{
    if ($key === '') { return null; }
    $ch = curl_init('https://api.pitchapi.dev/v1' . $path);
    curl_setopt_array($ch, [CURLOPT_RETURNTRANSFER => true, CURLOPT_TIMEOUT => 12, CURLOPT_CONNECTTIMEOUT => 6,
        CURLOPT_HTTPHEADER => ['X-API-KEY: ' . $key, 'Accept: application/json']]);
    $body = curl_exec($ch);
    $code = (int) curl_getinfo($ch, CURLINFO_RESPONSE_CODE);
    curl_close($ch);
    if ($code !== 200 || !$body) { return null; }
    $j = json_decode($body, true);
    return $j['data'] ?? null;
}

/** Find live statistics anywhere in the snapshot: items shaped {key, home, away}. */
function pitch_stats($node, array &$out): void
{
    if (!is_array($node)) { return; }
    if (isset($node['key'], $node['home'], $node['away']) && !isset($out[$node['key']])) {
        $n = fn($v) => is_numeric($v) ? (float) $v : (float) preg_replace('/[^0-9.].*$/', '', (string) $v);
        $out[$node['key']] = [$n($node['home']), $n($node['away'])];
    }
    foreach ($node as $v) { pitch_stats($v, $out); }
}

$base = jload('live_base.json')['fixtures'] ?? [];
$now = time();
$days = [gmdate('Ymd', $now)];
if ((int) gmdate('G', $now) < 4) { $days[] = gmdate('Ymd', $now - 86400); }
$espn = [];
$err = null;
foreach ($days as $d) {
    $r = espn_day($d);
    if (isset($r['error'])) { $err = $r['error']; continue; }
    $espn = array_merge($espn, $r);
}

// PitchAPI: today's matches (to find live ones and their statistics)
$pitchList = [];
if ($pkey !== '') {
    foreach ($days as $d) {
        $pl = pitch_get('/date/' . substr($d, 0, 4) . '-' . substr($d, 4, 2) . '-' . substr($d, 6, 2) . '?status=all', $pkey);
        foreach ($pl['matches'] ?? [] as $m) {
            $pitchList[] = ['id' => $m['id'], 'home' => $m['home_team']['name'] ?? '', 'away' => $m['away_team']['name'] ?? '',
                            'time' => strtotime($m['time_utc'] ?? '') ?: 0, 'status' => $m['status'] ?? '',
                            'hg' => $m['score_home'] ?? null, 'ag' => $m['score_away'] ?? null];
        }
    }
}
$pitchCalls = 0;

// the AI's selections on the current tickets / best picks, so their live state can be shown
$tix = jload('tickets.json');
$legsBy = [];
foreach ($tix['tickets'] ?? [] as $book => $byT) {
    foreach ($byT as $target => $list) {
        foreach ($list as $n => $t) {
            foreach ($t['legs'] as $l) {
                $legsBy[$l['fixture_id']][$l['market'] . '|' . $l['label']][] = "$book {$target}-odds ticket " . ($n + 1);
            }
        }
    }
}
foreach ($tix['best_picks'] ?? [] as $n => $p) {
    $legsBy[$p['fixture_id']][$p['market'] . '|' . $p['label']][] = 'Best pick #' . ($n + 1);
}

$matches = [];
$noFeed = [];
foreach ($base as $fx) {
    if ($fx['kickoff'] > $now + 300 || $fx['kickoff'] < $now - 4 * 3600) { continue; }
    $best = null;
    $bs = 0;
    foreach ($espn as $e) {
        $ets = strtotime($e['date']);
        if ($ets && abs($ets - $fx['kickoff']) > 3 * 3600) { continue; }
        $s = min(lsim($fx['home'], $e['home']), lsim($fx['away'], $e['away']));
        if ($s > $bs) { $bs = $s; $best = $e; }
    }
    if (!$best || $bs < 0.72) {
        // second source: PitchAPI's own live scores (77 leagues)
        $best = null;
        $pm = null;
        $ps = 0;
        foreach ($pitchList as $pmx) {
            if ($pmx['time'] && abs($pmx['time'] - $fx['kickoff']) > 3 * 3600) { continue; }
            $sc = min(lsim($fx['home'], $pmx['home']), lsim($fx['away'], $pmx['away']));
            if ($sc > $ps) { $ps = $sc; $pm = $pmx; }
        }
        $st = strtolower((string) ($pm['status'] ?? ''));
        if ($pm && $ps >= 0.72 && $pm['hg'] !== null && !in_array($st, ['notstarted', 'not_started', 'scheduled', 'upcoming', 'postponed', 'cancelled'], true)
            && $pitchCalls < 20) {
            $snap = pitch_get('/matches/' . rawurlencode($pm['id']) . '/live', $pkey);
            $pitchCalls++;
            $clk = $snap['clock'] ?? null;
            $minute = is_numeric($clk) ? (float) $clk : (is_array($clk) ? (float) ($clk['minute'] ?? $clk['minutes'] ?? 0) : (float) preg_replace('/[^0-9].*$/', '', (string) $clk));
            $raw = [];
            pitch_stats($snap['stats'] ?? [], $raw);
            $fin = $st === 'finished' || ($snap['status'] ?? '') === 'finished';
            $best = ['hg' => (int) ($snap['score_home'] ?? $pm['hg']), 'ag' => (int) ($snap['score_away'] ?? $pm['ag']),
                     'state' => $fin ? 'post' : 'in', 'clock' => $minute * 60, 'display' => $minute ? round($minute) . "'" : '',
                     'detail' => $fin ? 'FT' : ($minute ? round($minute) . "'" : 'Live'), 'period' => 0,
                     'reds' => ['home' => (int) ($raw['red_cards'][0] ?? 0), 'away' => (int) ($raw['red_cards'][1] ?? 0)], 'events' => [],
                     'pitch_snap' => $snap];
        }
        if (!$best) {
            if ($fx['kickoff'] <= $now && $fx['kickoff'] > $now - 2.5 * 3600) {
                $noFeed[] = ['home' => $fx['home'], 'away' => $fx['away'], 'league' => $fx['league'], 'kickoff_wat' => $fx['kickoff_wat']];
            }
            continue;
        }
    }
    $e = $best;
    // live statistics from PitchAPI (xG, shots, possession...) for matches in play
    $lstats = null;
    if (!empty($e['pitch_snap'])) {
        $raw = [];
        pitch_stats($e['pitch_snap']['stats'] ?? [], $raw);
        $pick = function (array $keys) use ($raw) { foreach ($keys as $k) { if (isset($raw[$k])) { return $raw[$k]; } } return null; };
        $lstats = array_filter(['xg' => $pick(['expected_goals']), 'shots' => $pick(['total_shots']),
            'sot' => $pick(['ShotsOnTarget', 'shots_on_target']), 'poss' => $pick(['BallPossesion', 'ball_possession']),
            'big' => $pick(['big_chance']), 'corners' => $pick(['corners'])], fn($v) => $v !== null) ?: null;
    } elseif ($pitchList && $e['state'] === 'in' && $pitchCalls < 20) {
        $pm = null;
        $ps = 0;
        foreach ($pitchList as $pmx) {
            if ($pmx['time'] && abs($pmx['time'] - $fx['kickoff']) > 3 * 3600) { continue; }
            $sc = min(lsim($fx['home'], $pmx['home']), lsim($fx['away'], $pmx['away']));
            if ($sc > $ps) { $ps = $sc; $pm = $pmx; }
        }
        if ($pm && $ps >= 0.72) {
            $snap = pitch_get('/matches/' . rawurlencode($pm['id']) . '/live', $pkey);
            $pitchCalls++;
            if ($snap) {
                $raw = [];
                pitch_stats($snap['stats'] ?? [], $raw);
                $pick = function (array $keys) use ($raw) { foreach ($keys as $k) { if (isset($raw[$k])) { return $raw[$k]; } } return null; };
                $lstats = array_filter(['xg' => $pick(['expected_goals']), 'shots' => $pick(['total_shots']),
                    'sot' => $pick(['ShotsOnTarget', 'shots_on_target']), 'poss' => $pick(['BallPossesion', 'ball_possession']),
                    'big' => $pick(['big_chance']), 'corners' => $pick(['corners'])], fn($v) => $v !== null);
                if (!$lstats) { $lstats = null; }
            }
        }
    }
    $rates = base_rates($fx);
    $min = $e['state'] === 'post' ? 90 : min(95, max(0, $e['clock'] / 60));
    if (stripos($e['detail'], 'HT') !== false) { $min = 45; }
    $left = $e['state'] === 'post' ? 0 : max(0.0, (93 - $min) / 90);
    $live = null;
    $next = null;
    if ($rates) {
        [$lh, $la] = $rates;
        // what has happened so far updates each team's scoring rate: pre-match view counts as 60 minutes of evidence,
        // the live xG as the minutes played (rate per 90 = (pre*60 + 90*xg_so_far) / (60 + minutes))
        if ($lstats && isset($lstats['xg']) && $min >= 10) {
            $lh = ($lh * 60 + 90 * $lstats['xg'][0]) / (60 + $min);
            $la = ($la * 60 + 90 * $lstats['xg'][1]) / (60 + $min);
        }
        $lh *= (0.67 ** $e['reds']['home']) * (1.25 ** $e['reds']['away']);
        $la *= (0.67 ** $e['reds']['away']) * (1.25 ** $e['reds']['home']);
        $m = final_matrix($e['hg'], $e['ag'], $lh * $left, $la * $left);
        $live = market_probs($m);
        $tot = ($lh + $la) * $left;
        $pNone = exp(-$tot);
        $next = $tot > 0 ? ['home' => round((1 - $pNone) * $lh / ($lh + $la), 4), 'away' => round((1 - $pNone) * $la / ($lh + $la), 4),
                            'none' => round($pNone, 4)] : ['home' => 0, 'away' => 0, 'none' => 1];
        $live['xg_left'] = [round($lh * $left, 2), round($la * $left, 2)];
    }
    // live state of the AI's own selections on this match
    $sel = [];
    foreach ($legsBy[$fx['id']] ?? [] as $key => $where) {
        [$mk, $label] = explode('|', $key, 2);
        $h = $e['hg'];
        $a = $e['ag'];
        $okMap = ['1' => $h > $a, 'x' => $h === $a, '2' => $a > $h, '1X' => $h >= $a, 'X2' => $a >= $h, '12' => $h !== $a,
                  'O25' => $h + $a >= 3, 'U25' => $h + $a <= 2, 'GG' => $h > 0 && $a > 0, 'NG' => !($h > 0 && $a > 0),
                  'O15' => $h + $a >= 2, 'U15' => $h + $a <= 1, 'O35' => $h + $a >= 4, 'U35' => $h + $a <= 3, 'O45' => $h + $a >= 5,
                  'U45' => $h + $a <= 4, 'HO05' => $h >= 1, 'HU05' => $h === 0, 'HO15' => $h >= 2, 'HU15' => $h <= 1, 'HO25' => $h >= 3,
                  'HU25' => $h <= 2, 'AO05' => $a >= 1, 'AU05' => $a === 0, 'AO15' => $a >= 2, 'AU15' => $a <= 1, 'AO25' => $a >= 3,
                  'AU25' => $a <= 2, 'H-1.5' => $h - $a >= 2, 'A+1.5' => $h - $a <= 1, 'A-1.5' => $a - $h >= 2, 'H+1.5' => $a - $h <= 1,
                  'ODD' => ($h + $a) % 2 === 1, 'EVEN' => ($h + $a) % 2 === 0];
        $now_ok = $okMap[$mk] ?? null;
        $p = null;
        if ($live) {
            $pMap = ['1' => $live['p1'], 'x' => $live['px'], '2' => $live['p2'], '1X' => $live['p1'] + $live['px'], 'X2' => $live['px'] + $live['p2'],
                     '12' => $live['p1'] + $live['p2'], 'O25' => $live['o25'], 'U25' => 1 - $live['o25'], 'GG' => $live['btts'], 'NG' => 1 - $live['btts'],
                     'O15' => $live['o15'], 'U15' => 1 - $live['o15'], 'O35' => $live['o35'], 'U35' => 1 - $live['o35']];
            $p = $pMap[$mk] ?? null;
        }
        $sel[] = ['label' => $label, 'market' => $mk, 'on' => array_values(array_unique($where)), 'winning_now' => $now_ok,
                  'live_prob' => $p === null ? null : round($p, 4)];
    }
    $matches[] = ['id' => $fx['id'], 'home' => $fx['home'], 'away' => $fx['away'], 'league' => $fx['league'], 'kickoff_wat' => $fx['kickoff_wat'],
                  'hg' => $e['hg'], 'ag' => $e['ag'], 'state' => $e['state'], 'minute' => $e['display'] ?: (round($min) . "'"),
                  'detail' => $e['detail'], 'reds' => $e['reds'], 'events' => $e['events'], 'pre' => $fx['model'] ?: $fx['market'],
                  'pre_source' => $fx['model'] ? 'AI' : 'bookmakers', 'live' => $live, 'live_stats' => $lstats, 'next_goal' => $next, 'selections' => $sel];
}
usort($matches, fn($x, $y) => [($x['state'] === 'post') ? 1 : 0, empty($x['selections']) ? 1 : 0, $x['kickoff_wat']]
                              <=> [($y['state'] === 'post') ? 1 : 0, empty($y['selections']) ? 1 : 0, $y['kickoff_wat']]);
$res = json_encode(['updated' => gmdate('c'), 'live_stats_source' => $pkey !== '' ? 'PitchAPI' : null, 'updated_wat' => gmdate('H:i', $now + 3600), 'count' => count($matches),
                    'tracked_today' => count($base), 'espn_error' => $err, 'matches' => $matches, 'no_feed' => $noFeed]);
@file_put_contents($cacheFile, $res);
echo $res;
