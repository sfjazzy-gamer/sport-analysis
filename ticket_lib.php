<?php
/**
 * Ticket analyser (shared by ticket.php and chat.php).
 * Takes a SportyBet booking code or a list of chosen games, rates every game with the tracker's AI
 * probabilities, marks weak games to remove, and suggests replacement games with similar odds.
 */

if (!function_exists('str_contains')) {
    function str_contains(string $h, string $n): bool { return $n === '' || strpos($h, $n) !== false; }
}

const TL_MARKETS = [
    '1' => 'Home win', 'x' => 'Draw', '2' => 'Away win', '1X' => 'Home or draw (1X)', 'X2' => 'Draw or away (X2)',
    '12' => 'Home or away (12)', 'O25' => 'Over 2.5 goals', 'U25' => 'Under 2.5 goals',
    'GG' => 'Both teams score (GG)', 'NG' => 'Not both score (NG)',
    'O15' => 'Over 1.5 goals', 'U15' => 'Under 1.5 goals', 'O35' => 'Over 3.5 goals', 'U35' => 'Under 3.5 goals',
    'O45' => 'Over 4.5 goals', 'U45' => 'Under 4.5 goals',
    'HO05' => 'Home team over 0.5 goals', 'HU05' => 'Home team under 0.5 goals', 'HO15' => 'Home team over 1.5 goals',
    'HU15' => 'Home team under 1.5 goals', 'HO25' => 'Home team over 2.5 goals', 'HU25' => 'Home team under 2.5 goals',
    'AO05' => 'Away team over 0.5 goals', 'AU05' => 'Away team under 0.5 goals', 'AO15' => 'Away team over 1.5 goals',
    'AU15' => 'Away team under 1.5 goals', 'AO25' => 'Away team over 2.5 goals', 'AU25' => 'Away team under 2.5 goals',
    'H-1.5' => 'Home win by 2+ (handicap -1.5)', 'A+1.5' => 'Away +1.5 handicap', 'A-1.5' => 'Away win by 2+ (handicap -1.5)',
    'H+1.5' => 'Home +1.5 handicap', 'ODD' => 'Odd number of goals', 'EVEN' => 'Even number of goals',
];

function tl_load(string $f): array
{
    $p = __DIR__ . "/$f";
    return is_file($p) ? (json_decode((string) file_get_contents($p), true) ?: []) : [];
}

function tl_norm(string $s): string
{
    $s = strtolower(iconv('UTF-8', 'ASCII//TRANSLIT//IGNORE', $s) ?: $s);
    $s = preg_replace('/\b(fc|afc|cf|sc|ac|cd|club|the|de|fk|sk)\b/', ' ', $s);
    return trim(preg_replace('/[^a-z0-9]+/', ' ', $s));
}

function tl_sim(string $a, string $b): float
{
    $a = tl_norm($a);
    $b = tl_norm($b);
    if ($a === '' || $b === '') { return 0.0; }
    if ($a === $b) { return 1.0; }
    if (str_contains($a, $b) || str_contains($b, $a)) { return 0.9; }
    similar_text($a, $b, $pct);
    return $pct / 100;
}

/** Poisson probability that total goals is above $line, from the AI's expected goals. */
function tl_over(float $lambda, float $line): float
{
    $under = 0.0;
    $p = exp(-$lambda);
    for ($k = 0; $k <= floor($line); $k++) {
        if ($k > 0) { $p *= $lambda / $k; }
        $under += $p;
    }
    return max(0.0, min(1.0, 1 - $under));
}

function tl_prob(array $fx, string $mk, ?float $line = null, ?float $odds = null): ?float
{
    $m = $fx['model'] ?? null;
    if (!$m) { return null; }
    if (isset($m['x_' . $mk])) { return (float) $m['x_' . $mk]; }     // extra markets priced by the AI
    switch ($mk) {
        case '1': return $m['p1'];
        case 'x': return $m['px'];
        case '2': return $m['p2'];
        case '1X': return $m['p1'] + $m['px'];
        case 'X2': return $m['px'] + $m['p2'];
        case '12': return $m['p1'] + $m['p2'];
        case 'O25': return $m['o25'];
        case 'U25': return 1 - $m['o25'];
        case 'GG': return $m['btts'];
        case 'NG': return 1 - $m['btts'];
        case 'OVER':
        case 'UNDER':
            $g = $fx['goals'] ?? null;
            if (!$g || $line === null) { return null; }
            $p = tl_over((float) $g['xg_home'] + (float) $g['xg_away'], $line);
            if ($mk === 'UNDER') { $p = 1 - $p; }
            if ($odds) { $p = 0.5 * $p + 0.5 * min(0.97, (1 / $odds) / 1.06); }   // half model, half price
            return $p;
    }
    return null;
}

function tl_book_odds(array $fx, string $book, string $mk): ?float
{
    $b = $fx['books'][$book] ?? null;
    if (!$b) { return null; }
    if (in_array($mk, ['1', 'x', '2'], true)) { return isset($b['curr'][$mk]) ? (float) $b['curr'][$mk] : null; }
    return isset($b['extra'][$mk]) ? (float) $b['extra'][$mk] : null;
}

/** SportyBet market/outcome ids -> tracker market keys. */
function tl_sporty_market(string $mid, string $oid, string $spec): array
{
    if ($mid === '1' && $spec === '') { return [['1' => '1', '2' => 'x', '3' => '2'][$oid] ?? null, null]; }
    if ($mid === '10') { return [['9' => '1X', '10' => '12', '11' => 'X2'][$oid] ?? null, null]; }
    if ($mid === '29') { return [['74' => 'GG', '76' => 'NG'][$oid] ?? null, null]; }
    if ($mid === '18' && preg_match('/total=([0-9.]+)/', $spec, $mm)) {
        $line = (float) $mm[1];
        $tag = ['1.5' => '15', '2.5' => '25', '3.5' => '35', '4.5' => '45'][$mm[1]] ?? null;
        if ($tag) { return [(['12' => 'O', '13' => 'U'][$oid] ?? '') . $tag ?: null, null]; }
        return [['12' => 'OVER', '13' => 'UNDER'][$oid] ?? null, $line];
    }
    if (($mid === '19' || $mid === '20') && preg_match('/total=(0\.5|1\.5|2\.5)$/', $spec, $mm)) {
        $ou = ['12' => 'O', '13' => 'U'][$oid] ?? null;
        return [$ou ? ($mid === '19' ? 'H' : 'A') . $ou . str_replace('.', '', $mm[1]) : null, null];
    }
    if ($mid === '16' && ($spec === 'hcp=-1.5' || $spec === 'hcp=1.5')) {
        $map = $spec === 'hcp=-1.5' ? ['1714' => 'H-1.5', '1715' => 'A+1.5'] : ['1714' => 'H+1.5', '1715' => 'A-1.5'];
        return [$map[$oid] ?? null, null];
    }
    if ($mid === '26') { return [['70' => 'ODD', '72' => 'EVEN'][$oid] ?? null, null]; }
    return [null, null];
}

function tl_http(string $url): array
{
    $ch = curl_init($url);
    curl_setopt_array($ch, [CURLOPT_RETURNTRANSFER => true, CURLOPT_TIMEOUT => 25, CURLOPT_FOLLOWLOCATION => true,
        CURLOPT_USERAGENT => 'Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 Chrome/131 Mobile Safari/537.36',
        CURLOPT_HTTPHEADER => ['Accept: application/json', 'Referer: https://www.sportybet.com/ng/']]);
    $body = curl_exec($ch);
    $code = (int) curl_getinfo($ch, CURLINFO_RESPONSE_CODE);
    curl_close($ch);
    return [$code, $body === false ? null : json_decode($body, true)];
}

function tl_find_events($node, array &$acc): void
{
    if (!is_array($node)) { return; }
    if (isset($node['eventId']) && isset($node['markets']) && is_array($node['markets'])) {
        $acc[] = $node;
        return;
    }
    foreach ($node as $v) { tl_find_events($v, $acc); }
}

/** Booking code -> legs [{event_id, home, away, market, line, odds, pick_label}] */
function tl_sporty_code(string $code): array
{
    $code = strtoupper(preg_replace('/[^A-Za-z0-9]/', '', $code));
    if ($code === '' || strlen($code) > 12) { return ['error' => 'That does not look like a booking code.']; }
    [$c, $j] = tl_http('https://www.sportybet.com/api/ng/orders/share/' . rawurlencode($code));
    if ($c !== 200 || !$j) { return ['error' => "SportyBet did not answer (HTTP $c). Try again in a minute."]; }
    if (($j['bizCode'] ?? 0) !== 10000) { return ['error' => 'SportyBet says: ' . ($j['message'] ?? 'code not found')]; }
    $events = [];
    tl_find_events($j['data'] ?? $j, $events);
    $legs = [];
    foreach ($events as $e) {
        foreach ($e['markets'] as $m) {
            foreach ($m['outcomes'] ?? [] as $o) {
                [$mk, $line] = tl_sporty_market((string) ($m['id'] ?? ''), (string) ($o['id'] ?? ''), (string) ($m['specifier'] ?? ''));
                $legs[] = ['event_id' => (string) $e['eventId'], 'home' => $e['homeTeamName'] ?? '', 'away' => $e['awayTeamName'] ?? '',
                           'league' => $e['sport']['category']['tournament']['name'] ?? '', 'market' => $mk, 'line' => $line,
                           'odds' => isset($o['odds']) ? (float) $o['odds'] : null,
                           'pick_label' => trim(($m['desc'] ?? $m['name'] ?? '') . ' - ' . ($o['desc'] ?? '')),
                           'kickoff' => isset($e['estimateStartTime']) ? (int) round($e['estimateStartTime'] / 1000) : null];
                break 2;   // one outcome per event on a ticket
            }
        }
    }
    if (!$legs) { return ['error' => 'No games could be read from that code.']; }
    return ['legs' => $legs, 'code' => $code];
}

function tl_find_fixture(array $fixtures, array $leg, string $book): ?array
{
    if (!empty($leg['fixture_id'])) {
        foreach ($fixtures as $f) { if ($f['id'] === $leg['fixture_id']) { return $f; } }
    }
    if (!empty($leg['event_id'])) {
        foreach ($fixtures as $f) {
            if ((string) ($f['books'][$book]['eid'] ?? '') === $leg['event_id']) { return $f; }
        }
    }
    $best = null;
    $bs = 0;
    foreach ($fixtures as $f) {
        if (!empty($leg['kickoff']) && abs($f['kickoff'] - $leg['kickoff']) > 3 * 3600) { continue; }
        $s = min(tl_sim($leg['home'] ?? '', $f['home']), tl_sim($leg['away'] ?? '', $f['away']));
        if ($s > $bs) { $bs = $s; $best = $f; }
    }
    return $bs >= 0.75 ? $best : null;
}

function tl_verdict(?float $p, ?float $odds): array
{
    if ($p === null) { return ['unrated', 'The tracker has no AI rating for this game or market.']; }
    $edge = $odds ? $p * $odds - 1 : null;
    if ($p >= 0.72 || ($p >= 0.55 && $edge !== null && $edge >= 0.03)) { return ['keep', 'Strong: high chance and a fair price.']; }
    if ($p < 0.30) { return ['remove', 'Low chance (' . round($p * 100) . '%) – one of the riskiest games on the ticket.']; }
    if ($edge !== null && $edge < -0.10) { return ['remove', 'The odds are much shorter than its real chance – poor value.']; }
    if ($p < 0.50) { return ['risky', 'Less likely than not – this leg carries much of the risk.']; }
    if ($edge !== null && $edge < -0.05) { return ['risky', 'Likely, but the price is poor for its chance.']; }
    return ['keep', 'Reasonable chance at a fair price.'];
}

function tl_candidates(array $fixtures, string $book, array $exclude, float $now): array
{
    $perf = tl_load('market_perf_public.json');
    $blocked = [];
    foreach ($perf['markets'] ?? [] as $mk => $r) { if (!empty($r['blocked'])) { $blocked[$mk] = true; } }
    $out = [];
    foreach ($fixtures as $f) {
        if (empty($f['model']) || isset($exclude[$f['id']]) || $f['kickoff'] < $now + 20 * 60 || !isset($f['books'][$book])) { continue; }
        foreach (TL_MARKETS as $mk => $label) {
            if (isset($blocked[$mk])) { continue; }
            $o = tl_book_odds($f, $book, $mk);
            $p = tl_prob($f, $mk);
            if (!$o || $p === null || $o < 1.12) { continue; }
            $out[] = ['fixture_id' => $f['id'], 'match' => $f['home'] . ' vs ' . $f['away'], 'league' => $f['league'],
                      'kickoff_wat' => $f['kickoff_wat'], 'market' => $mk, 'label' => $label, 'odds' => $o,
                      'prob' => round($p, 4), 'edge' => round($p * $o - 1, 4)];
        }
    }
    return $out;
}

/**
 * $legs: from tl_sporty_code() or [{fixture_id, market}] chosen on the page.
 * Returns ratings for each leg, an improved ticket and a safer ticket.
 */
function tl_analyse(array $legs, string $book = 'sportybet'): array
{
    $odds = tl_load('odds.json');
    $fixtures = $odds['fixtures'] ?? [];
    $now = time();
    $rated = [];
    $exclude = [];
    foreach ($legs as $leg) {
        $f = tl_find_fixture($fixtures, $leg, $book);
        $mk = $leg['market'] ?? null;
        $o = $leg['odds'] ?? null;
        $row = ['match' => $f ? $f['home'] . ' vs ' . $f['away'] : trim(($leg['home'] ?? '') . ' vs ' . ($leg['away'] ?? '')),
                'league' => $f['league'] ?? ($leg['league'] ?? ''), 'kickoff_wat' => $f['kickoff_wat'] ?? null,
                'fixture_id' => $f['id'] ?? null, 'market' => $mk,
                'label' => $mk ? (TL_MARKETS[$mk] ?? (($mk === 'OVER' ? 'Over ' : 'Under ') . $leg['line'] . ' goals')) : ($leg['pick_label'] ?? 'Unknown market'),
                'odds' => $o];
        if ($f) {
            $exclude[$f['id']] = true;
            if (!$o && $mk) { $o = tl_book_odds($f, $book, $mk); $row['odds'] = $o; }
            if ($f['kickoff'] <= $now) {
                $row += ['prob' => null, 'verdict' => 'started', 'why' => 'This game has already started.'];
                $rated[] = $row;
                continue;
            }
        }
        $p = ($f && $mk) ? tl_prob($f, $mk, $leg['line'] ?? null, $o) : null;
        [$v, $why] = tl_verdict($p, $o);
        if (!$f) { $why = 'Not in the tracker (league not covered, or more than 3 days away).'; }
        $row += ['prob' => $p === null ? null : round($p, 4), 'fair_odds' => $p ? round(1 / $p, 2) : null,
                 'edge' => ($p && $o) ? round($p * $o - 1, 4) : null, 'verdict' => $v, 'why' => $why,
                 'stats' => $f ? ['form' => isset($f['stats']['home_form']) ? $f['stats']['home_form'] . ' vs ' . $f['stats']['away_form'] : null,
                                  'xg' => isset($f['goals']) ? $f['goals']['xg_home'] . ' - ' . $f['goals']['xg_away'] : null,
                                  'lineup' => $f['lineup_note'] ?? null] : null];
        $rated[] = $row;
    }
    $cands = tl_candidates($fixtures, $book, $exclude, $now);
    $used = [];
    $improved = [];
    foreach ($rated as $i => $r) {
        if (!in_array($r['verdict'], ['remove', 'risky', 'started'], true)) {
            $improved[] = $r + ['swapped' => false];
            continue;
        }
        $target = $r['odds'] ?: 1.5;
        $opts = array_values(array_filter($cands, fn($c) => !isset($used[$c['fixture_id']])
            && $c['odds'] >= $target * 0.8 && $c['odds'] <= $target * 1.25 && $c['prob'] > ($r['prob'] ?? 0) + 0.05
            && $c['edge'] >= -0.05));
        usort($opts, fn($a, $b) => ($b['edge'] + 0.6 * $b['prob']) <=> ($a['edge'] + 0.6 * $a['prob']));
        $rated[$i]['alternatives'] = array_slice($opts, 0, 3);
        if ($opts) {
            $used[$opts[0]['fixture_id']] = true;
            $improved[] = $opts[0] + ['swapped' => true, 'replaces' => $r['match'] . ' – ' . $r['label'], 'verdict' => 'new'];
        } elseif ($r['verdict'] === 'risky') {
            $improved[] = $r + ['swapped' => false];
        }
    }
    $sum = function (array $ls) {
        $tot = 1.0; $p = 1.0; $known = true;
        foreach ($ls as $l) {
            $tot *= $l['odds'] ?: 1.0;
            if ($l['prob'] === null) { $known = false; } else { $p *= $l['prob']; }
        }
        return ['legs' => count($ls), 'total_odds' => round($tot, 2), 'win_prob' => $known ? round($p, 4) : null,
                'win_prob_rated_legs' => round($p, 4)];
    };
    $safer = array_values(array_filter($improved, fn($l) => ($l['prob'] ?? 0) >= 0.6));
    return ['original' => ['legs' => $rated] + $sum($rated), 'improved' => ['legs' => $improved] + $sum($improved),
            'safer' => ['legs' => $safer] + $sum($safer), 'book' => $book,
            'data_updated' => $odds['meta']['last_updated_wat'] ?? null,
            'note' => 'Chances are AI estimates (statistics model blended with bookmaker prices). A ticket wins only if every game wins.'];
}
