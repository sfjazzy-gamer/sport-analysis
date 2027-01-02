<?php
/**
 * Bet9ja reader for your own hosting (Bet9ja refuses GitHub's servers).
 * Run it from a cron job in your hosting panel, every hour at minute 50:
 *   /usr/local/bin/php /home/suncharg/domains/sunchargev.com.ng/public_html/sport-ai/bet9ja_feed.php
 * It saves bet9ja-feed.json; the GitHub workflow downloads it from your website.
 */
if (PHP_SAPI !== 'cli') {
    http_response_code(403);
    exit('Run from cron only.');
}
@set_time_limit(600);
date_default_timezone_set('Africa/Lagos');
$dir = __DIR__;   // writes bet9ja-feed.json + bet9ja-status.txt next to the tracker

function get_json(string $url): ?array
{
    $ch = curl_init($url);
    curl_setopt_array($ch, [
        CURLOPT_RETURNTRANSFER => true, CURLOPT_TIMEOUT => 30, CURLOPT_CONNECTTIMEOUT => 12, CURLOPT_ENCODING => '',
        CURLOPT_USERAGENT => 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
        CURLOPT_HTTPHEADER => ['Accept: application/json', 'Referer: https://sports.bet9ja.com/'],
    ]);
    $body = curl_exec($ch);
    $code = (int) curl_getinfo($ch, CURLINFO_RESPONSE_CODE);
    curl_close($ch);
    if ($body === false || $code !== 200) {
        fwrite(STDERR, "HTTP $code for $url\n");
        return null;
    }
    $j = json_decode($body, true);
    return is_array($j) ? $j : null;
}

$sports = get_json('https://sports.bet9ja.com/desktop/feapi/PalimpsestAjax/GetSports?DISP=0');
if (!$sports || ($sports['R'] ?? '') !== 'OK') {
    file_put_contents($dir . '/bet9ja-status.txt', date('Y-m-d H:i') . " Bet9ja refused this server too\n");
    exit(1);
}
$soccer = $sports['D']['PAL']['1'] ?? null;
$end = gmdate('Y-m-d H:i:s', strtotime('today +3 days'));
$groups = [];
foreach ($soccer['SG'] ?? [] as $sg) {
    foreach ($sg['G'] ?? [] as $gid => $g) {
        if ((int) ($g['V_I'] ?? 0) === 0 && (empty($g['D']) || $g['D'] <= $end)) {
            $groups[] = $gid;
        }
    }
}
$events = [];
foreach ($groups as $i => $gid) {
    $j = get_json('https://sports.bet9ja.com/desktop/feapi/PalimpsestAjax/GetEventsInGroupV2?GROUPID=' . rawurlencode((string) $gid) . '&DISP=0&GROUPMARKETID=1&matches=true');
    usleep(300000);
    if (!$j || ($j['R'] ?? '') !== 'OK') {
        continue;
    }
    foreach ($j['D']['E'] ?? [] as $e) {
        $parts = explode(' - ', (string) ($e['DS'] ?? ''));
        $o = $e['O'] ?? [];
        if (count($parts) !== 2 || empty($o['S_1X2_1'])) {
            continue;
        }
        $extra = ['1X' => $o['S_DC_1X'] ?? null, '12' => $o['S_DC_12'] ?? null, 'X2' => $o['S_DC_X2'] ?? null,
                  'O25' => $o['S_OU@2.5_O'] ?? null, 'U25' => $o['S_OU@2.5_U'] ?? null];
        foreach ($o as $k => $v) {
            $ku = strtoupper($k);
            if (strpos($ku, 'GG') !== false && strpos($ku, '@') === false && strpos($ku, 'HT') === false) {
                if (preg_match('/_(Y|GG|YES)$/', $ku)) { $extra['GG'] = $v; }
                elseif (preg_match('/_(N|NG|NO)$/', $ku)) { $extra['NG'] = $v; }
            }
        }
        $events[] = [
            'id' => (string) $e['ID'], 'home' => trim($parts[0]), 'away' => trim($parts[1]),
            'league' => (string) ($e['GN'] ?? ''), 'country' => trim((string) ($e['SG'] ?? '')),
            'kickoff' => (string) ($e['STARTDATEUTC'] ?? ''), 'o1' => $o['S_1X2_1'], 'ox' => $o['S_1X2_X'] ?? null,
            'o2' => $o['S_1X2_2'] ?? null, 'extra' => array_filter($extra),
        ];
    }
}
$tmp = $dir . '/bet9ja-feed.json.tmp';
file_put_contents($tmp, json_encode(['ts' => time(), 'updated' => date('Y-m-d H:i') . ' WAT', 'events' => $events]));
rename($tmp, $dir . '/bet9ja-feed.json');
file_put_contents($dir . '/bet9ja-status.txt', date('Y-m-d H:i') . ' OK: ' . count($events) . " matches from " . count($groups) . " leagues\n");
echo count($events) . " Bet9ja matches saved\n";
