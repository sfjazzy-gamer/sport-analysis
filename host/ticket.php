<?php
/**
 * Check my ticket - POST {code: "SportyBet booking code"} or {legs: [{fixture_id, market}], book: "sportybet"}
 */
header('Content-Type: application/json; charset=utf-8');
header('Cache-Control: no-store');
require __DIR__ . '/ticket_lib.php';

function tout($a, $c = 200) { http_response_code($c); echo json_encode($a); exit; }
if ($_SERVER['REQUEST_METHOD'] !== 'POST') { tout(['error' => 'POST only'], 405); }

$rl = sys_get_temp_dir() . '/sa_ticket_' . md5(__DIR__) . '.json';
$hits = is_file($rl) ? (json_decode((string) file_get_contents($rl), true) ?: []) : [];
$hits = array_values(array_filter($hits, fn($t) => $t > time() - 3600));
if (count($hits) >= 120) { tout(['error' => 'Too many checks this hour, please wait a little.'], 429); }
$hits[] = time();
@file_put_contents($rl, json_encode($hits));

$in = json_decode(file_get_contents('php://input'), true) ?: [];
$book = in_array($in['book'] ?? 'sportybet', ['sportybet', 'bet9ja', 'betking', 'betano'], true) ? ($in['book'] ?? 'sportybet') : 'sportybet';
if (!empty($in['code'])) {
    $got = tl_sporty_code((string) $in['code']);
    if (isset($got['error'])) { tout($got, 400); }
    $res = tl_analyse($got['legs'], 'sportybet');
    $res['code'] = $got['code'];
    tout($res);
}
$legs = [];
foreach (array_slice($in['legs'] ?? [], 0, 30) as $l) {
    if (!empty($l['fixture_id']) && isset(TL_MARKETS[$l['market'] ?? ''])) {
        $legs[] = ['fixture_id' => (string) $l['fixture_id'], 'market' => $l['market'],
                   'odds' => isset($l['odds']) && $l['odds'] > 1 ? (float) $l['odds'] : null];
    }
}
if (!$legs) { tout(['error' => 'Add at least one game first.'], 400); }
tout(tl_analyse($legs, $book));
