<?php
/**
 * Sport Analysis - hosting updater.
 * Downloads the latest tracker files that GitHub publishes, so GitHub never needs to log in to this server.
 * Cron job (every 15 minutes):
 *   /usr/local/bin/php /home/suncharg/domains/sunchargev.com.ng/public_html/sport-ai/update.php
 */
if (PHP_SAPI !== 'cli') {
    http_response_code(403);
    exit('Run from cron only.');
}
@set_time_limit(300);
const REPO = 'sfjazzy-gamer/sport-analysis';
const BRANCH = 'site';
const PRIVATE_KEY = <<<'KEY'
(your private key is only in the copy Claude sent you)
KEY;   // unlocks the chat settings; keep this file private
$dir = __DIR__;
$base = 'https://raw.githubusercontent.com/' . REPO . '/' . BRANCH . '/';

function fetch(string $url): ?string
{
    $ch = curl_init($url . (strpos($url, '?') === false ? '?' : '&') . 't=' . time());
    curl_setopt_array($ch, [CURLOPT_RETURNTRANSFER => true, CURLOPT_FOLLOWLOCATION => true, CURLOPT_TIMEOUT => 60,
        CURLOPT_CONNECTTIMEOUT => 15, CURLOPT_USERAGENT => 'sport-analysis-updater', CURLOPT_HTTPHEADER => ['Cache-Control: no-cache']]);
    $body = curl_exec($ch);
    $code = (int) curl_getinfo($ch, CURLINFO_RESPONSE_CODE);
    curl_close($ch);
    return ($body !== false && $code === 200) ? $body : null;
}

function save(string $path, string $data): bool
{
    if (!is_dir(dirname($path))) {
        mkdir(dirname($path), 0755, true);
    }
    $tmp = $path . '.tmp';
    if (file_put_contents($tmp, $data) === false) {
        return false;
    }
    return rename($tmp, $path);
}

function decrypt_openssl(string $blob, string $pass): ?string
{
    // matches: openssl enc -aes-256-cbc -pbkdf2 -iter 100000 -salt
    if (substr($blob, 0, 8) !== 'Salted__') {
        return null;
    }
    $salt = substr($blob, 8, 8);
    $kiv = hash_pbkdf2('sha256', $pass, $salt, 100000, 48, true);
    $out = openssl_decrypt(substr($blob, 16), 'aes-256-cbc', substr($kiv, 0, 32), OPENSSL_RAW_DATA, substr($kiv, 32, 16));
    return $out === false ? null : $out;
}

$log = [];
$manifestRaw = fetch($base . 'manifest.json');
$manifest = $manifestRaw ? json_decode($manifestRaw, true) : null;
if (!$manifest || empty($manifest['files'])) {
    file_put_contents($dir . '/update-status.txt', date('Y-m-d H:i') . " Could not read the update list from GitHub\n");
    exit(1);
}
$state = is_file($dir . '/.update-state.json') ? (json_decode((string) file_get_contents($dir . '/.update-state.json'), true) ?: []) : [];
$changed = 0;
foreach ($manifest['files'] as $file => $sha) {
    if (strpos($file, '..') !== false || $file === 'update.php' || $file === 'chat-config.key' || $file === 'bet9ja-feed.json' || $file === 'bet9ja-status.txt') {
        continue;
    }
    if (($state[$file] ?? '') === $sha && (is_file($dir . '/' . $file) || $file === 'chat-config.enc')) {
        continue;
    }
    $data = fetch($base . $file);
    if ($data === null || sha1($data) !== $sha) {
        $log[] = "skip $file (download incomplete)";
        continue;
    }
    if (substr($file, -5) === '.json' && json_decode($data) === null) {
        $log[] = "skip $file (bad JSON)";
        continue;
    }
    if ($file === 'chat-config.enc') {
        $wrapped = fetch($base . 'chat-config.key');
        $pass = null;
        if ($wrapped === null || !openssl_private_decrypt($wrapped, $pass, PRIVATE_KEY, OPENSSL_PKCS1_OAEP_PADDING)) {
            $log[] = 'chat settings key could not be opened';
            continue;
        }
        $plain = decrypt_openssl($data, $pass);
        if ($plain === null || strpos($plain, '<?php') !== 0) {
            $log[] = 'chat settings could not be decrypted';
            continue;
        }
        save($dir . '/chat-config.php', $plain);
    } else {
        save($dir . '/' . $file, $data);
    }
    $state[$file] = $sha;
    $changed++;
}
file_put_contents($dir . '/.update-state.json', json_encode($state));
file_put_contents($dir . '/update-status.txt', date('Y-m-d H:i') . " OK: $changed files updated (data from " . ($manifest['generated'] ?? '?') . ")\n" . implode("\n", $log) . "\n");
echo "$changed files updated\n";
