import subprocess
import sys

party, dealer, enabled = sys.argv[1:]
enabled = enabled == 'ON'
common = ['--id', '1', '--config', '/no/such/config', '--bundle', '/no/such/bundle', '--insecure-plaintext']
for flag in (['--seed', '1'], ['--bench-reuse-pool'], ['--test-crash-after-r1'], ['--test-import-bad-degree'], ['--test-period-unchecked'], ['--tls-insecure-bench']):
    result = subprocess.run([party] + common + flag, capture_output=True, text=True)
    assert ('Usage:' not in result.stderr) == enabled, (flag, result.stderr)
result = subprocess.run([dealer, '-n', '3', '--out-dir', '/no/such/dir', '--seed', '1'], capture_output=True, text=True)
assert ('Usage:' not in result.stderr) == enabled, result.stderr
print('benchmark switch configuration: PASS')
