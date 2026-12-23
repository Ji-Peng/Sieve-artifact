import subprocess
import sys

binary = sys.argv[1]
for mode in ('keygen', 'prep', 'sign'):
    args = [binary, '--mode', mode, '--id', '1', '--config', '/no/such/config', '--bundle', '/no/such/bundle']
    result = subprocess.run(args, capture_output=True, text=True)
    assert result.returncode != 0 and 'TLS required' in result.stderr, (mode, result.stderr)
    result = subprocess.run(args + ['--insecure-plaintext'], capture_output=True, text=True)
    assert 'WARNING: plaintext transport is unauthenticated' in result.stderr, (mode, result.stderr)
print('transport opt-in: PASS')
