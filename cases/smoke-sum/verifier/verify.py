import json
import pathlib
import sys

nums = json.loads(pathlib.Path('/input/numbers.json').read_text(encoding='utf-8'))
out = pathlib.Path('/candidate/answer.txt')
if not out.exists():
    sys.stderr.write('Missing /candidate/answer.txt\n')
    sys.exit(10)
try:
    got = int(out.read_text(encoding='utf-8').strip())
except ValueError:
    sys.stderr.write('Invalid integer in /candidate/answer.txt\n')
    sys.exit(10)
want = sum(nums)
if got != want:
    sys.stderr.write(f'Expected {want}, got {got}\n')
    sys.exit(10)
print(f'PASS: sum={got}')
