# Copyright 2026 The OpenXLA Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Summarizes the HANGPROBE lines hang_probe.sh wrote to test logs.

Groups the test runs by the machine that ran them (boot_id), prints a table of
nodes with their test count, wall times and stalls, lists the stalled tests,
and writes one TSV row per test run.

A test run counts as stalled if the probe dumped its stacks (HANG), if it was
killed by a signal (SIGNAL), or if its log has no EXIT line, which means the
executor killed the probe too.
"""

import argparse
import collections
import os
import re
import shutil
import statistics
import sys

_KV = re.compile(r'(\w+)=("[^"]*"|\S*)')


def _kv(line):
  return {k: v.strip('"') for k, v in _KV.findall(line)}


def parse_log(path):
  """Returns a dict describing one test run, or None if it has no probe lines."""
  run = {'log': path, 'events': []}
  with open(path, errors='replace') as f:
    for line in f:
      if not line.startswith('HANGPROBE '):
        continue
      tag, _, rest = line[len('HANGPROBE '):].rstrip('\n').partition(' ')
      if tag == 'NODE' and 'boot_id' not in run:
        run.update(_kv(rest))
      elif tag == 'GPU':
        run['gpus'] = _kv(rest).get('gpus', '')
      elif tag == 'START':
        run['start_load'] = _kv(rest).get('loadavg', '')
      elif tag in ('SLOW', 'HANG', 'SIGNAL'):
        run['events'].append(tag)
      elif tag == 'END':
        run['end_load'] = _kv(rest).get('loadavg', '')
      elif tag == 'EXIT':
        run.update(_kv(rest))
  if 'boot_id' not in run:
    return None
  run['stalled'] = ('HANG' in run['events'] or 'SIGNAL' in run['events'] or
                    'rc' not in run)
  return run


def find_logs(testlogs, newer_than):
  for root, _, files in os.walk(testlogs, followlinks=True):
    for name in files:
      if name != 'test.log':
        continue
      path = os.path.join(root, name)
      if newer_than and os.path.getmtime(path) < newer_than:
        continue
      yield path


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--testlogs', default='bazel-testlogs')
  parser.add_argument('--marker', help='Only read logs newer than this file.')
  parser.add_argument('--tsv', help='Write one row per test run here.')
  parser.add_argument('--copy-dir', help='Copy the logs of stalled runs here.')
  args = parser.parse_args()

  newer_than = os.path.getmtime(args.marker) if args.marker else 0
  runs = [r for r in (parse_log(p) for p in find_logs(args.testlogs, newer_than))
          if r]
  print(f'================ HANGPROBE summary: {len(runs)} test runs '
        '================')
  if not runs:
    return 0

  nodes = collections.defaultdict(list)
  for r in runs:
    nodes[r['boot_id']].append(r)

  print(f'{"boot_id":36} {"host":28} {"runs":>5} {"stalls":>6} '
        f'{"p50_s":>6} {"max_s":>6} {"sum_s":>7} gpus')
  for boot_id, rs in sorted(nodes.items(),
                            key=lambda kv: (-sum(r['stalled'] for r in kv[1]),
                                            -len(kv[1]))):
    walls = [int(r['wall_s']) for r in rs if r.get('wall_s', '').isdigit()]
    gpus = sorted({g.split(':uid=')[1] if ':uid=' in g else g
                   for r in rs for g in r.get('gpus', '').split(',') if g})
    print(f'{boot_id:36} {rs[0].get("host", "?")[:28]:28} {len(rs):5} '
          f'{sum(r["stalled"] for r in rs):6} '
          f'{int(statistics.median(walls)) if walls else -1:6} '
          f'{max(walls) if walls else -1:6} {sum(walls):7} '
          f'{" ".join(gpus)[:120]}')

  stalled = [r for r in runs if r['stalled']]
  print(f'-- stalled test runs: {len(stalled)}')
  for r in stalled:
    print(f'{r.get("target", "?")} shard={r.get("shard")} run={r.get("run")} '
          f'boot_id={r["boot_id"]} host={r.get("host")} gpus={r.get("gpus")} '
          f'events={",".join(r["events"]) or "no-EXIT"} rc={r.get("rc", "-")} '
          f'start_load="{r.get("start_load", "")}" log={r["log"]}')

  if args.copy_dir and stalled:
    os.makedirs(args.copy_dir, exist_ok=True)
    for i, r in enumerate(stalled):
      name = re.sub(r'[^\w.-]+', '_', r.get('target', 'unknown')).strip('_')
      shutil.copy(r['log'], os.path.join(args.copy_dir, f'{i:03d}_{name}.log'))
    print(f'-- copied {len(stalled)} logs to {args.copy_dir}')

  if args.tsv:
    cols = ['target', 'shard', 'run', 'boot_id', 'host', 'machine_id', 'gpus',
            'start_epoch', 'wall_s', 'rc', 'stalled', 'start_load', 'end_load']
    with open(args.tsv, 'w') as f:
      f.write('\t'.join(cols) + '\n')
      for r in runs:
        f.write('\t'.join(str(r.get(c, '')) for c in cols) + '\n')
    print(f'-- wrote {args.tsv}')
  return 0


if __name__ == '__main__':
  sys.exit(main())
