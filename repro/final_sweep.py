#!/usr/bin/env python3
"""Run the final emulated-WAN matrix and record each planned point."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import aggregate_sustained as sus  # noqa: E402


def run(cmd, *, env=None):
    print('+', ' '.join(str(x) for x in cmd), flush=True)
    try:
        return subprocess.run([str(x) for x in cmd], env=env, check=False).returncode
    except OSError as exc:
        print(f'Could not start command: {exc}', file=sys.stderr, flush=True)
        return 127


def detect_valgrind():
    if not shutil.which('valgrind'):
        return False, 'valgrind not installed'
    cc = os.environ.get('CC', 'cc')
    try:
        rc = subprocess.run(
            [cc, '-E', '-x', 'c', '-'],
            input='#include <valgrind/memcheck.h>\n',
            text=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode
    except OSError:
        rc = 1
    if rc != 0:
        return False, 'valgrind/memcheck.h not installed'
    return True, ''


def scrub_log(text, root, bd):
    import re, tempfile
    out = text.replace(str(root), '.').replace(str(bd), 'build')
    td = re.escape(tempfile.gettempdir().rstrip(os.sep) + os.sep)
    out = re.sub(td + r'[^\s"\']+', '<tmp>', out)
    return out


def main():
    start = time.monotonic()
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('quick', 'full'), required=True)
    ap.add_argument('--results-dir', required=True)
    ap.add_argument('--build-dir', required=True)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--bw-model', choices=('nic', 'link'), default='nic')
    ap.add_argument('--max-n', type=int, default=0)
    ap.add_argument('--only', default='', help='Comma-separated group filter')
    ap.add_argument('--skip', default='', help='Comma-separated groups to skip')
    ap.add_argument('--only-points', default='', help='Comma-separated point names to run')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    only_groups = {g.strip() for g in args.only.split(',') if g.strip()}
    skip_groups = {g.strip() for g in args.skip.split(',') if g.strip()}
    only_points = {p.strip() for p in args.only_points.split(',') if p.strip()}

    out = Path(args.results_dir).resolve()
    bd = Path(args.build_dir).resolve()
    if (out / 'planned_points.csv').exists():
        if not args.force:
            ap.error('results already exist; choose a new directory or use --force')
        archive = out.with_name(out.name + '.old-' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()))
        out.rename(archive)
        print(f'Archived previous results to {archive.name}', flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'csv').mkdir(exist_ok=True)
    (out / 'raw').mkdir(exist_ok=True)
    paired_dir = out / 'raw' / 'wan_paired'
    fault_dir = out / 'raw' / 'wan_fault'
    sign = out / 'raw' / 'final_sign'
    prep = out / 'raw' / 'final_prep'
    pools = out / 'raw' / 'pools'
    sus_dir = out / 'raw' / 'sustained'
    for d in (paired_dir, fault_dir, sign, prep, pools, sus_dir):
        d.mkdir(parents=True, exist_ok=True)
    for f in (paired_dir / 'manifest.tsv', fault_dir / 'manifest.tsv', sign / 'manifest.tsv', prep / 'manifest.tsv', out / 'manifest.tsv'):
        f.unlink(missing_ok=True)

    allowed = os.sched_getaffinity(0)
    cores = set()
    for cpu in allowed:
        try:
            p = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
            cores.add(((p / 'physical_package_id').read_text().strip(), (p / 'core_id').read_text().strip()))
        except OSError:
            cores.add(('cpu', cpu))
    count = len(cores)
    reps = 2 if args.mode == 'quick' else 300
    plan = []
    paired_chunks = {}

    def group_skip_reason(group, name):
        if group == 'build':
            return ''
        if only_points and name not in only_points:
            return 'excluded by --only-points filter'
        if only_groups and group not in only_groups:
            return f'group {group} excluded by --only'
        if group in skip_groups:
            return f'group {group} excluded by --skip'
        return ''

    def add(name, requests, n=0, quick=True, group='wan'):
        reason = group_skip_reason(group, name)
        if not reason and args.mode == 'quick' and not quick and name not in only_points:
            reason = 'not included in quick mode'
        elif not reason and args.max_n and n > args.max_n:
            reason = 'exceeds selected maximum party count'
        elif not reason and n and n + 1 > count:
            reason = 'insufficient allocated physical cores'
        plan.append((name, requests, reason))

    vg_ok, vg_reason = detect_valgrind()
    add('build', 1, group='build')
    add('ctest', 1, group='ctest')
    ct_reason = group_skip_reason('ctest', 'ct_test') or ('' if vg_ok else vg_reason)
    plan.append(('ct_test', 1, ct_reason))
    add('kernels', 1, group='kernels')

    # Paired interleaved WAN signing (Sieve all-to-all, Sieve leader fallback, Quorus 2.0)
    for p in (44, 65, 87):
        for n in (3, 7, 31, 63, 127):
            if args.mode == 'quick':
                chunks_str = '1 1 1'
                p_reqs = 3
            elif n <= 31:
                chunks_str = '100 100 100'
                p_reqs = 300
            else:
                chunks_str = '34 33 33'
                p_reqs = 100
            for bw in ((1000, 100) if p == 65 else (1000,)):
                pname = f'p_{p}_n{n}_bw{bw}'
                paired_chunks[pname] = chunks_str
                add(pname, p_reqs, n, n == 3, group='wan')

    # Fault-injection robust-mode sweep (42 paper points in --full; 2 small points in --quick)
    fault_specs = {}
    fault_suites = (
        (65, 'a3', 5, 300),
        (65, 'a3', 13, 300),
        (65, 'a3', 31, 100),
        (65, 'b5', 4, 300),
        (65, 'b5', 7, 300),
        (65, 'b5', 31, 100),
        (44, 'a3', 13, 300),
        (44, 'b5', 7, 300),
    )
    quick_faults = {'f_65_a3_n5_silent_1', 'f_65_b5_n4_corrupt_1'}
    for p, online, n, full_reps in fault_suites:
        t_val = (n - 1) // 4 if online == 'a3' else (n - 1) // 3
        kinds = ('none', 'corrupt_1', 'silent_1') if t_val == 1 else (
            'none', 'corrupt_1', 'corrupt_t', 'silent_1', 'silent_t', 'mixed_t'
        )
        for fk in kinds:
            fname = f'f_{p}_{online}_n{n}_{fk}'
            fault_specs[fname] = (p, online, n, fk)
            f_reqs = 3 if args.mode == 'quick' else full_reps
            add(fname, f_reqs, n, fname in quick_faults, group='fault')

    # Additional Sieve wave profiles (economy/tail), decisive keys, robust A3/B5 refills, and preprocessing
    for p in (44, 65, 87):
        for n in (3, 7, 31, 63, 127):
            n_reps = reps if n <= 31 else (2 if args.mode == 'quick' else 100)
            for bw in ((1000, 100) if p == 65 else (1000,)):
                for prof in ('economy', 'tail'):
                    add(f'a_{p}_n{n}_bw{bw}_leader_{prof}', n_reps, n, n == 3, group='wan')
                    add(f'a_{p}_n{n}_bw{bw}_all_{prof}', n_reps, n, n == 3, group='wan')
        if p == 65:
            for n in (3, 31):
                for key_index in (2, 3):
                    for prof in ('balanced', 'economy'):
                        add(f'a_{p}_n{n}_bw1000_leader_{prof}_k{key_index}', reps, n, False, group='wan')
        for online, ns in (('a3', (5, 13, 31)), ('b5', (4, 7, 31))):
            for n in ns:
                add(f'r_{p}_n{n}_bw1000_{online}', reps, n, p == 44 and n in (4, 5), group='robust')
        for n in (3, 7, 15, 31, 63, 127):
            for bw in ((1000, 100) if p == 65 else (1000,)):
                for cfg in ('chosen', 'old'):
                    add(f'{cfg}_{p}_n{n}_bw{bw}', 1, n, n == 3, group='prep')
        for n in (3, 7):
            for cfg in ('chosen', 'old'):
                add(f'{cfg}_{p}_n{n}_local', 1, n, n == 3, group='prep')

    for n in (3, 7, 31, 63, 127):
        for bw in (1000, 100):
            add(f'beskar_44_n{n}_bw{bw}', 2 if args.mode == 'quick' else (200 if n <= 31 else 70 if n == 127 else 50), n, n == 3, group='baselines')
    for p in (44, 65, 87):
        for nstar, n in ((3, 2), (3, 3), (5, 3), (5, 5), (6, 4), (6, 6)):
            for bw in (1000, 100):
                add(f'mithril_{p}_{nstar}_{n}_bw{bw}', 2 if args.mode == 'quick' else 200, n, nstar == 3 and n == 2, group='baselines')

    sus_specs = {}
    for sname, sn, scores, sargs in sus.build_plan(args.mode):
        pname = f'sus_{sname}'
        sus_specs[pname] = (sname, sargs)
        reason = group_skip_reason('sustained', pname)
        if not reason and args.bw_model != 'nic':
            reason = 'sustained experiment requires NIC bandwidth model'
        elif not reason and args.max_n and sn > args.max_n:
            reason = 'exceeds selected maximum party count'
        elif not reason and scores > count:
            reason = 'insufficient allocated physical cores'
        plan.append((pname, 1, reason))

    with (out / 'planned_points.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(('point', 'requests', 'skip_reason'))
        w.writerows(plan)

    results = {}

    def record(name, requests, status, note='', elapsed=0):
        if name in results:
            raise RuntimeError('duplicate point ' + name)
        results[name] = (name, requests, status, int(elapsed), note)
        with (out / 'manifest.tsv').open('a') as f:
            f.write('\t'.join(map(str, results[name])) + '\n')
        print(f'{status}: {name} {note}', flush=True)

    for name, requests, reason in plan:
        if reason:
            record(name, requests, 'SKIP', reason)

    def execute(name, requests, cmd, env=None):
        t = time.monotonic()
        rc = run(cmd, env=env)
        record(name, requests, 'OK' if rc == 0 else 'FAILED', '' if rc == 0 else f'exit {rc}', time.monotonic() - t)
        return rc == 0

    run([ROOT / 'repro/env_report.sh', '--out', out / 'env.txt', '--build-dir', bd])
    t = time.monotonic()
    cmake_cfg = ['cmake', '-S', ROOT, '-B', bd, '-DCMAKE_BUILD_TYPE=Release', '-DSIEVE_BENCH_SWITCHES=ON',
                 f'-DSIEVE_CT_TEST={"ON" if vg_ok else "OFF"}']
    built = run(cmake_cfg) == 0 and run(['cmake', '--build', bd, '-j', str(args.jobs)]) == 0
    record('build', 1, 'OK' if built else 'FAILED', '' if built else 'build failed', time.monotonic() - t)
    run([ROOT / 'repro/env_report.sh', '--out', out / 'env.txt', '--build-dir', bd])
    try:
        commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = 'unavailable'
    flags = []
    cache = bd / 'CMakeCache.txt'
    if cache.exists():
        flags = [line for line in cache.read_text().splitlines() if line.startswith(('CMAKE_BUILD_TYPE:', 'CMAKE_C_FLAGS:', 'CMAKE_C_FLAGS_RELEASE:', 'SIEVE_GCC15_AUTOVEC_256:', 'SIEVE_CT_TEST:'))]
    (out / 'provenance.txt').write_text('code_commit=' + commit + '\nbw_model=' + args.bw_model + '\naffinity=' + ','.join(map(str, sorted(allowed))) + '\n' + '\n'.join(flags) + '\n')

    if built:
        ctest_text = ''
        test_log = bd / 'Testing/Temporary/LastTest.log'
        if 'ctest' not in results:
            execute('ctest', 1, ['ctest', '--test-dir', bd, '-E', '^test_ct_(44|65|87)$', '--output-on-failure'])
            if test_log.exists():
                ctest_text = scrub_log(test_log.read_text(errors='replace'), ROOT, bd)
        if 'ct_test' not in results and vg_ok:
            execute('ct_test', 1, ['ctest', '--test-dir', bd, '-R', '^test_ct_(44|65|87)$', '--output-on-failure'])
            if test_log.exists():
                ctest_text += '\n' + scrub_log(test_log.read_text(errors='replace'), ROOT, bd)
        if ctest_text:
            (out / 'ctest.log').write_text(ctest_text)
        if 'kernels' not in results:
            e = os.environ.copy()
            e.update(SIEVE_BENCH_SAMPLES='11' if args.mode == 'quick' else '51', SIEVE_BENCH_CSV=str(out / 'csv/kernels_x86.csv'))
            (out / 'csv/kernels_x86.csv').unlink(missing_ok=True)
            execute('kernels', 1, [bd / 'bench_kernels'], e)
    else:
        for req_name in ('ctest', 'ct_test', 'kernels'):
            if req_name not in results:
                record(req_name, 1, 'FAILED', 'build failed')

    env_sign = os.environ.copy()
    env_sign.update(C=str(ROOT), BD=str(bd), OUT=str(sign), POOLROOT=str(pools), BW_MODEL=args.bw_model)
    env_paired = os.environ.copy()
    env_paired.update(C=str(ROOT), BD=str(bd), OUT=str(paired_dir), POOLROOT=str(pools), BW_MODEL=args.bw_model)
    env_fault = os.environ.copy()
    env_fault.update(C=str(ROOT), BD=str(bd), OUT=str(fault_dir), POOLROOT=str(pools), BW_MODEL=args.bw_model)
    helper = str(ROOT / 'repro/final_common.sh')

    def helper_call(script, argv, call_env=None):
        return run(['bash', '-c', 'source "$1"; shift; ' + script, 'sweep', helper, *map(str, argv)], env=call_env or env_sign)

    def valid_csv(folder, pattern, phase, repeats):
        files = list(folder.glob(pattern))
        rows = []
        for file in files:
            with file.open(newline='', encoding='utf-8') as f:
                rows.extend(r for r in csv.DictReader(f) if not phase or r.get('phase') == phase)
        return bool(rows) and all(r.get('verified') == '1' and int(r.get('repeats', '0')) == repeats for r in rows)

    pool_rem = {}
    fault_pool_rem = {}
    for name, requests, reason in plan:
        if reason:
            continue
        if name.startswith('a_'):
            parts = name.split('_')
            key = (int(parts[1]), int(parts[2][1:]), parts[6] if len(parts) > 6 else 'k1')
            pool_rem[key] = pool_rem.get(key, 0) + 1
        elif name in fault_specs:
            fp, fonl, fn, _ = fault_specs[name]
            fkey = (fp, fonl, fn)
            fault_pool_rem[fkey] = fault_pool_rem.get(fkey, 0) + 1
    pools_ok = {}
    fault_pools_ok = {}

    for name, requests, reason in plan:
        if name in results:
            continue
        if not built:
            record(name, requests, 'FAILED', 'build failed')
            continue
        parts = name.split('_')
        t = time.monotonic()
        rc = 1
        if parts[0] == 'p':
            p, n, bw = int(parts[1]), int(parts[2][1:]), int(parts[3][2:])
            rc = helper_call('paired_point "$@"', ['p', p, n, bw, paired_chunks[name]], call_env=env_paired)
        elif name in fault_specs:
            p, online, n, fk = fault_specs[name]
            fkey = (p, online, n)
            fpool = pools / f'fault_p{p}_{online}_n{n}'
            t_val = (n - 1) // 4 if online == 'a3' else (n - 1) // 3
            if fkey not in fault_pools_ok:
                fault_pools_ok[fkey] = helper_call('make_pool "$1" "$2" "$3" 1 "$4"', [p, n, t_val, fpool], call_env=env_fault) == 0
            if fault_pools_ok[fkey]:
                rc = helper_call('fault_point "$@"', [name, p, online, n, fpool, requests, fk], call_env=env_fault)
            else:
                with (fault_dir / 'manifest.tsv').open('a') as f:
                    f.write(f'{name}\t{requests}\tFAILED\t0\tdealer failed\n')
            fault_pool_rem[fkey] = fault_pool_rem.get(fkey, 1) - 1
            if fault_pool_rem[fkey] <= 0 and fpool.exists():
                shutil.rmtree(fpool, ignore_errors=True)
        elif parts[0] == 'a':
            p, n, bw = int(parts[1]), int(parts[2][1:]), int(parts[3][2:])
            rel, prof = parts[4:6]
            key_index = parts[6] if len(parts) > 6 else 'k1'
            key = (p, n, key_index)
            pool = pools / f'p{p}_n{n}_{key_index}'
            if key not in pools_ok:
                pools_ok[key] = helper_call('make_pool "$1" "$2" "$(( ($2 - 1) / 2 ))" "$(pool_count "$1" "$3")" "$4"', [p, n, requests, pool]) == 0
            if pools_ok[key]:
                rc = helper_call('sign_point "$@"', [name, p, n, pool, requests, bw, 'abort', prof, rel])
            else:
                with (sign / 'manifest.tsv').open('a') as f:
                    f.write(f'{name}\t{requests}\tFAILED\t0\tdealer failed\n')
            pool_rem[key] = pool_rem.get(key, 1) - 1
            if pool_rem[key] <= 0 and pool.exists():
                shutil.rmtree(pool, ignore_errors=True)
        elif parts[0] == 'r':
            p, n, online = int(parts[1]), int(parts[2][1:]), parts[4]
            rc = helper_call('robust_point "$@"', ['r', p, online, n, requests])
        elif parts[0] in ('chosen', 'old'):
            cfg, p, n = parts[0], int(parts[1]), int(parts[2][1:])
            d = prep / name
            network = ['-d', '0', '--prep-delays', '0'] if parts[3] == 'local' else ['--wan', '--prep-wan', '--bandwidths', int(parts[3][2:])]
            prep_reps = 1 if args.mode == 'quick' else (5 if n <= 31 else 3 if n == 63 else 2)
            cmd = [ROOT / 'scripts/run_eval.sh', *network, '--skip-sign', '-p', p, '-n', n, '--bw-model', args.bw_model, '--keygen-repeats', 1, '--prep-repeats', prep_reps, '--build-dir', bd, '--results-dir', d, '--raw-dir', d / 'raw']
            if cfg == 'chosen':
                cmd += ['-B', {44: 31, 65: 23, 87: 18}[p], '--verify-kappa', '256', '--verify-levels', '2']
            rc = run(cmd)
            if rc == 0 and not valid_csv(d, '*mldsa*.csv', 'prep', prep_reps):
                rc = 1
        elif name in sus_specs:
            sname, sargs = sus_specs[name]
            d = sus_dir / sname
            rc = run([ROOT / 'scripts/run_sustained.sh', '--build-dir', bd, '-o', d, *sargs])
            if rc == 0 and not (d / 'meta.json').exists():
                rc = 1
        else:
            d = out / 'raw' / name
            if parts[0] == 'beskar':
                n = int(parts[2][1:])
                bw = int(parts[3][2:])
                cmd = [ROOT / 'baselines/run_baselines.sh', '--wan', '--only', 'beskar', '--beskar-ns', n, '--bandwidths', bw, '--beskar-repeats', requests]
            else:
                p, nstar, n, bw = map(int, (parts[1], parts[2], parts[3], parts[4][2:]))
                cmd = [ROOT / 'baselines/run_baselines.sh', '--wan', '--only', 'mithril', '--mithril-params', p, '--mithril-pairs', f'{nstar},{n}', '--bandwidths', bw, '--mithril-repeats', requests]
            rc = run(cmd + ['--bw-model', args.bw_model, '--out-dir', d])
            if rc == 0 and not valid_csv(d, '*summary.csv', None, requests):
                rc = 1
        record(name, requests, 'OK' if rc == 0 else 'FAILED', '' if rc == 0 else f'exit {rc}', time.monotonic() - t)

    shutil.rmtree(pools, ignore_errors=True)
    plan_rc = run([sys.executable, ROOT / 'repro/check_plan.py', out / 'planned_points.csv', out / 'manifest.tsv'])
    aggregate_rc = 0

    ran_paired = any(n.startswith('p_') and results.get(n, (None, None, ''))[2] == 'OK' for n in results)
    ran_fault = any(n in fault_specs and results.get(n, (None, None, ''))[2] == 'OK' for n in results)
    ran_sign = any((n.startswith('a_') or n.startswith('r_')) and results.get(n, (None, None, ''))[2] == 'OK' for n in results)
    ran_prep = any((n.startswith('chosen_') or n.startswith('old_')) and results.get(n, (None, None, ''))[2] == 'OK' for n in results)
    ran_sus = any(n.startswith('sus_') and results.get(n, (None, None, ''))[2] == 'OK' for n in results)

    if ran_paired and paired_dir.joinpath('manifest.tsv').exists():
        aggregate_rc |= run([sys.executable, ROOT / 'repro/aggregate_paired.py', out / 'csv', paired_dir])
    if ran_fault and fault_dir.joinpath('manifest.tsv').exists():
        aggregate_rc |= run([sys.executable, ROOT / 'repro/aggregate_fault.py', out / 'csv/wan_fault_sign.csv', fault_dir])
    if ran_sign and sign.joinpath('manifest.tsv').exists():
        aggregate_rc |= run([sys.executable, ROOT / 'repro/aggregate_sign.py', out / 'csv/wan_final_sign.csv', sign])
    if ran_prep:
        dirs = [str(p) for p in prep.iterdir() if p.is_dir()]
        if dirs:
            aggregate_rc |= run([sys.executable, ROOT / 'repro/aggregate_prep.py', out / 'csv/wan_final_prep.csv', out / 'csv/wan_final_sign.csv', *dirs])
        else:
            aggregate_rc = 1
    if ran_sus:
        aggregate_rc |= run([sys.executable, ROOT / 'repro/aggregate_sustained.py', out / 'csv/points.csv', out / 'csv/saturation.csv', sus_dir])

    aggregate_rc |= run([sys.executable, ROOT / 'repro/gen_tables.py', '--manifest', ROOT / 'repro/manifest.json', '--results-dir', out, '--quoted', ROOT / 'repro/quoted.csv', '--mode', args.mode, '--final'])
    aggregate_rc |= run([sys.executable, ROOT / 'repro/check_results.py', '--manifest', ROOT / 'repro/manifest.json', '--expected-dir', ROOT / 'repro/expected', '--results-dir', out, '--mode', args.mode, '--final', '--strict'])

    (out / 'runtime_seconds.txt').write_text(f'{time.monotonic() - start:.3f}\n')
    with (out / 'provenance.txt').open('a') as f:
        try:
            head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            head = 'unavailable'
        f.write('code_commit_end=' + head + '\n')
        for rel in ('scripts/reproduce.sh', 'scripts/run_eval.sh', 'scripts/run_sustained.sh', 'repro/final_sweep.py', 'repro/final_common.sh', 'repro/aggregate_paired.py', 'repro/aggregate_fault.py', 'repro/aggregate_sign.py', 'repro/aggregate_prep.py', 'repro/aggregate_sustained.py'):
            f.write('sha256_' + rel + '=' + hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() + '\n')
    print(f'Planned {len(plan)} points: ' + ', '.join(f'{s}={sum(r[2] == s for r in results.values())}' for s in ('OK', 'FAILED', 'SKIP')), flush=True)
    return 1 if plan_rc or aggregate_rc or any(r[2] == 'FAILED' for r in results.values()) else 0


if __name__ == '__main__':
    raise SystemExit(main())
