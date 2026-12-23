#!/usr/bin/env python3
"""Compare final measurements against NIC-model reference datasets."""
import csv
import math
from pathlib import Path


def read(path):
    if not path.exists():
        return []
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def finite_pos(val):
    try:
        x = float(val)
        return math.isfinite(x) and x > 0.0
    except (TypeError, ValueError):
        return False


def compare(results, expected):
    root = Path(results)
    ref = Path(expected)
    checks = []

    # 0. Paired WAN signing (wan_paired_sign.csv: Sieve all-to-all, Sieve leader fallback, Quorus 2.0)
    paired_keys = ('param_set', 'system', 'n', 'bandwidth_mbps', 'bw_model')
    paired_refs = {tuple(r.get(k, '') for k in paired_keys): r for r in read(ref / 'wan_paired_sign.csv')}
    for row in read(root / 'csv' / 'wan_paired_sign.csv'):
        key = tuple(row.get(k, '') for k in paired_keys)
        label = ' / '.join(key)
        target = paired_refs.get(key)
        if not target:
            checks.append(('wan_paired_sign.csv', label, 'reference', 'NOT_RUN', 'no matching reference'))
            continue
        completed = int(row.get('completed', '0') or 0)
        if not row.get('lat_req_median_ms') or not target.get('lat_req_median_ms'):
            checks.append(('wan_paired_sign.csv', label, 'lat_req_median_ms', 'NOT_RUN', 'missing metric'))
        elif completed < 10:
            checks.append(('wan_paired_sign.csv', label, 'lat_req_median_ms', 'NOT_RUN', 'fewer than 10 requests'))
        else:
            exp_v = float(target['lat_req_median_ms'])
            act_v = float(row['lat_req_median_ms'])
            passed = abs(act_v - exp_v) <= abs(exp_v) * 0.30
            checks.append(('wan_paired_sign.csv', label, 'lat_req_median_ms', 'PASS' if passed else 'FAIL',
                           f'{act_v:g} vs {exp_v:g}; tolerance 30%'))
        b_field = 'traffic_per_party' if row.get('system') == 'sieve_leader' else 'bytes_per_party'
        if not row.get(b_field) or not target.get(b_field):
            checks.append(('wan_paired_sign.csv', label, b_field, 'NOT_RUN', 'missing metric'))
        elif completed < 10:
            checks.append(('wan_paired_sign.csv', label, b_field, 'NOT_RUN', 'fewer than 10 requests'))
        else:
            exp_v = float(target[b_field])
            act_v = float(row[b_field])
            passed = abs(act_v - exp_v) <= abs(exp_v) * 0.15
            checks.append(('wan_paired_sign.csv', label, b_field, 'PASS' if passed else 'FAIL',
                           f'{act_v:g} vs {exp_v:g}; tolerance 15%'))

    # 0b. Fault-injection robust-mode sweep (wan_fault_sign.csv)
    fault_keys = ('param_set', 'online', 'n', 'fault_kind')
    fault_refs = {tuple(r.get(k, '') for k in fault_keys): r for r in read(ref / 'wan_fault_sign.csv')}
    for row in read(root / 'csv' / 'wan_fault_sign.csv'):
        key = tuple(row.get(k, '') for k in fault_keys)
        label = ' / '.join(key)
        for exact_col in ('unverified', 'honest_blamed', 'blame_missing'):
            val = int(row.get(exact_col, '1') or 0)
            checks.append(('wan_fault_sign.csv', label, exact_col, 'PASS' if val == 0 else 'FAIL',
                           f'{val} vs 0; exact'))
        target = fault_refs.get(key)
        if not target:
            checks.append(('wan_fault_sign.csv', label, 'reference', 'NOT_RUN', 'no matching reference'))
            continue
        completed = int(row.get('completed', '0') or 0)
        if not row.get('lat_req_median_ms') or not target.get('lat_req_median_ms'):
            checks.append(('wan_fault_sign.csv', label, 'lat_req_median_ms', 'NOT_RUN', 'missing metric'))
        elif completed < 10:
            checks.append(('wan_fault_sign.csv', label, 'lat_req_median_ms', 'NOT_RUN', 'fewer than 10 requests'))
        else:
            exp_v = float(target['lat_req_median_ms'])
            act_v = float(row['lat_req_median_ms'])
            passed = abs(act_v - exp_v) <= abs(exp_v) * 0.30
            checks.append(('wan_fault_sign.csv', label, 'lat_req_median_ms', 'PASS' if passed else 'FAIL',
                           f'{act_v:g} vs {exp_v:g}; tolerance 30%'))

    # 1. Sieve WAN signing (wan_final_sign.csv, including leader-fallback rows with notices)
    sign_keys = ('param_set', 'online', 'n', 'bandwidth_mbps', 'bw_model', 'profile', 'release', 'r1_header')
    sign_refs = {tuple(r.get(k, '') for k in sign_keys): r for r in read(ref / 'wan_final_sign.csv')}
    for row in read(root / 'csv' / 'wan_final_sign.csv'):
        key = tuple(row.get(k, '') for k in sign_keys)
        label = ' / '.join(key)
        target = sign_refs.get(key)
        if not target:
            checks.append(('wan_final_sign.csv', label, 'reference', 'NOT_RUN', 'no matching reference'))
            continue
        completed = int(row.get('completed', '0') or 0)
        # Median request latency (+/-30% when completed >= 10)
        if not row.get('lat_req_median_ms') or not target.get('lat_req_median_ms'):
            checks.append(('wan_final_sign.csv', label, 'lat_req_median_ms', 'NOT_RUN', 'missing metric'))
        elif completed < 10:
            checks.append(('wan_final_sign.csv', label, 'lat_req_median_ms', 'NOT_RUN', 'fewer than 10 requests'))
        else:
            exp_v = float(target['lat_req_median_ms'])
            act_v = float(row['lat_req_median_ms'])
            passed = abs(act_v - exp_v) <= abs(exp_v) * 0.30
            checks.append(('wan_final_sign.csv', label, 'lat_req_median_ms', 'PASS' if passed else 'FAIL',
                           f'{act_v:g} vs {exp_v:g}; tolerance 30%'))
        # Per-party traffic: traffic_per_party (incl. notices) for leader mode, bytes_per_party for all-to-all
        if row.get('release') == 'leader' and row.get('traffic_per_party') and target.get('traffic_per_party'):
            b_field = 'traffic_per_party'
        else:
            b_field = 'bytes_per_party'
        if not row.get(b_field) or not target.get(b_field):
            checks.append(('wan_final_sign.csv', label, b_field, 'NOT_RUN', 'missing metric'))
        elif completed < 10:
            checks.append(('wan_final_sign.csv', label, b_field, 'NOT_RUN', 'fewer than 10 requests'))
        else:
            exp_v = float(target[b_field])
            act_v = float(row[b_field])
            passed = abs(act_v - exp_v) <= abs(exp_v) * 0.15
            checks.append(('wan_final_sign.csv', label, b_field, 'PASS' if passed else 'FAIL',
                           f'{act_v:g} vs {exp_v:g}; tolerance 15%'))

    # 2. Sieve preprocessing (wan_final_prep.csv)
    prep_keys = ('param_set', 'config', 'network', 'bandwidth_mbps', 'bw_model', 'n', 'phase', 'B')
    prep_refs = {tuple(r.get(k, '') for k in prep_keys): r for r in read(ref / 'wan_final_prep.csv')}
    for row in read(root / 'csv' / 'wan_final_prep.csv'):
        if row.get('phase') != 'prep':
            continue
        key = tuple(row.get(k, '') for k in prep_keys)
        label = ' / '.join(key)
        target = prep_refs.get(key)
        if not target:
            checks.append(('wan_final_prep.csv', label, 'reference', 'NOT_RUN', 'no matching reference'))
            continue
        for metric, tol in (('bytes_per_attempt', 0.03), ('rounds', 0.0)):
            if not row.get(metric) or not target.get(metric):
                checks.append(('wan_final_prep.csv', label, metric, 'NOT_RUN', 'missing metric'))
                continue
            exp_v = float(target[metric])
            act_v = float(row[metric])
            passed = abs(act_v - exp_v) <= abs(exp_v) * tol + (0.01 if tol == 0.0 else 0.0)
            checks.append(('wan_final_prep.csv', label, metric, 'PASS' if passed else 'FAIL',
                           f'{act_v:g} vs {exp_v:g}; tolerance {tol:.0%}'))

    # 3. NIC-model baselines (read wan_nic_quorus2.csv, wan_nic_beskar.csv, wan_nic_mithril.csv, fallback wan_nic_summary.csv)
    ref_q2 = read(ref / 'wan_nic_quorus2.csv')
    ref_bk = read(ref / 'wan_nic_beskar.csv')
    ref_mi = read(ref / 'wan_nic_mithril.csv')
    ref_sum = read(ref / 'wan_nic_summary.csv')

    def lookup_baseline(proto, param, n_val, active_val, bw, bw_model):
        if proto == 'Quorus 2.0':
            for r in ref_q2:
                if (r.get('param_set', '').replace('ML-DSA-', '') == param
                        and r.get('n') == n_val and r.get('bandwidth_mbps') == bw
                        and r.get('bw_model') == bw_model and r.get('phase') == 'sign'):
                    return r.get('latency_median_ms', '')
            for r in ref_sum:
                if (r.get('protocol') == 'Quorus 2.0' and r.get('mode') == 'online'
                        and r.get('param_set') == param and r.get('n') == n_val
                        and r.get('bandwidth_mbps') == bw and r.get('bw_model') == bw_model):
                    return r.get('latency_median_ms', '')
        elif proto == 'Beskar':
            for r in ref_bk:
                if (r.get('param_set', '').replace('ML-DSA-', '') == param
                        and r.get('n') == n_val and r.get('bandwidth_mbps') == bw
                        and r.get('bw_model') == bw_model):
                    return r.get('latency_median_ms', '')
            for r in ref_sum:
                if (r.get('protocol') == 'Beskar' and r.get('param_set') == param
                        and r.get('n') == n_val and r.get('bandwidth_mbps') == bw
                        and r.get('bw_model') == bw_model):
                    return r.get('latency_median_ms', '')
        elif proto == 'Mithril':
            for r in ref_mi:
                if (r.get('param_set', '').replace('ML-DSA-', '') == param
                        and r.get('n_star') == n_val and r.get('n') == active_val
                        and r.get('bandwidth_mbps') == bw and r.get('bw_model') == bw_model):
                    return r.get('latency_median_ms') or r.get('lat_median_ms', '')
            for r in ref_sum:
                if (r.get('protocol') == 'Mithril' and r.get('param_set') == param
                        and r.get('n') == n_val and r.get('active') == active_val
                        and r.get('bandwidth_mbps') == bw and r.get('bw_model') == bw_model):
                    return r.get('latency_median_ms', '')
        return ''

    baseline_sources = [
        ('quorus2_*/*mldsa*.csv', 'wan_nic_quorus2.csv', 'Quorus 2.0', ('latency_median_ms',)),
        ('beskar_*/*summary.csv', 'wan_nic_beskar.csv', 'Beskar', ('sig_lat_median_ms', 'latency_median_ms')),
        ('mithril_*/*summary.csv', 'wan_nic_mithril.csv', 'Mithril', ('lat_median_ms', 'latency_median_ms')),
    ]
    for raw_pat, csv_name, proto, med_fields in baseline_sources:
        paths = sorted((root / 'raw').glob(raw_pat))
        if not paths and (root / 'csv' / csv_name).exists():
            paths = [root / 'csv' / csv_name]
        for path in paths:
            for row in read(path):
                if proto == 'Quorus 2.0' and row.get('phase') != 'sign':
                    continue
                param = row.get('param_set', '').replace('ML-DSA-', '')
                if proto == 'Mithril':
                    n_val = row.get('n_star', row.get('n', ''))
                    active_val = row.get('n', '')
                else:
                    n_val = row.get('n', '')
                    active_val = n_val
                bw = row.get('bandwidth_mbps', '')
                bw_model = row.get('bw_model', '')
                label = f'{proto} {param} n={n_val}' + (f'/{active_val}' if proto == 'Mithril' else '') + f' bw={bw} {bw_model}'
                target_str = lookup_baseline(proto, param, n_val, active_val, bw, bw_model)
                if not target_str:
                    checks.append((path.name, label, med_fields[0], 'NOT_RUN', 'no matching reference'))
                    continue
                if int(row.get('repeats', '0') or 0) < 10:
                    checks.append((path.name, label, med_fields[0], 'NOT_RUN', 'fewer than 10 requests'))
                    continue
                val_str = next((row.get(mf, '') for mf in med_fields if row.get(mf)), '')
                if not val_str:
                    checks.append((path.name, label, med_fields[0], 'NOT_RUN', 'missing metric'))
                    continue
                actual = float(val_str)
                target = float(target_str)
                passed = abs(actual - target) <= target * 0.30
                checks.append((path.name, label, med_fields[0], 'PASS' if passed else 'FAIL',
                               f'{actual:g} vs {target:g}; tolerance 30%'))

    # 4. Sustained throughput (saturation.csv and points.csv)
    sus_pts = read(root / 'csv' / 'points.csv')
    sus_sat = read(root / 'csv' / 'saturation.csv')
    ref_sat = {(r['param'], r['n'], r['cores'], r['profile'], r['release']): r for r in read(ref / 'saturation.csv')}
    ref_pts = read(ref / 'points.csv')
    dur_by_cfg = {}
    for pt in sus_pts:
        cfg_k = (pt.get('param', ''), pt.get('n', ''), pt.get('cores', ''), pt.get('profile', ''), pt.get('release', ''))
        try:
            d_s = float(pt.get('duration_s', '0') or 0)
        except ValueError:
            d_s = 0.0
        dur_by_cfg[cfg_k] = max(dur_by_cfg.get(cfg_k, 0.0), d_s)
        ok_pos = finite_pos(pt.get('achieved_rate')) and finite_pos(pt.get('lat_median_ms'))
        checks.append(('points.csv', pt.get('name', '/'.join(cfg_k)), 'achieved_and_latency',
                       'PASS' if ok_pos else 'FAIL',
                       f'achieved={pt.get("achieved_rate", "")} lat_med={pt.get("lat_median_ms", "")}'))
        # Compare below-saturation latency against matching reference point when duration >= 60 s
        if d_s >= 60.0 and ok_pos:
            try:
                low_k = float(pt.get('pool_frac_below_K', '1') or 1)
                rate = float(pt.get('rate', '0') or 0)
            except ValueError:
                low_k, rate = 1.0, 0.0
            if low_k <= 0.2 and rate > 0:
                matches = [
                    r for r in ref_pts
                    if (r.get('param'), r.get('n'), r.get('cores'), r.get('profile'), r.get('release'), r.get('variant'))
                    == (pt.get('param'), pt.get('n'), pt.get('cores'), pt.get('profile'), pt.get('release'), pt.get('variant'))
                    and abs(float(r.get('rate', '0') or 0) - rate) <= 0.05 * rate
                    and float(r.get('pool_frac_below_K', '1') or 1) <= 0.2
                ]
                if matches:
                    exp_l = float(matches[0]['lat_median_ms'])
                    act_l = float(pt['lat_median_ms'])
                    passed = abs(act_l - exp_l) <= exp_l * 0.35
                    checks.append(('points.csv', pt.get('name', '/'.join(cfg_k)), 'lat_median_ms',
                                   'PASS' if passed else 'FAIL',
                                   f'{act_l:g} vs {exp_l:g}; tolerance 35%'))

    for row in sus_sat:
        key = (row.get('param', ''), row.get('n', ''), row.get('cores', ''), row.get('profile', ''), row.get('release', ''))
        label = f'ML-DSA-{key[0]} n={key[1]} c={key[2]} {key[3]} {key[4]}'
        target = ref_sat.get(key)
        if not target:
            checks.append(('saturation.csv', label, 'saturation_rate', 'NOT_RUN', 'no matching reference'))
            continue
        over_n = int(float(row.get('overloaded_points', '0') or 0))
        d_s = dur_by_cfg.get(key, 60.0 if not sus_pts else 0.0)
        if d_s < 60.0:
            checks.append(('saturation.csv', label, 'saturation_rate', 'NOT_RUN', 'short sustained sample (<60s)'))
            continue
        if over_n < 1:
            checks.append(('saturation.csv', label, 'saturation_rate', 'NOT_RUN', 'no overloaded point'))
            continue
        exp_v = float(target['saturation_rate'])
        act_v = float(row['saturation_rate'])
        passed = abs(act_v - exp_v) <= exp_v * 0.35
        checks.append(('saturation.csv', label, 'saturation_rate', 'PASS' if passed else 'FAIL',
                       f'{act_v:g} vs {exp_v:g}; tolerance 35%'))

    dest = root / 'csv' / 'final_checks.csv'
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(('input', 'configuration', 'metric', 'status', 'detail'))
        w.writerows(checks)
    print(
        f'Final reference checks: {sum(x[3] == "PASS" for x in checks)} PASS, '
        f'{sum(x[3] == "FAIL" for x in checks)} FAIL, '
        f'{sum(x[3] == "NOT_RUN" for x in checks)} not compared'
    )
    if not checks:
        print('No final measurements available for comparison.')
    return int(not checks or any(x[3] == 'FAIL' for x in checks))
