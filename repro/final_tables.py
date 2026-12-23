#!/usr/bin/env python3
"""Generate a standalone LaTeX report from measured final-sweep CSVs."""
import csv
import math
from pathlib import Path


def rows(path):
    if not path.exists():
        return []
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def esc(value):
    return (
        str(value)
        .replace('\\', r'\textbackslash{}')
        .replace('_', r'\_')
        .replace('%', r'\%')
        .replace('&', r'\&')
        .replace('#', r'\#')
    )


def table(title, label, headers, data, first_weight='2.1'):
    cols = ' '.join(f'X[{first_weight},l]' if i == 0 else 'X[c]' for i in range(len(headers)))
    lines = [
        r'\begin{longtblr}[caption={' + title + '},label={' + label + r'}]{width=\linewidth,colspec={'
        + cols + r'},rowhead=1,row{1}={font=\bfseries},hline{1,2,Z}={1pt}}'
    ]
    lines.append(' & '.join(map(esc, headers)) + r' \\')
    for row in data:
        lines.append(' & '.join(map(esc, row)) + r' \\')
    if not data:
        lines.append(' & '.join(['Not measured'] + ['--'] * (len(headers) - 1)) + r' \\')
    return '\n'.join(lines + [r'\end{longtblr}'])


ATT_ANALYTIC = {'ML-DSA-44': 9.913975664403957, 'ML-DSA-65': 12.11129489885654, 'ML-DSA-87': 8.81096899280565}


def scaled(value, divisor, decimals=2):
    if value in ('', None, '--'):
        return '--'
    return f'{float(value) / divisor:.{decimals}f}'


def offline_mb_sig(row):
    """Offline MB/sig at analytic balanced attempts per signature (9.91 / 12.11 / 8.81)."""
    val = row.get('bytes_per_attempt')
    if val in ('', None, '--'):
        return '--'
    mult = ATT_ANALYTIC.get(row.get('param_set', ''), 0.0)
    if mult <= 0.0:
        return scaled(row.get('bytes_per_sig_balanced'), 1e6)
    return f'{float(val) * mult / 1e6:.2f}'


def sign_traffic(s):
    """Per-party traffic bytes: includes abort notices for leader-fallback rows."""
    if (s.get('release') == 'leader' or s.get('system') == 'sieve_leader') and s.get('traffic_per_party'):
        return s['traffic_per_party']
    return s.get('bytes_per_party') or s.get('traffic_per_party', '')


def fmt_with_ci(val, ci):
    if not val:
        return '--'
    if ci:
        return f'{val} [{ci}]'
    return val


def half_up(val):
    return int(math.floor(float(val) + 0.5))


def generate(results):
    root = Path(results)
    csvdir = root / 'csv'
    paired = rows(csvdir / 'wan_paired_sign.csv')
    bci = {r.get('n', '').strip(): r for r in rows(csvdir / 'beskar_ci.csv')}
    fault = rows(csvdir / 'wan_fault_sign.csv')
    aws_sum = rows(csvdir / 'wan_aws_summary.csv')
    mh_rows = rows(csvdir / 'multihost_sign.csv')
    sign = rows(csvdir / 'wan_final_sign.csv')
    prep = rows(csvdir / 'wan_final_prep.csv')
    kernels = rows(csvdir / 'kernels_x86.csv')

    preview = []
    paired_keys_seen = set()
    for s in paired:
        key = (s.get('param_set', ''), s.get('n', ''), s.get('bandwidth_mbps', ''), s.get('system', ''))
        paired_keys_seen.add(key)
        if s.get('n') != '3' or s.get('bandwidth_mbps') != '1000':
            continue
        sys_name = s.get('system', '')
        if sys_name == 'quorus2':
            preview.append([
                'Q2-' + s['param_set'].replace('ML-DSA-', ''),
                s.get('bw_model', 'nic'),
                s.get('lat_req_median_ms', ''),
                scaled(s.get('bytes_per_party'), 1e3, 1),
                '--',
                '--',
            ])
        else:
            candidates = [
                p for p in prep
                if p.get('param_set') == s.get('param_set') and p.get('config') == 'chosen'
                and p.get('n') == '3' and p.get('phase') == 'prep'
                and p.get('bandwidth_mbps') == '1000' and p.get('bw_model') == s.get('bw_model', 'nic')
            ]
            p = candidates[0] if candidates else {}
            label = s['param_set'] + (' (leader)' if sys_name == 'sieve_leader' else ' (all-to-all)')
            preview.append([
                label,
                s.get('bw_model', 'nic'),
                s.get('lat_req_median_ms', ''),
                scaled(sign_traffic(s), 1e3, 1),
                scaled(p.get('bytes_per_attempt'), 1e6),
                offline_mb_sig(p),
            ])

    for s in sign:
        if (s.get('online') != 'abort' or s.get('n') != '3'
                or s.get('profile') != 'balanced' or s.get('bandwidth_mbps') != '1000'):
            continue
        if s.get('release') not in ('all', 'leader'):
            continue
        sys_equiv = 'sieve_leader' if s.get('release') == 'leader' else 'sieve_all'
        if (s.get('param_set', ''), '3', '1000', sys_equiv) in paired_keys_seen:
            continue
        candidates = [
            p for p in prep
            if p.get('param_set') == s.get('param_set') and p.get('config') == 'chosen'
            and p.get('n') == '3' and p.get('phase') == 'prep'
            and p.get('bandwidth_mbps') == '1000' and p.get('bw_model') == s.get('bw_model')
        ]
        p = candidates[0] if candidates else {}
        label = s['param_set'] + (' (leader)' if s.get('release') == 'leader' else ' (all-to-all)')
        preview.append([
            label,
            s.get('bw_model', ''),
            s.get('lat_req_median_ms', ''),
            scaled(sign_traffic(s), 1e3, 1),
            scaled(p.get('bytes_per_attempt'), 1e6),
            offline_mb_sig(p),
        ])

    online = []
    # Paired Sieve (leader/all) + Quorus 2.0 rows first, with 95% stratified bootstrap CIs
    for s in paired:
        sys_name = s.get('system', '')
        p_short = s['param_set'].replace('ML-DSA-', '')
        scheme = ('Q2-' + p_short) if sys_name == 'quorus2' else ('S-' + p_short + ' paired')
        t_bytes = sign_traffic(s)
        ntc = s.get('notice_wire_per_party', '') if sys_name == 'sieve_leader' else ''
        online.append([
            scheme,
            s['n'],
            s.get('bw_model', 'nic'),
            s['bandwidth_mbps'],
            s.get('profile', 'balanced'),
            s.get('release', 'all'),
            s['lat_req_median_ms'],
            fmt_with_ci(s['lat_req_mean_ms'], s.get('lat_req_mean_ci95', '')),
            fmt_with_ci(s['lat_req_p95_ms'], s.get('lat_req_p95_ci95', '')),
            scaled(t_bytes, 1e3, 1),
            ntc if ntc else '--',
            s.get('cpu_ms_per_party', '--'),
        ])

    # Non-paired profile/robust rows from wan_final_sign.csv
    for s in sign:
        if s.get('online') == 'abort' and s.get('profile') == 'balanced':
            sys_equiv = 'sieve_leader' if s.get('release') == 'leader' else 'sieve_all'
            if (s.get('param_set', ''), s.get('n', ''), s.get('bandwidth_mbps', ''), sys_equiv) in paired_keys_seen:
                continue
        t_bytes = sign_traffic(s)
        ntc = s.get('notice_wire_per_party', '') if s.get('release') == 'leader' else ''
        online.append([
            s['param_set'].replace('ML-DSA-', 'S-') + ' ' + s['online'],
            s['n'],
            s.get('bw_model', ''),
            s['bandwidth_mbps'],
            s['profile'],
            s['release'],
            s['lat_req_median_ms'],
            fmt_with_ci(s['lat_req_mean_ms'], s.get('lat_req_mean_ci95', '')),
            fmt_with_ci(s['lat_req_p95_ms'], s.get('lat_req_p95_ci95', '')),
            scaled(t_bytes, 1e3, 1),
            ntc if ntc else '--',
            s.get('cpu_ms_per_party', '--'),
        ])

    # Fallback unpaired Quorus 2.0 rows if paired data was not present
    q2_files = sorted((root / 'raw').glob('quorus2_*/*mldsa*.csv'))
    if not q2_files and (csvdir / 'wan_nic_quorus2.csv').exists():
        q2_files = [csvdir / 'wan_nic_quorus2.csv']
    for file in q2_files:
        for r in rows(file):
            if r.get('phase') != 'sign':
                continue
            pset = r.get('param_set', '')
            if not pset.startswith('ML-DSA-'):
                pset = 'ML-DSA-' + pset
            if (pset, r.get('n', ''), r.get('bandwidth_mbps', ''), 'quorus2') in paired_keys_seen:
                continue
            p_short = pset.replace('ML-DSA-', '')
            online.append([
                'Q2-' + p_short,
                r.get('n', ''),
                r.get('bw_model', ''),
                r.get('bandwidth_mbps', ''),
                '--',
                'all',
                r.get('latency_median_ms', ''),
                r.get('latency_mean_ms', ''),
                r.get('latency_p95_ms', '--'),
                scaled(r.get('bytes_per_party'), 1e3, 1),
                '--',
                r.get('cpu_ms_per_party', '--'),
            ])
            if r.get('n') == '3' and r.get('bandwidth_mbps') == '1000':
                preview.append([
                    'Q2-' + p_short,
                    r.get('bw_model', ''),
                    r.get('latency_median_ms', ''),
                    scaled(r.get('bytes_per_party'), 1e3, 1),
                    '--',
                    '--',
                ])

    for proto, raw_pat, csv_fb in [
        ('Beskar', 'beskar_*/*summary.csv', 'wan_nic_beskar.csv'),
        ('Mithril', 'mithril_*/*summary.csv', 'wan_nic_mithril.csv'),
    ]:
        files = sorted((root / 'raw').glob(raw_pat))
        if not files and (csvdir / csv_fb).exists():
            files = [csvdir / csv_fb]
        for file in files:
            for r in rows(file):
                if proto == 'Beskar':
                    med = r.get('sig_lat_median_ms') or r.get('latency_median_ms', '')
                    mean = r.get('sig_lat_mean_ms') or r.get('latency_mean_ms', '')
                    p95 = r.get('sig_lat_p95_ms') or r.get('latency_p95_ms', '--')
                    payload = r.get('payload_bytes_per_party_sig') or r.get('bytes_per_party', '')
                    cpu = r.get('cpu_ms_per_party_sig') or r.get('cpu_ms_per_party', '--')
                    scheme = proto + ' ' + r.get('param_set', '')
                    n_disp = r.get('n', '')
                    ci_r = bci.get(n_disp)
                    mean_disp = fmt_with_ci(f'{float(mean):.1f}', ci_r['lat_mean_ci95_strat']) if (mean and ci_r) else mean
                    p95_disp = fmt_with_ci(f'{float(p95):.1f}', ci_r['lat_p95_ci95_strat']) if (p95 not in ('', '--') and ci_r) else p95
                    rel_disp = 'leader'
                    is_prev = r.get('bandwidth_mbps') == '1000' and r.get('n') == '3'
                else:
                    med = r.get('lat_median_ms') or r.get('latency_median_ms', '')
                    mean_disp = r.get('lat_mean_ms') or r.get('latency_mean_ms', '')
                    p95_disp = r.get('lat_p95_ms') or r.get('latency_p95_ms', '--')
                    payload = r.get('payload_bytes_per_party') or r.get('bytes_per_party', '')
                    cpu = r.get('cpu_ms_per_party') or r.get('cpu_ms_per_party_sig', '--')
                    scheme = proto + ' ' + r.get('param_set', '') + ' (' + r.get('n_star', '') + ',' + r.get('n', '') + ')'
                    n_disp = r.get('n', '')
                    rel_disp = '--'
                    is_prev = r.get('bandwidth_mbps') == '1000' and r.get('n_star') == '3' and r.get('n') == '2'
                online.append([
                    scheme, n_disp, r.get('bw_model', ''), r.get('bandwidth_mbps', ''),
                    '--', rel_disp, med, mean_disp, p95_disp, scaled(payload, 1e3, 1), '--', cpu,
                ])
                if is_prev:
                    preview.append([
                        scheme, r.get('bw_model', ''), med, scaled(payload, 1e3, 1), '--', '--',
                    ])

    # Real seven-region WAN vs emulation table (tab:eval-aws)
    aws_tbl = []
    if aws_sum:
        for r in aws_sum:
            pb = (
                f"{half_up(r['passB_med_ms'])}/{half_up(r['passB_mean_ms'])}/{half_up(r['passB_p95_ms'])}"
                if r.get('passB_med_ms') else '--'
            )
            pa = f"{half_up(r['passA_med_ms'])}" if r.get('passA_med_ms') else '--'
            em = f"{half_up(r['emul_med_ms'])}" if r.get('emul_med_ms') else '--'
            aws_tbl.append([
                f"{r['param_set']} {r.get('system_label', r['system'])}",
                r['n'],
                pb,
                pa,
                em,
                r.get('realB_over_emul_med', '') or '--',
                r.get('passA_over_passB_med', '') or '--',
            ])
    elif mh_rows:
        for m in mh_rows:
            aws_tbl.append([
                f"{m['param_set']} {m['online']} ({m['release']})",
                m['n'],
                f"{half_up(m['lat_req_median_ms'])}/{half_up(m['lat_req_mean_ms'])}/{half_up(m['lat_req_p95_ms'])}",
                '--',
                '--',
                '--',
                '--',
            ])

    # Fault-injection table (tab:eval-fault)
    fault_tbl = [
        [
            f"{r['param_set'].replace('ML-DSA-', 'S-')} {r['online'].upper()} ({r['n']},{r['t']})",
            r['fault_kind'],
            r['completed'],
            r['lat_req_median_ms'],
            fmt_with_ci(r['lat_req_mean_ms'], r.get('lat_req_mean_ci95', '')),
            fmt_with_ci(r['lat_req_p95_ms'], r.get('lat_req_p95_ci95', '')),
            f"{float(r['attempts_per_sig_mean']):.2f}",
            r['kb_per_party'],
            r['blame_exact'],
        ]
        for r in fault
    ]

    pr = [
        [
            r['param_set'], r['n'], r.get('bw_model', ''), r['bandwidth_mbps'],
            r['config'], r['B'], r['wall_ms_per_attempt'],
            scaled(r['bytes_per_attempt'], 1e6),
            offline_mb_sig(r),
            scaled(r.get('cpu_ms_per_sig_balanced'), 1000),
        ]
        for r in prep if r.get('phase') == 'prep'
    ]
    kr = [[r['kernel'], r['backend'], r.get('median_ns', '--'), r.get('median_cycles', '--')] for r in kernels]
    sat_rows = rows(csvdir / 'saturation.csv')
    sus_pts = rows(csvdir / 'points.csv')
    sus_tbl = [
        [
            'ML-DSA-' + r['param'],
            r['n'],
            r['cores'],
            r['profile'],
            r['release'],
            f"{float(r['analytic_bw_ceiling']):.2f}",
            f"{float(r['saturation_rate']):.2f}",
            f"{100.0 * float(r['saturation_rate']) / float(r['analytic_bw_ceiling']):.0f}%",
            f"{float(r['cpu_util_overload']):.2f}",
            f"{float(r['nic_util_overload']):.2f}",
            r['binding'],
        ]
        for r in sat_rows
    ]
    prio_tbl = [
        [
            'ML-DSA-' + r['param'],
            r['n'],
            r['cores'],
            r['variant'],
            f"{float(r['offered_rate']):.2f}",
            f"{float(r['achieved_rate']):.2f}",
            r.get('lat_median_ms', '--'),
            r.get('lat_p95_ms', '--'),
        ]
        for r in sus_pts
        if r.get('variant') == 'prio' or (
            r.get('param') == '65' and r.get('profile') == 'balanced' and r.get('release') == 'all'
            and r.get('cores') in ('2', '4') and float(r.get('pool_frac_below_K', '1') or 1) <= 0.2
            and r.get('lat_median_ms')
        )
    ]

    tex = [
        r'\documentclass{article}',
        r'\ifdefined\pdfsuppressptexinfo\pdfsuppressptexinfo=15\fi',
        r'\usepackage[landscape,margin=1.1cm]{geometry}',
        r'\usepackage{tabularray}',
        r'\usepackage[pdfauthor={},pdftitle={Sieve Measured Reproduction Tables},pdfcreator={},pdfproducer={}]{hyperref}',
        r'\begin{document}',
        r'\section*{Measured reproduction tables}',
        r'Times are in milliseconds (kernels in nanoseconds); bytes are decimal ($10^3$~B = KB, $10^6$~B = MB). Leader-fallback rows include abort-notice wire bytes in per-party KB. Brackets show 95\% stratified percentile-bootstrap CIs (2,000 resamples). Missing values are not imputed.',
        table(
            'Measured Table 1 rows.',
            'tab:preview',
            ['Set', 'Model', 'Median ms', 'Online KB/sig', 'Offline MB/att', 'Offline MB/sig'],
            preview,
        ),
        table(
            'Observed online request latency (with 95\\% CIs), per-party traffic (notices included in leader mode), and CPU.',
            'tab:eval-online',
            ['Scheme', 'n', 'Model', 'Mbit/s', 'Profile', 'Release', 'Median', 'Mean [95% CI]', 'p95 [95% CI]', 'KB/party', 'Notice B', 'CPU ms'],
            online,
            first_weight='1.8',
        ),
        table(
            'Real seven-region WAN latency vs. emulation (Pass B: \\texttt{tcp\\_slow\\_start\\_after\\_idle}=0; Pass A: default 1).',
            'tab:eval-aws',
            ['Scheme', 'n', 'Pass B med/mean/p95', 'Pass A med', 'Emul med', 'B / Emul', 'A / B'],
            aws_tbl,
        ),
        table(
            'Robust Modes A3 and B5 fault-injection emulated-WAN sweep (pre-filled pools, 1 Gbit/s, all-to-all).',
            'tab:eval-fault',
            ['Mode (n,t)', 'Fault', 'N', 'Median', 'Mean [95% CI]', 'p95 [95% CI]', 'Att/sig', 'KB/party', 'Blame exact'],
            fault_tbl,
            first_weight='1.6',
        ),
        table(
            'Distributed preprocessing per party.',
            'tab:eval-prep',
            ['Set', 'n', 'Model', 'Mbit/s', 'Config', 'B', 'ms/att', 'MB/att', 'MB/sig', 'CPU s/sig'],
            pr,
        ),
        table(
            'Sustained signing throughput at 1 Gbit/s (open-loop Poisson, pipelined Mode V refills).',
            'tab:eval-sustained',
            ['Set', 'n', 'Cores', 'Profile', 'Release', 'BW ceil', 'Sat sig/s', 'Of BW', 'CPU util', 'NIC util', 'Binding'],
            sus_tbl,
        ),
        table(
            'Sustained below-saturation latency: shared FIFO egress vs. strict online egress priority.',
            'tab:eval-sustained-prio',
            ['Set', 'n', 'Cores', 'Egress', 'Offered', 'Achieved', 'Median ms', 'p95 ms'],
            prio_tbl,
        ),
        table(
            'Single-core kernel latencies.',
            'tab:kernels',
            ['Kernel', 'Backend', 'Median ns', 'Cycles'],
            kr,
        ),
        r'\end{document}',
    ]
    path = root / 'final_tables.tex'
    path.write_text('\n\n'.join(tex) + '\n', encoding='utf-8')
    return path
