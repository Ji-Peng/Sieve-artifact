#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Multi-host evaluation orchestrator for Sieve and baselines (stdlib only)."""

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
TESTS_DIR = os.path.join(REPO_ROOT, "tests")
DEFAULT_SSH_OPTS = "-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15"
DEFAULT_REMOTE_DIR = "sieve-mh-work"

K_DEFAULT = {44: 9, 65: 11, 87: 8}
B_DEFAULT = {44: 31, 65: 23, 87: 18}
SIG_BYTES = {44: 2420, 65: 3309, 87: 4627}
BIN_NAMES = (
    "sieve_party_44",
    "sieve_party_65",
    "sieve_party_87",
    "sieve_dealer_44",
    "sieve_dealer_65",
    "sieve_dealer_87",
)


def log(msg):
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def is_local(ssh_target):
    return ssh_target == "local"


def is_loopback(ip):
    return ip in ("127.0.0.1", "::1", "localhost")


def bind_addr_for(ip):
    if is_loopback(ip):
        return ip
    return "::" if ":" in ip else "0.0.0.0"


def format_host_port(host, port):
    if ":" in host and not host.startswith("["):
        return f"[{host}]:{port}"
    return f"{host}:{port}"


def pool_count_for(param, reps):
    p = {44: 1.0 / 4.25, 65: 1.0 / 5.1, 87: 1.0 / 3.85}[param]
    kt = {44: 12, 65: 14, 87: 11}[param]
    exp_per_sig = kt / (1.0 - (1.0 - p) ** kt)
    return math.ceil(reps * exp_per_sig * 1.08) + 3 * kt


def t_for(online, n):
    if online == "a3":
        return (n - 1) // 4
    if online == "b5":
        return (n - 1) // 3
    return (n - 1) // 2


def parse_hosts_tsv(path):
    """Parse hosts.tsv: party_id  ssh_target  public_ip  listen_port  [region]."""
    entries = []
    seen_ids = set()
    seen_endpoints = set()
    host_order = OrderedDict()

    with open(path, encoding="utf-8") as fp:
        for lineno, raw in enumerate(fp, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t") if "\t" in line else line.split()
            if lineno == 1 and parts[0].lower() == "party_id":
                continue
            if len(parts) < 4:
                raise SystemExit(
                    f"{path}:{lineno}: expected 4 columns (party_id ssh_target public_ip listen_port)"
                )
            pid = int(parts[0])
            ssh_target = parts[1]
            public_ip = parts[2]
            port = int(parts[3])
            region_col = parts[4] if len(parts) >= 5 else ""

            if pid < 1 or pid > 255:
                raise SystemExit(f"{path}:{lineno}: party_id {pid} out of range [1, 255]")
            if pid in seen_ids:
                raise SystemExit(f"{path}:{lineno}: duplicate party_id {pid}")
            seen_ids.add(pid)
            ep = (ssh_target, port)
            if ep in seen_endpoints:
                raise SystemExit(f"{path}:{lineno}: duplicate (ssh_target, port) {ep}")
            seen_endpoints.add(ep)

            if ssh_target not in host_order:
                label = region_col if region_col else f"site_{len(host_order) + 1}"
                host_order[ssh_target] = {
                    "ssh_target": ssh_target,
                    "public_ip": public_ip,
                    "first_port": port,
                    "region": label,
                    "parties": [],
                }
            entry = {
                "party_id": pid,
                "ssh_target": ssh_target,
                "public_ip": public_ip,
                "listen_port": port,
                "region": host_order[ssh_target]["region"],
            }
            entries.append(entry)
            host_order[ssh_target]["parties"].append(entry)

    if not entries:
        raise SystemExit(f"{path}: no hosts defined")
    entries.sort(key=lambda e: e["party_id"])
    expected_ids = list(range(1, len(entries) + 1))
    if [e["party_id"] for e in entries] != expected_ids:
        raise SystemExit(f"{path}: party_ids must be contiguous 1..{len(entries)}")
    return entries, list(host_order.values())


def parse_config_file(path):
    """Load JSON or key=value configuration file."""
    with open(path, encoding="utf-8") as fp:
        raw = fp.read().strip()
    if not raw:
        return {}
    if raw.startswith("{"):
        return json.loads(raw)
    cfg = {}
    for lineno, line in enumerate(raw.splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if "=" not in s:
            raise SystemExit(f"{path}:{lineno}: expected key=value")
        k, v = s.split("=", 1)
        k = k.strip().replace("-", "_")
        v = v.strip().strip('"').strip("'")
        cfg[k] = v
    return cfg


def ssh_tokens(ssh_opts_str):
    return shlex.split(ssh_opts_str) if ssh_opts_str else []


def scp_tokens(ssh_opts_str):
    toks = ssh_tokens(ssh_opts_str)
    out = []
    i = 0
    while i < len(toks):
        if toks[i] == "-p" and i + 1 < len(toks):
            out.extend(["-P", toks[i + 1]])
            i += 2
        else:
            out.append(toks[i])
            i += 1
    return out


def run_on_host(ssh_target, script, ssh_opts_str, check=True, capture=True):
    if is_local(ssh_target):
        cmd = ["bash", "-c", script]
    else:
        cmd = ["ssh", *ssh_tokens(ssh_opts_str), ssh_target, "bash", "-s"]
    if is_local(ssh_target):
        proc = subprocess.run(cmd, text=True, capture_output=capture)
    else:
        proc = subprocess.run(cmd, input=script, text=True, capture_output=capture)
    if check and proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-2000:]
        raise RuntimeError(f"command failed on {ssh_target} (rc={proc.returncode}):\n{err_tail}")
    return proc


def exec_launch(ssh_target, script, ssh_opts_str, attempts=3):
    """Run a host's launcher, retrying only when ssh itself failed to connect.

    ssh exits with 255 when the connection or handshake fails, in which case
    nothing ran on the host and a retry cannot start a party twice.  The
    launcher's own exit status is 0 or 1.
    """
    for i in range(attempts):
        proc = run_on_host(ssh_target, script, ssh_opts_str, check=False)
        if proc.returncode != 255 or is_local(ssh_target):
            return proc
        log(f"launch: ssh to {ssh_target} failed (rc=255, attempt {i + 1}/{attempts}): "
            f"{(proc.stderr or '').strip()[-300:]}")
        time.sleep(2)
    return proc


def copy_to_host(ssh_target, local_path, remote_path, ssh_opts_str):
    if is_local(ssh_target):
        dst = os.path.abspath(remote_path)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.abspath(local_path) != dst:
            shutil.copy2(local_path, dst)
        return
    cmd = ["scp", "-q", *scp_tokens(ssh_opts_str), local_path, f"{ssh_target}:{remote_path}"]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"scp to {ssh_target}:{remote_path} failed: {proc.stderr.strip()}")


def copy_from_host(ssh_target, remote_path, local_path, ssh_opts_str, optional=False):
    os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
    if is_local(ssh_target):
        src = os.path.abspath(remote_path)
        if not os.path.exists(src):
            if optional:
                return False
            raise RuntimeError(f"missing local file {src}")
        if src != os.path.abspath(local_path):
            shutil.copy2(src, local_path)
        return True
    cmd = ["scp", "-q", *scp_tokens(ssh_opts_str), f"{ssh_target}:{remote_path}", local_path]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0:
        if optional:
            return False
        raise RuntimeError(f"scp from {ssh_target}:{remote_path} failed: {proc.stderr.strip()}")
    return True


def write_remote_text(ssh_target, remote_path, content, ssh_opts_str, mode=0o644):
    if is_local(ssh_target):
        dst = os.path.abspath(remote_path)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "w", encoding="utf-8") as fp:
            fp.write(content)
        os.chmod(dst, mode)
        return
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tf:
        tf.write(content)
        tmp_path = tf.name
    try:
        os.chmod(tmp_path, mode)
        copy_to_host(ssh_target, tmp_path, remote_path, ssh_opts_str)
    finally:
        os.unlink(tmp_path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sigs_fips204(param, pk_path, sigs_path, reps):
    """Verify every signature in sigs_path against pk.bin using tests/fips204_ref_verifier.py."""
    if TESTS_DIR not in sys.path:
        sys.path.insert(0, TESTS_DIR)
    import fips204_ref_verifier as fips204  # pylint: disable=import-outside-toplevel

    sig_len = SIG_BYTES[param]
    pk_bytes = open(pk_path, "rb").read()
    sigs_raw = open(sigs_path, "rb").read()
    expected = reps * sig_len
    if len(sigs_raw) != expected:
        raise RuntimeError(f"signature file size {len(sigs_raw)} != expected {expected}")

    for sig_idx in range(reps):
        msg = hashlib.shake_256(b"SIEVE-SIGN-MSG01" + struct.pack("<Q", sig_idx)).digest(32)
        sig = sigs_raw[sig_idx * sig_len : (sig_idx + 1) * sig_len]
        if not fips204.mldsa_verify(param, pk_bytes, msg, sig):
            raise RuntimeError(f"FIPS 204 ML-DSA-{param} verification FAILED at sig_idx={sig_idx}")
    return reps


def render_peers_conf(entries, self_entry=None):
    """Build peers.conf lines.

    When self_entry is None, writes canonical public_ip entries.
    When self_entry is given, binds self to 0.0.0.0/::/loopback, routes
    same-host peers via 127.0.0.1 (avoiding cloud NAT hairpinning), and
    routes remote peers via public_ip.
    """
    lines = []
    for e in entries:
        ip = e["public_ip"]
        if self_entry is not None:
            if e["party_id"] == self_entry["party_id"]:
                ip = bind_addr_for(ip)
            elif e["ssh_target"] == self_entry["ssh_target"] and not is_loopback(ip):
                ip = "::1" if ":" in ip else "127.0.0.1"
        lines.append(f"{e['party_id']} {ip} {e['listen_port']}\n")
    return "".join(lines)


def render_mithril_peers_conf(entries, self_idx):
    lines = []
    self_entry = entries[self_idx]
    for idx, e in enumerate(entries):
        ip = e["public_ip"]
        if idx == self_idx:
            ip = bind_addr_for(ip)
        elif e["ssh_target"] == self_entry["ssh_target"] and not is_loopback(ip):
            ip = "::1" if ":" in ip else "127.0.0.1"
        lines.append(f"{idx} {ip} {e['listen_port']}\n")
    return "".join(lines)


def build_host_launch_script(run_dir, bin_path, pool_dir, host_parties, common_args, leader_only):
    """Generate a POSIX bash script that starts this host's parties with core pinning and RSS logging."""
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"RUN_DIR={shlex.quote(run_dir)}",
        f"BIN={shlex.quote(bin_path)}",
        f"POOL_DIR={shlex.quote(pool_dir)}",
        "read -r -a PHYS < <(python3 - <<'PY'",
        "import os",
        "allowed = os.sched_getaffinity(0)",
        "seen = {}",
        "cpu = core = None",
        "phys = 0",
        "try:",
        "    for raw in open('/proc/cpuinfo', encoding='utf-8'):",
        "        line = raw.strip()",
        "        if not line:",
        "            if cpu is not None and core is not None and cpu in allowed:",
        "                seen.setdefault((phys, core), cpu)",
        "            cpu = core = None; phys = 0",
        "            continue",
        "        if ':' not in line: continue",
        "        k, v = [p.strip() for p in line.split(':', 1)]",
        "        if k == 'processor': cpu = int(v)",
        "        elif k == 'physical id': phys = int(v)",
        "        elif k == 'core id': core = int(v)",
        "    if cpu is not None and core is not None and cpu in allowed:",
        "        seen.setdefault((phys, core), cpu)",
        "except OSError:",
        "    pass",
        "print(' '.join(str(c) for c in seen.values()) if seen else ' '.join(map(str, sorted(allowed))))",
        "PY",
        ")",
        "HAS_TASKSET=0; command -v taskset >/dev/null 2>&1 && HAS_TASKSET=1",
        "TIME_BIN=''; [[ -x /usr/bin/time ]] && TIME_BIN=/usr/bin/time",
        "PIDS=()",
        "PARTY_IDS=()",
    ]
    quoted_common = " ".join(shlex.quote(str(a)) for a in common_args)
    for slot, entry in enumerate(host_parties):
        pid = entry["party_id"]
        sig_flag = ""
        if not leader_only or pid == 1:
            sig_flag = f"--sig-out \"$RUN_DIR/party_{pid}.sigs\""
        lines.extend([
            "CMD=()",
            f"if (( HAS_TASKSET == 1 && {slot} < ${{#PHYS[@]}} )); then CMD+=(taskset -c \"${{PHYS[{slot}]}}\"); fi",
            f"if [[ -n \"$TIME_BIN\" ]]; then CMD+=(\"$TIME_BIN\" -f \"%M\" -o \"$RUN_DIR/party_{pid}.rss\"); fi",
            (
                f"CMD+=(\"$BIN\" --id {pid} --config \"$RUN_DIR/peers_{pid}.conf\" "
                f"--bundle \"$POOL_DIR/party_{pid}.bin\" --pk \"$POOL_DIR/pk.bin\" "
                f"--eval-log \"$RUN_DIR/party_{pid}.eval.csv\" --log \"$RUN_DIR/party_{pid}.sig.csv\" "
                f"{sig_flag} {quoted_common})"
            ),
            f"nohup \"${{CMD[@]}}\" </dev/null >\"$RUN_DIR/party_{pid}.out\" 2>\"$RUN_DIR/party_{pid}.err\" &",
            "PIDS+=($!)",
            f"PARTY_IDS+=({pid})",
        ])
    lines.extend([
        "FAIL=0",
        ": > \"$RUN_DIR/exit_codes.tsv\"",
        "for idx in \"${!PIDS[@]}\"; do",
        "    rc=0",
        "    wait \"${PIDS[$idx]}\" || rc=$?",
        "    printf '%s\\t%s\\n' \"${PARTY_IDS[$idx]}\" \"$rc\" >> \"$RUN_DIR/exit_codes.tsv\"",
        "    if (( rc != 0 )); then FAIL=1; fi",
        "done",
        "exit $FAIL",
    ])
    return "\n".join(lines) + "\n"


def cmd_push(args):
    _entries, hosts = parse_hosts_tsv(args.hosts)
    tarball = os.path.abspath(args.tarball)
    if not os.path.isfile(tarball):
        raise SystemExit(f"tarball not found: {tarball}")
    remote_dir = args.remote_dir
    ssh_opts = args.ssh_opts

    def push_one(host_info):
        target = host_info["ssh_target"]
        log(f"push: preparing {target} ({host_info['region']})")
        run_on_host(target, f"mkdir -p {shlex.quote(remote_dir)}", ssh_opts)
        copy_to_host(target, tarball, f"{remote_dir}/src.tar.gz", ssh_opts)
        cc_select = (
            f"CC_BIN={shlex.quote(args.cc)}"
            if args.cc
            else "if command -v gcc-13 >/dev/null 2>&1; then CC_BIN=gcc-13; else CC_BIN=gcc; fi"
        )
        jobs_expr = str(args.jobs) if args.jobs else "$(nproc)"
        test_cmd = (
            "ctest --test-dir build -R 'test_net|test_sched' --output-on-failure"
            if not args.skip_tests
            else "echo 'tests skipped'"
        )
        build_script = f"""
set -euo pipefail
cd {shlex.quote(remote_dir)}
rm -rf src.stage src build
mkdir -p src.stage
tar -xzf src.tar.gz -C src.stage
if [[ -f src.stage/CMakeLists.txt ]]; then
    mv src.stage src
else
    TOP=$(find src.stage -mindepth 1 -maxdepth 1 -type d | head -n 1)
    if [[ -z "$TOP" || ! -f "$TOP/CMakeLists.txt" ]]; then
        echo "Error: CMakeLists.txt not found inside tarball" >&2
        exit 1
    fi
    mv "$TOP" src
    rmdir src.stage
fi
{cc_select}
if command -v ninja >/dev/null 2>&1; then GEN="Ninja"; else GEN="Unix Makefiles"; fi
cmake -S src -B build -G "$GEN" \
    -DCMAKE_C_COMPILER="$CC_BIN" \
    -DCMAKE_BUILD_TYPE=Release -DSIEVE_BENCH_SWITCHES=ON \
    -DCMAKE_C_FLAGS="-march={args.march}" \
    -DCMAKE_ASM_FLAGS="-march={args.march}"
cmake --build build -j {jobs_expr}
{test_cmd}
echo "===SIEVE_META==="
echo "cc=$("$CC_BIN" --version | head -n 1)"
echo "nproc=$(nproc)"
echo "===SIEVE_SHA256==="
(cd build && sha256sum {' '.join(BIN_NAMES)})
"""
        proc = run_on_host(target, build_script, ssh_opts, check=True, capture=True)
        out = proc.stdout
        if "===SIEVE_SHA256===" not in out:
            raise RuntimeError(f"missing sha256 marker on {target}")
        meta_part = out.split("===SIEVE_META===", 1)[1].split("===SIEVE_SHA256===", 1)[0].strip()
        sha_part = out.split("===SIEVE_SHA256===", 1)[1].strip()
        hashes = {}
        for line in sha_part.splitlines():
            toks = line.split()
            if len(toks) == 2:
                hashes[toks[1]] = toks[0]
        if set(hashes.keys()) != set(BIN_NAMES):
            raise RuntimeError(f"incomplete binary set on {target}: {sorted(hashes)}")
        log(f"push: {target} OK ({meta_part.replace(chr(10), '; ')})")
        return target, host_info["region"], meta_part, hashes

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(hosts))) as pool:
        futs = [pool.submit(push_one, h) for h in hosts]
        for fut in futs:
            results.append(fut.result())

    ref_target, _ref_reg, _ref_meta, ref_hashes = results[0]
    mismatches = []
    for target, _reg, _meta, hashes in results[1:]:
        for bname in BIN_NAMES:
            if hashes[bname] != ref_hashes[bname]:
                mismatches.append(f"{bname}: {ref_target}={ref_hashes[bname]} vs {target}={hashes[bname]}")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fp:
            for target, reg, meta, hashes in results:
                fp.write(f"# region={reg} {meta.replace(chr(10), ' ')}\n")
                for bname in BIN_NAMES:
                    fp.write(f"{hashes[bname]}  {bname}\n")

    if mismatches:
        raise SystemExit("ERROR: binary SHA-256 mismatch across hosts:\n  " + "\n  ".join(mismatches))
    log(f"push: verified identical SHA-256 for all {len(BIN_NAMES)} binaries across {len(hosts)} host(s)")
    for bname in BIN_NAMES:
        print(f"  {ref_hashes[bname]}  {bname}")


def deal_on_hosts(entries, hosts, param, t_val, pool_size, seed, pool_name, remote_dir, ssh_opts, d_w1=None):
    n = len(entries)
    dealer_bin = f"{remote_dir}/build/sieve_dealer_{param}"
    pool_dir = f"{remote_dir}/pools/{pool_name}"
    dw1_flag = f"--d-w1 {int(d_w1)}" if d_w1 is not None else ""

    def deal_one(host_info):
        target = host_info["ssh_target"]
        owned = sorted(e["party_id"] for e in host_info["parties"])
        keep_expr = " ".join(f"party_{pid}.bin" for pid in owned)
        script = f"""
set -euo pipefail
rm -rf {shlex.quote(pool_dir)}
mkdir -p {shlex.quote(pool_dir)}
{shlex.quote(dealer_bin)} -n {n} -t {t_val} -K {pool_size} --seed {seed} {dw1_flag} --out-dir {shlex.quote(pool_dir)} -q
cd {shlex.quote(pool_dir)}
for f in party_*.bin; do
    keep=0
    for k in {keep_expr}; do
        if [[ "$f" == "$k" ]]; then keep=1; break; fi
    done
    if (( keep == 0 )); then rm -f "$f"; fi
done
sha256sum pk.bin
"""
        proc = run_on_host(target, script, ssh_opts, check=True, capture=True)
        pk_sha = proc.stdout.strip().splitlines()[-1].split()[0]
        return target, pk_sha

    pk_hashes = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(hosts))) as pool:
        futs = [pool.submit(deal_one, h) for h in hosts]
        for fut in futs:
            pk_hashes.append(fut.result())

    ref_target, ref_sha = pk_hashes[0]
    for target, sha in pk_hashes[1:]:
        if sha != ref_sha:
            raise SystemExit(
                f"ERROR: dealer pk.bin mismatch across hosts: {ref_target}={ref_sha} vs {target}={sha}"
            )
    log(
        f"deal: ML-DSA-{param} n={n} t={t_val} pool={pool_size} seed={seed} "
        f"name={pool_name} pk_sha256={ref_sha[:16]}... ({len(hosts)} host(s))"
    )
    return pool_dir, ref_sha


def cmd_deal(args):
    entries, hosts = parse_hosts_tsv(args.hosts)
    n = len(entries)
    if args.n is not None and args.n != n:
        raise SystemExit(f"-n {args.n} does not match hosts.tsv party count {n}")
    t_val = args.t if args.t is not None else (n - 1) // 2
    if args.pool is not None:
        pool_size = args.pool
    elif args.reps is not None:
        pool_size = pool_count_for(args.param, args.reps)
    elif args.K is not None:
        pool_size = args.K
    else:
        raise SystemExit("deal requires --pool <N>, --reps <R>, or -K <N>")

    pool_name = args.pool_name or f"p{args.param}_n{n}_t{t_val}_s{args.seed}"
    deal_on_hosts(
        entries,
        hosts,
        args.param,
        t_val,
        pool_size,
        args.seed,
        pool_name,
        args.remote_dir,
        args.ssh_opts,
        d_w1=args.d_w1,
    )


def cmd_rtt(args):
    _entries, hosts = parse_hosts_tsv(args.hosts)
    remote_dir = args.remote_dir
    ssh_opts = args.ssh_opts
    probe_local = os.path.join(SCRIPT_DIR, "rtt_probe.py")

    for h in hosts:
        target = h["ssh_target"]
        run_on_host(target, f"mkdir -p {shlex.quote(remote_dir)}", ssh_opts)
        copy_to_host(target, probe_local, f"{remote_dir}/rtt_probe.py", ssh_opts)

    ports = [args.port if args.port else h["first_port"] for h in hosts]
    started = []
    try:
        for h, port in zip(hosts, ports):
            target = h["ssh_target"]
            bind_ip = bind_addr_for(h["public_ip"])
            pidfile = f"{remote_dir}/rtt_probe.pid"
            log_path = f"{remote_dir}/rtt_probe.log"
            start_script = f"""
set -euo pipefail
if [[ -f {shlex.quote(pidfile)} ]]; then
    kill "$(cat {shlex.quote(pidfile)})" 2>/dev/null || true
    rm -f {shlex.quote(pidfile)}
fi
nohup python3 {shlex.quote(remote_dir + '/rtt_probe.py')} serve \
    --bind {shlex.quote(bind_ip)} --port {port} --pidfile {shlex.quote(pidfile)} \
    </dev/null >{shlex.quote(log_path)} 2>&1 &
for _ in $(seq 1 50); do
    [[ -f {shlex.quote(pidfile)} ]] && exit 0
    sleep 0.05
done
echo "rtt_probe serve did not write pidfile" >&2
cat {shlex.quote(log_path)} >&2 || true
exit 1
"""
            run_on_host(target, start_script, ssh_opts, check=True, capture=True)
            started.append((target, pidfile))

        directed = {}
        for i, hi in enumerate(hosts):
            target_specs = []
            for j, hj in enumerate(hosts):
                dst_ip = "127.0.0.1" if i == j else hj["public_ip"]
                if i == j and ":" in hj["public_ip"]:
                    dst_ip = "::1"
                target_specs.append(f"{hj['region']}={format_host_port(dst_ip, ports[j])}")
            meas_cmd = (
                f"python3 {shlex.quote(remote_dir + '/rtt_probe.py')} measure "
                f"--samples {args.samples} --warmup {args.warmup} "
                + " ".join(shlex.quote(s) for s in target_specs)
            )
            proc = run_on_host(hi["ssh_target"], meas_cmd, ssh_opts, check=True, capture=True)
            directed[hi["region"]] = json.loads(proc.stdout.strip())
            log(f"rtt: measured from {hi['region']} ({args.samples} samples/pair)")
    finally:
        for target, pidfile in started:
            stop_script = (
                f"if [[ -f {shlex.quote(pidfile)} ]]; then "
                f"kill \"$(cat {shlex.quote(pidfile)})\" 2>/dev/null || true; "
                f"rm -f {shlex.quote(pidfile)}; fi"
            )
            run_on_host(target, stop_script, ssh_opts, check=False, capture=True)

    regions = [h["region"] for h in hosts]
    sym = [[0.0] * len(regions) for _ in range(len(regions))]
    max_asym = 0.0
    for i, ri in enumerate(regions):
        for j, rj in enumerate(regions):
            m_ij = float(directed[ri][rj]["median_ms"])
            m_ji = float(directed[rj][ri]["median_ms"])
            sym[i][j] = m_ij if i == j else 0.5 * (m_ij + m_ji)
            if i < j:
                max_asym = max(max_asym, abs(m_ij - m_ji))

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as fp:
        fp.write(
            f"# Measured inter-host TCP echo RTT matrix in ms ({args.samples} samples per directed pair, "
            f"symmetrized medians; max directed asymmetry {max_asym:.3f} ms).\n"
        )
        fp.write("region," + ",".join(regions) + "\n")
        for i, ri in enumerate(regions):
            vals = [f"{v:.2f}" if v < 10.0 else f"{v:.1f}" for v in sym[i]]
            fp.write(ri + "," + ",".join(vals) + "\n")
    log(f"rtt: wrote {out_path} ({len(regions)}x{len(regions)})")

    if args.detail:
        det_path = os.path.abspath(args.detail)
        os.makedirs(os.path.dirname(det_path), exist_ok=True)
        with open(det_path, "w", encoding="utf-8") as fp:
            json.dump({"samples": args.samples, "regions": regions, "directed": directed}, fp, indent=2)


def resolve_run_settings(args, is_quorus2):
    cfg = {}
    if args.config:
        cfg = parse_config_file(args.config)

    def pick(name, default=None, cast=None):
        cli_val = getattr(args, name, None)
        val = cli_val if cli_val is not None else cfg.get(name, default)
        if val is not None and cast is not None:
            return cast(val)
        return val

    param = pick("param", cast=int)
    if param not in (44, 65, 87):
        raise SystemExit("--param (or config param) must be 44, 65, or 87")
    outdir = pick("outdir")
    if not outdir:
        raise SystemExit("--outdir (or config outdir) is required")
    reps = pick("reps", 20, int)
    online = "quorus2" if is_quorus2 else pick("online", "abort", str)
    profile = "balanced" if is_quorus2 else pick("profile", "balanced", str)
    release = pick("release", "all", str)
    r1_header = "legacy" if is_quorus2 else pick("r1_header", "shared", str)
    k_val = pick("K", K_DEFAULT[param], int)
    b_val = pick("B", B_DEFAULT[param], int)
    seed = pick("seed", 20261201, int)
    pool_name = pick("pool_name", "")
    round_timeout_ms = pick("round_timeout_ms", 10000, int)
    verify_kappa = pick("verify_kappa", 256, int)
    verify_levels = pick("verify_levels", 2, int)
    point = pick("point", "")
    extra_args = list(cfg.get("extra_args", [])) if isinstance(cfg.get("extra_args"), list) else []
    if args.extra_arg:
        extra_args.extend(args.extra_arg)

    return {
        "param": param,
        "outdir": os.path.abspath(outdir),
        "reps": reps,
        "online": online,
        "profile": profile,
        "release": release,
        "r1_header": r1_header,
        "K": k_val,
        "B": b_val,
        "seed": seed,
        "pool_name": pool_name,
        "round_timeout_ms": round_timeout_ms,
        "verify_kappa": verify_kappa,
        "verify_levels": verify_levels,
        "point": point,
        "extra_args": extra_args,
        "keep_sigs": bool(args.keep_sigs or cfg.get("keep_sigs", False)),
    }


def append_manifest(outdir, point, reps, status, elapsed_s, note):
    os.makedirs(outdir, exist_ok=True)
    mpath = os.path.join(outdir, "manifest.tsv")
    lines = []
    if os.path.isfile(mpath):
        with open(mpath, encoding="utf-8") as fp:
            for line in fp:
                if line.split("\t", 1)[0] != point:
                    lines.append(line)
    lines.append(f"{point}\t{reps}\t{status}\t{int(elapsed_s)}\t{note}\n")
    with open(mpath, "w", encoding="utf-8") as fp:
        fp.writelines(lines)


def probe_clock_note(hosts, ssh_opts):
    """Best-effort summary of host CLOCK_REALTIME sync quality (chrony)."""
    if len(hosts) <= 1:
        return "single-host"
    cmd = "chronyc -c tracking 2>/dev/null || true"
    max_ofs_ms = None
    max_disp_ms = None
    synced = 0

    def query_one(h):
        proc = run_on_host(h["ssh_target"], cmd, ssh_opts, check=False, capture=True)
        return proc.stdout.strip() if proc.returncode == 0 else ""

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(hosts))) as pool:
        outputs = [f.result() for f in [pool.submit(query_one, h) for h in hosts]]

    for out in outputs:
        if not out:
            continue
        fields = out.splitlines()[0].split(",")
        if len(fields) >= 12:
            try:
                ofs_ms = abs(float(fields[4])) * 1e3
                disp_ms = abs(float(fields[11])) * 1e3
            except ValueError:
                continue
            synced += 1
            max_ofs_ms = ofs_ms if max_ofs_ms is None else max(max_ofs_ms, ofs_ms)
            max_disp_ms = disp_ms if max_disp_ms is None else max(max_disp_ms, disp_ms)

    if synced == len(hosts) and max_ofs_ms is not None and max_disp_ms is not None:
        return f"chrony({synced}/{len(hosts)} max_ofs={max_ofs_ms:.3f}ms max_disp={max_disp_ms:.3f}ms)"
    if synced > 0 and max_ofs_ms is not None:
        return f"chrony({synced}/{len(hosts)} max_ofs={max_ofs_ms:.3f}ms)"
    return "realtime"


def run_sieve_or_q2(args, is_quorus2):
    entries, hosts = parse_hosts_tsv(args.hosts)
    n = len(entries)
    st = resolve_run_settings(args, is_quorus2)
    param = st["param"]
    reps = st["reps"]
    online = st["online"]
    profile = st["profile"]
    release = st["release"]
    k_val = st["K"]
    b_val = st["B"]
    t_val = t_for(online, n)
    remote_dir = args.remote_dir
    ssh_opts = args.ssh_opts

    if not st["point"]:
        if is_quorus2:
            st["point"] = f"mh_q2_{param}_n{n}_{release}"
        else:
            st["point"] = f"mh_{param}_n{n}_{online}_{release}_{profile}"
    point = st["point"]

    pool_name = st["pool_name"]
    if not pool_name:
        if is_quorus2:
            pool_size = 0
            pool_name = f"q2_p{param}_n{n}_t{t_val}_s{st['seed']}"
        elif online == "abort":
            pool_size = pool_count_for(param, reps)
            pool_name = f"p{param}_n{n}_t{t_val}_s{st['seed']}_c{pool_size}"
        else:
            pool_size = 1
            pool_name = f"p{param}_n{n}_t{t_val}_{online}_s{st['seed']}"
        d_w1 = 2 * t_val if online == "a3" else None
        pool_dir, pk_sha = deal_on_hosts(
            entries, hosts, param, t_val, pool_size, st["seed"], pool_name, remote_dir, ssh_opts, d_w1=d_w1
        )
    else:
        pool_dir = f"{remote_dir}/pools/{pool_name}"
        pk_sha = ""

    remote_run_dir = f"{remote_dir}/runs/{point}"
    party_bin = f"{remote_dir}/build/sieve_party_{param}"

    # WAN emulation is off: no --wan-matrix, no --bandwidth, --delay-ms 0,
    # --bw-model link (zero sender-clock stamps on the wire).
    if is_quorus2:
        common_args = [
            "--mode", "sign",
            "--protocol", "quorus2",
            "-q",
            "--repeats", str(reps),
            "-K", str(k_val),
            "-B", str(b_val),
            "--replenish",
            "--delay-ms", "0",
            "--bw-model", "link",
            "--round-timeout-ms", str(st["round_timeout_ms"]),
            "--bench-reuse-pool",
            "--seed", str(st["seed"]),
        ]
        if release == "leader":
            common_args.append("--leader-only-r3")
    else:
        common_args = [
            "--mode", "sign",
            "--protocol", "sieve",
            "-q",
            "--repeats", str(reps),
            "-K", str(k_val),
            "-B", str(b_val),
            "--verify-kappa", str(st["verify_kappa"]),
            "--verify-levels", str(st["verify_levels"]),
            "--replenish",
            "--profile", profile,
            "--r1-header", st["r1_header"],
            "--delay-ms", "0",
            "--bw-model", "link",
            "--round-timeout-ms", str(st["round_timeout_ms"]),
            "--bench-reuse-pool",
        ]
        if online != "abort":
            common_args.extend(["--online", online])
        if release == "leader":
            common_args.append("--leader-only-r3")
    common_args.append("--insecure-plaintext")
    common_args.extend(st["extra_args"])

    # Stage per-party configs and launcher scripts on every distinct host before starting.
    def stage_host(host_info):
        target = host_info["ssh_target"]
        run_on_host(
            target,
            f"rm -rf {shlex.quote(remote_run_dir)} && mkdir -p {shlex.quote(remote_run_dir)}",
            ssh_opts,
        )
        for pe in host_info["parties"]:
            conf_txt = render_peers_conf(entries, self_entry=pe)
            write_remote_text(target, f"{remote_run_dir}/peers_{pe['party_id']}.conf", conf_txt, ssh_opts)
        launcher = build_host_launch_script(
            remote_run_dir,
            party_bin,
            pool_dir,
            host_info["parties"],
            common_args,
            leader_only=(release == "leader"),
        )
        write_remote_text(target, f"{remote_run_dir}/launch.sh", launcher, ssh_opts, mode=0o755)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(hosts))) as pool:
        futs = [pool.submit(stage_host, h) for h in hosts]
        for fut in futs:
            fut.result()

    log(
        f"run: starting {point} (ML-DSA-{param} online={online} n={n} t={t_val} "
        f"reps={reps} release={release} profile={profile} hosts={len(hosts)})"
    )
    t0 = time.monotonic()

    def exec_host(host_info):
        target = host_info["ssh_target"]
        proc = exec_launch(target, f"bash {shlex.quote(remote_run_dir + '/launch.sh')}", ssh_opts)
        if proc.returncode != 0:
            log(f"launch: {target} rc={proc.returncode}: {(proc.stderr or '').strip()[-300:]}")
        return target, proc.returncode, proc.stderr

    host_rcs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(hosts))) as pool:
        futs = [pool.submit(exec_host, h) for h in hosts]
        for fut in futs:
            host_rcs.append(fut.result())
    elapsed = time.monotonic() - t0

    local_point_dir = os.path.join(st["outdir"], point)
    if os.path.exists(local_point_dir):
        shutil.rmtree(local_point_dir)
    os.makedirs(local_point_dir, exist_ok=True)

    with open(os.path.join(local_point_dir, "peers.conf"), "w", encoding="utf-8") as fp:
        fp.write(render_peers_conf(entries, self_entry=None))

    # Fetch pk.bin from party 1's host and per-party artifacts from every host.
    p1_host = entries[0]["ssh_target"]
    copy_from_host(p1_host, f"{pool_dir}/pk.bin", os.path.join(local_point_dir, "pk.bin"), ssh_opts)
    pk_sha = sha256_file(os.path.join(local_point_dir, "pk.bin"))

    for h in hosts:
        target = h["ssh_target"]
        for pe in h["parties"]:
            pid = pe["party_id"]
            for suffix, opt in (
                ("eval.csv", False),
                ("sig.csv", False),
                ("rss", True),
                ("out", True),
                ("err", True),
                ("sigs", release == "leader" and pid != 1),
            ):
                copy_from_host(
                    target,
                    f"{remote_run_dir}/party_{pid}.{suffix}",
                    os.path.join(local_point_dir, f"party_{pid}.{suffix}"),
                    ssh_opts,
                    optional=opt,
                )

    meta = {
        "name": point,
        "protocol": "quorus2" if is_quorus2 else "sieve",
        "param": param,
        "n": n,
        "t": t_val,
        "reps": reps,
        "bandwidth_mbps": 0,
        "bw_model": "real",
        "online": online,
        "profile": profile,
        "release": release,
        "K": k_val,
        "B_ondemand": b_val,
        "pool": pool_name,
        "key_id": pk_sha,
        "seed": st["seed"],
        "hosts": len(hosts),
        "multi_host": len(hosts) > 1,
        "clock_note": probe_clock_note(hosts, ssh_opts),
        "round_timeout_ms": st["round_timeout_ms"],
        "extra": " ".join(st["extra_args"]),
    }
    with open(os.path.join(local_point_dir, "meta.json"), "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)
        fp.write("\n")

    # Count attempt-budget exhaustions if any.
    exh = 0
    for pid in range(1, n + 1):
        ef = os.path.join(local_point_dir, f"party_{pid}.err")
        if os.path.exists(ef):
            exh += open(ef, encoding="utf-8", errors="replace").read().count("attempt budget")

    failed_hosts = [(t, rc, err) for t, rc, err in host_rcs if rc != 0]
    if failed_hosts:
        append_manifest(st["outdir"], point, reps, "FAILED", elapsed, f"exhaustions={exh}")
        for target, rc, err in failed_hosts:
            print(f"FAILED host {target} (rc={rc}): {err.strip()}", file=sys.stderr)
        for pid in range(1, n + 1):
            ef = os.path.join(local_point_dir, f"party_{pid}.err")
            if os.path.exists(ef) and os.path.getsize(ef) > 0:
                tail = open(ef, encoding="utf-8", errors="replace").read().splitlines()[-5:]
                print(f"  party_{pid}.err: " + " | ".join(tail), file=sys.stderr)
        raise SystemExit(1)

    sig1_path = os.path.join(local_point_dir, "party_1.sigs")
    want_bytes = reps * SIG_BYTES[param]
    if not os.path.isfile(sig1_path) or os.path.getsize(sig1_path) != want_bytes:
        append_manifest(st["outdir"], point, reps, "FAILED_SIGBYTES", elapsed, f"exhaustions={exh}")
        raise SystemExit(f"FAILED {point}: unexpected signature file size in {sig1_path}")

    if release == "all":
        sig1_bytes = open(sig1_path, "rb").read()
        for pid in range(2, n + 1):
            sp = os.path.join(local_point_dir, f"party_{pid}.sigs")
            if not os.path.isfile(sp) or open(sp, "rb").read() != sig1_bytes:
                append_manifest(st["outdir"], point, reps, "FAILED_SIGMISMATCH", elapsed, f"party={pid}")
                raise SystemExit(f"FAILED {point}: signature mismatch at party {pid}")

    # Independent FIPS 204 verification of every produced signature.
    verified_count = verify_sigs_fips204(param, os.path.join(local_point_dir, "pk.bin"), sig1_path, reps)
    sig_sha = sha256_file(sig1_path)
    with open(os.path.join(local_point_dir, "sigs.sha256"), "w", encoding="utf-8") as fp:
        fp.write(sig_sha + "\n")
    with open(os.path.join(local_point_dir, "verify.txt"), "w", encoding="utf-8") as fp:
        fp.write(f"verified={verified_count}/{reps} verifier=fips204_ref_verifier.py sigs_sha256={sig_sha}\n")

    if not st["keep_sigs"]:
        for pid in range(1, n + 1):
            sp = os.path.join(local_point_dir, f"party_{pid}.sigs")
            if os.path.exists(sp):
                os.unlink(sp)

    # Drop empty stdout/stderr files to keep point directories compact.
    for pid in range(1, n + 1):
        for ext in ("out", "err"):
            lp = os.path.join(local_point_dir, f"party_{pid}.{ext}")
            if os.path.exists(lp) and os.path.getsize(lp) == 0:
                os.unlink(lp)

    append_manifest(
        st["outdir"], point, reps, "OK", elapsed, f"exhaustions={exh};verified={verified_count}/{reps}"
    )
    log(f"run: {point} OK ({elapsed:.1f} s, verified {verified_count}/{reps} FIPS 204 signatures)")


def cmd_push_baselines(args):
    _entries, hosts = parse_hosts_tsv(args.hosts)
    remote_dir = args.remote_dir
    ssh_opts = args.ssh_opts
    only = args.only

    env = os.environ.copy()
    env["GOAMD64"] = args.goamd64
    binfo = os.path.join(REPO_ROOT, "baselines", "build-info.txt")
    want_line = f"GOAMD64: {args.goamd64}"
    need_rebuild = not (os.path.isfile(binfo) and want_line in open(binfo, encoding="utf-8").read().splitlines())
    if need_rebuild:
        for bpath in (
            os.path.join(REPO_ROOT, "baselines", "beskar", "tmldsa"),
            os.path.join(REPO_ROOT, "baselines", "mithril", "threshold-mldsa-bench", "netbench"),
        ):
            if os.path.isfile(bpath):
                os.unlink(bpath)
    fetch_sh = os.path.join(REPO_ROOT, "baselines", "fetch.sh")
    log(f"push-baselines: building static Go binaries locally (CGO_ENABLED=0 GOAMD64={args.goamd64})")
    proc = subprocess.run([fetch_sh, "--only", only], env=env, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"baselines/fetch.sh failed (rc={proc.returncode})")

    bins = []
    if only in ("all", "beskar"):
        bins.append(("tmldsa", os.path.join(REPO_ROOT, "baselines", "beskar", "tmldsa")))
    if only in ("all", "mithril"):
        bins.append(("netbench", os.path.join(REPO_ROOT, "baselines", "mithril", "threshold-mldsa-bench", "netbench")))

    local_hashes = {}
    for name, path in bins:
        if not os.path.isfile(path):
            raise SystemExit(f"expected baseline binary missing: {path}")
        local_hashes[name] = sha256_file(path)

    for h in hosts:
        target = h["ssh_target"]
        dst_dir = f"{remote_dir}/baselines"
        run_on_host(target, f"mkdir -p {shlex.quote(dst_dir)}", ssh_opts)
        for name, path in bins:
            copy_to_host(target, path, f"{dst_dir}/{name}", ssh_opts)
            run_on_host(target, f"chmod +x {shlex.quote(dst_dir + '/' + name)}", ssh_opts)
            chk = run_on_host(target, f"sha256sum {shlex.quote(dst_dir + '/' + name)}", ssh_opts)
            rsha = chk.stdout.strip().split()[0]
            if rsha != local_hashes[name]:
                raise SystemExit(f"SHA-256 mismatch copying {name} to {target}")
        log(f"push-baselines: copied {', '.join(n for n, _ in bins)} to {target}")


def rewrite_multiaddr(raw_addr, ip, port):
    """Rewrite /ip4/<any>/tcp/<any>/p2p/<id> (or /ip6/...) to reach ip:port."""
    m = re.search(r"/p2p/([^\s,]+)$", raw_addr.strip())
    if not m:
        raise RuntimeError(f"unexpected libp2p multiaddr: {raw_addr!r}")
    peer_id = m.group(1)
    proto = "ip6" if ":" in ip else "ip4"
    return f"/{proto}/{ip}/tcp/{port}/p2p/{peer_id}"


def cmd_beskar(args):
    entries, hosts = parse_hosts_tsv(args.hosts)
    n = len(entries)
    cfg = parse_config_file(args.config) if args.config else {}
    outdir = os.path.abspath(args.outdir or cfg.get("outdir") or "")
    if not outdir:
        raise SystemExit("--outdir is required")
    reps = int(args.reps if args.reps is not None else cfg.get("reps", 20))
    k_val = int(args.K if args.K is not None else cfg.get("K", 8))
    t_val = (n - 1) // 2
    point = args.point or cfg.get("point") or f"mh_beskar_44_n{n}"
    remote_dir = args.remote_dir
    ssh_opts = args.ssh_opts
    bin_path = f"{remote_dir}/baselines/tmldsa"
    remote_run_dir = f"{remote_dir}/runs/{point}"

    for h in hosts:
        run_on_host(
            h["ssh_target"],
            f"rm -rf {shlex.quote(remote_run_dir)} && mkdir -p {shlex.quote(remote_run_dir)}",
            ssh_opts,
        )

    log(f"beskar: starting {point} (ML-DSA-44 n={n} t={t_val} K={k_val} reps={reps} hosts={len(hosts)})")
    t0 = time.monotonic()

    host_slot = {h["ssh_target"]: 0 for h in hosts}
    known_peers = []
    procs = []

    def start_beskar_party(entry, connect_list):
        target = entry["ssh_target"]
        pid = entry["party_id"]
        slot = host_slot[target]
        host_slot[target] += 1
        bind_ip = bind_addr_for(entry["public_ip"])
        proto = "ip6" if ":" in bind_ip else "ip4"
        listen_ma = f"/{proto}/{bind_ip}/tcp/{entry['listen_port']}"
        extra = [
            f"-n={n}", f"-t={t_val}", "-delay-ms=0", "-quiet", "-timeout=24h",
            f"-listen={listen_ma}",
            f"-addr-file={remote_run_dir}/a{pid}",
            f"-eval-csv={remote_run_dir}/party_{pid}.csv",
        ]
        if pid == 1:
            extra.extend([f"-sessions={k_val}", f"-repeats={reps}", "-retry"])
        else:
            extra.append(f"-connect={','.join(connect_list)}")

        cmd_str = " ".join(shlex.quote(a) for a in extra)
        script = f"""
set -euo pipefail
CMD=()
if command -v taskset >/dev/null 2>&1; then
    CORE=$(python3 -c 'import os; a=sorted(os.sched_getaffinity(0)); print(a[{slot} % len(a)])')
    CMD+=(taskset -c "$CORE")
fi
if [[ -x /usr/bin/time ]]; then CMD+=(/usr/bin/time -f "%M" -o {shlex.quote(f"{remote_run_dir}/party_{pid}.rss")}); fi
CMD+=({shlex.quote(bin_path)} {cmd_str})
nohup "${{CMD[@]}}" </dev/null >{shlex.quote(f"{remote_run_dir}/party_{pid}.out")} 2>{shlex.quote(f"{remote_run_dir}/party_{pid}.err")} &
P=$!
echo "$P" > {shlex.quote(f"{remote_run_dir}/party_{pid}.pid")}
wait "$P"
"""
        if is_local(target):
            return subprocess.Popen(["bash", "-c", script], text=True, stderr=subprocess.PIPE)
        p = subprocess.Popen(
            ["ssh", *ssh_tokens(ssh_opts), target, "bash", "-s"],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        p.stdin.write(script)
        p.stdin.close()
        p.stdin = None
        return p

    for entry in entries:
        target = entry["ssh_target"]
        pid = entry["party_id"]
        conn_addrs = []
        for prev_entry, raw_ma in known_peers:
            if prev_entry["ssh_target"] == target and not is_loopback(prev_entry["public_ip"]):
                dial_ip = "::1" if ":" in prev_entry["public_ip"] else "127.0.0.1"
            else:
                dial_ip = prev_entry["public_ip"]
            conn_addrs.append(rewrite_multiaddr(raw_ma, dial_ip, prev_entry["listen_port"]))

        proc = start_beskar_party(entry, conn_addrs)
        procs.append((entry, proc))

        wait_script = (
            f"for _ in $(seq 1 200); do [[ -s {shlex.quote(f'{remote_run_dir}/a{pid}')} ]] && "
            f"cat {shlex.quote(f'{remote_run_dir}/a{pid}')} && exit 0; sleep 0.05; done; exit 1"
        )
        addr_res = run_on_host(target, wait_script, ssh_opts, check=True, capture=True)
        known_peers.append((entry, addr_res.stdout.strip()))

    fail = 0
    for entry, proc in procs:
        _out, err = proc.communicate()
        if proc.returncode != 0:
            fail = 1
            print(f"Beskar party {entry['party_id']} failed (rc={proc.returncode}): {err.strip()}", file=sys.stderr)
    elapsed = time.monotonic() - t0

    local_point_dir = os.path.join(outdir, point)
    if os.path.exists(local_point_dir):
        shutil.rmtree(local_point_dir)
    os.makedirs(local_point_dir, exist_ok=True)

    for entry in entries:
        pid = entry["party_id"]
        for suffix, opt in (("csv", False), ("rss", True), ("err", True)):
            copy_from_host(
                entry["ssh_target"],
                f"{remote_run_dir}/party_{pid}.{suffix}",
                os.path.join(local_point_dir, f"party_{pid}.{suffix}"),
                ssh_opts,
                optional=opt,
            )

    meta = {
        "name": point,
        "protocol": "beskar",
        "param": 44,
        "n": n,
        "t": t_val,
        "reps": reps,
        "bandwidth_mbps": 0,
        "bw_model": "real",
        "online": "beskar",
        "profile": "balanced",
        "release": "leader",
        "K": k_val,
        "hosts": len(hosts),
        "multi_host": len(hosts) > 1,
    }
    with open(os.path.join(local_point_dir, "meta.json"), "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)
        fp.write("\n")

    if fail:
        append_manifest(outdir, point, reps, "FAILED", elapsed, "")
        raise SystemExit(1)

    append_manifest(outdir, point, reps, "OK", elapsed, "")
    log(f"beskar: {point} OK ({elapsed:.1f} s)")


def cmd_mithril(args):
    entries, hosts = parse_hosts_tsv(args.hosts)
    n = len(entries)
    cfg = parse_config_file(args.config) if args.config else {}
    param = int(args.param if args.param is not None else cfg.get("param", 65))
    n_star = int(args.n_star if args.n_star is not None else cfg.get("n_star", n))
    if n < 2 or n > n_star or n_star > 6:
        raise SystemExit(f"Mithril requires 2 <= n ({n}) <= n_star ({n_star}) <= 6")
    outdir = os.path.abspath(args.outdir or cfg.get("outdir") or "")
    if not outdir:
        raise SystemExit("--outdir is required")
    reps = int(args.reps if args.reps is not None else cfg.get("reps", 20))
    point = args.point or cfg.get("point") or f"mh_mithril_{param}_ns{n_star}_n{n}"
    remote_dir = args.remote_dir
    ssh_opts = args.ssh_opts
    bin_path = f"{remote_dir}/baselines/netbench"
    remote_run_dir = f"{remote_dir}/runs/{point}"

    def stage_host(host_info):
        target = host_info["ssh_target"]
        run_on_host(
            target,
            f"rm -rf {shlex.quote(remote_run_dir)} && mkdir -p {shlex.quote(remote_run_dir)}",
            ssh_opts,
        )
        lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "PIDS=()",
        ]
        for slot, pe in enumerate(host_info["parties"]):
            idx = pe["party_id"] - 1
            write_remote_text(
                target,
                f"{remote_run_dir}/peers_{idx}.conf",
                render_mithril_peers_conf(entries, idx),
                ssh_opts,
            )
            lines.extend([
                "CMD=()",
                "if command -v taskset >/dev/null 2>&1; then "
                f"CORE=$(python3 -c 'import os; a=sorted(os.sched_getaffinity(0)); print(a[{slot} % len(a)])'); "
                "CMD+=(taskset -c \"$CORE\"); fi",
                f"if [[ -x /usr/bin/time ]]; then CMD+=(/usr/bin/time -f \"%M\" -o {shlex.quote(f'{remote_run_dir}/party_{idx}.rss')}); fi",
                (
                    f"CMD+=({shlex.quote(bin_path)} -param={param} -n-star={n_star} -n={n} -id={idx} "
                    f"-config={shlex.quote(f'{remote_run_dir}/peers_{idx}.conf')} -delay-ms=0 "
                    f"-repeats={reps} -eval-csv={shlex.quote(f'{remote_run_dir}/party_{idx}.csv')})"
                ),
                f"nohup \"${{CMD[@]}}\" </dev/null >{shlex.quote(f'{remote_run_dir}/party_{idx}.out')} "
                f"2>{shlex.quote(f'{remote_run_dir}/party_{idx}.err')} &",
                "PIDS+=($!)",
            ])
        lines.extend([
            "FAIL=0",
            "for p in \"${PIDS[@]}\"; do wait \"$p\" || FAIL=1; done",
            "exit $FAIL",
        ])
        write_remote_text(target, f"{remote_run_dir}/launch.sh", "\n".join(lines) + "\n", ssh_opts, mode=0o755)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(hosts))) as pool:
        for fut in [pool.submit(stage_host, h) for h in hosts]:
            fut.result()

    log(f"mithril: starting {point} (ML-DSA-{param} ({n_star},{n}) reps={reps} hosts={len(hosts)})")
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(hosts))) as pool:
        futs = [
            pool.submit(exec_launch, h["ssh_target"], f"bash {shlex.quote(remote_run_dir + '/launch.sh')}", ssh_opts)
            for h in hosts
        ]
        rcs = [f.result().returncode for f in futs]
    elapsed = time.monotonic() - t0

    local_point_dir = os.path.join(outdir, point)
    if os.path.exists(local_point_dir):
        shutil.rmtree(local_point_dir)
    os.makedirs(local_point_dir, exist_ok=True)
    for entry in entries:
        idx = entry["party_id"] - 1
        for suffix, opt in (("csv", False), ("rss", True), ("err", True)):
            copy_from_host(
                entry["ssh_target"],
                f"{remote_run_dir}/party_{idx}.{suffix}",
                os.path.join(local_point_dir, f"party_{idx}.{suffix}"),
                ssh_opts,
                optional=opt,
            )

    meta = {
        "name": point,
        "protocol": "mithril",
        "param": param,
        "n": n,
        "n_star": n_star,
        "t": n - 1,
        "reps": reps,
        "bandwidth_mbps": 0,
        "bw_model": "real",
        "online": "mithril",
        "profile": "balanced",
        "release": "all",
        "K": 1,
        "hosts": len(hosts),
        "multi_host": len(hosts) > 1,
        "clock_note": probe_clock_note(hosts, ssh_opts),
    }
    with open(os.path.join(local_point_dir, "meta.json"), "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)
        fp.write("\n")

    if any(rc != 0 for rc in rcs):
        append_manifest(outdir, point, reps, "FAILED", elapsed, "")
        raise SystemExit(1)
    append_manifest(outdir, point, reps, "OK", elapsed, "")
    log(f"mithril: {point} OK ({elapsed:.1f} s)")


def cmd_aggregate(args):
    cmd = [sys.executable, os.path.join(SCRIPT_DIR, "aggregate.py"), args.out_csv]
    if args.rtt:
        cmd.extend(["--rtt", args.rtt])
    cmd.extend(args.result_dirs)
    raise SystemExit(subprocess.run(cmd).returncode)


def add_common_transport_args(sp):
    sp.add_argument("--remote-dir", default=os.environ.get("MH_REMOTE_DIR", DEFAULT_REMOTE_DIR))
    sp.add_argument("--ssh-opts", default=os.environ.get("MH_SSH_OPTS", DEFAULT_SSH_OPTS))


def add_sign_args(sp, is_quorus2):
    sp.add_argument("hosts", help="Path to hosts.tsv")
    sp.add_argument("config", nargs="?", default=None, help="Optional point config file (JSON or key=value)")
    sp.add_argument("--outdir", default=None, help="Output directory for point results and manifest.tsv")
    sp.add_argument("--point", default=None, help="Point name (subdirectory under outdir)")
    sp.add_argument("--param", type=int, choices=(44, 65, 87), default=None)
    sp.add_argument("--reps", type=int, default=None)
    if not is_quorus2:
        sp.add_argument("--online", choices=("abort", "a3", "b5"), default=None)
        sp.add_argument("--profile", choices=("balanced", "economy", "tail"), default=None)
        sp.add_argument("--r1-header", dest="r1_header", choices=("shared", "legacy"), default=None)
        sp.add_argument("--verify-kappa", dest="verify_kappa", type=int, default=None)
        sp.add_argument("--verify-levels", dest="verify_levels", type=int, default=None)
    sp.add_argument("--release", choices=("all", "leader"), default=None)
    sp.add_argument("-K", dest="K", type=int, default=None)
    sp.add_argument("-B", dest="B", type=int, default=None)
    sp.add_argument("--pool-name", dest="pool_name", default=None)
    sp.add_argument("--seed", type=int, default=None)
    sp.add_argument("--round-timeout-ms", dest="round_timeout_ms", type=int, default=None)
    sp.add_argument("--keep-sigs", action="store_true")
    sp.add_argument("--extra-arg", action="append", default=[])
    add_common_transport_args(sp)


def main():
    ap = argparse.ArgumentParser(description="Multi-host runner for Sieve and baselines")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_push = sub.add_parser("push", help="Copy source tarball, build Release, test, verify binary SHA-256")
    sp_push.add_argument("hosts", help="Path to hosts.tsv")
    sp_push.add_argument("tarball", help="Path to source .tar.gz")
    sp_push.add_argument("--cc", default="", help="Compiler override (default: gcc-13 if present, else gcc)")
    sp_push.add_argument("--march", default="x86-64-v4", help="Target ISA flag (default: x86-64-v4)")
    sp_push.add_argument("--jobs", type=int, default=0, help="Parallel build jobs (default: nproc)")
    sp_push.add_argument("--out", default="", help="Optional path to save binary SHA-256 report")
    sp_push.add_argument("--skip-tests", action="store_true")
    add_common_transport_args(sp_push)
    sp_push.set_defaults(func=cmd_push)

    sp_deal = sub.add_parser("deal", help="Run seeded trusted dealer on every host and keep owned bundles")
    sp_deal.add_argument("hosts", help="Path to hosts.tsv")
    sp_deal.add_argument("--param", type=int, choices=(44, 65, 87), required=True)
    sp_deal.add_argument("-n", type=int, default=None)
    sp_deal.add_argument("-t", type=int, default=None)
    sp_deal.add_argument("-K", dest="K", type=int, default=None)
    sp_deal.add_argument("--pool", type=int, default=None, help="Presignature pool count for sieve_dealer")
    sp_deal.add_argument("--reps", type=int, default=None, help="Compute pool size automatically for R requests")
    sp_deal.add_argument("--seed", type=int, required=True)
    sp_deal.add_argument("--d-w1", dest="d_w1", type=int, default=None)
    sp_deal.add_argument("--pool-name", dest="pool_name", default="")
    add_common_transport_args(sp_deal)
    sp_deal.set_defaults(func=cmd_deal)

    sp_rtt = sub.add_parser("rtt", help="Measure inter-host RTT matrix via TCP echo probe")
    sp_rtt.add_argument("hosts", help="Path to hosts.tsv")
    sp_rtt.add_argument("--samples", type=int, default=50)
    sp_rtt.add_argument("--warmup", type=int, default=2)
    sp_rtt.add_argument("--out", default="rtt_measured.csv")
    sp_rtt.add_argument("--detail", default="", help="Optional JSON path for per-pair min/median/p95/max")
    sp_rtt.add_argument("--port", type=int, default=0, help="Override echo probe port on all hosts")
    add_common_transport_args(sp_rtt)
    sp_rtt.set_defaults(func=cmd_rtt)

    sp_run = sub.add_parser("run", help="Run a multi-host Sieve signing point (WAN emulation off)")
    add_sign_args(sp_run, is_quorus2=False)
    sp_run.set_defaults(func=lambda a: run_sieve_or_q2(a, is_quorus2=False))

    sp_q2 = sub.add_parser("quorus2", help="Run a multi-host Quorus 2.0 signing point (WAN emulation off)")
    add_sign_args(sp_q2, is_quorus2=True)
    sp_q2.set_defaults(func=lambda a: run_sieve_or_q2(a, is_quorus2=True))

    sp_pb = sub.add_parser("push-baselines", help="Build static Go baselines locally and copy to hosts")
    sp_pb.add_argument("hosts", help="Path to hosts.tsv")
    sp_pb.add_argument("--only", choices=("all", "beskar", "mithril"), default="all")
    sp_pb.add_argument("--goamd64", default="v4")
    add_common_transport_args(sp_pb)
    sp_pb.set_defaults(func=cmd_push_baselines)

    sp_bk = sub.add_parser("beskar", help="Run a multi-host Beskar (ML-DSA-44) signing point")
    sp_bk.add_argument("hosts", help="Path to hosts.tsv")
    sp_bk.add_argument("config", nargs="?", default=None)
    sp_bk.add_argument("--outdir", default=None)
    sp_bk.add_argument("--point", default=None)
    sp_bk.add_argument("--reps", type=int, default=None)
    sp_bk.add_argument("-K", dest="K", type=int, default=None)
    add_common_transport_args(sp_bk)
    sp_bk.set_defaults(func=cmd_beskar)

    sp_mi = sub.add_parser("mithril", help="Run a multi-host Mithril signing point (2 <= n <= n* <= 6)")
    sp_mi.add_argument("hosts", help="Path to hosts.tsv")
    sp_mi.add_argument("config", nargs="?", default=None)
    sp_mi.add_argument("--outdir", default=None)
    sp_mi.add_argument("--point", default=None)
    sp_mi.add_argument("--param", type=int, choices=(44, 65, 87), default=None)
    sp_mi.add_argument("--n-star", dest="n_star", type=int, default=None)
    sp_mi.add_argument("--reps", type=int, default=None)
    add_common_transport_args(sp_mi)
    sp_mi.set_defaults(func=cmd_mithril)

    sp_agg = sub.add_parser("aggregate", help="Aggregate point directories into a wan_final_sign-format CSV")
    sp_agg.add_argument("out_csv", help="Output CSV path")
    sp_agg.add_argument("--rtt", default="", help="Optional measured RTT CSV to copy next to out_csv")
    sp_agg.add_argument("result_dirs", nargs="+")
    sp_agg.set_defaults(func=cmd_aggregate)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
