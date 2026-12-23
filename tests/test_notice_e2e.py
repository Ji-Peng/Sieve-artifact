#!/usr/bin/env python3
"""End-to-end abort-notice tests with real party processes and sockets.

Each scenario starts a dealer and n sieve_party processes on loopback; one
party may deviate through a test-only option. Checks, per scenario:
  invalid      invalid notices of every kind are ignored: all sign, nobody
               is noticed or blamed.
  flood        a party sends 20000 invalid notices ahead of every frame:
               the receivers' notice budget and read quotas keep their
               rounds within the deadlines; nobody honest is blamed, and
               B5 still outputs with the flooder's late slots as erasures
               (in abort mode a request may fail on the flooder's late
               frame, with notices only from honest parties).
  cascade      a wrong Round-2 share to one honest party: it aborts and
               gives notice; the others see NOTICED slots and abort without
               blaming it; no honest party is blamed by an honest party.
               A variant sends the notice after the frame that carries the
               erasure marker: the marker decides no slot, the notice does.
  withhold     a party withholds its Round-2 frame from one honest party:
               that party waits for its deadline, and its next message (its
               notices in abort mode, its data in B5/A3) still meets the
               chained deadlines of the parties that finished early. No
               honest party is blamed; robust modes still output.
  notice-b5/a3 a party sends valid notices to one (or every) party while it
               keeps sending data: decoding treats its slots as erasures
               and every honest party outputs.
  leader-cont  a corrupt leader withholds the release of wave 0 (status
               cont): the request completes in all-to-all wave 1, so the
               leader burns at most wave 0.
  leader-early a corrupt leader sends its status before Round 3: the status
               is read at the end of Round 4 only, after every non-leader
               sent its Round-3 share.
  late-request the leader sends cont to all but one party and withholds the
               status from it: that party ends the request at its Round-4
               deadline, and its request notice still reaches the others
               before the deadline of wave 1, Round 1; it is not blamed.
  skew         a party starts its first request past the skew bound: it
               refuses it without sending anything; no crash, and later
               requests sign.
  load         the cascade repeated over 1000 requests (round timeout
               100 ms), and 100 fault-free requests at the default 200 ms,
               with background CPU load on every core (only with
               SIEVE_RUN_LOAD_TESTS=1).
  overrun      with a single-wave budget, a withheld last frame (last
               round, or the leader status) makes one party wait for the
               request's last deadline; the enforced period keeps it on
               time for the next request (abort, abort with the journal,
               leader, B5), and a period one round short does not.
  a3-wave-start Mode A3 wave-start rule (clean wave starts wave 1 early;
               wrong share, withheld packet, or mismatched allocation map
               in wave 0 delays wave 1 Round 1 until the scheduled start,
               in both agreed and benchmark pacing; Mode B5 unchanged).

Usage: test_notice_e2e.py <build_dir> [plain|tls|load|a3-wave-start]
"""

import csv
import multiprocessing
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP = 77


def free_ports(n):
    socks, ports = [], []
    for _ in range(n):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        ports.append(s.getsockname()[1])
        socks.append(s)
    for s in socks:
        s.close()
    return ports


def min_period_ms(build, k, max_att, online, leader, round_ms, waves=None,
                  profile=None):
    """Shortest request period the parties accept, from the party binary
    itself (skew + (j_max + 1) rounds), so the bound has one definition."""
    cmd = [os.path.join(build, "sieve_party_44"), "--print-min-period",
           "--max-attempts", str(max_att),
           "--round-timeout-ms", str(round_ms)]
    if waves is not None:
        cmd += ["--waves", waves]
    elif profile is not None:
        cmd += ["--profile", profile]
    else:
        cmd += ["-K", str(k)]
    if online != "abort":
        cmd += ["--online", online]
    if leader:
        cmd += ["--leader-only-r3"]
    return int(subprocess.run(cmd, check=True, capture_output=True,
                              text=True).stdout.strip())


def run(build, name, n, t, k, reps, tls, online="abort", leader=False,
        extra=None, presigs=None, round_ms=200, timeout_s=600, seed=4242,
        max_att=None, period_ms=None, journal=False, waves=None,
        profile=None, agreed=True, wave_logs=None):
    """Run one scenario; return {party_id: (exit_code, rows, stderr)}.

    The harness is the requester: every party gets the same agreed input,
    request k starting at T_0 = base + k * period and owning pool
    positions [k M, (k+1) M) for its attempt budget M. All parties run on
    this host, so T_0 is on CLOCK_MONOTONIC (no clock conversion), and the
    harness picks the base only after every party has reported that its
    setup (including robust preprocessing) is complete.
    """
    if max_att is None:
        max_att = 3 * k
    if agreed and period_ms is None:
        period_ms = min_period_ms(build, k, max_att, online, leader,
                                  round_ms if round_ms is not None else 200,
                                  waves=waves, profile=profile)
    # Scratch files (including the start-time handshake files) go to the
    # local temporary directory: a network file system under the build
    # tree can delay when a party first sees the start-time file.
    work = tempfile.mkdtemp(prefix=f"ntc_{name}_",
                            dir=os.environ.get("SIEVE_TEST_TMPDIR"))
    try:
        cfg = os.path.join(work, "peers.conf")
        with open(cfg, "w") as f:
            for i, p in enumerate(free_ports(n)):
                f.write(f"{i + 1} 127.0.0.1 {p}\n")
        if presigs is None:
            presigs = max_att * reps
        subprocess.run([os.path.join(build, "sieve_dealer_44"), "-n", str(n),
                        "-t", str(t), "-K", str(presigs), "--config", cfg,
                        "--out-dir", work, "-q", "--seed", str(seed)],
                       check=True, stdout=subprocess.DEVNULL)
        if tls:
            subprocess.run([os.path.join(ROOT, "scripts", "gen_test_pki.sh"),
                            "-n", str(n), "--out-dir",
                            os.path.join(work, "pki")],
                           check=True, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
        procs = {}
        base_files = {}
        for pid in range(1, n + 1):
            args = list((extra or {}).get(pid, []))
            shift = 0
            for a in list(args):
                # "T0SHIFT:<ms>": this party's own, shifted view of T_0.
                if a.startswith("T0SHIFT:"):
                    shift = int(a.split(":")[1])
                    args.remove(a)
            base_files[pid] = (os.path.join(work, f"t0base.{shift}"), shift)
            cmd = [os.path.join(build, "sieve_party_44"), "--insecure-plaintext", "--id", str(pid),
                   "--config", cfg,
                   "--bundle", os.path.join(work, f"party_{pid}.bin"),
                   "--pk", os.path.join(work, "pk.bin"),
                   "--repeats", str(reps), "-q",
                   "--max-attempts", str(max_att),
                   "--log", os.path.join(work, f"party_{pid}.csv"),
                   "--seed", str(seed + pid)]
            if waves is not None:
                cmd += ["--waves", waves]
            elif profile is not None:
                cmd += ["--profile", profile]
            else:
                cmd += ["-K", str(k)]
            if agreed:
                cmd += ["--t0-clock", "mono",
                        "--t0-base-file", base_files[pid][0],
                        "--t0-period-ms", str(period_ms)]
            if wave_logs is not None:
                cmd += ["--test-wave-log",
                        os.path.join(work, f"wave_{pid}.csv")]
            if journal:
                cmd += ["--journal", os.path.join(work, f"party_{pid}.jrn"), "--journal-first-use"]
            else:
                cmd += ["--bench-reuse-pool"]
            if round_ms is not None:
                cmd += ["--round-timeout-ms", str(round_ms)]
            if online != "abort":
                cmd += ["--online", online, "--replenish", "-B", "8"]
            if leader:
                cmd += ["--leader-only-r3"]
            if tls:
                pki = os.path.join(work, "pki")
                cmd += ["--tls", "--tls-ca", os.path.join(pki, "ca.crt"),
                        "--tls-peers", os.path.join(pki, "tls_peers.conf"),
                        "--tls-cert", os.path.join(pki, f"party_{pid}.crt"),
                        "--tls-key", os.path.join(pki, f"party_{pid}.key")]
            cmd += args
            err = open(os.path.join(work, f"party_{pid}.err"), "w")
            procs[pid] = (subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                           stderr=err), err)
        if agreed:
            # Readiness handshake: T_0 of request 0 only after every party
            # is set up (a party that exits early ends the wait).
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                ready = all(
                    os.path.exists(f"{base_files[p][0]}.ready.{p}")
                    for p in procs)
                if ready or any(
                        q.poll() is not None for q, _ in procs.values()):
                    break
                time.sleep(0.005)
            base = time.monotonic_ns() + START_MARGIN_MS * 1000000
            for path, shift in set(base_files.values()):
                with open(path + ".tmp", "w") as f:
                    f.write(f"{base + shift * 1000000}\n")
                os.replace(path + ".tmp", path)
        out = {}
        for pid, (p, err) in procs.items():
            try:
                code = p.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                for q, _ in procs.values():
                    q.kill()
                raise SystemExit(f"{name}: party {pid} timed out")
            err.close()
            rows = []
            path = os.path.join(work, f"party_{pid}.csv")
            if os.path.exists(path):
                with open(path, newline="") as f:
                    rows = list(csv.DictReader(f))
            if wave_logs is not None:
                wrows = []
                wpath = os.path.join(work, f"wave_{pid}.csv")
                if os.path.exists(wpath):
                    with open(wpath, newline="") as f:
                        wrows = list(csv.DictReader(f))
                wave_logs[pid] = wrows
            with open(os.path.join(work, f"party_{pid}.err")) as f:
                out[pid] = (code, rows, f.read())
        return out
    finally:
        shutil.rmtree(work, ignore_errors=True)


def ids(field):
    return {int(x) for x in field.split(";") if x}


# Lead time between the readiness handshake and T_0 of request 0. It must
# cover a party's wake-up and its read of the start-time file on a loaded
# host; a party that reads the start time too late refuses its requests
# (admission cutoff), and its peers then correctly blame it.
START_MARGIN_MS = 1000


def check(cond, name, msg, res=None):
    if not cond:
        detail = ""
        if res is not None:
            for pid, (code, rows, err) in sorted(res.items()):
                detail += f"\n  party {pid}: exit {code}, rows {len(rows)}"
                for r in rows[:4]:
                    detail += (f"\n    sig {r['sig_idx']}: {r['outcome']} "
                               f"batches {r['batches']} blamed "
                               f"{{{r['blamed_ids']}}} noticed "
                               f"{{{r['noticed_ids']}}} note "
                               f"{r.get('note', '')!r}")
                lines = err.splitlines()
                # Refusals and clock warnings explain a silent party; keep
                # the first few even when the tail is all later requests.
                cause = [ln for ln in lines[:-4]
                         if "refused" in ln or "no start time" in ln
                         or "clock moved" in ln][:4]
                detail += "\n    " + "\n    ".join(cause + lines[-4:])
        raise SystemExit(f"{name}: FAIL: {msg}{detail}")


def common(name, res, n, reps, corrupt, expect_exit=None):
    honest = [p for p in range(1, n + 1) if p not in corrupt]
    for pid in honest:
        code, rows, _ = res[pid]
        check(code in (0, 3), name, f"party {pid} exit {code}", res)
        if expect_exit is not None:
            check(code == expect_exit, name,
                  f"party {pid} exit {code}, expected {expect_exit}", res)
        check(len(rows) == reps, name, f"party {pid} wrote {len(rows)} rows",
              res)
        for r in rows:
            check("clock-step" not in r["note"], name,
                  f"party {pid} saw a clock step: {r['note']}", res)
            bad = ids(r["blamed_ids"]) & set(honest)
            check(not bad, name,
                  f"party {pid} blamed honest {sorted(bad)} in request "
                  f"{r['sig_idx']}", res)
    print(f"{name}: OK")
    return honest


def scenario_invalid(build, tls):
    name = "invalid" + ("-tls" if tls else "")
    res = run(build, name, 4, 1, 9, 4, tls,
              extra={4: ["--test-invalid-notices"]})
    common(name, res, 4, 4, set(), expect_exit=0)
    for pid in range(1, 5):
        for r in res[pid][1]:
            check(r["outcome"] == "sig" and not r["noticed_ids"] and
                  not r["blamed_ids"], name, f"party {pid} row {r}", res)


def scenario_flood(build, online, tls=False):
    name = f"flood-{online}" + ("-tls" if tls else "")
    reps = 2 if online == "abort" else 1
    res = run(build, name, 4, 1, 9, reps, tls, online=online,
              extra={4: ["--test-flood", "20000"]})
    common(name, res, 4, reps, {4})
    # Under host load the flooder's own frame can miss its deadline behind
    # its notices; honest parties then blame the flooder and give notice,
    # so in abort mode notices from honest parties are allowed on failed
    # requests. B5 must still output without any notice.
    for pid in range(1, 4):
        for r in res[pid][1]:
            if online == "abort":
                noticed = set(filter(None, r["noticed_ids"].split(";")))
                ok = not noticed or (r["outcome"] == "bot" and
                                     noticed <= {"1", "2", "3"})
            else:
                ok = not r["noticed_ids"] and r["outcome"] == "sig"
            check(ok, name, f"party {pid} row {r}", res)


def scenario_skew(build):
    """A party starts its first request past the skew bound: it refuses
    the request (sending nothing), no claim is made about that request,
    nobody crashes, and the next requests sign."""
    name = "skew"
    res = run(build, name, 4, 1, 9, 3, False,
              extra={2: ["--test-start-delay-ms", "400"]})
    for pid in range(1, 5):
        code, rows, _ = res[pid]
        check(code == 3 and len(rows) == 3, name, f"party {pid}", res)
        check(rows[0]["outcome"] == "bot", name, f"party {pid} row 0", res)
        for r in rows[1:]:
            check(r["outcome"] == "sig", name, f"party {pid} row {r}", res)
    print(f"{name}: OK")


def scenario_saturation(build):
    """Fault-free requests under CPU saturation with the default round
    budget: rounds stay within their deadlines, so nobody is blamed."""
    name = "load-saturation"
    # The default round timeout on loopback (200 ms).
    res = run(build, name, 4, 1, 3, 100, False, round_ms=200, max_att=6,
              timeout_s=3600)
    # Exit status 3 is expected: some requests exhaust their budget.
    common(name, res, 4, 100, set())
    for pid in range(1, 5):
        for r in res[pid][1]:
            # A request may exhaust its two-wave budget (all attempts
            # rejected); that ends it without blame or notice.
            check(not r["blamed_ids"] and not r["noticed_ids"], name,
                  f"party {pid} row {r}", res)


def scenario_view_shift(build, tls, what, online="abort"):
    """A corrupt party runs with its own view of the request input (T_0
    shifted by 50 ms, or the allocation shifted by one position). It
    cannot change any other party's view: honest parties keep their
    common T_0, labels and pids and blame only the deviating party."""
    name = f"shift-{what}-{online}" + ("-tls" if tls else "")
    arg = (["T0SHIFT:50"] if what == "t0"
           else ["--test-alloc-shift", "1"])
    n = 4
    wlogs = {}
    res = run(build, name, n, 1, 9, 3, tls, online=online,
              extra={n: arg}, presigs=27 * 3 + 1, wave_logs=wlogs)
    honest = common(name, res, n, 3, {n})
    if what == "t0":
        # T_0 is bound into the request identifier: the same pids under
        # another T_0 are another request, which no honest party joins.
        sids = {}
        for pid in honest:
            for r in wlogs[pid]:
                sids.setdefault(int(r["sig_idx"]), set()).add(r["sid_hex"])
        check(sids and all(len(v) == 1 for v in sids.values()), name,
              f"honest parties disagree on the request id: {sids}", res)
        shifted = [r for r in wlogs[n] if int(r["sig_idx"]) in sids]
        check(len(shifted) > 0, name, "shifted party ran no request", res)
        for r in shifted:
            mine = bytes.fromhex(r["sid_hex"])
            theirs = bytes.fromhex(next(iter(sids[int(r["sig_idx"])])))
            check(mine[:13] == theirs[:13] and mine != theirs, name,
                  f"request {r['sig_idx']}: same pids and another T_0 "
                  f"must give another request id", res)
        for pid in honest:
            for r in res[pid][1]:
                check(n in ids(r["blamed_ids"]), name,
                      f"party {pid} did not blame the shifted party: {r}",
                      res)
    for pid in honest:
        for r in res[pid][1]:
            check(int(r["batches"]) >= 1, name,
                  f"honest party {pid} refused: {r}", res)
            if online != "abort":
                check(r["outcome"] == "sig", name,
                      f"robust party {pid} gave no output: {r}", res)


def scenario_bad_frame(build, tls, kind, online="abort"):
    """A corrupt party sends a frame with an unknown round id before
    every request (dropped unread: everybody signs), or also a frame
    longer than any of the service (refused on its header, which ends
    that peer's stream at the receiver: only it is blamed)."""
    name = f"bad-frame-{kind}-{online}" + ("-tls" if tls else "")
    res = run(build, name, 4, 1, 9, 3, tls, online=online,
              extra={4: ["--test-bad-frame", str(kind)]})
    honest = common(name, res, 4, 3, {4})
    for pid in honest:
        rows = res[pid][1]
        for r in (rows if kind != 2 else rows[:1]):
            check(r["outcome"] == "sig" and not r["blamed_ids"], name,
                  f"party {pid} row {r}", res)
        for r in rows:
            check(int(r["batches"]) >= 1, name, f"party {pid} refused", res)


def scenario_stop_reading(build, tls):
    """A corrupt party keeps its connections open but stops reading and
    sending. Honest rounds end at their deadlines without waiting for it,
    every request starts on time (none is refused), and only it is
    blamed."""
    name = "stop-reading" + ("-tls" if tls else "")
    res = run(build, name, 4, 1, 9, 5, tls,
              extra={4: ["--test-stop-reading"]})
    honest = common(name, res, 4, 5, {4})
    for pid in honest:
        for r in res[pid][1]:
            check(int(r["batches"]) == 1 and r["outcome"] == "bot" and
                  ids(r["blamed_ids"]) == {4}, name,
                  f"party {pid} row {r}", res)


def scenario_overrun(build, online, leader=False, journal=False,
                     below=False):
    """A corrupt party withholds the last frame of every request from one
    honest victim (its last-round frame, or the leader's status), with a
    single-wave budget, so the victim waits until the request's last
    deadline D(j_max). At the enforced period (skew + (j_max + 1) rounds)
    the victim still starts every later request: nobody refuses one, and
    no honest party blames an honest one; with the reservation journal
    too. Below the bound (`below`: period j_max rounds, check disabled)
    the victim refuses the next requests, which shows the bound is what
    keeps it on time."""
    n, t = (5, 2) if leader else (4, 1)
    victim = 3 if leader else 2
    last = 5 if online == "b5" else 3
    k = 9
    extra = ({1: ["--test-withhold-status", str(victim)]} if leader
             else {n: ["--test-withhold", f"{last}:{victim}"]})
    name = (f"overrun-{online}" + ("-leader" if leader else "") +
            ("-journal" if journal else "") + ("-below" if below else ""))
    period = None
    if below:
        j_max = (5 if online == "b5" else 3) + (1 if leader else 0)
        period = j_max * 200
        for p in range(1, n + 1):
            extra.setdefault(p, []).append("--test-period-unchecked")
    res = run(build, name, n, t, k, 4, False, online=online, leader=leader,
              max_att=k, extra=extra, journal=journal, period_ms=period)
    corrupt = {1} if leader else {n}
    if below:
        late = [r for r in res[victim][1] if r["note"] == "late-start"]
        check(late, name, "the victim never started late", res)
        print(f"{name}: OK (victim refused {len(late)} of 3 later "
              "requests)")
        return
    honest = common(name, res, n, 4, corrupt)
    for pid in honest:
        for r in res[pid][1]:
            check(int(r["batches"]) == 1 and r["note"] == "", name,
                  f"party {pid} refused request {r['sig_idx']}", res)


def scenario_cascade(build, tls, reps=4, k=3, load=False, late=False):
    name = ("load-cascade" if load else "cascade") + ("-tls" if tls else "")
    extra = {4: ["--test-corrupt", "2:2"]}
    if late:
        name += "-marker-first"
        # Only attempt 0 aborts at party 2, so its Round-3 frame exists
        # and carries the marker, followed by the notice.
        extra = {4: ["--test-corrupt", "2:2:1"],
                 2: ["--test-notice-after-frame"]}
    res = run(build, name, 4, 1, k, reps, tls, extra=extra,
              max_att=k if load else None,
              round_ms=100 if load else 200, timeout_s=3600)
    common(name, res, 4, reps, {4}, expect_exit=3)
    for pid in (1, 3):
        for r in res[pid][1]:
            # Under load the corrupt party's own frames may miss a
            # deadline first; the request then ends without the notice,
            # with only the corrupt party blamed (checked above).
            check(r["outcome"] == "bot" and
                  (2 in ids(r["noticed_ids"]) or
                   (load and ids(r["blamed_ids"]) == {4})),
                  name, f"party {pid} did not see the notice: {r}", res)
    for r in res[2][1]:
        check(r["outcome"] == "bot", name, f"party 2 row {r}", res)


def scenario_withhold(build, tls, online):
    n, t = (5, 1) if online == "a3" else (4, 1)
    name = f"withhold-{online}" + ("-tls" if tls else "")
    reps = 3 if online == "abort" else 2
    res = run(build, name, n, t, 9, reps, tls, online=online,
              extra={n: ["--test-withhold", f"2:2"]})
    honest = common(name, res, n, reps, {n})
    for r in res[2][1]:
        check(n in ids(r["blamed_ids"]), name,
              f"party 2 did not blame the withholding party: {r}", res)
    if online == "abort":
        for pid in honest:
            if pid != 2:
                for r in res[pid][1]:
                    check(r["outcome"] == "bot" and
                          2 in ids(r["noticed_ids"]), name,
                          f"party {pid} row {r}", res)
    else:
        for pid in honest:
            for r in res[pid][1]:
                check(r["outcome"] == "sig", name,
                      f"robust party {pid} gave no output: {r}", res)


def scenario_notice(build, online, target):
    n, t = (5, 1) if online == "a3" else (4, 1)
    name = f"notice-{online}-to{target}"
    first = 3 if online == "b5" else 2
    res = run(build, name, n, t, 9, 2, False, online=online,
              extra={n: ["--test-notice", f"{first}:{target}"]})
    honest = common(name, res, n, 2, {n}, expect_exit=0)
    for pid in honest:
        for r in res[pid][1]:
            check(r["outcome"] == "sig", name, f"party {pid} row {r}", res)
            if target in (0, pid):
                check(n in ids(r["noticed_ids"]), name,
                      f"party {pid} did not record the notice: {r}", res)


def scenario_leader_cont(build, tls):
    name = "leader-cont" + ("-tls" if tls else "")
    k = 9
    # A budget of four waves: the corrupt leader burns wave 0, and the
    # request must still find an accepting all-to-all wave.
    res = run(build, name, 5, 2, k, 4, tls, leader=True, max_att=4 * k,
              extra={1: ["--test-leader-cont"]})
    common(name, res, 5, 4, {1}, expect_exit=0)
    for pid in range(2, 6):
        for r in res[pid][1]:
            waves = int(r["batches"])
            check(r["outcome"] == "sig" and waves >= 2 and
                  int(r["fallback_waves"]) == waves - 1 and
                  int(r["attempts"]) == k * waves, name,
                  f"party {pid} row {r}", res)


def scenario_leader_early(build, tls=False):
    name = "leader-early" + ("-tls" if tls else "")
    res = run(build, name, 5, 2, 9, 5, tls, leader=True,
              extra={1: ["--test-leader-early-status"]})
    common(name, res, 5, 5, {1}, expect_exit=0)
    for pid in range(2, 6):
        for r in res[pid][1]:
            check(r["outcome"] == "top" and not r["blamed_ids"], name,
                  f"party {pid} row {r}", res)
    sigs = [r for r in res[1][1] if r["outcome"] == "sig"]
    check(sigs, name, "the leader never received every Round-3 share", res)


def scenario_late_request(build, tls):
    name = "late-request" + ("-tls" if tls else "")
    reps = 3
    res = run(build, name, 5, 2, 9, reps, tls, leader=True,
              extra={1: ["--test-leader-cont", "--test-withhold-status",
                         "3"]})
    common(name, res, 5, reps, {1})
    for r3 in res[3][1]:
        check(r3["outcome"] == "bot" and ids(r3["blamed_ids"]) <= {1},
              name, f"party 3 row {r3}", res)
    for pid in (2, 4, 5):
        for r in res[pid][1]:
            check(int(r["batches"]) == 2 and 3 in ids(r["noticed_ids"]),
                  name, f"party {pid} missed the late request notice: {r}",
                  res)


def check_wave1_timing(name, res, wave_logs, wait_pids, early_pids):
    """Verify wave-1 Round-1 send timestamps against scheduled start D(3)."""
    for pid in wait_pids:
        w1 = [r for r in wave_logs[pid] if int(r["wave_idx"]) == 1]
        check(len(w1) > 0, name, f"party {pid} never entered wave 1", res)
        for r in w1:
            send_ns = int(r["send_ns"])
            sched_ns = int(r["sched_start_ns"])
            check(int(r["prev_dirty"]) == 1, name,
                  f"party {pid} sig {r['sig_idx']} expected prev_dirty=1",
                  res)
            check(send_ns >= sched_ns, name,
                  f"party {pid} sig {r['sig_idx']} sent wave 1 R1 early: "
                  f"{(send_ns - sched_ns) / 1e6:.3f} ms before D(3)", res)
    for pid in early_pids:
        w1 = [r for r in wave_logs[pid] if int(r["wave_idx"]) == 1]
        check(len(w1) > 0, name, f"party {pid} never entered wave 1", res)
        for r in w1:
            send_ns = int(r["send_ns"])
            sched_ns = int(r["sched_start_ns"])
            t0_ns = int(r["chain_t0_ns"])
            check(send_ns < sched_ns, name,
                  f"party {pid} sig {r['sig_idx']} waited until D(3): "
                  f"{(send_ns - t0_ns) / 1e6:.3f} ms vs "
                  f"{(sched_ns - t0_ns) / 1e6:.3f} ms", res)


def check_sid_decode(name, res, wave_logs, pids, max_att, prof_idx):
    """Verify each agreed 256-bit request identifier decodes injectively
    to (alloc_start, M_cap, profile_idx) and carries fresh bits."""
    by_sig = {}
    for pid in pids:
        check(len(wave_logs[pid]) > 0, name, f"party {pid} empty wave log",
              res)
        for r in wave_logs[pid]:
            sid = bytes.fromhex(r["sid_hex"])
            check(len(sid) == 32, name, f"party {pid} sid len {len(sid)}",
                  res)
            start, m_cap, pidx = struct.unpack("<QIB", sid[:13])
            sig_idx = int(r["sig_idx"])
            check(start == sig_idx * max_att, name,
                  f"party {pid} sig {sig_idx}: decoded start {start} != "
                  f"{sig_idx * max_att}", res)
            check(m_cap == max_att, name,
                  f"party {pid} sig {sig_idx}: decoded M_cap {m_cap} != "
                  f"{max_att}", res)
            check(pidx == prof_idx, name,
                  f"party {pid} sig {sig_idx}: decoded profile {pidx} != "
                  f"{prof_idx}", res)
            if sig_idx in by_sig:
                check(by_sig[sig_idx] == sid, name,
                      f"party {pid} sig {sig_idx}: sid mismatch", res)
            else:
                by_sig[sig_idx] = sid
    check(len(set(by_sig.values())) == len(by_sig), name,
          "agreed request identifiers were not distinct across requests",
          res)


def scenario_a3_wave_start(build):
    """Mode A3 wave-start rule and fixed-width request identifier:
    - Agreed Mode A3 refuses custom profiles not in the built-in table.
    - Agreed request identifiers decode injectively to (start, M_cap,
      profile_idx).
    - Fault-free wave 0 starts wave 1 early (well before D(3)).
    - A wrong share or withheld packet in wave 0 delays wave 1 Round 1
      until at least D(3) at every honest party that observed the fault.
    - A peer with a mismatched built-in profile or M_cap derives a
      different sid, is blamed in wave 0, and triggers the delay.
    - Mode B5 keeps unconditional early wave starts.
    """
    reps = 6
    round_ms = 120
    # Built-in economy profile for ML-DSA-44: waves (3, 9), index 1.
    prof_economy = 1
    prof_tail = 2

    # 0. Agreed Mode A3 must refuse custom --waves / -K not in the table.
    for tag, bad_args in (("custom-waves", ["--waves", "1,9"]),
                          ("custom-k", ["-K", "3"])):
        name = f"a3-refuse-{tag}"
        p = subprocess.run(
            [os.path.join(build, "sieve_party_44"), "--insecure-plaintext", "--id", "1",
             "--config", "/nonexistent", "--bundle", "/nonexistent",
             "--bench-reuse-pool", "--online", "a3",
             "--t0-base", "1000000000", "--t0-period-ms", "1000"] +
            bad_args, capture_output=True, text=True)
        check(p.returncode != 0 and "built-in" in p.stderr, name,
              f"expected refusal, got rc={p.returncode}, err={p.stderr!r}")
        print(f"{name}: OK")

    # 1. Fault-free Mode A3 (agreed): wave 1 starts early, sid decodes.
    name = "a3-wave-start-clean-agreed"
    wlogs = {}
    res = run(build, name, 5, 1, 9, reps, False, online="a3",
              profile="economy", max_att=12, round_ms=round_ms,
              wave_logs=wlogs)
    honest = common(name, res, 5, reps, set())
    for pid in honest:
        for r in res[pid][1]:
            check(not r["blamed_ids"] and not r["noticed_ids"], name,
                  f"party {pid} row {r}", res)
    check_sid_decode(name, res, wlogs, honest, 12, prof_economy)
    check_wave1_timing(name, res, wlogs, [], honest)

    # 2. Wrong share to all honest peers in wave 0 (agreed): all honest
    # parties wait until D(3) before sending wave 1 Round 1.
    name = "a3-wave-start-corrupt-all-agreed"
    wlogs = {}
    res = run(build, name, 5, 1, 9, reps, False, online="a3",
              profile="economy", max_att=12, round_ms=round_ms,
              extra={5: ["--test-corrupt", "2:0"]}, wave_logs=wlogs)
    honest = common(name, res, 5, reps, {5})
    for pid in honest:
        for r in res[pid][1]:
            check(ids(r["blamed_ids"]) == {5}, name,
                  f"party {pid} blamed {r['blamed_ids']}", res)
    check_sid_decode(name, res, wlogs, honest, 12, prof_economy)
    check_wave1_timing(name, res, wlogs, honest, [])

    # 3. Wrong share to one honest peer only (party 2, agreed): party 2
    # waits until D(3), while clean peers 1, 3, 4 still start wave 1 early.
    name = "a3-wave-start-corrupt-one-agreed"
    wlogs = {}
    res = run(build, name, 5, 1, 9, reps, False, online="a3",
              profile="economy", max_att=12, round_ms=round_ms,
              extra={5: ["--test-corrupt", "2:2"]}, wave_logs=wlogs)
    common(name, res, 5, reps, {5})
    check_sid_decode(name, res, wlogs, [1, 2, 3, 4], 12, prof_economy)
    check_wave1_timing(name, res, wlogs, [2], [1, 3, 4])

    # 4. Withheld Round-2 packet to all honest peers (agreed): wave 0
    # finishes shortly after D(2), then honest parties wait until D(3).
    name = "a3-wave-start-withhold-agreed"
    wlogs = {}
    res = run(build, name, 5, 1, 9, reps, False, online="a3",
              profile="economy", max_att=12, round_ms=round_ms,
              extra={5: ["--test-withhold", "2:0"]}, wave_logs=wlogs)
    honest = common(name, res, 5, reps, {5})
    for pid in honest:
        for r in res[pid][1]:
            check(ids(r["blamed_ids"]) == {5}, name,
                  f"party {pid} blamed {r['blamed_ids']}", res)
    check_sid_decode(name, res, wlogs, honest, 12, prof_economy)
    check_wave1_timing(name, res, wlogs, honest, [])

    # 5. Benchmark pacing (no --t0-base): fault-free starts early, wrong
    # share waits until D(3).
    name = "a3-wave-start-clean-bench"
    wlogs = {}
    res = run(build, name, 5, 1, 9, reps, False, online="a3",
              profile="economy", max_att=12, round_ms=round_ms,
              agreed=False, wave_logs=wlogs)
    honest = common(name, res, 5, reps, set())
    check_wave1_timing(name, res, wlogs, [], honest)

    name = "a3-wave-start-corrupt-bench"
    wlogs = {}
    res = run(build, name, 5, 1, 9, reps, False, online="a3",
              profile="economy", max_att=12, round_ms=round_ms,
              agreed=False, extra={5: ["--test-corrupt", "2:0"]},
              wave_logs=wlogs)
    honest = common(name, res, 5, reps, {5})
    check_wave1_timing(name, res, wlogs, honest, [])

    # 6. Fixed-width sid binding (agreed): differing built-in profile
    # (tail vs economy) or M_cap (11 vs 12) yields distinct decodable
    # sids, causes a tag mismatch in wave 0, blames party 5, and delays
    # wave 1.
    name = "a3-sid-bind-profile"
    wlogs = {}
    res = run(build, name, 5, 1, 9, reps, False, online="a3",
              profile="economy", max_att=12, round_ms=round_ms,
              extra={5: ["--profile", "tail"]}, wave_logs=wlogs)
    honest = common(name, res, 5, reps, {5})
    for pid in honest:
        for r in res[pid][1]:
            check(ids(r["blamed_ids"]) == {5}, name,
                  f"party {pid} did not blame mismatched profile: {r}",
                  res)
    check_sid_decode(name, res, wlogs, honest, 12, prof_economy)
    check_sid_decode(name, res, wlogs, [5], 12, prof_tail)
    check_wave1_timing(name, res, wlogs, honest, [])

    name = "a3-sid-bind-max-attempts"
    wlogs = {}
    # 6 * 12 = 72 and 6 * 11 = 66 both need 9 prep batches of B = 8.
    res = run(build, name, 5, 1, 9, reps, False, online="a3",
              profile="economy", max_att=12, round_ms=round_ms,
              extra={5: ["--max-attempts", "11"]}, wave_logs=wlogs)
    honest = common(name, res, 5, reps, {5})
    for pid in honest:
        # Request 0 has alloc_start == 0 and profile == economy at every
        # party, so only M_cap distinguishes party 5's sid.
        check(ids(res[pid][1][0]["blamed_ids"]) == {5}, name,
              f"party {pid} did not blame mismatched M_cap on req 0", res)
    check_sid_decode(name, res, wlogs, honest, 12, prof_economy)
    check_sid_decode(name, res, wlogs, [5], 11, prof_economy)
    check_wave1_timing(name, res, wlogs, honest, [])

    # 7. Mode B5 control: wrong share in wave 0 still starts wave 1 early.
    name = "b5-wave-start-unchanged"
    wlogs = {}
    res = run(build, name, 4, 1, 9, reps, False, online="b5",
              profile="economy", max_att=12, round_ms=round_ms,
              extra={4: ["--test-corrupt", "2:0"]}, wave_logs=wlogs)
    honest = common(name, res, 4, reps, {4})
    check_sid_decode(name, res, wlogs, honest, 12, prof_economy)
    check_wave1_timing(name, res, wlogs, [], honest)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    build = os.path.abspath(sys.argv[1])
    mode = sys.argv[2] if len(sys.argv) > 2 else "plain"
    if mode == "admission-cutoff":
        # The cutoff applies to Mode A3 only.
        res = run(build, "admission-cutoff", 5, 1, 3, 1, False,
                  online="a3", profile="economy", round_ms=200,
                  extra={1: [f"T0SHIFT:{10 - START_MARGIN_MS}"]})
        check("admission cutoff reached" in res[1][2],
              "admission-cutoff", "late input was accepted", res)
        check(res[1][1] and res[1][1][0]["note"] == "setup-late",
              "admission-cutoff", "late input was not refused", res)
        for online, n in (("abort", 3), ("b5", 4)):
            res = run(build, f"admission-cutoff-{online}", n, 1, 3, 1,
                      False, online=online, round_ms=200,
                      extra={1: [f"T0SHIFT:{10 - START_MARGIN_MS}"]})
            check("admission cutoff reached" not in res[1][2],
                  f"admission-cutoff-{online}",
                  "the cutoff applied outside Mode A3", res)
        print("test_admission_cutoff: PASS")
        return 0
    if mode == "a3-wave-start":
        scenario_a3_wave_start(build)
        print("test_a3_wave_start: PASS")
        return 0
    if mode == "load":
        if os.environ.get("SIEVE_RUN_LOAD_TESTS") != "1":
            print("load test skipped (set SIEVE_RUN_LOAD_TESTS=1)")
            return SKIP
        # One busy loop per CPU as background load (nice 10: the deadline
        # bound assumes the service's own compute stays within c_max, which
        # equal-priority overload of every core cannot provide).
        hogs = [subprocess.Popen(["nice", "-n", "10", "sh", "-c",
                                  "while :; do :; done"])
                for _ in range(multiprocessing.cpu_count())]
        try:
            scenario_cascade(build, False, reps=1000, k=1, load=True)
            scenario_saturation(build)
        finally:
            for h in hogs:
                h.kill()
        return 0
    tls = (mode == "tls")
    scenario_cascade(build, tls)
    scenario_withhold(build, tls, "abort")
    scenario_late_request(build, tls)
    scenario_view_shift(build, tls, "t0")
    scenario_view_shift(build, tls, "alloc")
    scenario_bad_frame(build, tls, 2)
    scenario_stop_reading(build, tls)
    if tls:
        scenario_invalid(build, tls)
        scenario_cascade(build, True, late=True)
        scenario_flood(build, "abort", tls=True)
        scenario_leader_early(build, tls=True)
        scenario_withhold(build, True, "b5")
        print("test_notice_e2e: PASS")
        return 0
    scenario_view_shift(build, False, "t0", online="b5")
    scenario_overrun(build, "abort")
    scenario_overrun(build, "abort", journal=True)
    scenario_overrun(build, "abort", leader=True)
    scenario_overrun(build, "b5")
    scenario_overrun(build, "abort", below=True)
    scenario_bad_frame(build, False, 1)
    # A frame tagged as preprocessing: robust preprocessing runs before
    # the schedule, so inside it such a frame is skipped.
    scenario_bad_frame(build, False, 3, online="b5")
    scenario_cascade(build, False, late=True)
    scenario_invalid(build, False)
    scenario_skew(build)
    scenario_flood(build, "abort")
    scenario_flood(build, "b5")
    scenario_leader_cont(build, False)
    scenario_leader_early(build)
    scenario_withhold(build, False, "b5")
    scenario_withhold(build, False, "a3")
    scenario_notice(build, "b5", 2)
    scenario_notice(build, "a3", 0)
    print("test_notice_e2e: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
