#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Minimal TCP echo probe for measuring inter-host RTT matrices.

Subcommands:
  serve   --bind <ip> --port <port> [--pidfile <path>]
  measure --samples <N> [--warmup <W>] [--timeout <sec>] <label=host:port>...
"""

import argparse
import json
import os
import signal
import socket
import statistics
import sys
import threading
import time


def handle_client(conn):
    try:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(30.0)
        while True:
            data = conn.recv(1)
            if not data:
                break
            conn.sendall(data)
    except OSError:
        pass
    finally:
        try:
            conn.close()
        except OSError:
            pass


def cmd_serve(args):
    family = socket.AF_INET6 if ":" in args.bind else socket.AF_INET
    srv = socket.socket(family, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.bind, args.port))
    srv.listen(64)
    srv.settimeout(0.5)

    stop = threading.Event()

    def on_sig(_signum, _frame):
        stop.set()

    signal.signal(signal.SIGTERM, on_sig)
    signal.signal(signal.SIGINT, on_sig)

    if args.pidfile:
        tmp = f"{args.pidfile}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as fp:
            fp.write(f"{os.getpid()}\n")
        os.replace(tmp, args.pidfile)

    try:
        while not stop.is_set():
            try:
                conn, _addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                if stop.is_set():
                    break
                raise
            t = threading.Thread(target=handle_client, args=(conn,), daemon=True)
            t.start()
    finally:
        try:
            srv.close()
        except OSError:
            pass
        if args.pidfile:
            try:
                os.unlink(args.pidfile)
            except OSError:
                pass


def parse_target(spec):
    if "=" not in spec:
        raise ValueError(f"target must be label=host:port, got {spec!r}")
    label, hp = spec.split("=", 1)
    if hp.startswith("["):
        end = hp.find("]")
        if end < 0 or end + 2 > len(hp) or hp[end + 1] != ":":
            raise ValueError(f"invalid IPv6 host:port {hp!r}")
        host = hp[1:end]
        port = int(hp[end + 2 :])
    else:
        host, port_s = hp.rsplit(":", 1)
        port = int(port_s)
    return label, host, port


def quantile(xs, p):
    ys = sorted(xs)
    pos = p * (len(ys) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ys) - 1)
    return ys[lo] + (pos - lo) * (ys[hi] - ys[lo])


def probe_one(host, port, samples, warmup, timeout_s):
    deadline = time.monotonic() + max(timeout_s, 3.0)
    sock = None
    last_err = None
    while time.monotonic() < deadline:
        try:
            sock = socket.create_connection((host, port), timeout=timeout_s)
            break
        except OSError as exc:
            last_err = exc
            time.sleep(0.05)
    if sock is None:
        raise RuntimeError(f"failed to connect to {host}:{port}: {last_err}")

    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(timeout_s)
        for _ in range(warmup):
            sock.sendall(b"p")
            got = sock.recv(1)
            if len(got) != 1:
                raise RuntimeError(f"short warmup reply from {host}:{port}")
        rtts_ms = []
        for _ in range(samples):
            t0 = time.perf_counter_ns()
            sock.sendall(b"p")
            got = sock.recv(1)
            t1 = time.perf_counter_ns()
            if len(got) != 1:
                raise RuntimeError(f"short reply from {host}:{port}")
            rtts_ms.append((t1 - t0) / 1e6)
    finally:
        try:
            sock.close()
        except OSError:
            pass

    return {
        "samples": len(rtts_ms),
        "median_ms": round(statistics.median(rtts_ms), 3),
        "min_ms": round(min(rtts_ms), 3),
        "p95_ms": round(quantile(rtts_ms, 0.95), 3),
        "max_ms": round(max(rtts_ms), 3),
    }


def cmd_measure(args):
    out = {}
    for spec in args.targets:
        label, host, port = parse_target(spec)
        out[label] = probe_one(host, port, args.samples, args.warmup, args.timeout)
    print(json.dumps(out, sort_keys=True))


def main():
    ap = argparse.ArgumentParser(description="TCP echo RTT probe")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_srv = sub.add_parser("serve", help="Run TCP echo server")
    sp_srv.add_argument("--bind", required=True)
    sp_srv.add_argument("--port", type=int, required=True)
    sp_srv.add_argument("--pidfile", default="")
    sp_srv.set_defaults(func=cmd_serve)

    sp_meas = sub.add_parser("measure", help="Measure RTTs to targets")
    sp_meas.add_argument("--samples", type=int, default=50)
    sp_meas.add_argument("--warmup", type=int, default=2)
    sp_meas.add_argument("--timeout", type=float, default=10.0)
    sp_meas.add_argument("targets", nargs="+")
    sp_meas.set_defaults(func=cmd_measure)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
