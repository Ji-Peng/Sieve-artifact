#!/usr/bin/env python3
"""
Standalone reference implementation of NIST FIPS 204 Algorithm 3 (ML-DSA.Verify)
for ML-DSA-44, ML-DSA-65, and ML-DSA-87 using only Python 3 standard library
SHAKE128 / SHAKE256 primitives.
"""

import hashlib
import sys

MOD_Q = 8380417
DEG_N = 256
DROP_D = 13

ZETAS = [pow(1753, int(f"{idx:08b}"[::-1], 2), MOD_Q) for idx in range(DEG_N)]
INV_256 = pow(DEG_N, -1, MOD_Q)

PARAMS = {
    44: {
        "k": 4,
        "l": 4,
        "gamma1": 1 << 17,
        "gamma2": (MOD_Q - 1) // 88,
        "tau": 39,
        "beta": 78,
        "omega": 80,
        "ctilde_bytes": 32,
        "z_bits": 18,
        "w1_bits": 6,
        "pk_bytes": 1312,
        "sig_bytes": 2420,
    },
    65: {
        "k": 6,
        "l": 5,
        "gamma1": 1 << 19,
        "gamma2": (MOD_Q - 1) // 32,
        "tau": 49,
        "beta": 196,
        "omega": 55,
        "ctilde_bytes": 48,
        "z_bits": 20,
        "w1_bits": 4,
        "pk_bytes": 1952,
        "sig_bytes": 3309,
    },
    87: {
        "k": 8,
        "l": 7,
        "gamma1": 1 << 19,
        "gamma2": (MOD_Q - 1) // 32,
        "tau": 60,
        "beta": 120,
        "omega": 75,
        "ctilde_bytes": 64,
        "z_bits": 20,
        "w1_bits": 4,
        "pk_bytes": 2592,
        "sig_bytes": 4627,
    },
}


def ntt(poly):
    w = list(poly)
    idx = 0
    span = 128
    while span >= 1:
        for start in range(0, DEG_N, 2 * span):
            idx += 1
            zeta = ZETAS[idx]
            for j in range(start, start + span):
                t = (zeta * w[j + span]) % MOD_Q
                w[j + span] = (w[j] - t) % MOD_Q
                w[j] = (w[j] + t) % MOD_Q
        span //= 2
    return w


def intt(poly):
    w = list(poly)
    idx = DEG_N
    span = 1
    while span < DEG_N:
        for start in range(0, DEG_N, 2 * span):
            idx -= 1
            zeta = (-ZETAS[idx]) % MOD_Q
            for j in range(start, start + span):
                t = w[j]
                w[j] = (t + w[j + span]) % MOD_Q
                w[j + span] = (zeta * (t - w[j + span])) % MOD_Q
        span *= 2
    return [(x * INV_256) % MOD_Q for x in w]


def unpack_bits(buf, width):
    val = int.from_bytes(buf, "little")
    mask = (1 << width) - 1
    return [(val >> (width * i)) & mask for i in range(DEG_N)]


def pack_bits(coeffs, width):
    acc = 0
    for i, c in enumerate(coeffs):
        acc |= (c & ((1 << width) - 1)) << (width * i)
    return acc.to_bytes((DEG_N * width) // 8, "little")


def expand_a(rho, dim_k, dim_l):
    mat = []
    for r in range(dim_k):
        row = []
        for s in range(dim_l):
            seed = rho + bytes([s, r])
            stream = hashlib.shake_128(seed).digest(840)
            coeffs = []
            pos = 0
            while len(coeffs) < DEG_N:
                if pos + 3 > len(stream):
                    stream = hashlib.shake_128(seed).digest(len(stream) + 336)
                v = stream[pos] | (stream[pos + 1] << 8) | ((stream[pos + 2] & 0x7F) << 16)
                pos += 3
                if v < MOD_Q:
                    coeffs.append(v)
            row.append(coeffs)
        mat.append(row)
    return mat


def sample_in_ball(c_tilde, tau):
    stream = hashlib.shake_256(c_tilde).digest(544)
    signs = int.from_bytes(stream[:8], "little")
    pos = 8
    c = [0] * DEG_N
    for i in range(DEG_N - tau, DEG_N):
        while True:
            if pos >= len(stream):
                stream = hashlib.shake_256(c_tilde).digest(len(stream) + 272)
            j = stream[pos]
            pos += 1
            if j <= i:
                break
        c[i] = c[j]
        c[j] = (MOD_Q - 1) if (signs & 1) else 1
        signs >>= 1
    return c


def decompose(r, gamma2):
    r_plus = r % MOD_Q
    two_g2 = 2 * gamma2
    r0 = r_plus % two_g2
    if r0 > gamma2:
        r0 -= two_g2
    if r_plus - r0 == MOD_Q - 1:
        return 0, r0 - 1
    return (r_plus - r0) // two_g2, r0


def use_hint(hint_bit, r, gamma2):
    m = (MOD_Q - 1) // (2 * gamma2)
    r1, r0 = decompose(r, gamma2)
    if hint_bit == 1:
        if r0 > 0:
            return (r1 + 1) % m
        return (r1 - 1) % m
    return r1


def pk_decode(pk, prm):
    if len(pk) != prm["pk_bytes"]:
        return None
    rho = pk[:32]
    poly_bytes = (DEG_N * 10) // 8
    t1 = []
    off = 32
    for _ in range(prm["k"]):
        t1.append(unpack_bits(pk[off : off + poly_bytes], 10))
        off += poly_bytes
    return rho, t1


def sig_decode(sig, prm):
    if len(sig) != prm["sig_bytes"]:
        return None
    ct_len = prm["ctilde_bytes"]
    c_tilde = sig[:ct_len]
    off = ct_len
    z_poly_bytes = (DEG_N * prm["z_bits"]) // 8
    gamma1 = prm["gamma1"]
    z = []
    for _ in range(prm["l"]):
        raw = unpack_bits(sig[off : off + z_poly_bytes], prm["z_bits"])
        off += z_poly_bytes
        z.append([gamma1 - v for v in raw])

    hint_bytes = sig[off:]
    omega = prm["omega"]
    dim_k = prm["k"]
    if len(hint_bytes) != omega + dim_k:
        return None
    hints = []
    idx = 0
    for i in range(dim_k):
        limit = hint_bytes[omega + i]
        if limit < idx or limit > omega:
            return None
        h_poly = [0] * DEG_N
        prev = -1
        for j in range(idx, limit):
            loc = hint_bytes[j]
            if loc <= prev:
                return None
            prev = loc
            h_poly[loc] = 1
        hints.append(h_poly)
        idx = limit
    for pad_idx in range(idx, omega):
        if hint_bytes[pad_idx] != 0:
            return None
    return c_tilde, z, hints


def mldsa_verify(param_set, pk_bytes, msg_bytes, sig_bytes, ctx_bytes=b""):
    if len(ctx_bytes) > 255 or param_set not in PARAMS:
        return False
    prm = PARAMS[param_set]
    dec_pk = pk_decode(pk_bytes, prm)
    dec_sig = sig_decode(sig_bytes, prm)
    if dec_pk is None or dec_sig is None:
        return False
    rho, t1 = dec_pk
    c_tilde, z, hints = dec_sig

    bound = prm["gamma1"] - prm["beta"]
    for poly in z:
        for coeff in poly:
            if abs(coeff) >= bound:
                return False

    a_hat = expand_a(rho, prm["k"], prm["l"])
    tr = hashlib.shake_256(pk_bytes).digest(64)
    msg_prime = bytes([0, len(ctx_bytes)]) + ctx_bytes + msg_bytes
    mu = hashlib.shake_256(tr + msg_prime).digest(64)

    c_ntt = ntt(sample_in_ball(c_tilde, prm["tau"]))
    z_ntt = [ntt([x % MOD_Q for x in poly]) for poly in z]

    w1_encoded = bytearray()
    for i in range(prm["k"]):
        az_i = [0] * DEG_N
        for j in range(prm["l"]):
            a_ij = a_hat[i][j]
            z_j = z_ntt[j]
            for idx in range(DEG_N):
                az_i[idx] = (az_i[idx] + a_ij[idx] * z_j[idx]) % MOD_Q
        t1_shift_ntt = ntt([(x << DROP_D) % MOD_Q for x in t1[i]])
        w_approx_ntt = [(az_i[idx] - c_ntt[idx] * t1_shift_ntt[idx]) % MOD_Q for idx in range(DEG_N)]
        w_approx = intt(w_approx_ntt)
        w1_poly = [use_hint(hints[i][idx], w_approx[idx], prm["gamma2"]) for idx in range(DEG_N)]
        w1_encoded.extend(pack_bits(w1_poly, prm["w1_bits"]))

    c_tilde_chk = hashlib.shake_256(mu + bytes(w1_encoded)).digest(prm["ctilde_bytes"])
    return c_tilde_chk == c_tilde


def main():
    if len(sys.argv) != 5:
        print(f"Usage: {sys.argv[0]} <44|65|87> <pk.bin> <sig.bin> <msg.bin>", file=sys.stderr)
        return 2
    param = int(sys.argv[1])
    with open(sys.argv[2], "rb") as fp:
        pk = fp.read()
    with open(sys.argv[3], "rb") as fp:
        sig = fp.read()
    with open(sys.argv[4], "rb") as fp:
        msg = fp.read()

    if not mldsa_verify(param, pk, msg, sig):
        print(f"Python FIPS 204 ML-DSA-{param} verify FAILED", file=sys.stderr)
        return 1

    # Negative tamper checks.
    bad_sig = bytearray(sig)
    bad_sig[0] ^= 0x01
    if mldsa_verify(param, pk, msg, bytes(bad_sig)):
        print("Python verifier accepted corrupted signature", file=sys.stderr)
        return 1
    if mldsa_verify(param, pk, msg + b"\x00", sig):
        print("Python verifier accepted corrupted message", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
