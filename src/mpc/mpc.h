/*
 * Honest-majority maliciously secure arithmetic MPC backend over
 * F_q (q = 8380417 = 2^23 - 2^13 + 1) with batched verification over the
 * degree-4 extension field F_{q^4} = F_q[X] / (X^4 - 5).
 *
 * Protocol overview:
 *   - Supports any party count n >= 2*t + 1 (n <= 255) and any number of
 *     statically corrupted parties t_corrupt <= t.
 *   - Random, zero, and double sharings via all-to-all polynomial dealing
 *     followed by (n - t) x n Vandermonde extraction.
 *   - Batched degree and zero-constant verification of dealt polynomials
 * via masked random linear combinations over F_{q^4}.
 *   - Direct all-to-all checked openings, king-reconstructed openings,
 *     two-round block-compressed batched checked openings, and
 * re-randomized openings (masking with fresh degree-t sharings of zero so
 * openings reveal only the secret and corrupt shares even when t_corrupt <
 * t or n > 2*t + 1).
 *   - Two-round king-coordinated multiplication and arbitrary-length inner
 *     products using expanded (t, n - 1) mask pairs (private output) or
 *     [r]_t + [o]_{n-1} masks (public-scalar output).
 *   - Batched verification of all recorded multiplication and
 * inner-product assertions via de-linearization, recursive inner-product
 * dimension reduction, public-scalar digest comparison, king-dealing
 * degree checks, and randomized polynomial evaluation over F_{q^4}.
 */

#ifndef SIEVE_MPC_H
#define SIEVE_MPC_H

#include <stddef.h>
#include <stdint.h>

#include "fq/fq.h"
#include "net/net.h"
#include "pack/pack.h"
#include "protocol/sim_net.h"
#include "shamir/shamir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Degree of the verifier extension field K = F_{q^4} = F_q[X] / (X^4 - 5).
 */
#define MPC_EXT_DEG 4U

/* Non-residue beta = 5 defining F_{q^4} = F_q[X] / (X^4 - 5). */
#define MPC_EXT_BETA 5U

/* Primitive 8192-th root of unity in F_q (10^((q - 1) / 8192) mod q). */
#define MPC_OMEGA_8192 1938117U

/* Default reduction radix kappa (power of two <= 4096) when kappa == 0. */
#define MPC_DEFAULT_KAPPA 512U

/* Default number of independent parallel verification instances over
 * F_{q^4} (r = 1 gives ~2^-65 soundness per batch; r = 2 gives <= 2^-128
 * in the same round count). */
#ifndef MPC_DEFAULT_VERIFY_REPS
#    define MPC_DEFAULT_VERIFY_REPS 2U
#endif

/* Return codes for MPC operations. */
#define MPC_OK 0
#define MPC_ABORT (-1)

/*
 * Element of K = F_{q^4} = F_q[X] / (X^4 - 5), stored as four canonical
 * base-field coordinates c[0] + c[1]*X + c[2]*X^2 + c[3]*X^3 in [0, q)^4.
 */
typedef struct {
    uint32_t c[MPC_EXT_DEG];
} fq4_t;

/* Construct zero, one, or embedded base-field element (x, 0, 0, 0) in K.
 */
static inline fq4_t fq4_zero(void)
{
    fq4_t r = {{0U, 0U, 0U, 0U}};
    return r;
}

static inline fq4_t fq4_one(void)
{
    fq4_t r = {{1U, 0U, 0U, 0U}};
    return r;
}

static inline fq4_t fq4_from_fq(uint32_t x)
{
    fq4_t r;
    r.c[0] = x;
    r.c[1] = 0U;
    r.c[2] = 0U;
    r.c[3] = 0U;
    return r;
}

static inline int fq4_is_zero(fq4_t a)
{
    return (a.c[0] | a.c[1] | a.c[2] | a.c[3]) == 0U;
}

static inline int fq4_eq(fq4_t a, fq4_t b)
{
    return ((a.c[0] ^ b.c[0]) | (a.c[1] ^ b.c[1]) | (a.c[2] ^ b.c[2]) |
            (a.c[3] ^ b.c[3])) == 0U;
}

static inline fq4_t fq4_add(fq4_t a, fq4_t b)
{
    fq4_t r;
    r.c[0] = fq_add(a.c[0], b.c[0]);
    r.c[1] = fq_add(a.c[1], b.c[1]);
    r.c[2] = fq_add(a.c[2], b.c[2]);
    r.c[3] = fq_add(a.c[3], b.c[3]);
    return r;
}

static inline fq4_t fq4_sub(fq4_t a, fq4_t b)
{
    fq4_t r;
    r.c[0] = fq_sub(a.c[0], b.c[0]);
    r.c[1] = fq_sub(a.c[1], b.c[1]);
    r.c[2] = fq_sub(a.c[2], b.c[2]);
    r.c[3] = fq_sub(a.c[3], b.c[3]);
    return r;
}

static inline fq4_t fq4_neg(fq4_t a)
{
    fq4_t r;
    r.c[0] = fq_neg(a.c[0]);
    r.c[1] = fq_neg(a.c[1]);
    r.c[2] = fq_neg(a.c[2]);
    r.c[3] = fq_neg(a.c[3]);
    return r;
}

static inline fq4_t fq4_mul_fq(fq4_t a, uint32_t s)
{
    fq4_t r;
    r.c[0] = fq_mul(a.c[0], s);
    r.c[1] = fq_mul(a.c[1], s);
    r.c[2] = fq_mul(a.c[2], s);
    r.c[3] = fq_mul(a.c[3], s);
    return r;
}

/* Extension-field multiplication, inversion, exponentiation, and
 * self-check. */
fq4_t fq4_mul(fq4_t a, fq4_t b);
fq4_t fq4_inv(fq4_t a);
fq4_t fq4_pow_u64(fq4_t a, uint64_t exp);

/*
 * Verify algebraically at runtime that X^4 - 5 is irreducible over F_q via
 * Rabin's irreducibility test: gcd(X^q - X, X^4 - 5) == 1,
 * gcd(X^{q^2} - X, X^4 - 5) == 1, and X^{q^4} == X (mod X^4 - 5).
 * Returns 1 if irreducible, 0 otherwise.
 */
int fq4_verify_irreducible(void);

/* -------------------------------------------------------------------------
 */
/* Common synchronous round transport interface */
/* -------------------------------------------------------------------------
 */

/*
 * Execute one synchronous point-to-point round for party `self_idx` out of
 * `n`:
 *   - For each peer `p != self_idx` with `send_mask == NULL ||
 * send_mask[p]`, delivers `send_bufs[p][0 .. send_lens[p] - 1]` to peer
 * `p`.
 *   - For each peer `p != self_idx` with `recv_mask == NULL ||
 * recv_mask[p]`, receives peer `p`'s payload into buffer memory owned by
 * the transport (valid until the next `exchange` call) and writes its
 * pointer and byte length into `recv_bufs_out[p]` and `recv_lens_out[p]`.
 *   - Writes total payload bytes sent and received in this round into
 *     `*bytes_sent_out` and `*bytes_recv_out`.
 * Returns 0 on success, or -1 if any expected message is missing or on I/O
 * error.
 */
typedef int (*mpc_exchange_fn)(
    void *impl, size_t round_idx, size_t self_idx, size_t n,
    const uint8_t *send_mask, const uint8_t *const *send_bufs,
    const size_t *send_lens, const uint8_t *recv_mask,
    const uint8_t **recv_bufs_out, size_t *recv_lens_out,
    uint64_t *bytes_sent_out, uint64_t *bytes_recv_out);

typedef struct {
    void *impl;
    mpc_exchange_fn exchange;
} mpc_transport_t;

/*
 * Fault-injection rule for the in-process multi-party simulator
 * `mpc_sim_t`. Evaluated when `round_idx == round` and `sender ==
 * sender_idx` and
 * (`target_idx < 0` or `dst == (size_t)target_idx`).
 */
typedef struct {
    sim_corrupt_kind_t kind;
    size_t round;
    size_t sender_idx;
    int target_idx;
    size_t payload_offset;
    size_t num_elems;
    size_t index;
    uint32_t delta;
} mpc_corrupt_rule_t;

#define MPC_MAX_CORRUPT_RULES 16U

/*
 * Shared in-process multi-party network coordinator backed by `sim_net_t`.
 * Synchronizes `n` worker threads across arbitrary round counts while
 * routing frames and applying optional corruption rules through
 * `sim_net_t`.
 */
typedef struct mpc_sim_shared mpc_sim_shared_t;

typedef struct {
    mpc_sim_shared_t *shared;
    size_t party_idx;
    mpc_transport_t transport;
} mpc_sim_endpoint_t;

/*
 * Allocate an in-process simulator for `n` parties with initial per-link
 * buffer capacity `init_cap` bytes (automatically grown on larger
 * payloads), and populate `endpoints_out[0 .. n - 1]`. If `record_party0`
 * is non-zero, records incoming frames delivered to party 0 in every round
 * for deterministic single-thread cycle replay.
 */
int mpc_sim_init(mpc_sim_shared_t **sim_out,
                 mpc_sim_endpoint_t *endpoints_out, size_t n,
                 size_t init_cap, int record_party0);
void mpc_sim_free(mpc_sim_shared_t *sim);
void mpc_sim_reset(mpc_sim_shared_t *sim);
int mpc_sim_add_corrupt(mpc_sim_shared_t *sim,
                        const mpc_corrupt_rule_t *rule);
void mpc_sim_clear_corrupt(mpc_sim_shared_t *sim);
size_t mpc_sim_recorded_rounds(const mpc_sim_shared_t *sim);

typedef struct mpc_party mpc_party_t;

/*
 * Run `fn(&parties[i], args ? args[i] : NULL)` concurrently across all `n`
 * parties over `sim`, storing each party's return code in `rc_out[i]` (if
 * non-NULL). Automatically wakes peers if any party aborts early.
 * Returns MPC_OK if every party returned MPC_OK, or MPC_ABORT otherwise.
 */
typedef int (*mpc_party_entry_fn)(mpc_party_t *party, void *arg);
int mpc_sim_run(mpc_sim_shared_t *sim, mpc_party_t *parties, size_t n,
                mpc_party_entry_fn fn, void *const *args, int *rc_out);

/*
 * Deterministic single-party replay transport for cycle-accurate local
 * benchmarking without thread-synchronization overhead. Replays the peer
 * payloads recorded by `sim` (with `record_party0 != 0`) for party 0.
 */
typedef struct {
    const mpc_sim_shared_t *sim;
    size_t cursor;
    mpc_transport_t transport;
} mpc_replay_t;

int mpc_replay_init(mpc_replay_t *rep, const mpc_sim_shared_t *sim);
void mpc_replay_reset(mpc_replay_t *rep, size_t start_round);

/*
 * TCP / TLS transport adapter wrapping `net_ctx_t` (`src/net/`).
 */
typedef struct {
    net_ctx_t *net;
    uint64_t session_id;
    uint32_t attempt_id;
    mpc_transport_t transport;
} mpc_net_adapter_t;

int mpc_net_adapter_init(mpc_net_adapter_t *adapter, net_ctx_t *net,
                         uint64_t session_id, uint32_t attempt_id);

/* -------------------------------------------------------------------------
 */
/* ChaCha20 CSPRNG and MPC Party Context */
/* -------------------------------------------------------------------------
 */

typedef struct {
    uint32_t key[8];
    uint64_t counter;
    uint64_t nonce;
    uint8_t buf[64];
    size_t pos;
} mpc_rng_t;

/*
 * Fill `out[0 .. len - 1]` from the operating system CSPRNG (`getrandom`)
 * checking full completion across partial reads and EINTR. Returns 0 on
 * success or -1 on failure. `mpc_os_random_or_abort` terminates the
 * process via `abort()` on any short or failed read.
 */
int mpc_os_random(uint8_t *out, size_t len);
void mpc_os_random_or_abort(uint8_t *out, size_t len);
void mpc_test_set_rng_fail(int fail);

/*
 * Initialize `rng` from fresh operating-system entropy (`getrandom`),
 * aborting if full-length entropy cannot be obtained. Deterministic
 * seeding is available only through `mpc_rng_init_bench_seed`.
 */
void mpc_rng_init(mpc_rng_t *rng, uint64_t domain);
void mpc_rng_init_bench_seed(mpc_rng_t *rng, const uint8_t seed[32],
                             uint64_t domain);
void mpc_rng_bytes(mpc_rng_t *rng, uint8_t *out, size_t len);
uint32_t mpc_rng_fq(mpc_rng_t *rng);
void mpc_rng_fq_vec(mpc_rng_t *rng, uint32_t *out, size_t count);
fq4_t mpc_rng_fq4(mpc_rng_t *rng);

/*
 * Dealt-polynomial degree-check buffer per class (d, is_zero).
 * Accumulates received dealer evaluations p_{d, s}(alpha_self) across one
 * or more dealing calls so all dealt polynomials can be verified in one
 * batched check over F_{q^4}.
 */
typedef struct {
    int active;
    size_t degree;
    int is_zero_const;
    size_t n;
    size_t count_per_dealer[SHAMIR_MAX_PARTIES];
    size_t cap_per_dealer[SHAMIR_MAX_PARTIES];
    uint32_t *shares[SHAMIR_MAX_PARTIES];
} mpc_degcheck_buf_t;

/* Maximum distinct (degree, is_zero) classes tracked concurrently. */
#define MPC_MAX_DEG_CLASSES 6U

/*
 * Per-party MPC context: quorum parameters, evaluation points, precomputed
 * Shamir parity-check and interpolation tables, Vandermonde extraction and
 * coordinator-expansion matrices, CSPRNG, transport handle, per-round byte
 * counters, and optional batched degree-check accumulators.
 */
struct mpc_party {
    size_t n;
    size_t t;
    size_t self_idx;
    uint8_t self_id;
    uint8_t parties[SHAMIR_MAX_PARTIES];

    /* Dual-code consistency & reconstruction contexts for deg t and deg
     * 2t. */
    shamir_parity_t parity_t;
    shamir_parity_t parity_2t;

    /* Degree-(n - 1) Lagrange weights at 0 over all n parties, plus
     * inv[0]. */
    uint32_t lambda_all[SHAMIR_MAX_PARTIES];
    uint32_t inv_lambda_all0;

    /* Degree-2t Lagrange weights at 0 over T = parties[0 .. 2*t]. */
    uint32_t lambda_T[SHAMIR_MAX_PARTIES];

    /* Powers alpha_pow[i][k] = parties[i]^k mod q for 0 <= k <= 2*t. */
    uint32_t *alpha_pow;

    /* (n - t) x n Vandermonde extraction matrix V_{a, j} = parties[j]^a.
     */
    uint32_t *extract_V;

    /* n x t Vandermonde expansion matrix C_{k, b} = parties[k]^b. */
    uint32_t *expand_C;

    /* (t + 1) x (t + 1) inverse Vandermonde on parties[0 .. t] for batch
     * open. */
    uint32_t *inv_vand_t1;

    mpc_rng_t rng;
    mpc_transport_t *transport;

    /* Per-round and cumulative communication statistics. */
    size_t rounds_executed;
    uint64_t total_bytes_sent;
    uint64_t total_bytes_recv;
    size_t round_stats_cap;
    uint64_t *round_bytes_sent;
    uint64_t *round_bytes_recv;

    /* Scratch buffers for wire packing/unpacking to avoid per-round
     * mallocs. */
    uint8_t *tx_scratch;
    size_t tx_scratch_cap;

    /* Optional dealt-sharing degree-check tracking. */
    int record_dealings;
    mpc_degcheck_buf_t deg_classes[MPC_MAX_DEG_CLASSES];

    /* Number of independent parallel F_{q^4} verification instances r >= 1
     * and per-instance failure bitmasks from the most recent checks. */
    size_t verify_reps;
    uint64_t last_verify_fail_mask;
    uint64_t last_degcheck_fail_mask;
};

/*
 * Initialize `party` for `n` parties (`n >= 2*t + 1`, `t >= 1`, `n <=
 * 255`), party index `self_idx < n`, distinct non-zero evaluation points
 * `parties[0 .. n - 1]` (if NULL, defaults to `{1, 2, ..., n}`), and
 * `transport`, seeding the party CSPRNG from OS entropy (`getrandom`,
 * fail-closed). Deterministic seeding is available only via
 * `mpc_party_init_bench_seed`.
 */
int mpc_party_init(mpc_party_t *party, size_t n, size_t t, size_t self_idx,
                   const uint8_t *parties, mpc_transport_t *transport);
int mpc_party_init_bench_seed(mpc_party_t *party, size_t n, size_t t,
                              size_t self_idx, const uint8_t *parties,
                              mpc_transport_t *transport,
                              const uint8_t seed[32]);
void mpc_party_free(mpc_party_t *party);
void mpc_party_reset_stats(mpc_party_t *party);
void mpc_party_set_record_dealings(mpc_party_t *party, int enable);
void mpc_party_clear_dealings(mpc_party_t *party);
int mpc_party_set_verify_reps(mpc_party_t *party, size_t verify_reps);
size_t mpc_party_get_verify_reps(const mpc_party_t *party);

/* Low-level round exchange wrapper updating `party` round/byte counters.
 */
int mpc_round_exchange(mpc_party_t *party, const uint8_t *send_mask,
                       const uint8_t *const *send_bufs,
                       const size_t *send_lens, const uint8_t *recv_mask,
                       const uint8_t **recv_bufs_out,
                       size_t *recv_lens_out);

int mpc_round_broadcast(mpc_party_t *party, const uint8_t *send_buf,
                        size_t send_len, const uint8_t **recv_bufs_out,
                        size_t *recv_lens_out);

/* -------------------------------------------------------------------------
 */
/* Random, Zero, and Double Sharings */
/* -------------------------------------------------------------------------
 */

/*
 * Generate `count` independent uniform sharings of degree `deg` (t <= deg
 * < n) in 1 round via all-to-all dealing and (n - t) Vandermonde
 * extraction.
 */
int mpc_rand_sharings_deg(mpc_party_t *party, uint32_t *out, size_t count,
                          size_t deg);

static inline int mpc_rand_sharings(mpc_party_t *party, uint32_t *out,
                                    size_t count)
{
    return mpc_rand_sharings_deg(party, out, count, party->t);
}

static inline int mpc_rand_sharings_2t(mpc_party_t *party, uint32_t *out,
                                       size_t count)
{
    return mpc_rand_sharings_deg(party, out, count, 2U * party->t);
}

/* Generate `count` uniform degree-t sharings over F_{q^4} in 1 round. */
int mpc_rand_sharings_fq4(mpc_party_t *party, fq4_t *out, size_t count);

/*
 * Generate `count` independent sharings of 0 of degree `deg` (t <= deg <
 * n) in 1 round via all-to-all dealing and (n - t) Vandermonde extraction.
 */
int mpc_zero_sharings_deg(mpc_party_t *party, uint32_t *out, size_t count,
                          size_t deg);

static inline int mpc_zero_sharings_t(mpc_party_t *party, uint32_t *out,
                                      size_t count)
{
    return mpc_zero_sharings_deg(party, out, count, party->t);
}

static inline int mpc_zero_sharings_2t(mpc_party_t *party, uint32_t *out,
                                       size_t count)
{
    return mpc_zero_sharings_deg(party, out, count, 2U * party->t);
}

static inline int mpc_zero_sharings_n1(mpc_party_t *party, uint32_t *out,
                                       size_t count)
{
    return mpc_zero_sharings_deg(party, out, count, party->n - 1U);
}

/*
 * Generate `count` independent (t, n - 1) product mask pairs ([r]_t,
 * [R]_{n-1}) with R(0) == r(0) in 1 round via (n - t) Vandermonde
 * extraction.
 */
int mpc_double_sharings(mpc_party_t *party, uint32_t *out_t,
                        uint32_t *out_n1, size_t count);

/*
 * Generate `count` independent (t, 2*t) double sharings ([r]_t, [R]_{2t})
 * with R(0) == r(0) in 1 round via (n - t) Vandermonde extraction.
 */
int mpc_double_sharings_2t(mpc_party_t *party, uint32_t *out_t,
                           uint32_t *out_2t, size_t count);

/*
 * Pre-expanded pool of `capacity` coordinator-assigned (t, n - 1) mask
 * pairs generated from t * ceil(capacity / n) extracted pairs via the n x
 * t expansion matrix C.
 */
typedef struct {
    size_t capacity;
    size_t cursor;
    uint32_t *r_t;
    uint32_t *R_n1;
} mpc_mask_pool_t;

int mpc_mask_pool_gen(mpc_party_t *party, mpc_mask_pool_t *pool,
                      size_t num_products);
void mpc_mask_pool_free(mpc_mask_pool_t *pool);

/* -------------------------------------------------------------------------
 */
/* Openings, Coin Tossing, and Batched Degree Checks */
/* -------------------------------------------------------------------------
 */

/*
 * Direct 1-round all-to-all checked opening of `count` sharings of degree
 * `deg` (0 <= deg < n). Verifies dual-code RS consistency across all `n`
 * shares and reconstructs at 0. Returns MPC_OK or MPC_ABORT.
 */
int mpc_open_direct_deg(mpc_party_t *party, uint32_t *out,
                        const uint32_t *shares, size_t count, size_t deg);

static inline int mpc_open_direct(mpc_party_t *party, uint32_t *out,
                                  const uint32_t *shares, size_t count)
{
    return mpc_open_direct_deg(party, out, shares, count, party->t);
}

/* Direct 1-round checked opening of `count` degree-t sharings over
 * F_{q^4}. */
int mpc_open_direct_fq4(mpc_party_t *party, fq4_t *out,
                        const fq4_t *shares, size_t count);

/*
 * Re-randomized 1-round checked opening of `count` degree-t sharings: adds
 * `zero_t_shares` (or generates them if NULL) before opening so the opened
 * polynomial is fresh and uniform given the secret for any t_corrupt <= t.
 */
int mpc_open_rerand(mpc_party_t *party, uint32_t *out,
                    const uint32_t *shares, const uint32_t *zero_t_shares,
                    size_t count);

/*
 * King-reconstructed 2-round opening of `count` sharings of degree `deg`:
 * Round 1 sends each share to king `idx % n`, who checks degree-`deg`
 * consistency and reconstructs; Round 2 broadcasts reconstructed values.
 */
int mpc_open_king_deg(mpc_party_t *party, uint32_t *out,
                      const uint32_t *shares, size_t count, size_t deg);

static inline int mpc_open_king(mpc_party_t *party, uint32_t *out,
                                const uint32_t *shares, size_t count)
{
    return mpc_open_king_deg(party, out, shares, count, party->t);
}

/*
 * Block-compressed 2-round batched checked opening of `count` degree-t
 * sharings (2 * (n - 1) * ceil(count / (t + 1)) elements per party) with
 * two all-to-all degree-t consistency checks. If `rerand` is non-zero,
 * masks each input with `zero_t_shares` (or deals fresh degree-t zeros if
 * NULL).
 */
int mpc_open_batch(mpc_party_t *party, uint32_t *out,
                   const uint32_t *shares, size_t count, int rerand,
                   const uint32_t *zero_t_shares);

/*
 * Public coin-tossing functionality from pre-dealt random degree-t
 * sharings (1 round), or standalone dealing + checked opening (2 rounds if
 * `rand_shares == NULL`).
 */
int mpc_coin_fq(mpc_party_t *party, uint32_t *coins_out,
                const uint32_t *rand_shares, size_t count);
int mpc_coin_fq4(mpc_party_t *party, fq4_t *coins_out,
                 const fq4_t *rand_shares, size_t count);

/*
 * Verify a batch of shares dealt by `n` dealers for class (`deg`,
 * `is_zero`) using random linear combinations masked over F_{q^4}:
 *   `dealt_shares[d][0 .. counts[d] - 1]` holds `self_idx`'s received
 * shares from dealer `d`. Returns MPC_OK if every dealer's shares lie on a
 * valid class polynomial, or MPC_ABORT on inconsistency (soundness error
 * <= max_d counts[d] / q^4).
 */
int mpc_degree_check_class(mpc_party_t *party,
                           const uint32_t *const *dealt_shares,
                           const size_t *counts, size_t deg, int is_zero);

/*
 * Run batched degree/zero checks over F_{q^4} for all classes recorded in
 * `party->deg_classes` since the last clear, then clear the accumulators.
 */
int mpc_degree_check_recorded(mpc_party_t *party);

/* -------------------------------------------------------------------------
 */
/* Multiplication, Inner Products, and Batched Verification */
/* -------------------------------------------------------------------------
 */

/*
 * Per-party transcript recording unverified product and inner-product
 * assertions (<x_a, y_a> = z_a), received public masked scalars (for
 * public-scalar gates), and received king resharing values (for king
 * degree checks) until `mpc_verify` completes.
 */
typedef struct {
    size_t num_gates;
    size_t gate_cap;
    size_t total_vec_len;
    size_t vec_cap;
    size_t *gate_offsets;
    uint32_t *x_vec;
    uint32_t *y_vec;
    uint32_t *z_vec;

    size_t num_dn_scalars;
    size_t dn_cap;
    uint32_t *dn_scalars;

    size_t n;
    size_t king_counts[SHAMIR_MAX_PARTIES];
    size_t king_caps[SHAMIR_MAX_PARTIES];
    uint32_t *king_shares[SHAMIR_MAX_PARTIES];

    /* Optional [tile_count][tile_kappa][16] layout for level-0 NTT. */
    size_t tile_kappa;
    size_t tile_m_next;
    size_t tile_count;
    size_t tile_expected_len;
} mpc_transcript_t;

int mpc_transcript_init(mpc_transcript_t *tr, size_t n,
                        size_t reserve_gates, size_t reserve_vec_len);
int mpc_transcript_init_tiled(mpc_transcript_t *tr, size_t n,
                              size_t reserve_gates, size_t reserve_vec_len,
                              size_t kappa);
void mpc_transcript_free(mpc_transcript_t *tr);
void mpc_transcript_reset(mpc_transcript_t *tr);

/* Runtime/compile-time switch selecting the legacy unfactored verifier. */
void mpc_set_verify_legacy(int enable);
int mpc_get_verify_legacy(void);

/* Append a custom degree-t inner-product assertion (<x, y> == z) of length
 * m. */
int mpc_transcript_record_ip(mpc_transcript_t *tr, const uint32_t *x_share,
                             const uint32_t *y_share, uint32_t z_share,
                             size_t m);

/* Append `count` length-1 scalar multiplication assertions. */
int mpc_transcript_record_scalars(mpc_transcript_t *tr,
                                  const uint32_t *x_shares,
                                  const uint32_t *y_shares,
                                  const uint32_t *z_shares, size_t count);

/* Append `count` received public masked scalars to the digest list. */
int mpc_transcript_record_dn(mpc_transcript_t *tr, const uint32_t *scalars,
                             size_t count);

/* Append `count` king resharing evaluations received from `king_idx`. */
int mpc_transcript_record_king(mpc_transcript_t *tr, size_t king_idx,
                               const uint32_t *shares, size_t count);

/*
 * Multiply `count` pairs `(x_shares[g], y_shares[g])` in 2 rounds using
 * king-coordinated resharing with degree-(n - 1) product masks from `pool`
 * (if `pool == NULL`, generates an expanded mask pool automatically).
 * Writes unverified degree-t output shares into `z_shares_out[0 .. count -
 * 1]` and records all assertions and king dealings into `tr` (if
 * non-NULL).
 */
int mpc_mul_batch(mpc_party_t *party, uint32_t *z_shares_out,
                  const uint32_t *x_shares, const uint32_t *y_shares,
                  size_t count, mpc_mask_pool_t *pool,
                  mpc_transcript_t *tr);

/*
 * Public-scalar Damgard-Nielsen multiplication of `count` pairs in 2
 * rounds using `[r]_t + [o]_{n-1}` masks (generated automatically if `r_t`
 * or `o_n1` is NULL). Outputs `z_shares_out[g] = e_g - r_t[g]`, writes
 * public masked scalars to `scalars_out` (if non-NULL), and records
 * assertions and received scalars into `tr` (if non-NULL).
 */
int mpc_mul_dn_batch(mpc_party_t *party, uint32_t *z_shares_out,
                     uint32_t *scalars_out, const uint32_t *x_shares,
                     const uint32_t *y_shares, size_t count,
                     const uint32_t *r_t, const uint32_t *o_n1,
                     mpc_transcript_t *tr);

/*
 * Compute `num_ips` inner products in 2 rounds with the communication cost
 * of `num_ips` single multiplications: Gate `g` has length `lengths[g]`
 * starting at packed offsets in `x_concat` and `y_concat` (total length =
 * sum_g lengths[g]). Writes degree-t output shares into `z_shares_out[0 ..
 * num_ips - 1]` and records all vector assertions and king dealings into
 * `tr` (if non-NULL).
 */
int mpc_inner_product_batch(mpc_party_t *party, uint32_t *z_shares_out,
                            const uint32_t *x_concat,
                            const uint32_t *y_concat,
                            const size_t *lengths, size_t num_ips,
                            mpc_mask_pool_t *pool, mpc_transcript_t *tr);

/*
 * Pre-generated verifier randomness (`num_reps` parallel instances of
 * `coins_per_rep` challenges, two terminal masks in F_{q^4} per instance,
 * and per-king degree-check masks in F_{q^4} per instance) so `mpc_verify`
 * runs in exact 4 + 2 * L_red rounds without an extra mask-dealing round.
 */
typedef struct {
    size_t num_reps;
    size_t coins_per_rep;
    fq4_t *coin_shares;
    fq4_t *mask_a0;
    fq4_t *mask_b0;
    int has_king_masks;
    fq4_t *king_masks;
} mpc_verify_pool_t;

size_t mpc_verify_num_reductions(size_t total_vec_len, size_t kappa);

int mpc_verify_pool_gen(mpc_party_t *party, mpc_verify_pool_t *vpool,
                        size_t total_vec_len, size_t kappa,
                        int with_king_masks);
void mpc_verify_pool_free(mpc_verify_pool_t *vpool);

/*
 * Batched Goyal-Song multiplication and inner-product verification over
 * F_{q^4} with reduction radix `kappa` (0 selects MPC_DEFAULT_KAPPA =
 * 512). Verifies:
 *   1. All recorded king resharing dealings lie on degree-t polynomials.
 *   2. All honest parties received identical public masked scalars
 * (digest).
 *   3. Every recorded inner-product assertion <x_a, y_a> == z_a holds.
 * If `vpool == NULL`, generates verifier randomness automatically before
 * running the 4 + 2 * L_red verification rounds.
 * Returns MPC_OK on acceptance, or MPC_ABORT on any detected cheating.
 */
int mpc_verify(mpc_party_t *party, const mpc_transcript_t *tr,
               size_t kappa, const mpc_verify_pool_t *vpool);

/*
 * Identical to `mpc_verify`, except it releases `tr`'s large assertion
 * arrays as soon as each array has been consumed locally, minimizing peak
 * concurrent memory across many-party runs.
 */
int mpc_verify_consume(mpc_party_t *party, mpc_transcript_t *tr,
                       size_t kappa, const mpc_verify_pool_t *vpool);

#ifdef __cplusplus
}
#endif

#endif /* SIEVE_MPC_H */
