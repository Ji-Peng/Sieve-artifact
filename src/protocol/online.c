/*
 * Per-party state machine and simulation runners for the Sieve threshold
 * ML-DSA online signing protocol:
 *   - Abort mode (n >= 2*t + 1, 3 rounds, dual-code consistency checks).
 *   - Robust Mode A3 (n >= 4*t + 1, 3 rounds, degree-2t commitment and
 *     release, Reed-Solomon decoding and local blame identification).
 *   - Robust Mode B5 (n >= 3*t + 1, 5 rounds, tag agreement, degree-t
 *     commitment, slots, masked count d = C - theta, and degree-t release
 *     z + d*rho + theta*rho with Reed-Solomon decoding).
 */

#include <stdlib.h>
#include <string.h>

#include "mpc/mpc.h"
#include "protocol/protocol.h"
#include "sieve_profile.h"
#include "sieve_wipe.h"

void *sieve_alloc_aligned(size_t size)
{
    const size_t align = 64U;
    size_t padded;

    if (size == 0U) {
        size = align;
    }
    padded = ((size + align - 1U) / align) * align;
    return aligned_alloc(align, padded);
}

static void store_le64_tag(uint8_t out[8], uint64_t v)
{
    out[0] = (uint8_t)(v & 0xFFU);
    out[1] = (uint8_t)((v >> 8) & 0xFFU);
    out[2] = (uint8_t)((v >> 16) & 0xFFU);
    out[3] = (uint8_t)((v >> 24) & 0xFFU);
    out[4] = (uint8_t)((v >> 32) & 0xFFU);
    out[5] = (uint8_t)((v >> 40) & 0xFFU);
    out[6] = (uint8_t)((v >> 48) & 0xFFU);
    out[7] = (uint8_t)((v >> 56) & 0xFFU);
}

int sieve_compute_mu(uint8_t mu[MLDSA_CRHBYTES],
                     const uint8_t tr[MLDSA_TRBYTES], const uint8_t *msg,
                     size_t msg_len, const uint8_t *ctx, size_t ctx_len)
{
    uint8_t pre[2];
    mld_shake256ctx st;

    if (mu == NULL || tr == NULL || ctx_len > 255U) {
        return -1;
    }
    if ((msg_len > 0U && msg == NULL) || (ctx_len > 0U && ctx == NULL)) {
        return -1;
    }

    pre[0] = 0U;
    pre[1] = (uint8_t)ctx_len;

    mld_shake256_init(&st);
    mld_shake256_absorb(&st, tr, MLDSA_TRBYTES);
    mld_shake256_absorb(&st, pre, sizeof(pre));
    if (ctx_len > 0U) {
        mld_shake256_absorb(&st, ctx, ctx_len);
    }
    if (msg_len > 0U) {
        mld_shake256_absorb(&st, msg, msg_len);
    }
    mld_shake256_finalize(&st);
    mld_shake256_squeeze(mu, MLDSA_CRHBYTES, &st);
    mld_shake256_release(&st);
    return 0;
}

/* Pad per-party receive buffer stride by one 64-byte cache line to avoid
 * 4 KB L1d cache-set aliasing across parties when SIEVE_Z * 4 is a
 * power-of-two multiple of 1024 bytes. */
#define SIEVE_RECV_STRIDE (SIEVE_Z + 16U)

int sieve_online_state_init(sieve_online_state_t *state, size_t n)
{
    size_t i;

    if (state == NULL || n == 0U || n > SHAMIR_MAX_PARTIES) {
        return -1;
    }

    memset(state, 0, sizeof(*state));
    state->phase = SIEVE_PHASE_INIT;
    state->mode = SIEVE_MODE_ABORT;
    state->n = n;
    state->recv_buf =
        (uint32_t *)calloc(n * SIEVE_RECV_STRIDE, sizeof(uint32_t));
    if (state->recv_buf == NULL) {
        return -1;
    }
    for (i = 0U; i < n; i++) {
        state->recv_ptrs[i] = state->recv_buf + i * SIEVE_RECV_STRIDE;
    }
    return 0;
}

int sieve_online_notice_peer(sieve_online_state_t *state, size_t peer)
{
    if (state == NULL || peer >= state->n) {
        return -1;
    }
    state->noticed_mask[peer] = 1U;
    return 0;
}

void sieve_online_state_wipe_attempt(sieve_online_state_t *state)
{
    if (state == NULL) {
        return;
    }
    sieve_wipe(state->rs_seed, sizeof(state->rs_seed));
    sieve_wipe(state->u_slot_share, sizeof(state->u_slot_share));
    sieve_wipe(&state->d_open_share, sizeof(state->d_open_share));
    sieve_wipe(state->z_share, sizeof(state->z_share));
    sieve_wipe(state->release_share, sizeof(state->release_share));
    /*
     * recv_buf is not wiped per attempt: it holds only decoded copies of
     * messages that were sent to this party (its own outgoing message
     * included), which every recipient holds and the protocol treats as
     * public. At n = 127 it is 0.6-0.9 MB per attempt, and wiping it per
     * wave cost more than the attempt's computation. It is wiped once
     * when the state is freed.
     */
}

void sieve_online_state_free(sieve_online_state_t *state)
{
    if (state == NULL) {
        return;
    }
    sieve_online_state_wipe_attempt(state);
    if (state->recv_buf != NULL && state->n > 0U) {
        sieve_wipe(state->recv_buf,
                   state->n * SIEVE_RECV_STRIDE * sizeof(uint32_t));
    }
    free(state->recv_buf);
    sieve_wipe(state, sizeof(*state));
}

static int online_abort_state(sieve_online_state_t *state)
{
    if (state != NULL) {
        sieve_online_state_wipe_attempt(state);
        sieve_wipe(&state->c_fail_share, sizeof(state->c_fail_share));
        state->phase = SIEVE_PHASE_ABORTED;
    }
    return SIEVE_SIGN_ABORT;
}

static int bundle_try_consume(sieve_presig_bundle_t *bundle)
{
#if defined(__GNUC__) || defined(__clang__)
    int exp = SIEVE_BUNDLE_UNCONSUMED;
    if (__atomic_compare_exchange_n(&bundle->consumed, &exp,
                                    SIEVE_BUNDLE_CONSUMED, 0,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        return 0;
    }
    exp = SIEVE_BUNDLE_RESERVED;
    if (__atomic_compare_exchange_n(&bundle->consumed, &exp,
                                    SIEVE_BUNDLE_CONSUMED, 0,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        return 0;
    }
    return -1;
#else
    if (bundle->consumed == SIEVE_BUNDLE_UNCONSUMED ||
        bundle->consumed == SIEVE_BUNDLE_RESERVED) {
        bundle->consumed = SIEVE_BUNDLE_CONSUMED;
        return 0;
    }
    return -1;
#endif
}

/* -------------------------------------------------------------------------
 */
/* Shared Internal Helpers */
/* -------------------------------------------------------------------------
 */

static void online_form_tag(sieve_online_state_t *state,
                            const uint8_t sid[SIEVE_SID_BYTES],
                            uint64_t pid, const uint8_t mu[MLDSA_CRHBYTES])
{
    memcpy(state->mu, mu, MLDSA_CRHBYTES);
    memcpy(state->tag, sid, SIEVE_SID_BYTES);
    store_le64_tag(state->tag + SIEVE_SID_BYTES, pid);
    memcpy(state->tag + SIEVE_SID_BYTES + SIEVE_PID_BYTES, mu,
           MLDSA_CRHBYTES);
}

/*
 * Mode B5: digest of the Round-1 tag (sid, pid, mu) and the party set, of
 * SIEVE_B5_DIGEST_BYTES bytes. Every packet of rounds >= 2 carries it, and
 * a receiver accepts a share only under the digest of its own passing tag.
 */
static void online_tag_digest(sieve_online_state_t *state,
                              const sieve_party_key_t *key)
{
    static const uint8_t domain[] = "SIEVE-ROBUST-TAG";
    mld_shake256ctx hash;
    uint8_t n = (uint8_t)key->n;
    mld_shake256_init(&hash);
    mld_shake256_absorb(&hash, domain, sizeof(domain));
    mld_shake256_absorb(&hash, state->tag, sizeof(state->tag));
    mld_shake256_absorb(&hash, &n, 1U);
    mld_shake256_absorb(&hash, key->parties, key->n);
    mld_shake256_finalize(&hash);
    mld_shake256_squeeze(state->tag_digest, sizeof(state->tag_digest),
                         &hash);
    mld_shake256_release(&hash);
}

static int online_init_rs_seed(sieve_online_state_t *state,
                               const sieve_party_key_t *key,
                               const uint8_t sid[SIEVE_SID_BYTES],
                               uint64_t pid)
{
    static const uint8_t domain[] = "SIEVE-ONLINE-RS-SEED";
    uint8_t pid_buf[9];
    mld_shake256ctx st;
    if (!state->rs_prf_ready) {
        if (mpc_os_random(state->rs_prf_key, sizeof(state->rs_prf_key)) !=
            0)
            return -1;
        state->rs_prf_ready = 1;
    }
    store_le64_tag(pid_buf, pid);
    pid_buf[8] = key->party_id;
    mld_shake256_init(&st);
    mld_shake256_absorb(&st, domain, sizeof(domain));
    mld_shake256_absorb(&st, state->rs_prf_key, sizeof(state->rs_prf_key));
    mld_shake256_absorb(&st, sid, SIEVE_SID_BYTES);
    mld_shake256_absorb(&st, pid_buf, sizeof(pid_buf));
    mld_shake256_finalize(&st);
    mld_shake256_squeeze(state->rs_seed, 32U, &st);
    mld_shake256_release(&st);
    return 0;
}

static void online_round_rs_seed(uint8_t out[32], const uint8_t base[32],
                                 uint8_t round_id)
{
    memcpy(out, base, 32U);
    out[31] ^= round_id;
}

static void blame_clear(sieve_blame_t *b)
{
    memset(b, 0, sizeof(*b));
}

static void blame_sync(sieve_blame_t *b, const sieve_party_key_t *key)
{
    size_t nw = 0U, no = 0U, nd = 0U, na = 0U;
    size_t k;

    for (k = 0U; k < key->n; k++) {
        uint8_t pid = key->parties[k];
        uint8_t any = (uint8_t)(b->wrong_mask[k] | b->omit_mask[k] |
                                b->diff_mask[k]);
        b->any_mask[k] = any;
        if (b->wrong_mask[k]) {
            b->wrong_parties[nw++] = pid;
        }
        if (b->omit_mask[k]) {
            b->omit_parties[no++] = pid;
        }
        if (b->diff_mask[k]) {
            b->diff_parties[nd++] = pid;
        }
        if (any) {
            b->any_parties[na++] = pid;
        }
    }
    b->num_wrong = nw;
    b->num_omit = no;
    b->num_diff = nd;
    b->num_any = na;
}

static int online_derive_challenge(
    sieve_online_state_t *state,
    const uint32_t w1_packed_recon[SIEVE_W1_PACKED_LEN])
{
    uint32_t w1_flat[SIEVE_W];
    mld_shake256ctx st;
    unsigned int k, j;

    if (unpack_w1(w1_flat, w1_packed_recon, SIEVE_W, SIEVE_DELTA) != 0) {
        return -1;
    }

    for (k = 0U; k < MLDSA_K; k++) {
        for (j = 0U; j < MLDSA_N; j++) {
            state->w1.vec[k].coeffs[j] =
                (int32_t)w1_flat[(size_t)k * MLDSA_N + (size_t)j];
        }
        mld_polyw1_pack(
            state->w1_encoded + (size_t)k * MLDSA_POLYW1_PACKEDBYTES,
            &state->w1.vec[k]);
    }

    /* Derive c_tilde = H(mu || w1Encode(w1)) and c =
     * SampleInBall(c_tilde).
     */
    mld_shake256_init(&st);
    mld_shake256_absorb(&st, state->mu, MLDSA_CRHBYTES);
    mld_shake256_absorb(&st, state->w1_encoded, sizeof(state->w1_encoded));
    mld_shake256_finalize(&st);
    mld_shake256_squeeze(state->c_tilde, MLDSA_CTILDEBYTES, &st);
    mld_shake256_release(&st);

    mld_poly_challenge(&state->c_poly, state->c_tilde);
    if (sparse_challenge_from_ternary(&state->sc, state->c_poly.coeffs) !=
        0) {
        return -1;
    }
    return 0;
}

static void online_pack_slot_shares(sieve_online_state_t *state,
                                    const sieve_presig_bundle_t *bundle,
                                    uint8_t msg_out[SIEVE_R2_MSG_BYTES])
{
    uint32_t cg_share[SIEVE_SLOTS];

    sparse_inner_product(cg_share, &state->sc, bundle->G_share,
                         SIEVE_SLOTS);
    fq_vec_add(state->u_slot_share, bundle->a_share, cg_share,
               SIEVE_SLOTS);
    fq_vec_add(state->u_slot_share, state->u_slot_share, bundle->xi_share,
               SIEVE_SLOTS);
    pack_fq_23(msg_out, state->u_slot_share, SIEVE_SLOTS);
    sieve_wipe(cg_share, sizeof(cg_share));
}

static void online_eval_gates_and_z(sieve_online_state_t *state,
                                    const sieve_party_key_t *key,
                                    const sieve_presig_bundle_t *bundle,
                                    const uint32_t u_open[SIEVE_SLOTS])
{
    uint32_t fail_shares[SIEVE_SLOTS];
    mld_poly prod;
    uint32_t c_acc = 0U;
    size_t s;
    unsigned int l;

    gate_eval_horner(fail_shares, bundle->H_share, u_open, SIEVE_GATE_DEG,
                     SIEVE_SLOTS);
    for (s = 0U; s < SIEVE_SLOTS; s++) {
        c_acc = fq_add(c_acc, fail_shares[s]);
    }
    state->c_fail_share = c_acc;
    sieve_wipe(fail_shares, sizeof(fail_shares));
    SPROF_DECL(pt_cs1);
    (void)pt_cs1;

    state->chat = state->c_poly;
    mld_poly_ntt(&state->chat);
    for (l = 0U; l < MLDSA_L; l++) {
        prod = key->s1hat_share.vec[l];
        mld_poly_pointwise_montgomery(&prod, &state->chat);
        mld_poly_invntt_tomont(&prod);
        mld_poly_caddq(&prod);
        memcpy(state->z_share + (size_t)l * MLDSA_N, prod.coeffs,
               MLDSA_N * sizeof(uint32_t));
    }
    sieve_wipe(&prod, sizeof(prod));
    fq_vec_add(state->z_share, state->z_share, bundle->y_share, SIEVE_Z);
}

static int online_decode_rs_round(
    sieve_online_state_t *state, const sieve_party_key_t *key,
    const shamir_parity_t *parity_ctx, uint32_t *out,
    const uint8_t *const *peer_msgs, const size_t *peer_lens,
    size_t expected_bytes, size_t m, uint8_t round_id)
{
    uint8_t wrong_slots[SHAMIR_MAX_PARTIES];
    uint8_t rseed[32];
    size_t num_wrong = 0U;
    size_t i;

    for (i = 0U; i < key->n; i++) {
        uint32_t *dst = state->recv_buf + i * SIEVE_RECV_STRIDE;
        if (state->noticed_mask[i] || peer_msgs[i] == NULL ||
            peer_lens[i] != expected_bytes ||
            unpack_fq_23(dst, peer_msgs[i], m) != 0) {
            state->recv_ptrs[i] = NULL;
            state->blame.omit_mask[i] = 1U;
        } else if (state->mode == SIEVE_MODE_ROBUST_B5 &&
                   memcmp(peer_msgs[i] + expected_bytes -
                              SIEVE_B5_DIGEST_BYTES,
                          state->tag_digest, SIEVE_B5_DIGEST_BYTES) != 0) {
            /* A share bound to another tag is not a share of this
             * attempt: bot, and the sender is in Diff. */
            state->recv_ptrs[i] = NULL;
            state->blame.diff_mask[i] = 1U;
        } else {
            state->recv_ptrs[i] = dst;
        }
    }
    blame_sync(&state->blame, key);

    online_round_rs_seed(rseed, state->rs_seed, round_id);
    if (shamir_decode_rs(out, wrong_slots, &num_wrong, parity_ctx, key->t,
                         state->recv_ptrs, m, rseed) != 0) {
        return -1;
    }

    for (i = 0U; i < num_wrong; i++) {
        state->blame.wrong_mask[wrong_slots[i]] = 1U;
    }
    blame_sync(&state->blame, key);
    return 0;
}

static int online_post_process(sieve_online_state_t *state,
                               const sieve_party_key_t *key,
                               const uint32_t z_prime_fq[SIEVE_Z],
                               uint8_t sig_out[MLDSA_CRYPTO_BYTES])
{
    uint8_t sig_h[MLDSA_POLYVECH_PACKEDBYTES];
    mld_polyvecl z_vec;
    mld_polyvecl z_hat;
    mld_poly v_poly;
    mld_poly r1_poly;
    mld_poly r0_poly;
    mld_poly ct1d_poly;
    mld_poly ct0_poly;
    mld_poly h_poly;
    unsigned int hint_weight = 0U;
    unsigned int l, k, j;

    SPROF_DECL(pt_post);

    /* Public post-processing step 1: check ||z'||_inf < gamma1 - beta. */
    for (l = 0U; l < MLDSA_L; l++) {
        const uint32_t *zp = z_prime_fq + (size_t)l * MLDSA_N;
        int32_t *dst = z_vec.vec[l].coeffs;
        for (j = 0U; j < MLDSA_N; j++) {
            uint32_t u = zp[j];
            dst[j] =
                (int32_t)u - ((u > (FQ_Q - 1U) / 2U) ? (int32_t)FQ_Q : 0);
        }
        if (mld_poly_chknorm(&z_vec.vec[l], MLDSA_GAMMA1 - MLDSA_BETA)) {
            SPROF_ACC(SPROF_ONL_R3_ZNORM, pt_post);
            return SIEVE_SIGN_REJECT;
        }
    }
    SPROF_ACC(SPROF_ONL_R3_ZNORM, pt_post);

    /*
     * Public post-processing step 2:
     * Check ||c * t0||_inf < gamma2, compute v = A * z' - c * t1 * 2^d,
     * decompose (v - c * t0) mod+ q into (r1, r0), verify
     * ||r0||_inf < gamma2 - beta and r1 == w1, form packed hints via
     * mld_make_hint(r0 + c * t0, w1), and verify UseHint(h, v) == w1.
     */
    memset(sig_h, 0, sizeof(sig_h));
    z_hat = z_vec;
    mld_polyvecl_ntt(&z_hat);

    for (k = 0U; k < MLDSA_K; k++) {
        mld_sk_t0hat_get_poly(&ct0_poly, &key->t0hat, k);
        mld_poly_pointwise_montgomery(&ct0_poly, &state->chat);
        mld_poly_invntt_tomont(&ct0_poly);
        mld_poly_reduce(&ct0_poly);
        if (mld_poly_chknorm(&ct0_poly, MLDSA_GAMMA2)) {
            SPROF_ACC(SPROF_ONL_R3_AZ_HINT, pt_post);
            return SIEVE_SIGN_REJECT;
        }

        mld_polyvecl_pointwise_acc_montgomery(&v_poly, &key->mat.vec[k],
                                              &z_hat);
        ct1d_poly = key->t1_shifted_hat.vec[k];
        mld_poly_pointwise_montgomery(&ct1d_poly, &state->chat);
        mld_poly_sub(&v_poly, &ct1d_poly);
        mld_poly_reduce(&v_poly);
        mld_poly_invntt_tomont(&v_poly);
        mld_poly_caddq(&v_poly);

        r0_poly = v_poly;
        mld_poly_sub(&r0_poly, &ct0_poly);
        mld_poly_reduce(&r0_poly);
        mld_poly_caddq(&r0_poly);
        mld_poly_decompose(&r1_poly, &r0_poly);
        if (mld_poly_chknorm(&r0_poly, MLDSA_GAMMA2 - MLDSA_BETA) ||
            memcmp(r1_poly.coeffs, state->w1.vec[k].coeffs,
                   sizeof(r1_poly.coeffs)) != 0) {
            SPROF_ACC(SPROF_ONL_R3_AZ_HINT, pt_post);
            return SIEVE_SIGN_REJECT;
        }

        for (j = 0U; j < MLDSA_N; j++) {
            unsigned int hb =
                mld_make_hint(r0_poly.coeffs[j] + ct0_poly.coeffs[j],
                              state->w1.vec[k].coeffs[j]);
            h_poly.coeffs[j] = (int32_t)hb;
            if (hb != 0U) {
                if (hint_weight >= MLDSA_OMEGA) {
                    SPROF_ACC(SPROF_ONL_R3_AZ_HINT, pt_post);
                    return SIEVE_SIGN_REJECT;
                }
                sig_h[hint_weight++] = (uint8_t)j;
            }
        }
        sig_h[MLDSA_OMEGA + k] = (uint8_t)hint_weight;

        mld_poly_use_hint(&v_poly, &h_poly);
        if (memcmp(v_poly.coeffs, state->w1.vec[k].coeffs,
                   sizeof(v_poly.coeffs)) != 0) {
            SPROF_ACC(SPROF_ONL_R3_AZ_HINT, pt_post);
            return SIEVE_SIGN_REJECT;
        }
    }
    SPROF_ACC(SPROF_ONL_R3_AZ_HINT, pt_post);

    /* Pack verified signature (c_tilde, z', h). */
    mld_pack_sig_c(sig_out, state->c_tilde);
    for (l = 0U; l < MLDSA_L; l++) {
        mld_pack_sig_z(sig_out, &z_vec.vec[l], l);
    }
    memcpy(sig_out + MLDSA_SIG_H_OFFSET, sig_h,
           MLDSA_POLYVECH_PACKEDBYTES);
    SPROF_ACC(SPROF_ONL_R3_PACK_VER, pt_post);
    return SIEVE_SIGN_ACCEPT;
}

/* -------------------------------------------------------------------------
 */
/* Abort Mode (n >= 2*t + 1, 3 rounds) */
/* -------------------------------------------------------------------------
 */

int sieve_online_round1_send(sieve_online_state_t *state,
                             const sieve_party_key_t *key,
                             sieve_presig_bundle_t *bundle,
                             const uint8_t sid[SIEVE_SID_BYTES],
                             uint64_t pid,
                             const uint8_t mu[MLDSA_CRHBYTES],
                             uint8_t msg_out[SIEVE_R1_MSG_BYTES])
{
    uint32_t w1_packed_sh[SIEVE_W1_PACKED_LEN];

    if (state != NULL) {
        blame_clear(&state->blame);
        memset(state->noticed_mask, 0, sizeof(state->noticed_mask));
    }
    if (state == NULL || key == NULL || bundle == NULL || sid == NULL ||
        mu == NULL || msg_out == NULL || state->recv_buf == NULL ||
        state->n != key->n) {
        return online_abort_state(state);
    }
    /* Atomically consume the one-time presignature before emitting
     * anything. */
    if (bundle_try_consume(bundle) != 0) {
        return online_abort_state(state);
    }
    if (bundle->has_b5 != 0 ||
        (bundle->d_w1 != key->t && bundle->d_w1 != 2U * key->t)) {
        sieve_presig_bundle_wipe(bundle);
        return online_abort_state(state);
    }

    {
        SPROF_DECL(pt_onl);
        state->mode = SIEVE_MODE_ABORT;
        state->d_w1 = bundle->d_w1;

        online_form_tag(state, sid, pid, mu);

        if (pack_w1_shares(w1_packed_sh, bundle->w1_share, SIEVE_W,
                           SIEVE_DELTA) != 0) {
            sieve_wipe(w1_packed_sh, sizeof(w1_packed_sh));
            sieve_presig_bundle_wipe(bundle);
            return online_abort_state(state);
        }

        memcpy(msg_out, state->tag, SIEVE_TAG_BYTES);
        pack_fq_23(msg_out + SIEVE_TAG_BYTES, w1_packed_sh,
                   SIEVE_W1_PACKED_LEN);
        sieve_wipe(w1_packed_sh, sizeof(w1_packed_sh));

        state->phase = SIEVE_PHASE_R1_SENT;
        SPROF_ACC(SPROF_ONL_R1_SEND, pt_onl);
    }
    return 0;
}

int sieve_online_round1_recv(sieve_online_state_t *state,
                             const sieve_party_key_t *key,
                             const uint8_t *const *peer_msgs,
                             const size_t *peer_lens)
{
    uint32_t w1_packed_recon[SIEVE_W1_PACKED_LEN];
    const shamir_parity_t *par;
    size_t i;
    int bad = 0;

    if (state == NULL || key == NULL || peer_msgs == NULL ||
        peer_lens == NULL || state->phase != SIEVE_PHASE_R1_SENT ||
        state->mode != SIEVE_MODE_ABORT) {
        return online_abort_state(state);
    }

    {
        SPROF_DECL(pt_onl);
        for (i = 0U; i < key->n; i++) {
            uint32_t *dst = state->recv_buf + i * SIEVE_RECV_STRIDE;
            if (state->noticed_mask[i]) {
                bad = 1;
                continue;
            }
            if (peer_msgs[i] == NULL ||
                peer_lens[i] != SIEVE_R1_MSG_BYTES) {
                state->blame.omit_mask[i] = 1U;
                bad = 1;
                continue;
            }
            if (memcmp(peer_msgs[i], state->tag, SIEVE_TAG_BYTES) != 0) {
                state->blame.diff_mask[i] = 1U;
                bad = 1;
                continue;
            }
            if (unpack_fq_23(dst, peer_msgs[i] + SIEVE_TAG_BYTES,
                             SIEVE_W1_PACKED_LEN) != 0) {
                state->blame.omit_mask[i] = 1U;
                bad = 1;
                continue;
            }
            state->recv_ptrs[i] = dst;
        }
        if (bad) {
            blame_sync(&state->blame, key);
            return online_abort_state(state);
        }

        par = (state->d_w1 == key->t) ? &key->parity_t : &key->parity_2t;
        if (shamir_reconstruct_checked(w1_packed_recon, par,
                                       state->recv_ptrs,
                                       SIEVE_W1_PACKED_LEN) != 0) {
            return online_abort_state(state);
        }
        SPROF_ACC(SPROF_ONL_R1_RECON, pt_onl);

        if (online_derive_challenge(state, w1_packed_recon) != 0) {
            return online_abort_state(state);
        }
        SPROF_ACC(SPROF_ONL_R1_CHAL, pt_onl);
    }

    state->phase = SIEVE_PHASE_R1_DONE;
    return 0;
}

int sieve_online_round2_send(sieve_online_state_t *state,
                             const sieve_presig_bundle_t *bundle,
                             uint8_t msg_out[SIEVE_R2_MSG_BYTES])
{
    if (state == NULL || bundle == NULL || msg_out == NULL ||
        state->phase != SIEVE_PHASE_R1_DONE ||
        state->mode != SIEVE_MODE_ABORT) {
        return online_abort_state(state);
    }

    {
        SPROF_DECL(pt_onl);
        online_pack_slot_shares(state, bundle, msg_out);
        state->phase = SIEVE_PHASE_R2_SENT;
        SPROF_ACC(SPROF_ONL_R2_SEND, pt_onl);
    }
    return 0;
}

int sieve_online_round2_recv(sieve_online_state_t *state,
                             const sieve_party_key_t *key,
                             const sieve_presig_bundle_t *bundle,
                             const uint8_t *const *peer_msgs,
                             const size_t *peer_lens)
{
    uint32_t u_open[SIEVE_SLOTS];
    uint32_t fail_shares[SIEVE_SLOTS];
    mld_poly prod;
    uint32_t c_acc = 0U;
    size_t i, s;
    unsigned int l;
    int bad = 0;

    if (state == NULL || key == NULL || bundle == NULL ||
        peer_msgs == NULL || peer_lens == NULL ||
        state->phase != SIEVE_PHASE_R2_SENT ||
        state->mode != SIEVE_MODE_ABORT) {
        return online_abort_state(state);
    }

    {
        SPROF_DECL(pt_onl);
        for (i = 0U; i < key->n; i++) {
            uint32_t *dst = state->recv_buf + i * SIEVE_RECV_STRIDE;
            if (state->noticed_mask[i]) {
                bad = 1;
                continue;
            }
            if (peer_msgs[i] == NULL ||
                peer_lens[i] != SIEVE_R2_MSG_BYTES ||
                unpack_fq_23(dst, peer_msgs[i], SIEVE_SLOTS) != 0) {
                state->blame.omit_mask[i] = 1U;
                bad = 1;
                continue;
            }
            state->recv_ptrs[i] = dst;
        }
        if (bad) {
            blame_sync(&state->blame, key);
            return online_abort_state(state);
        }

        if (shamir_reconstruct_checked(u_open, &key->parity_t,
                                       state->recv_ptrs,
                                       SIEVE_SLOTS) != 0) {
            return online_abort_state(state);
        }
        SPROF_ACC(SPROF_ONL_R2_RECON, pt_onl);

        /* Evaluate shifted threshold gates fail_j = H_j(u_j) and sum C. */
        gate_eval_horner(fail_shares, bundle->H_share, u_open,
                         SIEVE_GATE_DEG, SIEVE_SLOTS);
        for (s = 0U; s < SIEVE_SLOTS; s++) {
            c_acc = fq_add(c_acc, fail_shares[s]);
        }
        state->c_fail_share = c_acc;
        sieve_wipe(fail_shares, sizeof(fail_shares));
        SPROF_ACC(SPROF_ONL_R2_HORNER, pt_onl);

        /*
         * Compute c * s1 share via mldsa-native NTT and form degree-2t
         * release share: y + c * s1 + zero_2t + C * u_mask.
         */
        state->chat = state->c_poly;
        mld_poly_ntt(&state->chat);
        for (l = 0U; l < MLDSA_L; l++) {
            prod = key->s1hat_share.vec[l];
            mld_poly_pointwise_montgomery(&prod, &state->chat);
            mld_poly_invntt_tomont(&prod);
            mld_poly_caddq(&prod);
            memcpy(state->release_share + (size_t)l * MLDSA_N, prod.coeffs,
                   MLDSA_N * sizeof(uint32_t));
        }
        sieve_wipe(&prod, sizeof(prod));
        fq_vec_add(state->release_share, state->release_share,
                   bundle->y_share, SIEVE_Z);
        fq_vec_add(state->release_share, state->release_share,
                   bundle->zero_2t_share, SIEVE_Z);
        fq_vec_axpy(state->release_share, c_acc, bundle->u_mask_share,
                    SIEVE_Z);
        SPROF_ACC(SPROF_ONL_R2_CS1_REL, pt_onl);
    }

    state->phase = SIEVE_PHASE_R2_DONE;
    return 0;
}

int sieve_online_round3_send(sieve_online_state_t *state,
                             uint8_t msg_out[SIEVE_R3_MSG_BYTES])
{
    if (state == NULL || msg_out == NULL ||
        state->phase != SIEVE_PHASE_R2_DONE ||
        state->mode != SIEVE_MODE_ABORT) {
        return online_abort_state(state);
    }

    {
        SPROF_DECL(pt_onl);
        pack_fq_23(msg_out, state->release_share, SIEVE_Z);
        state->phase = SIEVE_PHASE_R3_SENT;
        SPROF_ACC(SPROF_ONL_R3_SEND, pt_onl);
    }
    return 0;
}

/* SIEVE_RECON_PLAIN=1 restores unpack-then-reconstruct in Round 3. */
static int online_recon_fused(void)
{
    static int sel = -1;
    if (sel < 0) {
        const char *env = getenv("SIEVE_RECON_PLAIN");
        sel = (env != NULL && env[0] == '1') ? 0 : 1;
    }
    return sel;
}

int sieve_online_round3_recv(sieve_online_state_t *state,
                             const sieve_party_key_t *key,
                             const uint8_t *const *peer_msgs,
                             const size_t *peer_lens,
                             uint8_t sig_out[MLDSA_CRYPTO_BYTES])
{
    uint32_t z_prime_fq[SIEVE_Z];
    size_t i;
    int bad = 0;
    int rc;

    if (state == NULL || key == NULL || peer_msgs == NULL ||
        peer_lens == NULL || sig_out == NULL ||
        state->phase != SIEVE_PHASE_R3_SENT ||
        state->mode != SIEVE_MODE_ABORT) {
        return online_abort_state(state);
    }

    {
        SPROF_DECL(pt_onl);
        const shamir_parity_t *par = &key->parity_2t;
        /*
         * Only the AVX-512 kernel is faster than unpack-then-combine
         * (measured); other backends keep the separate passes.
         */
        if (online_recon_fused() && par->num_rows == 0U &&
            par->d + 1U == key->n &&
            sieve_get_backend() == SIEVE_BACKEND_AVX512) {
            /*
             * No redundancy (n = 2t + 1): z' is the Lagrange combination
             * of the n shares; unpack and combine in one pass over the
             * packed messages. Invalid messages are blamed as before.
             */
            const uint8_t *msgs[SHAMIR_MAX_PARTIES];
            uint8_t bad_v[SHAMIR_MAX_PARTIES];
            for (i = 0U; i < key->n; i++) {
                if (state->noticed_mask[i]) {
                    bad = 1;
                    msgs[i] = NULL;
                    continue;
                }
                if (peer_msgs[i] == NULL ||
                    peer_lens[i] != SIEVE_R3_MSG_BYTES) {
                    state->blame.omit_mask[i] = 1U;
                    bad = 1;
                }
                msgs[i] = peer_msgs[i];
            }
            if (!bad &&
                fq_vec_lincomb_packed23(z_prime_fq, par->lambda_zero, msgs,
                                        key->n, SIEVE_Z, bad_v) != 0) {
                for (i = 0U; i < key->n; i++) {
                    if (bad_v[i] != 0U) {
                        state->blame.omit_mask[i] = 1U;
                    }
                }
                bad = 1;
            }
            if (bad) {
                blame_sync(&state->blame, key);
                return online_abort_state(state);
            }
        } else {
            for (i = 0U; i < key->n; i++) {
                uint32_t *dst = state->recv_buf + i * SIEVE_RECV_STRIDE;
                if (state->noticed_mask[i]) {
                    bad = 1;
                    continue;
                }
                if (peer_msgs[i] == NULL ||
                    peer_lens[i] != SIEVE_R3_MSG_BYTES ||
                    unpack_fq_23(dst, peer_msgs[i], SIEVE_Z) != 0) {
                    state->blame.omit_mask[i] = 1U;
                    bad = 1;
                    continue;
                }
                state->recv_ptrs[i] = dst;
            }
            if (bad) {
                blame_sync(&state->blame, key);
                return online_abort_state(state);
            }

            if (shamir_reconstruct_checked(
                    z_prime_fq, par, state->recv_ptrs, SIEVE_Z) != 0) {
                return online_abort_state(state);
            }
        }
        SPROF_ACC(SPROF_ONL_R3_RECON, pt_onl);
    }

    state->phase = SIEVE_PHASE_FINISHED;
    rc = online_post_process(state, key, z_prime_fq, sig_out);
    sieve_wipe(z_prime_fq, sizeof(z_prime_fq));
    sieve_online_state_wipe_attempt(state);
    return rc;
}

int sieve_online_run_sim(sim_net_t *net, sieve_online_state_t *states,
                         const sieve_party_key_t *keys,
                         sieve_presig_bundle_t *bundles, size_t n,
                         const uint8_t sid[SIEVE_SID_BYTES], uint64_t pid,
                         const uint8_t mu[MLDSA_CRHBYTES], int *outcomes,
                         uint8_t *sigs_out)
{
    uint8_t r1_msg[SIEVE_R1_MSG_BYTES];
    uint8_t r2_msg[SIEVE_R2_MSG_BYTES];
    uint8_t r3_msg[SIEVE_R3_MSG_BYTES];
    const uint8_t *peer_msgs[SHAMIR_MAX_PARTIES];
    size_t peer_lens[SHAMIR_MAX_PARTIES];
    uint8_t active[SHAMIR_MAX_PARTIES];
    size_t i, s;
    int any_abort = 0;

    if (net == NULL || states == NULL || keys == NULL || bundles == NULL ||
        sid == NULL || mu == NULL || outcomes == NULL ||
        sigs_out == NULL || n == 0U || n > SHAMIR_MAX_PARTIES ||
        net->n != n) {
        return SIEVE_SIGN_ABORT;
    }

    sim_net_clear_messages(net);
    for (i = 0U; i < n; i++) {
        outcomes[i] = SIEVE_SIGN_ABORT;
        active[i] = 1U;
    }

    /* Round 1: send tags and packed w1 shares, then reconstruct w1 and c.
     */
    for (i = 0U; i < n; i++) {
        if (sieve_online_round1_send(&states[i], &keys[i], &bundles[i],
                                     sid, pid, mu, r1_msg) != 0) {
            active[i] = 0U;
            any_abort = 1;
            continue;
        }
        if (sim_net_broadcast(net, 0U, i, r1_msg, SIEVE_R1_MSG_BYTES) !=
            0) {
            active[i] = 0U;
            any_abort = 1;
        }
    }

    for (i = 0U; i < n; i++) {
        if (!active[i]) {
            continue;
        }
        for (s = 0U; s < n; s++) {
            peer_msgs[s] = sim_net_recv(net, 0U, s, i, &peer_lens[s]);
        }
        if (sieve_online_round1_recv(&states[i], &keys[i], peer_msgs,
                                     peer_lens) != 0) {
            active[i] = 0U;
            any_abort = 1;
        }
    }

    /* Round 2: send slot openings u_j, then evaluate Horner gates and z.
     */
    for (i = 0U; i < n; i++) {
        if (!active[i]) {
            continue;
        }
        if (sieve_online_round2_send(&states[i], &bundles[i], r2_msg) !=
            0) {
            active[i] = 0U;
            any_abort = 1;
            continue;
        }
        if (sim_net_broadcast(net, 1U, i, r2_msg, SIEVE_R2_MSG_BYTES) !=
            0) {
            active[i] = 0U;
            any_abort = 1;
        }
    }

    for (i = 0U; i < n; i++) {
        if (!active[i]) {
            continue;
        }
        for (s = 0U; s < n; s++) {
            peer_msgs[s] = sim_net_recv(net, 1U, s, i, &peer_lens[s]);
        }
        if (sieve_online_round2_recv(&states[i], &keys[i], &bundles[i],
                                     peer_msgs, peer_lens) != 0) {
            active[i] = 0U;
            any_abort = 1;
        }
    }

    /* Round 3: send degree-2t release shares, reconstruct z', verify. */
    for (i = 0U; i < n; i++) {
        if (!active[i]) {
            continue;
        }
        if (sieve_online_round3_send(&states[i], r3_msg) != 0) {
            active[i] = 0U;
            any_abort = 1;
            continue;
        }
        if (sim_net_broadcast(net, 2U, i, r3_msg, SIEVE_R3_MSG_BYTES) !=
            0) {
            active[i] = 0U;
            any_abort = 1;
        }
    }

    for (i = 0U; i < n; i++) {
        int rc;
        if (!active[i]) {
            continue;
        }
        for (s = 0U; s < n; s++) {
            peer_msgs[s] = sim_net_recv(net, 2U, s, i, &peer_lens[s]);
        }
        rc = sieve_online_round3_recv(
            &states[i], &keys[i], peer_msgs, peer_lens,
            sigs_out + i * (size_t)MLDSA_CRYPTO_BYTES);
        outcomes[i] = rc;
        if (rc == SIEVE_SIGN_ABORT) {
            active[i] = 0U;
            any_abort = 1;
        }
    }

    sieve_wipe(r1_msg, sizeof(r1_msg));
    sieve_wipe(r2_msg, sizeof(r2_msg));
    sieve_wipe(r3_msg, sizeof(r3_msg));
    for (i = 0U; i < n; i++) {
        sieve_presig_bundle_wipe(&bundles[i]);
        sieve_online_state_wipe_attempt(&states[i]);
    }

    if (any_abort) {
        return SIEVE_SIGN_ABORT;
    }

    for (i = 1U; i < n; i++) {
        if (outcomes[i] != outcomes[0]) {
            return SIEVE_SIGN_ABORT;
        }
    }
    return outcomes[0];
}

/* -------------------------------------------------------------------------
 */
/* Robust Mode A3 (n >= 4*t + 1, 3 rounds) */
/* -------------------------------------------------------------------------
 */

int sieve_online_a3_round1_send(sieve_online_state_t *state,
                                const sieve_party_key_t *key,
                                sieve_presig_bundle_t *bundle,
                                const uint8_t sid[SIEVE_SID_BYTES],
                                uint64_t pid,
                                const uint8_t mu[MLDSA_CRHBYTES],
                                uint8_t msg_out[SIEVE_R1_MSG_BYTES])
{
    uint32_t w1_packed_sh[SIEVE_W1_PACKED_LEN];

    if (state != NULL) {
        blame_clear(&state->blame);
        memset(state->noticed_mask, 0, sizeof(state->noticed_mask));
    }
    if (state == NULL || key == NULL || bundle == NULL || sid == NULL ||
        mu == NULL || msg_out == NULL || state->recv_buf == NULL ||
        state->n != key->n || 4U * key->t + 1U > key->n) {
        return online_abort_state(state);
    }
    if (bundle_try_consume(bundle) != 0) {
        return online_abort_state(state);
    }
    if (bundle->has_b5 != 0 || bundle->d_w1 != 2U * key->t) {
        sieve_presig_bundle_wipe(bundle);
        return online_abort_state(state);
    }

    state->mode = SIEVE_MODE_ROBUST_A3;
    state->d_w1 = bundle->d_w1;

    online_form_tag(state, sid, pid, mu);
    if (online_init_rs_seed(state, key, sid, pid) != 0) {
        sieve_presig_bundle_wipe(bundle);
        return online_abort_state(state);
    }

    if (pack_w1_shares(w1_packed_sh, bundle->w1_share, SIEVE_W,
                       SIEVE_DELTA) != 0) {
        sieve_wipe(w1_packed_sh, sizeof(w1_packed_sh));
        sieve_presig_bundle_wipe(bundle);
        return online_abort_state(state);
    }

    memcpy(msg_out, state->tag, SIEVE_TAG_BYTES);
    pack_fq_23(msg_out + SIEVE_TAG_BYTES, w1_packed_sh,
               SIEVE_W1_PACKED_LEN);
    sieve_wipe(w1_packed_sh, sizeof(w1_packed_sh));
    state->phase = SIEVE_PHASE_R1_SENT;
    return 0;
}

int sieve_online_a3_round1_recv(sieve_online_state_t *state,
                                const sieve_party_key_t *key,
                                const uint8_t *const *peer_msgs,
                                const size_t *peer_lens)
{
    uint32_t w1_packed_recon[SIEVE_W1_PACKED_LEN];
    uint8_t wrong_slots[SHAMIR_MAX_PARTIES];
    uint8_t rseed[32];
    size_t matching_tags = 0U;
    size_t num_wrong = 0U;
    size_t i;

    if (state == NULL || key == NULL || peer_msgs == NULL ||
        peer_lens == NULL || state->phase != SIEVE_PHASE_R1_SENT ||
        state->mode != SIEVE_MODE_ROBUST_A3) {
        return online_abort_state(state);
    }

    for (i = 0U; i < key->n; i++) {
        uint32_t *dst = state->recv_buf + i * SIEVE_RECV_STRIDE;
        if (state->noticed_mask[i] || peer_msgs[i] == NULL ||
            peer_lens[i] != SIEVE_R1_MSG_BYTES ||
            unpack_fq_23(dst, peer_msgs[i] + SIEVE_TAG_BYTES,
                         SIEVE_W1_PACKED_LEN) != 0) {
            state->recv_ptrs[i] = NULL;
            state->blame.omit_mask[i] = 1U;
            continue;
        }
        state->recv_ptrs[i] = dst;
        if (memcmp(peer_msgs[i], state->tag, SIEVE_TAG_BYTES) == 0) {
            matching_tags++;
        } else {
            state->blame.diff_mask[i] = 1U;
        }
    }
    blame_sync(&state->blame, key);

    if (matching_tags < key->n - key->t) {
        return online_abort_state(state);
    }

    online_round_rs_seed(rseed, state->rs_seed, 1U);
    if (shamir_decode_rs(w1_packed_recon, wrong_slots, &num_wrong,
                         &key->parity_2t, key->t, state->recv_ptrs,
                         SIEVE_W1_PACKED_LEN, rseed) != 0) {
        sieve_wipe(rseed, sizeof(rseed));
        return online_abort_state(state);
    }
    sieve_wipe(rseed, sizeof(rseed));

    if (online_derive_challenge(state, w1_packed_recon) != 0) {
        return online_abort_state(state);
    }

    for (i = 0U; i < num_wrong; i++) {
        state->blame.wrong_mask[wrong_slots[i]] = 1U;
    }
    blame_sync(&state->blame, key);
    state->phase = SIEVE_PHASE_R1_DONE;
    return 0;
}

int sieve_online_a3_round2_send(sieve_online_state_t *state,
                                const sieve_presig_bundle_t *bundle,
                                uint8_t msg_out[SIEVE_R2_MSG_BYTES])
{
    if (state == NULL || bundle == NULL || msg_out == NULL ||
        state->phase != SIEVE_PHASE_R1_DONE ||
        state->mode != SIEVE_MODE_ROBUST_A3) {
        return online_abort_state(state);
    }

    online_pack_slot_shares(state, bundle, msg_out);
    state->phase = SIEVE_PHASE_R2_SENT;
    return 0;
}

int sieve_online_a3_round2_recv(sieve_online_state_t *state,
                                const sieve_party_key_t *key,
                                const sieve_presig_bundle_t *bundle,
                                const uint8_t *const *peer_msgs,
                                const size_t *peer_lens)
{
    uint32_t u_open[SIEVE_SLOTS];

    if (state == NULL || key == NULL || bundle == NULL ||
        peer_msgs == NULL || peer_lens == NULL ||
        state->phase != SIEVE_PHASE_R2_SENT ||
        state->mode != SIEVE_MODE_ROBUST_A3) {
        return online_abort_state(state);
    }

    if (online_decode_rs_round(state, key, &key->parity_t, u_open,
                               peer_msgs, peer_lens, SIEVE_R2_MSG_BYTES,
                               SIEVE_SLOTS, 2U) != 0) {
        return online_abort_state(state);
    }

    online_eval_gates_and_z(state, key, bundle, u_open);
    fq_vec_add(state->release_share, state->z_share, bundle->zero_2t_share,
               SIEVE_Z);
    fq_vec_axpy(state->release_share, state->c_fail_share,
                bundle->u_mask_share, SIEVE_Z);
    state->phase = SIEVE_PHASE_R2_DONE;
    return 0;
}

int sieve_online_a3_round3_send(sieve_online_state_t *state,
                                uint8_t msg_out[SIEVE_R3_MSG_BYTES])
{
    if (state == NULL || msg_out == NULL ||
        state->phase != SIEVE_PHASE_R2_DONE ||
        state->mode != SIEVE_MODE_ROBUST_A3) {
        return online_abort_state(state);
    }

    pack_fq_23(msg_out, state->release_share, SIEVE_Z);
    state->phase = SIEVE_PHASE_R3_SENT;
    return 0;
}

int sieve_online_a3_round3_recv(sieve_online_state_t *state,
                                const sieve_party_key_t *key,
                                const uint8_t *const *peer_msgs,
                                const size_t *peer_lens,
                                uint8_t sig_out[MLDSA_CRYPTO_BYTES])
{
    uint32_t z_prime_fq[SIEVE_Z];
    int rc;

    if (state == NULL || key == NULL || peer_msgs == NULL ||
        peer_lens == NULL || sig_out == NULL ||
        state->phase != SIEVE_PHASE_R3_SENT ||
        state->mode != SIEVE_MODE_ROBUST_A3) {
        return online_abort_state(state);
    }

    if (online_decode_rs_round(state, key, &key->parity_2t, z_prime_fq,
                               peer_msgs, peer_lens, SIEVE_R3_MSG_BYTES,
                               SIEVE_Z, 3U) != 0) {
        return online_abort_state(state);
    }

    state->phase = SIEVE_PHASE_FINISHED;
    rc = online_post_process(state, key, z_prime_fq, sig_out);
    sieve_wipe(z_prime_fq, sizeof(z_prime_fq));
    sieve_online_state_wipe_attempt(state);
    return rc;
}

int sieve_online_a3_run_sim(sim_net_t *net, sieve_online_state_t *states,
                            const sieve_party_key_t *keys,
                            sieve_presig_bundle_t *bundles, size_t n,
                            const uint8_t sid[SIEVE_SID_BYTES],
                            uint64_t pid, const uint8_t mu[MLDSA_CRHBYTES],
                            const uint8_t *honest_mask, int *outcomes,
                            uint8_t *sigs_out, sieve_blame_t *blames_out)
{
    uint8_t r1_msg[SIEVE_R1_MSG_BYTES];
    uint8_t r2_msg[SIEVE_R2_MSG_BYTES];
    uint8_t r3_msg[SIEVE_R3_MSG_BYTES];
    const uint8_t *peer_msgs[SHAMIR_MAX_PARTIES];
    size_t peer_lens[SHAMIR_MAX_PARTIES];
    uint8_t active[SHAMIR_MAX_PARTIES];
    size_t i, s;
    size_t first_honest = n;

    if (net == NULL || states == NULL || keys == NULL || bundles == NULL ||
        sid == NULL || mu == NULL || outcomes == NULL ||
        sigs_out == NULL || n == 0U || n > SHAMIR_MAX_PARTIES ||
        net->n != n) {
        return SIEVE_SIGN_ABORT;
    }

    sim_net_clear_messages(net);
    for (i = 0U; i < n; i++) {
        outcomes[i] = SIEVE_SIGN_ABORT;
        active[i] = 1U;
        if (honest_mask == NULL || honest_mask[i] != 0U) {
            if (first_honest == n) {
                first_honest = i;
            }
        }
    }
    if (first_honest == n) {
        return SIEVE_SIGN_ABORT;
    }

    /* Round 1 */
    for (i = 0U; i < n; i++) {
        if (sieve_online_a3_round1_send(&states[i], &keys[i], &bundles[i],
                                        sid, pid, mu, r1_msg) != 0 ||
            sim_net_broadcast(net, 0U, i, r1_msg, SIEVE_R1_MSG_BYTES) !=
                0) {
            active[i] = 0U;
        }
    }
    for (i = 0U; i < n; i++) {
        if (!active[i]) {
            continue;
        }
        for (s = 0U; s < n; s++) {
            peer_msgs[s] = sim_net_recv(net, 0U, s, i, &peer_lens[s]);
        }
        if (sieve_online_a3_round1_recv(&states[i], &keys[i], peer_msgs,
                                        peer_lens) != 0) {
            active[i] = 0U;
        }
    }

    /* Round 2 */
    for (i = 0U; i < n; i++) {
        if (!active[i]) {
            continue;
        }
        if (sieve_online_a3_round2_send(&states[i], &bundles[i], r2_msg) !=
                0 ||
            sim_net_broadcast(net, 1U, i, r2_msg, SIEVE_R2_MSG_BYTES) !=
                0) {
            active[i] = 0U;
        }
    }
    for (i = 0U; i < n; i++) {
        if (!active[i]) {
            continue;
        }
        for (s = 0U; s < n; s++) {
            peer_msgs[s] = sim_net_recv(net, 1U, s, i, &peer_lens[s]);
        }
        if (sieve_online_a3_round2_recv(&states[i], &keys[i], &bundles[i],
                                        peer_msgs, peer_lens) != 0) {
            active[i] = 0U;
        }
    }

    /* Round 3 */
    for (i = 0U; i < n; i++) {
        if (!active[i]) {
            continue;
        }
        if (sieve_online_a3_round3_send(&states[i], r3_msg) != 0 ||
            sim_net_broadcast(net, 2U, i, r3_msg, SIEVE_R3_MSG_BYTES) !=
                0) {
            active[i] = 0U;
        }
    }
    for (i = 0U; i < n; i++) {
        if (active[i]) {
            for (s = 0U; s < n; s++) {
                peer_msgs[s] = sim_net_recv(net, 2U, s, i, &peer_lens[s]);
            }
            outcomes[i] = sieve_online_a3_round3_recv(
                &states[i], &keys[i], peer_msgs, peer_lens,
                sigs_out + i * (size_t)MLDSA_CRYPTO_BYTES);
        }
        if (blames_out != NULL) {
            blames_out[i] = states[i].blame;
        }
    }

    sieve_wipe(r1_msg, sizeof(r1_msg));
    sieve_wipe(r2_msg, sizeof(r2_msg));
    sieve_wipe(r3_msg, sizeof(r3_msg));
    for (i = 0U; i < n; i++) {
        sieve_presig_bundle_wipe(&bundles[i]);
        sieve_online_state_wipe_attempt(&states[i]);
    }

    for (i = 0U; i < n; i++) {
        if (honest_mask != NULL && honest_mask[i] == 0U) {
            continue;
        }
        if (outcomes[i] == SIEVE_SIGN_ABORT ||
            outcomes[i] != outcomes[first_honest]) {
            return SIEVE_SIGN_ABORT;
        }
        if (outcomes[i] == SIEVE_SIGN_ACCEPT &&
            memcmp(sigs_out + i * (size_t)MLDSA_CRYPTO_BYTES,
                   sigs_out + first_honest * (size_t)MLDSA_CRYPTO_BYTES,
                   MLDSA_CRYPTO_BYTES) != 0) {
            return SIEVE_SIGN_ABORT;
        }
    }
    return outcomes[first_honest];
}

/* -------------------------------------------------------------------------
 */
/* Robust Mode B5 (n >= 3*t + 1, 5 rounds) */
/* -------------------------------------------------------------------------
 */

int sieve_online_b5_round1_send(sieve_online_state_t *state,
                                const sieve_party_key_t *key,
                                sieve_presig_bundle_t *bundle,
                                const uint8_t sid[SIEVE_SID_BYTES],
                                uint64_t pid,
                                const uint8_t mu[MLDSA_CRHBYTES],
                                uint8_t msg_out[SIEVE_B5_R1_MSG_BYTES])
{
    if (state != NULL) {
        blame_clear(&state->blame);
        memset(state->noticed_mask, 0, sizeof(state->noticed_mask));
    }
    if (state == NULL || key == NULL || bundle == NULL || sid == NULL ||
        mu == NULL || msg_out == NULL || state->recv_buf == NULL ||
        state->n != key->n || 3U * key->t + 1U > key->n) {
        return online_abort_state(state);
    }
    if (bundle_try_consume(bundle) != 0) {
        return online_abort_state(state);
    }
    if (bundle->has_b5 == 0 || bundle->d_w1 != key->t) {
        sieve_presig_bundle_wipe(bundle);
        return online_abort_state(state);
    }

    state->mode = SIEVE_MODE_ROBUST_B5;
    state->d_w1 = bundle->d_w1;

    online_form_tag(state, sid, pid, mu);
    online_tag_digest(state, key);
    if (online_init_rs_seed(state, key, sid, pid) != 0) {
        sieve_presig_bundle_wipe(bundle);
        return online_abort_state(state);
    }

    memcpy(msg_out, state->tag, SIEVE_TAG_BYTES);
    state->phase = SIEVE_PHASE_R1_SENT;
    return 0;
}

int sieve_online_b5_round1_recv(sieve_online_state_t *state,
                                const sieve_party_key_t *key,
                                const uint8_t *const *peer_msgs,
                                const size_t *peer_lens)
{
    size_t matching_tags = 0U;
    size_t i;

    if (state == NULL || key == NULL || peer_msgs == NULL ||
        peer_lens == NULL || state->phase != SIEVE_PHASE_R1_SENT ||
        state->mode != SIEVE_MODE_ROBUST_B5) {
        return online_abort_state(state);
    }

    for (i = 0U; i < key->n; i++) {
        if (state->noticed_mask[i] || peer_msgs[i] == NULL ||
            peer_lens[i] != SIEVE_B5_R1_MSG_BYTES) {
            state->blame.omit_mask[i] = 1U;
            continue;
        }
        if (memcmp(peer_msgs[i], state->tag, SIEVE_TAG_BYTES) == 0) {
            matching_tags++;
        } else {
            state->blame.diff_mask[i] = 1U;
        }
    }
    blame_sync(&state->blame, key);

    if (matching_tags < key->n - key->t) {
        return online_abort_state(state);
    }

    state->phase = SIEVE_PHASE_R1_DONE;
    return 0;
}

int sieve_online_b5_round2_send(sieve_online_state_t *state,
                                const sieve_presig_bundle_t *bundle,
                                uint8_t msg_out[SIEVE_B5_R2_MSG_BYTES])
{
    uint32_t w1_packed_sh[SIEVE_W1_PACKED_LEN];

    if (state == NULL || bundle == NULL || msg_out == NULL ||
        state->phase != SIEVE_PHASE_R1_DONE ||
        state->mode != SIEVE_MODE_ROBUST_B5) {
        return online_abort_state(state);
    }

    if (pack_w1_shares(w1_packed_sh, bundle->w1_share, SIEVE_W,
                       SIEVE_DELTA) != 0) {
        sieve_wipe(w1_packed_sh, sizeof(w1_packed_sh));
        return online_abort_state(state);
    }

    pack_fq_23(msg_out, w1_packed_sh, SIEVE_W1_PACKED_LEN);
    memcpy(msg_out + SIEVE_R1_W1_BYTES, state->tag_digest,
           SIEVE_B5_DIGEST_BYTES);
    sieve_wipe(w1_packed_sh, sizeof(w1_packed_sh));
    state->phase = SIEVE_PHASE_R2_SENT;
    return 0;
}

int sieve_online_b5_round2_recv(sieve_online_state_t *state,
                                const sieve_party_key_t *key,
                                const uint8_t *const *peer_msgs,
                                const size_t *peer_lens)
{
    uint32_t w1_packed_recon[SIEVE_W1_PACKED_LEN];
    uint8_t wrong_slots[SHAMIR_MAX_PARTIES];
    uint8_t rseed[32];
    size_t num_wrong = 0U;
    size_t i;

    if (state == NULL || key == NULL || peer_msgs == NULL ||
        peer_lens == NULL || state->phase != SIEVE_PHASE_R2_SENT ||
        state->mode != SIEVE_MODE_ROBUST_B5) {
        return online_abort_state(state);
    }

    for (i = 0U; i < key->n; i++) {
        uint32_t *dst = state->recv_buf + i * SIEVE_RECV_STRIDE;
        if (state->noticed_mask[i] || peer_msgs[i] == NULL ||
            peer_lens[i] != SIEVE_B5_R2_MSG_BYTES ||
            unpack_fq_23(dst, peer_msgs[i], SIEVE_W1_PACKED_LEN) != 0) {
            state->recv_ptrs[i] = NULL;
            state->blame.omit_mask[i] = 1U;
        } else if (memcmp(peer_msgs[i] + SIEVE_R1_W1_BYTES,
                          state->tag_digest, SIEVE_B5_DIGEST_BYTES) != 0) {
            state->recv_ptrs[i] = NULL;
            state->blame.diff_mask[i] = 1U;
        } else {
            state->recv_ptrs[i] = dst;
        }
    }
    blame_sync(&state->blame, key);

    online_round_rs_seed(rseed, state->rs_seed, 2U);
    if (shamir_decode_rs(w1_packed_recon, wrong_slots, &num_wrong,
                         &key->parity_t, key->t, state->recv_ptrs,
                         SIEVE_W1_PACKED_LEN, rseed) != 0) {
        sieve_wipe(rseed, sizeof(rseed));
        return online_abort_state(state);
    }
    sieve_wipe(rseed, sizeof(rseed));

    if (online_derive_challenge(state, w1_packed_recon) != 0) {
        return online_abort_state(state);
    }

    for (i = 0U; i < num_wrong; i++) {
        state->blame.wrong_mask[wrong_slots[i]] = 1U;
    }
    blame_sync(&state->blame, key);
    state->phase = SIEVE_PHASE_R2_DONE;
    return 0;
}

int sieve_online_b5_round3_send(sieve_online_state_t *state,
                                const sieve_presig_bundle_t *bundle,
                                uint8_t msg_out[SIEVE_B5_R3_MSG_BYTES])
{
    if (state == NULL || bundle == NULL || msg_out == NULL ||
        state->phase != SIEVE_PHASE_R2_DONE ||
        state->mode != SIEVE_MODE_ROBUST_B5) {
        return online_abort_state(state);
    }

    online_pack_slot_shares(state, bundle, msg_out);
    memcpy(msg_out + SIEVE_R2_MSG_BYTES, state->tag_digest,
           SIEVE_B5_DIGEST_BYTES);
    state->phase = SIEVE_PHASE_R3_SENT;
    return 0;
}

int sieve_online_b5_round3_recv(sieve_online_state_t *state,
                                const sieve_party_key_t *key,
                                const sieve_presig_bundle_t *bundle,
                                const uint8_t *const *peer_msgs,
                                const size_t *peer_lens)
{
    uint32_t u_open[SIEVE_SLOTS];

    if (state == NULL || key == NULL || bundle == NULL ||
        peer_msgs == NULL || peer_lens == NULL ||
        state->phase != SIEVE_PHASE_R3_SENT ||
        state->mode != SIEVE_MODE_ROBUST_B5) {
        return online_abort_state(state);
    }

    if (online_decode_rs_round(state, key, &key->parity_t, u_open,
                               peer_msgs, peer_lens, SIEVE_B5_R3_MSG_BYTES,
                               SIEVE_SLOTS, 3U) != 0) {
        return online_abort_state(state);
    }

    online_eval_gates_and_z(state, key, bundle, u_open);
    state->phase = SIEVE_PHASE_R3_DONE;
    return 0;
}

int sieve_online_b5_round4_send(sieve_online_state_t *state,
                                const sieve_presig_bundle_t *bundle,
                                uint8_t msg_out[SIEVE_B5_R4_MSG_BYTES])
{
    if (state == NULL || bundle == NULL || msg_out == NULL ||
        state->phase != SIEVE_PHASE_R3_DONE ||
        state->mode != SIEVE_MODE_ROBUST_B5 || bundle->has_b5 == 0) {
        return online_abort_state(state);
    }

    state->d_open_share = fq_sub(state->c_fail_share, bundle->theta_share);
    pack_fq_23(msg_out, &state->d_open_share, 1U);
    memcpy(msg_out + 3U, state->tag_digest, SIEVE_B5_DIGEST_BYTES);
    state->phase = SIEVE_PHASE_R4_SENT;
    return 0;
}

int sieve_online_b5_round4_recv(sieve_online_state_t *state,
                                const sieve_party_key_t *key,
                                const uint8_t *const *peer_msgs,
                                const size_t *peer_lens)
{
    uint32_t d_val = 0U;

    if (state == NULL || key == NULL || peer_msgs == NULL ||
        peer_lens == NULL || state->phase != SIEVE_PHASE_R4_SENT ||
        state->mode != SIEVE_MODE_ROBUST_B5) {
        return online_abort_state(state);
    }

    if (online_decode_rs_round(state, key, &key->parity_t, &d_val,
                               peer_msgs, peer_lens, SIEVE_B5_R4_MSG_BYTES,
                               1U, 4U) != 0) {
        return online_abort_state(state);
    }

    state->d_open = d_val;
    state->phase = SIEVE_PHASE_R4_DONE;
    return 0;
}

int sieve_online_b5_round5_send(sieve_online_state_t *state,
                                const sieve_presig_bundle_t *bundle,
                                uint8_t msg_out[SIEVE_B5_R5_MSG_BYTES])
{
    if (state == NULL || bundle == NULL || msg_out == NULL ||
        state->phase != SIEVE_PHASE_R4_DONE ||
        state->mode != SIEVE_MODE_ROBUST_B5 || bundle->has_b5 == 0) {
        return online_abort_state(state);
    }

    fq_vec_add(state->release_share, state->z_share, bundle->theta_u_share,
               SIEVE_Z);
    fq_vec_axpy(state->release_share, state->d_open, bundle->u_mask_share,
                SIEVE_Z);
    pack_fq_23(msg_out, state->release_share, SIEVE_Z);
    memcpy(msg_out + SIEVE_R3_MSG_BYTES, state->tag_digest,
           SIEVE_B5_DIGEST_BYTES);
    state->phase = SIEVE_PHASE_R5_SENT;
    return 0;
}

int sieve_online_b5_round5_recv(sieve_online_state_t *state,
                                const sieve_party_key_t *key,
                                const uint8_t *const *peer_msgs,
                                const size_t *peer_lens,
                                uint8_t sig_out[MLDSA_CRYPTO_BYTES])
{
    uint32_t z_prime_fq[SIEVE_Z];
    int rc;

    if (state == NULL || key == NULL || peer_msgs == NULL ||
        peer_lens == NULL || sig_out == NULL ||
        state->phase != SIEVE_PHASE_R5_SENT ||
        state->mode != SIEVE_MODE_ROBUST_B5) {
        return online_abort_state(state);
    }

    if (online_decode_rs_round(state, key, &key->parity_t, z_prime_fq,
                               peer_msgs, peer_lens, SIEVE_B5_R5_MSG_BYTES,
                               SIEVE_Z, 5U) != 0) {
        return online_abort_state(state);
    }

    state->phase = SIEVE_PHASE_FINISHED;
    rc = online_post_process(state, key, z_prime_fq, sig_out);
    sieve_wipe(z_prime_fq, sizeof(z_prime_fq));
    sieve_online_state_wipe_attempt(state);
    return rc;
}

int sieve_online_b5_run_sim(sim_net_t *net, sieve_online_state_t *states,
                            const sieve_party_key_t *keys,
                            sieve_presig_bundle_t *bundles, size_t n,
                            const uint8_t sid[SIEVE_SID_BYTES],
                            uint64_t pid, const uint8_t mu[MLDSA_CRHBYTES],
                            const uint8_t *honest_mask, int *outcomes,
                            uint8_t *sigs_out, sieve_blame_t *blames_out)
{
    uint8_t r1_msg[SIEVE_B5_R1_MSG_BYTES];
    uint8_t r2_msg[SIEVE_B5_R2_MSG_BYTES];
    uint8_t r3_msg[SIEVE_B5_R3_MSG_BYTES];
    uint8_t r4_msg[SIEVE_B5_R4_MSG_BYTES];
    uint8_t r5_msg[SIEVE_B5_R5_MSG_BYTES];
    const uint8_t *peer_msgs[SHAMIR_MAX_PARTIES];
    size_t peer_lens[SHAMIR_MAX_PARTIES];
    uint8_t active[SHAMIR_MAX_PARTIES];
    size_t i, s;
    size_t first_honest = n;

    if (net == NULL || states == NULL || keys == NULL || bundles == NULL ||
        sid == NULL || mu == NULL || outcomes == NULL ||
        sigs_out == NULL || n == 0U || n > SHAMIR_MAX_PARTIES ||
        net->n != n) {
        return SIEVE_SIGN_ABORT;
    }

    sim_net_clear_messages(net);
    for (i = 0U; i < n; i++) {
        outcomes[i] = SIEVE_SIGN_ABORT;
        active[i] = 1U;
        if (honest_mask == NULL || honest_mask[i] != 0U) {
            if (first_honest == n) {
                first_honest = i;
            }
        }
    }
    if (first_honest == n) {
        return SIEVE_SIGN_ABORT;
    }

    /* Round 1: tags */
    for (i = 0U; i < n; i++) {
        if (sieve_online_b5_round1_send(&states[i], &keys[i], &bundles[i],
                                        sid, pid, mu, r1_msg) != 0 ||
            sim_net_broadcast(net, 0U, i, r1_msg, SIEVE_B5_R1_MSG_BYTES) !=
                0) {
            active[i] = 0U;
        }
    }
    for (i = 0U; i < n; i++) {
        if (!active[i]) {
            continue;
        }
        for (s = 0U; s < n; s++) {
            peer_msgs[s] = sim_net_recv(net, 0U, s, i, &peer_lens[s]);
        }
        if (sieve_online_b5_round1_recv(&states[i], &keys[i], peer_msgs,
                                        peer_lens) != 0) {
            active[i] = 0U;
        }
    }

    /* Round 2: degree-t packed w1 shares */
    for (i = 0U; i < n; i++) {
        if (!active[i]) {
            continue;
        }
        if (sieve_online_b5_round2_send(&states[i], &bundles[i], r2_msg) !=
                0 ||
            sim_net_broadcast(net, 1U, i, r2_msg, SIEVE_B5_R2_MSG_BYTES) !=
                0) {
            active[i] = 0U;
        }
    }
    for (i = 0U; i < n; i++) {
        if (!active[i]) {
            continue;
        }
        for (s = 0U; s < n; s++) {
            peer_msgs[s] = sim_net_recv(net, 1U, s, i, &peer_lens[s]);
        }
        if (sieve_online_b5_round2_recv(&states[i], &keys[i], peer_msgs,
                                        peer_lens) != 0) {
            active[i] = 0U;
        }
    }

    /* Round 3: degree-t slot openings */
    for (i = 0U; i < n; i++) {
        if (!active[i]) {
            continue;
        }
        if (sieve_online_b5_round3_send(&states[i], &bundles[i], r3_msg) !=
                0 ||
            sim_net_broadcast(net, 2U, i, r3_msg, SIEVE_B5_R3_MSG_BYTES) !=
                0) {
            active[i] = 0U;
        }
    }
    for (i = 0U; i < n; i++) {
        if (!active[i]) {
            continue;
        }
        for (s = 0U; s < n; s++) {
            peer_msgs[s] = sim_net_recv(net, 2U, s, i, &peer_lens[s]);
        }
        if (sieve_online_b5_round3_recv(&states[i], &keys[i], &bundles[i],
                                        peer_msgs, peer_lens) != 0) {
            active[i] = 0U;
        }
    }

    /* Round 4: degree-t masked failure count d = C - theta */
    for (i = 0U; i < n; i++) {
        if (!active[i]) {
            continue;
        }
        if (sieve_online_b5_round4_send(&states[i], &bundles[i], r4_msg) !=
                0 ||
            sim_net_broadcast(net, 3U, i, r4_msg, SIEVE_B5_R4_MSG_BYTES) !=
                0) {
            active[i] = 0U;
        }
    }
    for (i = 0U; i < n; i++) {
        if (!active[i]) {
            continue;
        }
        for (s = 0U; s < n; s++) {
            peer_msgs[s] = sim_net_recv(net, 3U, s, i, &peer_lens[s]);
        }
        if (sieve_online_b5_round4_recv(&states[i], &keys[i], peer_msgs,
                                        peer_lens) != 0) {
            active[i] = 0U;
        }
    }

    /* Round 5: degree-t release z + d * rho + theta * rho */
    for (i = 0U; i < n; i++) {
        if (!active[i]) {
            continue;
        }
        if (sieve_online_b5_round5_send(&states[i], &bundles[i], r5_msg) !=
                0 ||
            sim_net_broadcast(net, 4U, i, r5_msg, SIEVE_B5_R5_MSG_BYTES) !=
                0) {
            active[i] = 0U;
        }
    }
    for (i = 0U; i < n; i++) {
        if (active[i]) {
            for (s = 0U; s < n; s++) {
                peer_msgs[s] = sim_net_recv(net, 4U, s, i, &peer_lens[s]);
            }
            outcomes[i] = sieve_online_b5_round5_recv(
                &states[i], &keys[i], peer_msgs, peer_lens,
                sigs_out + i * (size_t)MLDSA_CRYPTO_BYTES);
        }
        if (blames_out != NULL) {
            blames_out[i] = states[i].blame;
        }
    }

    sieve_wipe(r1_msg, sizeof(r1_msg));
    sieve_wipe(r2_msg, sizeof(r2_msg));
    sieve_wipe(r3_msg, sizeof(r3_msg));
    sieve_wipe(r4_msg, sizeof(r4_msg));
    sieve_wipe(r5_msg, sizeof(r5_msg));
    for (i = 0U; i < n; i++) {
        sieve_presig_bundle_wipe(&bundles[i]);
        sieve_online_state_wipe_attempt(&states[i]);
    }

    for (i = 0U; i < n; i++) {
        if (honest_mask != NULL && honest_mask[i] == 0U) {
            continue;
        }
        if (outcomes[i] == SIEVE_SIGN_ABORT ||
            outcomes[i] != outcomes[first_honest]) {
            return SIEVE_SIGN_ABORT;
        }
        if (outcomes[i] == SIEVE_SIGN_ACCEPT &&
            memcmp(sigs_out + i * (size_t)MLDSA_CRYPTO_BYTES,
                   sigs_out + first_honest * (size_t)MLDSA_CRYPTO_BYTES,
                   MLDSA_CRYPTO_BYTES) != 0) {
            return SIEVE_SIGN_ABORT;
        }
    }
    return outcomes[first_honest];
}

void sieve_presig_prefetch(const sieve_presig_bundle_t *bundle)
{
    static int sel = -1;
    const char *p, *end;
    if (sel < 0) {
        /* Off by default: no measured gain (the tables are reread from
           memory during the round anyway); SIEVE_PRESIG_PREFETCH=1. */
        const char *env = getenv("SIEVE_PRESIG_PREFETCH");
        sel = (env != NULL && env[0] == '1') ? 1 : 0;
    }
    if (!sel || bundle == NULL) {
        return;
    }
    p = (const char *)bundle->a_share;
    end = (const char *)bundle + sizeof(*bundle);
    for (; p < end; p += 64) {
        __builtin_prefetch(p, 0, 2);
    }
}
