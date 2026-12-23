/*
 * In-process point-to-point network simulator for threshold ML-DSA rounds.
 */

#include "protocol/sim_net.h"

#include <stdlib.h>
#include <string.h>

#include "pack/pack.h"

/* Room for the tag digest that Mode B5 appends to rounds >= 2: at most
 * 64 bytes (ML-DSA-87); this file is shared by all parameter sets. */
#define SIM_NET_DIGEST_SLACK 64U

int sim_net_init(sim_net_t *net, size_t n, size_t cap_r1, size_t cap_r2,
                 size_t cap_r3)
{
    size_t caps[SIM_NET_NUM_ROUNDS];
    size_t pairs;
    size_t r;

    if (net == NULL || n == 0U || n > SHAMIR_MAX_PARTIES || cap_r1 == 0U ||
        cap_r2 == 0U || cap_r3 == 0U) {
        return -1;
    }

    memset(net, 0, sizeof(*net));
    net->n = n;
    caps[0] = cap_r1;
    caps[1] = ((cap_r2 > cap_r1) ? cap_r2 : cap_r1) + SIM_NET_DIGEST_SLACK;
    caps[2] = ((cap_r3 > cap_r2) ? cap_r3 : cap_r2) + SIM_NET_DIGEST_SLACK;
    caps[3] = ((cap_r2 > 16U) ? cap_r2 : 16U) + SIM_NET_DIGEST_SLACK;
    caps[4] = cap_r3 + SIM_NET_DIGEST_SLACK;
    pairs = n * n;

    for (r = 0U; r < SIM_NET_NUM_ROUNDS; r++) {
        net->round_cap[r] = caps[r];
        net->round_buf[r] = (uint8_t *)calloc(pairs * caps[r], 1U);
        net->round_len[r] = (size_t *)calloc(pairs, sizeof(size_t));
        net->round_present[r] = (uint8_t *)calloc(pairs, sizeof(uint8_t));
        if (net->round_buf[r] == NULL || net->round_len[r] == NULL ||
            net->round_present[r] == NULL) {
            sim_net_free(net);
            return -1;
        }
    }

    return 0;
}

void sim_net_free(sim_net_t *net)
{
    size_t r;

    if (net == NULL) {
        return;
    }
    for (r = 0U; r < SIM_NET_NUM_ROUNDS; r++) {
        free(net->round_buf[r]);
        free(net->round_len[r]);
        free(net->round_present[r]);
    }
    memset(net, 0, sizeof(*net));
}

void sim_net_clear_messages(sim_net_t *net)
{
    size_t pairs;
    size_t r;

    if (net == NULL || net->n == 0U) {
        return;
    }
    pairs = net->n * net->n;
    for (r = 0U; r < SIM_NET_NUM_ROUNDS; r++) {
        memset(net->round_len[r], 0, pairs * sizeof(size_t));
        memset(net->round_present[r], 0, pairs * sizeof(uint8_t));
    }
    memset(net->bytes_sent, 0, sizeof(net->bytes_sent));
    memset(net->bytes_per_peer, 0, sizeof(net->bytes_per_peer));
}

void sim_net_clear_corrupt(sim_net_t *net)
{
    if (net == NULL) {
        return;
    }
    net->num_corrupt = 0U;
    memset(net->corrupt_rules, 0, sizeof(net->corrupt_rules));
}

void sim_net_reset(sim_net_t *net)
{
    sim_net_clear_messages(net);
    sim_net_clear_corrupt(net);
}

static int validate_corrupt_rule(const sim_net_t *net,
                                 const sim_corrupt_rule_t *rule)
{
    if (net == NULL || rule == NULL || rule->round >= SIM_NET_NUM_ROUNDS ||
        rule->sender_idx >= net->n || rule->target_idx < -1 ||
        rule->target_idx >= (int)net->n) {
        return -1;
    }
    switch (rule->kind) {
        case SIM_CORRUPT_ADD_SHARE:
            if (rule->num_elems == 0U || rule->index >= rule->num_elems ||
                rule->delta == 0U || rule->delta >= FQ_Q) {
                return -1;
            }
            return 0;
        case SIM_CORRUPT_XOR_BYTE:
            if (rule->delta == 0U || rule->delta > 0xFFU) {
                return -1;
            }
            return 0;
        case SIM_CORRUPT_DROP:
            return 0;
        case SIM_CORRUPT_RANDOM_SHARES:
            if (rule->num_elems == 0U) {
                return -1;
            }
            return 0;
        default:
            return -1;
    }
}

int sim_net_add_corrupt(sim_net_t *net, const sim_corrupt_rule_t *rule)
{
    if (validate_corrupt_rule(net, rule) != 0 ||
        net->num_corrupt >= SIM_NET_MAX_CORRUPT_RULES) {
        return -1;
    }
    net->corrupt_rules[net->num_corrupt++] = *rule;
    return 0;
}

int sim_net_corrupt_share(sim_net_t *net, size_t round, size_t sender_idx,
                          int target_idx, size_t payload_offset,
                          size_t num_elems, size_t elem_idx,
                          uint32_t delta_fq)
{
    sim_corrupt_rule_t rule;

    memset(&rule, 0, sizeof(rule));
    rule.kind = SIM_CORRUPT_ADD_SHARE;
    rule.round = round;
    rule.sender_idx = sender_idx;
    rule.target_idx = target_idx;
    rule.payload_offset = payload_offset;
    rule.num_elems = num_elems;
    rule.index = elem_idx;
    rule.delta = delta_fq;
    if (validate_corrupt_rule(net, &rule) != 0) {
        return -1;
    }
    net->corrupt_rules[0] = rule;
    net->num_corrupt = 1U;
    return 0;
}

int sim_net_corrupt_byte(sim_net_t *net, size_t round, size_t sender_idx,
                         int target_idx, size_t byte_idx, uint8_t xor_mask)
{
    sim_corrupt_rule_t rule;

    memset(&rule, 0, sizeof(rule));
    rule.kind = SIM_CORRUPT_XOR_BYTE;
    rule.round = round;
    rule.sender_idx = sender_idx;
    rule.target_idx = target_idx;
    rule.index = byte_idx;
    rule.delta = (uint32_t)xor_mask;
    if (validate_corrupt_rule(net, &rule) != 0) {
        return -1;
    }
    net->corrupt_rules[0] = rule;
    net->num_corrupt = 1U;
    return 0;
}

int sim_net_corrupt_drop(sim_net_t *net, size_t round, size_t sender_idx,
                         int target_idx)
{
    sim_corrupt_rule_t rule;

    memset(&rule, 0, sizeof(rule));
    rule.kind = SIM_CORRUPT_DROP;
    rule.round = round;
    rule.sender_idx = sender_idx;
    rule.target_idx = target_idx;
    if (validate_corrupt_rule(net, &rule) != 0) {
        return -1;
    }
    net->corrupt_rules[0] = rule;
    net->num_corrupt = 1U;
    return 0;
}

static uint64_t sim_splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

static uint32_t sim_rand_fq(uint64_t *state)
{
    const uint64_t limit = (UINT64_MAX / (uint64_t)FQ_Q) * (uint64_t)FQ_Q;
    uint64_t v;
    do {
        v = sim_splitmix64(state);
    } while (v >= limit);
    return (uint32_t)(v % (uint64_t)FQ_Q);
}

static void apply_share_corruption(uint8_t *msg_buf, size_t msg_len,
                                   const sim_corrupt_rule_t *rule,
                                   size_t dst_idx)
{
    uint32_t stack_elems[2048];
    uint32_t *elems = stack_elems;
    size_t packed_bytes = pack_fq_23_bytes(rule->num_elems);

    if (rule->payload_offset + packed_bytes > msg_len) {
        return;
    }
    if (rule->num_elems > 2048U) {
        elems = (uint32_t *)malloc(rule->num_elems * sizeof(uint32_t));
        if (elems == NULL) {
            return;
        }
    }

    if (unpack_fq_23(elems, msg_buf + rule->payload_offset,
                     rule->num_elems) == 0) {
        if (rule->kind == SIM_CORRUPT_ADD_SHARE) {
            elems[rule->index] = fq_add(elems[rule->index], rule->delta);
        } else if (rule->kind == SIM_CORRUPT_RANDOM_SHARES) {
            uint64_t st = ((uint64_t)rule->delta << 32U) ^
                          ((uint64_t)rule->round << 24U) ^
                          ((uint64_t)rule->sender_idx << 16U) ^
                          ((uint64_t)dst_idx << 8U) ^
                          (uint64_t)rule->index ^ 0x53494D524E445348ULL;
            int any_diff = 0;
            size_t j;
            for (j = 0U; j < rule->num_elems; j++) {
                uint32_t v = sim_rand_fq(&st);
                if (v != elems[j]) {
                    any_diff = 1;
                }
                elems[j] = v;
            }
            if (!any_diff) {
                elems[0] = fq_add(elems[0], 1U);
            }
        }
        pack_fq_23(msg_buf + rule->payload_offset, elems, rule->num_elems);
    }

    if (elems != stack_elems) {
        free(elems);
    }
}

static int apply_link_corruptions(const sim_net_t *net, size_t round,
                                  size_t sender_idx, size_t dst_idx,
                                  uint8_t *dst_buf, size_t len)
{
    size_t k;

    for (k = 0U; k < net->num_corrupt; k++) {
        const sim_corrupt_rule_t *r = &net->corrupt_rules[k];
        if (r->kind == SIM_CORRUPT_DROP && r->round == round &&
            r->sender_idx == sender_idx &&
            (r->target_idx < 0 || (size_t)r->target_idx == dst_idx)) {
            return 1;
        }
    }

    for (k = 0U; k < net->num_corrupt; k++) {
        const sim_corrupt_rule_t *r = &net->corrupt_rules[k];
        if (r->round == round && r->sender_idx == sender_idx &&
            (r->target_idx < 0 || (size_t)r->target_idx == dst_idx)) {
            if (r->kind == SIM_CORRUPT_ADD_SHARE ||
                r->kind == SIM_CORRUPT_RANDOM_SHARES) {
                apply_share_corruption(dst_buf, len, r, dst_idx);
            } else if (r->kind == SIM_CORRUPT_XOR_BYTE && r->index < len) {
                dst_buf[r->index] ^= (uint8_t)r->delta;
            }
        }
    }

    return 0;
}

int sim_net_ensure_cap(sim_net_t *net, size_t round, size_t min_cap)
{
    size_t old_cap;
    size_t new_cap;
    size_t pairs;
    size_t s;
    uint8_t *new_buf;

    if (net == NULL || net->n == 0U || round >= SIM_NET_NUM_ROUNDS) {
        return -1;
    }
    old_cap = net->round_cap[round];
    if (min_cap <= old_cap) {
        return 0;
    }
    new_cap = old_cap * 2U;
    if (new_cap < min_cap) {
        new_cap = min_cap;
    }
    pairs = net->n * net->n;
    new_buf = (uint8_t *)calloc(pairs * new_cap, 1U);
    if (new_buf == NULL) {
        return -1;
    }
    for (s = 0U; s < pairs; s++) {
        if (net->round_present[round][s] != 0U &&
            net->round_len[round][s] > 0U) {
            memcpy(new_buf + s * new_cap,
                   net->round_buf[round] + s * old_cap,
                   net->round_len[round][s]);
        }
    }
    free(net->round_buf[round]);
    net->round_buf[round] = new_buf;
    net->round_cap[round] = new_cap;
    return 0;
}

int sim_net_send(sim_net_t *net, size_t round, size_t sender_idx,
                 size_t dst_idx, const uint8_t *msg, size_t len)
{
    size_t cap;
    size_t slot;
    uint8_t *dst_buf;

    if (net == NULL || (len > 0U && msg == NULL) ||
        round >= SIM_NET_NUM_ROUNDS || sender_idx >= net->n ||
        dst_idx >= net->n) {
        return -1;
    }
    if (len > net->round_cap[round]) {
        if (sim_net_ensure_cap(net, round, len) != 0) {
            return -1;
        }
    }

    cap = net->round_cap[round];
    slot = sender_idx * net->n + dst_idx;

    if (dst_idx == sender_idx) {
        if (len > 0U) {
            memcpy(net->round_buf[round] + slot * cap, msg, len);
        }
        net->round_len[round][slot] = len;
        net->round_present[round][slot] = 1U;
        return 0;
    }

    dst_buf = net->round_buf[round] + slot * cap;
    if (len > 0U) {
        memcpy(dst_buf, msg, len);
    }
    if (net->num_corrupt > 0U &&
        apply_link_corruptions(net, round, sender_idx, dst_idx, dst_buf,
                               len) != 0) {
        net->round_present[round][slot] = 0U;
        net->round_len[round][slot] = 0U;
        return 0;
    }

    net->round_len[round][slot] = len;
    net->round_present[round][slot] = 1U;
    net->bytes_sent[sender_idx][round] += (uint64_t)len;
    if (net->n > 1U) {
        net->bytes_per_peer[sender_idx][round] =
            net->bytes_sent[sender_idx][round] / (uint64_t)(net->n - 1U);
    }
    return 0;
}

int sim_net_broadcast(sim_net_t *net, size_t round, size_t sender_idx,
                      const uint8_t *msg, size_t len)
{
    size_t cap;
    size_t dst;
    size_t self_slot;

    if (net == NULL || msg == NULL || round >= SIM_NET_NUM_ROUNDS ||
        sender_idx >= net->n) {
        return -1;
    }
    if (len > net->round_cap[round]) {
        if (sim_net_ensure_cap(net, round, len) != 0) {
            return -1;
        }
    }

    cap = net->round_cap[round];
    self_slot = sender_idx * net->n + sender_idx;
    memcpy(net->round_buf[round] + self_slot * cap, msg, len);
    net->round_len[round][self_slot] = len;
    net->round_present[round][self_slot] = 1U;

    for (dst = 0U; dst < net->n; dst++) {
        size_t slot;
        uint8_t *dst_buf;

        if (dst == sender_idx) {
            continue;
        }

        slot = sender_idx * net->n + dst;
        dst_buf = net->round_buf[round] + slot * cap;
        memcpy(dst_buf, msg, len);
        if (net->num_corrupt > 0U &&
            apply_link_corruptions(net, round, sender_idx, dst, dst_buf,
                                   len) != 0) {
            net->round_present[round][slot] = 0U;
            net->round_len[round][slot] = 0U;
            continue;
        }

        net->round_len[round][slot] = len;
        net->round_present[round][slot] = 1U;
        net->bytes_sent[sender_idx][round] += (uint64_t)len;
    }

    if (net->n > 1U) {
        net->bytes_per_peer[sender_idx][round] =
            net->bytes_sent[sender_idx][round] / (uint64_t)(net->n - 1U);
    }
    return 0;
}

const uint8_t *sim_net_recv(const sim_net_t *net, size_t round,
                            size_t sender_idx, size_t receiver_idx,
                            size_t *len_out)
{
    size_t slot;

    if (len_out != NULL) {
        *len_out = 0U;
    }
    if (net == NULL || round >= SIM_NET_NUM_ROUNDS ||
        sender_idx >= net->n || receiver_idx >= net->n) {
        return NULL;
    }

    slot = sender_idx * net->n + receiver_idx;
    if (net->round_present[round][slot] == 0U) {
        return NULL;
    }
    if (len_out != NULL) {
        *len_out = net->round_len[round][slot];
    }
    return net->round_buf[round] + slot * net->round_cap[round];
}
