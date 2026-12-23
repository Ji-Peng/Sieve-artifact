#include "notice.h"

#include <stdlib.h>
#include <string.h>

/* Notice payload, all integers big-endian: version (1), scope (1),
 * context (32), request label (32), wave (4), index (4), first round (1),
 * zero padding (2). Scope 2 stores the pid in the first eight label bytes;
 * its remaining label bytes, wave and index are zero. Scope 1 uses index
 * UINT32_MAX and starts at round 1. The channel authenticates the sender.
 */
static uint32_t read32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static void write32(uint8_t *p, uint32_t x)
{
    p[0] = (uint8_t)(x >> 24);
    p[1] = (uint8_t)(x >> 16);
    p[2] = (uint8_t)(x >> 8);
    p[3] = (uint8_t)x;
}

static int canonical(const sieve_notice_t *n, uint8_t last_round)
{
    size_t i;
    if (n->scope == SIEVE_NOTICE_REQUEST) {
        return n->index == UINT32_MAX && n->first_round == 1U;
    }
    if (n->scope != SIEVE_NOTICE_ATTEMPT &&
        n->scope != SIEVE_NOTICE_BARE) {
        return 0;
    }
    if (n->first_round < 2U || n->first_round > last_round) {
        return 0;
    }
    if (n->scope == SIEVE_NOTICE_BARE) {
        if (n->wave != 0U || n->index != 0U) {
            return 0;
        }
        for (i = 8U; i < sizeof(n->label); i++) {
            if (n->label[i] != 0U) {
                return 0;
            }
        }
    }
    return 1;
}

int sieve_notice_encode(uint8_t out[SIEVE_NOTICE_BYTES],
                        const sieve_notice_t *n, uint8_t last_round)
{
    if (out == NULL || n == NULL || !canonical(n, last_round)) {
        return -1;
    }
    out[0] = 2U;
    out[1] = n->scope;
    memcpy(out + 2U, n->context, 32U);
    memcpy(out + 34U, n->label, 32U);
    write32(out + 66U, n->wave);
    write32(out + 70U, n->index);
    out[74] = n->first_round;
    out[75] = 0U;
    out[76] = 0U;
    return 0;
}

int sieve_notice_decode(sieve_notice_t *n, const uint8_t *buf, size_t len,
                        uint8_t last_round)
{
    sieve_notice_t tmp;
    if (n == NULL || buf == NULL || len != SIEVE_NOTICE_BYTES ||
        buf[0] != 2U || buf[75] != 0U || buf[76] != 0U) {
        return -1;
    }
    tmp.scope = buf[1];
    memcpy(tmp.context, buf + 2U, 32U);
    memcpy(tmp.label, buf + 34U, 32U);
    tmp.wave = read32(buf + 66U);
    tmp.index = read32(buf + 70U);
    tmp.first_round = buf[74];
    if (!canonical(&tmp, last_round)) {
        return -1;
    }
    *n = tmp;
    return 0;
}

int sieve_notice_reg_init(sieve_notice_reg_t *reg, size_t n,
                          const uint8_t context[32], uint32_t max_index,
                          sieve_notice_sched_fn sched, void *sched_arg)
{
    size_t i;
    memset(reg, 0, sizeof(*reg));
    memcpy(reg->context, context, 32U);
    reg->n = n;
    reg->sched = sched;
    reg->sched_arg = sched_arg;
    reg->max_index = max_index;
    for (i = 0U; i < 256U; i++) {
        reg->req_from[i] = UINT32_MAX;
    }
    if (n == 0U || n > 256U || max_index == 0U) {
        return -1;
    }
    reg->att_first = calloc(n * (size_t)max_index, 1U);
    return (reg->att_first == NULL) ? -1 : 0;
}

void sieve_notice_reg_free(sieve_notice_reg_t *reg)
{
    if (reg != NULL) {
        free(reg->entries);
        free(reg->att_first);
        reg->entries = NULL;
        reg->att_first = NULL;
        reg->num_entries = 0U;
        reg->cap_entries = 0U;
    }
}

static void reg_clear(sieve_notice_reg_t *reg)
{
    size_t i;
    for (i = 0U; i < reg->num_entries; i++) {
        const sieve_notice_entry_t *e = &reg->entries[i];
        reg->att_first[e->peer * (size_t)reg->max_index + e->index] = 0U;
    }
    reg->num_entries = 0U;
    for (i = 0U; i < 256U; i++) {
        reg->req_from[i] = UINT32_MAX;
    }
}

void sieve_notice_reg_begin(sieve_notice_reg_t *reg,
                            const uint8_t label[32])
{
    reg_clear(reg);
    memcpy(reg->label, label, 32U);
    reg->active = 1;
}

void sieve_notice_reg_end(sieve_notice_reg_t *reg)
{
    reg_clear(reg);
    reg->active = 0;
}

static int reg_valid(const sieve_notice_reg_t *reg, size_t peer,
                     const sieve_notice_t *n)
{
    uint32_t first = 0U, count = 0U;
    uint8_t rounds = 0U;
    if (!reg->active || peer >= reg->n ||
        memcmp(n->context, reg->context, 32U) != 0 ||
        memcmp(n->label, reg->label, 32U) != 0 || reg->sched == NULL ||
        reg->sched(reg->sched_arg, n->wave, &first, &count, &rounds) !=
            0) {
        return 0;
    }
    if (n->scope == SIEVE_NOTICE_REQUEST) {
        return n->wave >= 1U;
    }
    if (n->scope != SIEVE_NOTICE_ATTEMPT) {
        return 0;
    }
    return n->index >= first && n->index - first < count &&
           n->first_round >= 2U && n->first_round <= rounds;
}

int sieve_notice_reg_receive(sieve_notice_reg_t *reg, size_t peer,
                             const uint8_t *buf, size_t len)
{
    sieve_notice_t n;
    uint8_t *slot;
    if (reg == NULL ||
        sieve_notice_decode(&n, buf, len, SIEVE_NOTICE_MAX_ROUNDS) != 0 ||
        !reg_valid(reg, peer, &n) ||
        (n.scope == SIEVE_NOTICE_ATTEMPT && n.index >= reg->max_index)) {
        if (reg != NULL) {
            reg->ignored++;
        }
        return 0;
    }
    if (n.scope == SIEVE_NOTICE_REQUEST) {
        if (n.wave < reg->req_from[peer]) {
            reg->req_from[peer] = n.wave;
        }
        reg->recorded++;
        return 1;
    }
    slot = &reg->att_first[peer * (size_t)reg->max_index + n.index];
    if (*slot != 0U) {
        /* Only the first valid notice per sender and scope counts. */
        reg->ignored++;
        return 0;
    }
    if (reg->num_entries == reg->cap_entries) {
        size_t cap =
            (reg->cap_entries == 0U) ? 16U : 2U * reg->cap_entries;
        sieve_notice_entry_t *grown =
            realloc(reg->entries, cap * sizeof(*grown));
        if (grown == NULL) {
            return -1;
        }
        reg->entries = grown;
        reg->cap_entries = cap;
    }
    reg->entries[reg->num_entries].peer = peer;
    reg->entries[reg->num_entries].wave = n.wave;
    reg->entries[reg->num_entries].index = n.index;
    reg->entries[reg->num_entries].first_round = n.first_round;
    reg->num_entries++;
    *slot = n.first_round;
    reg->recorded++;
    return 1;
}

int sieve_notice_reg_wave_covered(const sieve_notice_reg_t *reg,
                                  size_t peer, uint32_t wave)
{
    return reg != NULL && reg->active && peer < reg->n &&
           wave >= reg->req_from[peer];
}

int sieve_notice_reg_attempt_covered(const sieve_notice_reg_t *reg,
                                     size_t peer, uint32_t wave,
                                     uint32_t index, uint8_t round)
{
    uint8_t first;
    if (sieve_notice_reg_wave_covered(reg, peer, wave)) {
        return 1;
    }
    if (reg == NULL || !reg->active || peer >= reg->n ||
        index >= reg->max_index) {
        return 0;
    }
    /* An index belongs to one wave of the schedule, so the wave is
     * implied by the index. */
    first = reg->att_first[peer * (size_t)reg->max_index + index];
    return first != 0U && round >= first;
}
