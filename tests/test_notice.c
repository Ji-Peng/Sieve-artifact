/*
 * Abort notice codec and receiver-owned registry: canonical encodings,
 * validity against the receiver's own schedule and request, first valid
 * notice per sender and scope, and coverage of attempt and request
 * scopes, including waves that start after the notice was recorded.
 */
#include <stdint.h>
#include <string.h>

#include "net/notice.h"
#include "test_util.h"

/* Schedule of the test request: wave w has 4 attempts starting at 4w,
 * three rounds each, and the request has 3 waves. */
static int sched3(void *arg, uint32_t wave, uint32_t *first,
                  uint32_t *count, uint8_t *rounds)
{
    (void)arg;
    if (wave >= 3U) {
        return -1;
    }
    *first = 4U * wave;
    *count = 4U;
    *rounds = 3U;
    return 0;
}

static void make(sieve_notice_t *n, const uint8_t ctx[32],
                 const uint8_t label[32], uint8_t scope, uint32_t wave,
                 uint32_t index, uint8_t first_round)
{
    memset(n, 0, sizeof(*n));
    n->scope = scope;
    memcpy(n->context, ctx, 32U);
    memcpy(n->label, label, 32U);
    n->wave = wave;
    n->index = index;
    n->first_round = first_round;
}

static int put(sieve_notice_reg_t *reg, size_t peer,
               const sieve_notice_t *n)
{
    uint8_t wire[SIEVE_NOTICE_BYTES];
    if (sieve_notice_encode(wire, n, SIEVE_NOTICE_MAX_ROUNDS) != 0) {
        return -2;
    }
    return sieve_notice_reg_receive(reg, peer, wire, sizeof(wire));
}

int main(void)
{
    uint8_t ctx[32], label[32], other[32];
    uint8_t wire[SIEVE_NOTICE_BYTES];
    sieve_notice_t n, d;
    sieve_notice_reg_t reg;

    memset(ctx, 3, sizeof(ctx));
    memset(label, 7, sizeof(label));
    memset(other, 8, sizeof(other));

    /* Codec. */
    make(&n, ctx, label, SIEVE_NOTICE_ATTEMPT, 1U, 5U, 2U);
    TEST_ASSERT(sieve_notice_encode(wire, &n, 3U) == 0, "encode");
    TEST_ASSERT(sieve_notice_decode(&d, wire, sizeof(wire), 3U) == 0 &&
                    d.wave == 1U && d.index == 5U && d.first_round == 2U,
                "decode");
    TEST_ASSERT(sieve_notice_decode(&d, wire, sizeof(wire) - 1U, 3U) != 0,
                "length");
    wire[76] = 1U;
    TEST_ASSERT(sieve_notice_decode(&d, wire, sizeof(wire), 3U) != 0,
                "padding");
    make(&n, ctx, label, SIEVE_NOTICE_ATTEMPT, 1U, 5U, 1U);
    TEST_ASSERT(sieve_notice_encode(wire, &n, 3U) != 0,
                "attempt notices start at round two");
    make(&n, ctx, label, SIEVE_NOTICE_REQUEST, 1U, UINT32_MAX, 2U);
    TEST_ASSERT(sieve_notice_encode(wire, &n, 3U) != 0,
                "request notices start at round one");
    memset(&n, 0, sizeof(n));
    n.scope = SIEVE_NOTICE_BARE;
    n.first_round = 2U;
    TEST_ASSERT(sieve_notice_encode(wire, &n, 5U) == 0, "bare encoding");
    wire[69] = 1U;
    TEST_ASSERT(sieve_notice_decode(&d, wire, sizeof(wire), 5U) != 0,
                "bare wave must be zero");
    wire[69] = 0U;
    wire[73] = 1U;
    TEST_ASSERT(sieve_notice_decode(&d, wire, sizeof(wire), 5U) != 0,
                "bare index must be zero");

    /* Registry validity. */
    TEST_ASSERT(
        sieve_notice_reg_init(&reg, 4U, ctx, 12U, sched3, NULL) == 0,
        "init");
    make(&n, ctx, label, SIEVE_NOTICE_ATTEMPT, 0U, 1U, 2U);
    TEST_ASSERT(put(&reg, 1U, &n) == 0, "no request served yet");
    sieve_notice_reg_begin(&reg, label);
    make(&n, other, label, SIEVE_NOTICE_ATTEMPT, 0U, 1U, 2U);
    TEST_ASSERT(put(&reg, 1U, &n) == 0, "foreign context");
    make(&n, ctx, other, SIEVE_NOTICE_ATTEMPT, 0U, 1U, 2U);
    TEST_ASSERT(put(&reg, 1U, &n) == 0, "foreign request");
    make(&n, ctx, label, SIEVE_NOTICE_ATTEMPT, 3U, 12U, 2U);
    TEST_ASSERT(put(&reg, 1U, &n) == 0, "wave outside the schedule");
    make(&n, ctx, label, SIEVE_NOTICE_ATTEMPT, 1U, 3U, 2U);
    TEST_ASSERT(put(&reg, 1U, &n) == 0, "index of another wave");
    make(&n, ctx, label, SIEVE_NOTICE_ATTEMPT, 1U, 5U, 4U);
    TEST_ASSERT(put(&reg, 1U, &n) == 0, "round after the last");
    make(&n, ctx, label, SIEVE_NOTICE_REQUEST, 0U, UINT32_MAX, 1U);
    TEST_ASSERT(put(&reg, 1U, &n) == 0, "request interval from wave 0");
    memset(&n, 0, sizeof(n));
    n.scope = SIEVE_NOTICE_BARE;
    memcpy(n.context, ctx, 32U);
    n.first_round = 2U;
    TEST_ASSERT(put(&reg, 1U, &n) == 0, "bare scope not admitted");
    TEST_ASSERT(put(&reg, 9U, &n) == 0, "unknown peer");
    TEST_ASSERT(!sieve_notice_reg_attempt_covered(&reg, 1U, 1U, 5U, 3U) &&
                    !sieve_notice_reg_wave_covered(&reg, 1U, 1U),
                "ignored notices erase nothing");

    /* Attempt scope: first valid notice per sender and scope. */
    make(&n, ctx, label, SIEVE_NOTICE_ATTEMPT, 1U, 5U, 3U);
    TEST_ASSERT(put(&reg, 1U, &n) == 1, "valid attempt notice");
    make(&n, ctx, label, SIEVE_NOTICE_ATTEMPT, 1U, 5U, 2U);
    TEST_ASSERT(put(&reg, 1U, &n) == 0, "first notice retained");
    TEST_ASSERT(!sieve_notice_reg_attempt_covered(&reg, 1U, 1U, 5U, 2U),
                "earlier round untouched");
    TEST_ASSERT(sieve_notice_reg_attempt_covered(&reg, 1U, 1U, 5U, 3U),
                "covered round");
    TEST_ASSERT(!sieve_notice_reg_attempt_covered(&reg, 2U, 1U, 5U, 3U),
                "only the sender's slots");
    TEST_ASSERT(!sieve_notice_reg_attempt_covered(&reg, 1U, 1U, 6U, 3U),
                "only the named attempt");

    /* Request scope: covers later waves, also ones not yet started. */
    make(&n, ctx, label, SIEVE_NOTICE_REQUEST, 2U, UINT32_MAX, 1U);
    TEST_ASSERT(put(&reg, 2U, &n) == 1, "request notice");
    TEST_ASSERT(!sieve_notice_reg_wave_covered(&reg, 2U, 1U) &&
                    sieve_notice_reg_wave_covered(&reg, 2U, 2U) &&
                    sieve_notice_reg_attempt_covered(&reg, 2U, 2U, 9U, 1U),
                "interval from its wave on");

    /* A new request ends the records of the previous one. */
    sieve_notice_reg_begin(&reg, other);
    TEST_ASSERT(
        !sieve_notice_reg_wave_covered(&reg, 2U, 2U) &&
            !sieve_notice_reg_attempt_covered(&reg, 1U, 1U, 5U, 3U),
        "records are per request");
    sieve_notice_reg_end(&reg);
    make(&n, ctx, other, SIEVE_NOTICE_REQUEST, 1U, UINT32_MAX, 1U);
    TEST_ASSERT(put(&reg, 1U, &n) == 0, "ended request");
    sieve_notice_reg_free(&reg);
    return 0;
}
