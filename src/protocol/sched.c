/*
 * Scheduling profiles for online signing: wave sizes, attempt indices and
 * closed-form expectations.
 */

#include "protocol/sched.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if MLD_CONFIG_PARAMETER_SET == 44
#    define SCHED_K_BALANCED 9U
#    define SCHED_K_ECONOMY0 3U
#    define SCHED_K_TAIL 12U
#    define SCHED_ACCEPT_P 0.2327
#elif MLD_CONFIG_PARAMETER_SET == 65
#    define SCHED_K_BALANCED 11U
#    define SCHED_K_ECONOMY0 4U
#    define SCHED_K_TAIL 14U
#    define SCHED_ACCEPT_P 0.1953
#elif MLD_CONFIG_PARAMETER_SET == 87
#    define SCHED_K_BALANCED 8U
#    define SCHED_K_ECONOMY0 3U
#    define SCHED_K_TAIL 11U
#    define SCHED_ACCEPT_P 0.2580
#else
#    error "MLD_CONFIG_PARAMETER_SET must be 44, 65, or 87"
#endif

uint32_t sieve_sched_default_k(void)
{
    return SCHED_K_BALANCED;
}

double sieve_sched_default_accept_p(void)
{
    return SCHED_ACCEPT_P;
}

static void sched_set_name(sieve_sched_profile_t *prof, const char *name)
{
    size_t len = strlen(name);
    if (len >= SIEVE_SCHED_NAME_LEN) {
        len = SIEVE_SCHED_NAME_LEN - 1U;
    }
    memcpy(prof->name, name, len);
    prof->name[len] = '\0';
}

int sieve_sched_profile_named(sieve_sched_profile_t *prof,
                              const char *name, uint32_t k_balanced)
{
    uint32_t k = (k_balanced == 0U) ? SCHED_K_BALANCED : k_balanced;

    if (prof == NULL || name == NULL || k > SIEVE_SCHED_MAX_K) {
        return -1;
    }
    memset(prof, 0, sizeof(*prof));
    prof->max_attempts = SIEVE_SCHED_DEFAULT_MAX_ATTEMPTS;
    if (strcmp(name, "balanced") == 0) {
        prof->num_waves = 1U;
        prof->k[0] = k;
    } else if (strcmp(name, "economy") == 0) {
        prof->num_waves = 2U;
        prof->k[0] = SCHED_K_ECONOMY0;
        prof->k[1] = k;
    } else if (strcmp(name, "tail") == 0) {
        prof->num_waves = 1U;
        prof->k[0] = SCHED_K_TAIL;
    } else {
        return -1;
    }
    sched_set_name(prof, name);
    return 0;
}

int sieve_sched_profile_parse(sieve_sched_profile_t *prof,
                              const char *list)
{
    const char *p = list;
    char name[SIEVE_SCHED_NAME_LEN];
    size_t pos;

    if (prof == NULL || list == NULL || *list == '\0') {
        return -1;
    }
    memset(prof, 0, sizeof(*prof));
    prof->max_attempts = SIEVE_SCHED_DEFAULT_MAX_ATTEMPTS;
    while (*p != '\0') {
        char *end = NULL;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p || v == 0UL || v > SIEVE_SCHED_MAX_K ||
            prof->num_waves == SIEVE_SCHED_MAX_WAVES) {
            return -1;
        }
        prof->k[prof->num_waves++] = (uint32_t)v;
        if (*end == ',') {
            p = end + 1;
            if (*p == '\0') {
                return -1;
            }
        } else if (*end == '\0') {
            p = end;
        } else {
            return -1;
        }
    }
    pos = (size_t)snprintf(name, sizeof(name), "waves:");
    {
        size_t w;
        for (w = 0U; w < prof->num_waves && pos < sizeof(name); w++) {
            int wr = snprintf(name + pos, sizeof(name) - pos,
                              (w == 0U) ? "%u" : "-%u",
                              (unsigned int)prof->k[w]);
            if (wr < 0) {
                break;
            }
            pos += (size_t)wr;
        }
    }
    sched_set_name(prof, name);
    return 0;
}

uint32_t sieve_sched_wave_size(const sieve_sched_profile_t *prof, size_t w)
{
    if (prof == NULL || prof->num_waves == 0U) {
        return 0U;
    }
    return (w < prof->num_waves) ? prof->k[w]
                                 : prof->k[prof->num_waves - 1U];
}

uint32_t sieve_sched_max_wave_size(const sieve_sched_profile_t *prof)
{
    uint32_t mx = 0U;
    size_t w;
    if (prof == NULL) {
        return 0U;
    }
    for (w = 0U; w < prof->num_waves; w++) {
        if (prof->k[w] > mx) {
            mx = prof->k[w];
        }
    }
    return mx;
}

uint64_t sieve_sched_first_index(const sieve_sched_profile_t *prof,
                                 size_t w)
{
    uint64_t idx = 0ULL;
    size_t v;
    for (v = 0U; v < w; v++) {
        idx += (uint64_t)sieve_sched_wave_size(prof, v);
    }
    return idx;
}

/* Shared evaluation of the two expectations: weight K_w for attempts, 1
 * for waves. */
static double sched_expect(const sieve_sched_profile_t *prof, double p,
                           int count_attempts)
{
    double reach = 1.0;
    double acc = 0.0;
    size_t m, w;
    double f_last, k_last;

    if (prof == NULL || prof->num_waves == 0U || !(p > 0.0) || p > 1.0) {
        return NAN;
    }
    m = prof->num_waves;
    for (w = 0U; w + 1U < m; w++) {
        double kw = (double)prof->k[w];
        acc += reach * (count_attempts ? kw : 1.0);
        reach *= pow(1.0 - p, kw);
    }
    k_last = (double)prof->k[m - 1U];
    f_last = pow(1.0 - p, k_last);
    acc += reach * (count_attempts ? k_last : 1.0) / (1.0 - f_last);
    return acc;
}

double sieve_sched_expected_attempts(const sieve_sched_profile_t *prof,
                                     double p)
{
    return sched_expect(prof, p, 1);
}

double sieve_sched_expected_waves(const sieve_sched_profile_t *prof,
                                  double p)
{
    return sched_expect(prof, p, 0);
}

double sieve_sched_done_within(const sieve_sched_profile_t *prof, double p,
                               size_t w)
{
    double fail = 1.0;
    size_t v;
    if (prof == NULL || prof->num_waves == 0U) {
        return NAN;
    }
    for (v = 0U; v < w; v++) {
        fail *= pow(1.0 - p, (double)sieve_sched_wave_size(prof, v));
    }
    return 1.0 - fail;
}

int sieve_sched_select(const int *outcomes, size_t count)
{
    size_t k;
    if (outcomes == NULL) {
        return SIEVE_SCHED_SEL_ABORT;
    }
    for (k = 0U; k < count; k++) {
        if (outcomes[k] == SIEVE_SCHED_OUT_REJECT) {
            continue;
        }
        return (outcomes[k] == SIEVE_SCHED_OUT_ACCEPT)
                   ? (int)k
                   : SIEVE_SCHED_SEL_ABORT;
    }
    return SIEVE_SCHED_SEL_NEXT;
}

size_t sieve_sched_max_waves(const sieve_sched_profile_t *prof)
{
    uint64_t idx = 0ULL;
    size_t w = 0U;
    if (prof == NULL || prof->num_waves == 0U ||
        prof->max_attempts == 0U) {
        return 0U;
    }
    while (idx < prof->max_attempts) {
        idx += (uint64_t)sieve_sched_wave_size(prof, w);
        w++;
    }
    return w;
}

double sieve_sched_exhaust_prob(const sieve_sched_profile_t *prof,
                                double p)
{
    /* Direct product: 1 - (1 - x) would round values below 2^-53 to 0. */
    size_t w, nw = sieve_sched_max_waves(prof);
    double fail = 1.0;
    for (w = 0U; w < nw; w++) {
        fail *= pow(1.0 - p, (double)sieve_sched_wave_size(prof, w));
    }
    return fail;
}

int sieve_sched_status_decode(uint8_t status)
{
    if (status == 0U) {
        return SIEVE_SCHED_ST_CONT;
    }
    if (status == 1U) {
        return SIEVE_SCHED_ST_DONE;
    }
    return SIEVE_SCHED_ST_ABORT;
}

static void sched_store_le64(uint8_t out[8], uint64_t v)
{
    size_t i;
    for (i = 0U; i < 8U; i++) {
        out[i] = (uint8_t)((v >> (8U * i)) & 0xFFU);
    }
}

static void sched_store_le32(uint8_t out[4], uint32_t v)
{
    size_t i;
    for (i = 0U; i < 4U; i++) {
        out[i] = (uint8_t)((v >> (8U * i)) & 0xFFU);
    }
}

static uint64_t sched_load_le64(const uint8_t in[8])
{
    uint64_t v = 0ULL;
    size_t i;
    for (i = 0U; i < 8U; i++) {
        v |= (uint64_t)in[i] << (8U * i);
    }
    return v;
}

static uint32_t sched_load_le32(const uint8_t in[4])
{
    uint32_t v = 0U;
    size_t i;
    for (i = 0U; i < 4U; i++) {
        v |= (uint32_t)in[i] << (8U * i);
    }
    return v;
}

int sieve_sched_profile_index(const sieve_sched_profile_t *prof,
                              uint8_t *idx_out)
{
    size_t len;

    if (prof == NULL || idx_out == NULL || prof->num_waves == 0U ||
        prof->num_waves > SIEVE_SCHED_MAX_WAVES) {
        return -1;
    }
    len = prof->num_waves;
    while (len > 1U && prof->k[len - 1U] == prof->k[len - 2U]) {
        len--;
    }
    if (len == 1U && prof->k[0] == SCHED_K_BALANCED) {
        *idx_out = SIEVE_SCHED_PROF_BALANCED;
        return 0;
    }
    if (len == 2U && prof->k[0] == SCHED_K_ECONOMY0 &&
        prof->k[1] == SCHED_K_BALANCED) {
        *idx_out = SIEVE_SCHED_PROF_ECONOMY;
        return 0;
    }
    if (len == 1U && prof->k[0] == SCHED_K_TAIL) {
        *idx_out = SIEVE_SCHED_PROF_TAIL;
        return 0;
    }
    return -1;
}

int sieve_sched_profile_by_index(sieve_sched_profile_t *prof, uint8_t idx)
{
    static const char *const names[SIEVE_SCHED_NUM_BUILTIN_PROFILES] = {
        "balanced", "economy", "tail"};
    if (prof == NULL || idx >= SIEVE_SCHED_NUM_BUILTIN_PROFILES) {
        return -1;
    }
    return sieve_sched_profile_named(prof, names[idx], 0U);
}

int sieve_sched_req_id_encode(
    uint8_t id_out[SIEVE_REQ_ID_BYTES], uint64_t alloc_start,
    uint32_t max_attempts, uint8_t profile_idx, uint64_t t_start,
    const uint8_t fresh[SIEVE_REQ_ID_FRESH_BYTES])
{
    if (id_out == NULL || fresh == NULL || max_attempts == 0U ||
        (profile_idx >= SIEVE_SCHED_NUM_BUILTIN_PROFILES &&
         profile_idx != SIEVE_SCHED_PROF_CUSTOM)) {
        return -1;
    }
    sched_store_le64(id_out, alloc_start);
    sched_store_le32(id_out + 8U, max_attempts);
    id_out[12] = profile_idx;
    sched_store_le64(id_out + 13U, t_start);
    memcpy(id_out + 21U, fresh, SIEVE_REQ_ID_FRESH_BYTES);
    return 0;
}

int sieve_sched_req_id_decode(const uint8_t id[SIEVE_REQ_ID_BYTES],
                              uint64_t *alloc_start_out,
                              uint32_t *max_attempts_out,
                              uint8_t *profile_idx_out,
                              sieve_sched_profile_t *prof_out)
{
    uint64_t start;
    uint32_t m_cap;
    uint8_t pidx;

    if (id == NULL) {
        return -1;
    }
    start = sched_load_le64(id);
    m_cap = sched_load_le32(id + 8U);
    pidx = id[12];
    if (m_cap == 0U || (pidx >= SIEVE_SCHED_NUM_BUILTIN_PROFILES &&
                        pidx != SIEVE_SCHED_PROF_CUSTOM)) {
        return -1;
    }
    if (prof_out != NULL) {
        if (sieve_sched_profile_by_index(prof_out, pidx) != 0) {
            return -1;
        }
        prof_out->max_attempts = (uint64_t)m_cap;
    }
    if (alloc_start_out != NULL) {
        *alloc_start_out = start;
    }
    if (max_attempts_out != NULL) {
        *max_attempts_out = m_cap;
    }
    if (profile_idx_out != NULL) {
        *profile_idx_out = pidx;
    }
    return 0;
}
