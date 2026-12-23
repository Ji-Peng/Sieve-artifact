/*
 * Portable C11 reference implementation of sparse challenge encoding and
 * slot-major inner products over F_q.
 */

#include <string.h>

#include "sparse.h"

int sparse_challenge_from_ternary(sparse_challenge_t *sc,
                                  const int32_t c[SPARSE_RING_N])
{
    size_t i;
    size_t tau = 0;

    if (sc == NULL || c == NULL) {
        return -1;
    }
    memset(sc, 0, sizeof(*sc));
    for (i = 0; i < SPARSE_RING_N; i++) {
        if (c[i] == 1) {
            sc->pos[tau] = (uint8_t)i;
            sc->sign[tau] = 1;
            tau++;
        } else if (c[i] == -1) {
            sc->pos[tau] = (uint8_t)i;
            sc->sign[tau] = -1;
            tau++;
        } else if (c[i] != 0) {
            return -1;
        }
    }
    sc->tau = tau;
    return 0;
}

int sparse_challenge_from_fq(sparse_challenge_t *sc,
                             const uint32_t c_fq[SPARSE_RING_N])
{
    size_t i;
    size_t tau = 0;

    if (sc == NULL || c_fq == NULL) {
        return -1;
    }
    memset(sc, 0, sizeof(*sc));
    for (i = 0; i < SPARSE_RING_N; i++) {
        if (c_fq[i] == 1U) {
            sc->pos[tau] = (uint8_t)i;
            sc->sign[tau] = 1;
            tau++;
        } else if (c_fq[i] == FQ_Q - 1U) {
            sc->pos[tau] = (uint8_t)i;
            sc->sign[tau] = -1;
            tau++;
        } else if (c_fq[i] != 0U) {
            return -1;
        }
    }
    sc->tau = tau;
    return 0;
}

void sparse_inner_product_ref(uint32_t *out, const sparse_challenge_t *sc,
                              const uint32_t *G, size_t L)
{
    size_t t, j;

    if (L == 0) {
        return;
    }
    memset(out, 0, L * sizeof(uint32_t));
    if (sc == NULL || sc->tau == 0) {
        return;
    }

    for (t = 0; t < sc->tau; t++) {
        const uint32_t *row = G + (size_t)sc->pos[t] * L;
        int8_t s = sc->sign[t];
        if (s > 0) {
            for (j = 0; j < L; j++) {
                out[j] = fq_add(out[j], row[j]);
            }
        } else if (s < 0) {
            for (j = 0; j < L; j++) {
                out[j] = fq_sub(out[j], row[j]);
            }
        }
    }
}
