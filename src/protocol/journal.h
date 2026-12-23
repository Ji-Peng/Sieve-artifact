/*
 * Durable append-only presignature reservation journal and thread-safe
 * reservation pool.
 *
 * Before Round 1 of any online signing wave is constructed or transmitted,
 * the reserved attempt/presignature ID range [first_id, first_id + count)
 * is appended to the journal file and flushed with both file fsync() and
 * parent-directory fsync(). On startup/reload, every journaled ID is
 * marked consumed and its secret share material is wiped immediately so
 * abandoned reservations remain permanently burned.
 */

#ifndef SIEVE_JOURNAL_H
#define SIEVE_JOURNAL_H

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>

#include "protocol/protocol.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SIEVE_JOURNAL_HEADER_BYTES 144U
#define SIEVE_JOURNAL_TR_BYTES 64U
#define SIEVE_JOURNAL_BUNDLE_HASH_BYTES 32U
#define SIEVE_JOURNAL_ENTRY_BYTES 20U

typedef struct {
    uint64_t first_id;
    uint64_t count;
} sieve_journal_range_t;

typedef struct {
    int fd;
    int dir_fd;
    uint16_t param_set;
    uint8_t party_id;
    uint8_t sid_base[SIEVE_SID_BYTES];
    sieve_journal_range_t *ranges;
    size_t num_ranges;
    size_t cap_ranges;
    uint64_t next_id;
    uint64_t fsync_ns_total;
    uint64_t fsync_calls;
} sieve_journal_t;

typedef struct {
    pthread_mutex_t mtx;
    int mtx_inited;
    sieve_presig_bundle_t *bundles;
    size_t num_bundles;
    size_t cursor;
    uint64_t id_offset;
    sieve_journal_t *jrnl;
} sieve_presig_pool_t;

/*
 * Open or create a reservation journal at `path` bound to
 * `(param_set, party_id, sid_base)`. Replays all persisted reservation
 * records on open; fails closed (-1) on header mismatch, truncation, or
 * CRC-32 corruption.
 */
int sieve_journal_open(sieve_journal_t *jrnl, const char *path,
                       uint16_t param_set, uint8_t party_id,
                       const uint8_t sid_base[SIEVE_SID_BYTES]);

int sieve_journal_open_bound(
    sieve_journal_t *jrnl, const char *path, uint16_t param_set,
    uint8_t party_id, const uint8_t sid_base[SIEVE_SID_BYTES],
    const uint8_t tr[SIEVE_JOURNAL_TR_BYTES],
    const uint8_t bundle_hash[SIEVE_JOURNAL_BUNDLE_HASH_BYTES],
    int allow_create);

/* Close descriptors and free in-memory replay metadata. */
void sieve_journal_close(sieve_journal_t *jrnl);

/*
 * Persist reservation range `[first_id, first_id + count)` (`count >= 1`)
 * and flush both the journal file and its parent directory with fsync().
 * Rejects overlapping or non-positive reservations. Returns 0 on success,
 * -1 on error.
 */
int sieve_journal_reserve(sieve_journal_t *jrnl, uint64_t first_id,
                          uint64_t count);

/* Return 1 if `id` falls within any journaled reservation range, else 0.
 */
int sieve_journal_is_burned(const sieve_journal_t *jrnl, uint64_t id);

/*
 * Mark all journaled IDs `< num_bundles` as `SIEVE_BUNDLE_CONSUMED` and
 * wipe their secret shares immediately.
 */
void sieve_journal_apply_bundles(const sieve_journal_t *jrnl,
                                 sieve_presig_bundle_t *bundles,
                                 size_t num_bundles);

/*
 * Initialize a thread-safe presignature reservation pool backed by
 * `bundles[0..num_bundles-1]` and optional durable journal `jrnl` (NULL
 * only when explicit benchmark pool reuse is enabled). If `jrnl != NULL`
 * and `id_offset == 0`, applies `jrnl` to `bundles` and advances the pool
 * cursor past burned prefixes.
 */
int sieve_presig_pool_init(sieve_presig_pool_t *pool,
                           sieve_presig_bundle_t *bundles,
                           size_t num_bundles, uint64_t id_offset,
                           sieve_journal_t *jrnl);

void sieve_presig_pool_free(sieve_presig_pool_t *pool);

/* Update backing array pointer/length after on-demand batch replenishment.
 */
void sieve_presig_pool_update_storage(sieve_presig_pool_t *pool,
                                      sieve_presig_bundle_t *bundles,
                                      size_t num_bundles);

/* Thread-safe count of contiguous unconsumed bundles from cursor. */
size_t sieve_presig_pool_available(sieve_presig_pool_t *pool);

/*
 * min(sieve_presig_pool_available(pool), limit), stopping the scan once
 * `limit` unconsumed bundles are found (constant time per call when the
 * pool is large).
 */
size_t sieve_presig_pool_available_upto(sieve_presig_pool_t *pool,
                                        size_t limit);

/*
 * Thread-safe reservation of `count` contiguous unconsumed bundles:
 *   1. Atomically transitions each bundle `UNCONSUMED -> RESERVED`.
 *   2. If `pool->jrnl != NULL`, appends `(first_id, count)` and executes
 *      file + directory fsync() before returning.
 *   3. On journal failure, burns and wipes the candidate bundles and fails
 *      closed (-1).
 */
int sieve_presig_pool_reserve(sieve_presig_pool_t *pool, size_t count,
                              size_t *slot_idx_out,
                              uint64_t *first_id_out);

#ifdef __cplusplus
}
#endif

#endif /* SIEVE_JOURNAL_H */
