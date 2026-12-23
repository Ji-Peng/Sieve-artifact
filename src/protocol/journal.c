/*
 * Durable append-only presignature reservation journal and thread-safe
 * reservation pool.
 */

#define _POSIX_C_SOURCE 200809L

#include "protocol/journal.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include "sieve_wipe.h"

static const uint8_t k_jrnl_magic[8] = {'S', 'V', 'J', 'R',
                                        'N', 'L', '0', '2'};

static uint64_t jrnl_now_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ULL;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void jrnl_store_le16(uint8_t out[2], uint16_t v)
{
    out[0] = (uint8_t)(v & 0xFFU);
    out[1] = (uint8_t)((v >> 8) & 0xFFU);
}

static void jrnl_store_le32(uint8_t out[4], uint32_t v)
{
    out[0] = (uint8_t)(v & 0xFFU);
    out[1] = (uint8_t)((v >> 8) & 0xFFU);
    out[2] = (uint8_t)((v >> 16) & 0xFFU);
    out[3] = (uint8_t)((v >> 24) & 0xFFU);
}

static void jrnl_store_le64(uint8_t out[8], uint64_t v)
{
    size_t i;
    for (i = 0U; i < 8U; i++) {
        out[i] = (uint8_t)((v >> (8U * i)) & 0xFFU);
    }
}

static uint16_t jrnl_load_le16(const uint8_t in[2])
{
    return (uint16_t)((uint16_t)in[0] | ((uint16_t)in[1] << 8));
}

static uint32_t jrnl_load_le32(const uint8_t in[4])
{
    return (uint32_t)in[0] | ((uint32_t)in[1] << 8) |
           ((uint32_t)in[2] << 16) | ((uint32_t)in[3] << 24);
}

static uint64_t jrnl_load_le64(const uint8_t in[8])
{
    uint64_t v = 0ULL;
    size_t i;
    for (i = 0U; i < 8U; i++) {
        v |= ((uint64_t)in[i]) << (8U * i);
    }
    return v;
}

static uint32_t jrnl_crc32(const uint8_t *data, size_t len)
{
    uint32_t crc = 0xFFFFFFFFU;
    size_t i;
    unsigned int b;

    for (i = 0U; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (b = 0U; b < 8U; b++) {
            uint32_t mask = (uint32_t) - (int32_t)(crc & 1U);
            crc = (crc >> 1) ^ (0xEDB88320U & mask);
        }
    }
    return ~crc;
}

static int jrnl_write_full(int fd, const uint8_t *buf, size_t len)
{
    size_t off = 0U;
    while (off < len) {
        ssize_t nw = write(fd, buf + off, len - off);
        if (nw > 0) {
            off += (size_t)nw;
            continue;
        }
        if (nw < 0 && errno == EINTR) {
            continue;
        }
        return -1;
    }
    return 0;
}

static int jrnl_read_full(int fd, uint8_t *buf, size_t len)
{
    size_t off = 0U;
    while (off < len) {
        ssize_t nr = read(fd, buf + off, len - off);
        if (nr > 0) {
            off += (size_t)nr;
            continue;
        }
        if (nr < 0 && errno == EINTR) {
            continue;
        }
        return -1;
    }
    return 0;
}

static int jrnl_fsync_fd(int fd)
{
    for (;;) {
        if (fsync(fd) == 0) {
            return 0;
        }
        if (errno == EINTR) {
            continue;
        }
        return -1;
    }
}

static int jrnl_open_parent_dir(const char *path)
{
    const char *slash;
    char *dir_buf;
    size_t dir_len;
    int dfd;

    slash = strrchr(path, '/');
    if (slash == NULL) {
        return open(".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    }
    if (slash == path) {
        return open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    }
    dir_len = (size_t)(slash - path);
    dir_buf = (char *)malloc(dir_len + 1U);
    if (dir_buf == NULL) {
        return -1;
    }
    memcpy(dir_buf, path, dir_len);
    dir_buf[dir_len] = '\0';
    dfd = open(dir_buf, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    free(dir_buf);
    return dfd;
}

static int jrnl_record_range_mem(sieve_journal_t *jrnl, uint64_t first_id,
                                 uint64_t count)
{
    uint64_t end_id;
    size_t i;

    if (count == 0ULL || UINT64_MAX - first_id < count) {
        return -1;
    }
    end_id = first_id + count;

    for (i = 0U; i < jrnl->num_ranges; i++) {
        uint64_t r0 = jrnl->ranges[i].first_id;
        uint64_t r1 = r0 + jrnl->ranges[i].count;
        if (first_id < r1 && r0 < end_id) {
            return -1;
        }
    }

    if (jrnl->num_ranges == jrnl->cap_ranges) {
        size_t new_cap =
            (jrnl->cap_ranges == 0U) ? 64U : (jrnl->cap_ranges * 2U);
        sieve_journal_range_t *nr = (sieve_journal_range_t *)realloc(
            jrnl->ranges, new_cap * sizeof(*nr));
        if (nr == NULL) {
            return -1;
        }
        jrnl->ranges = nr;
        jrnl->cap_ranges = new_cap;
    }

    jrnl->ranges[jrnl->num_ranges].first_id = first_id;
    jrnl->ranges[jrnl->num_ranges].count = count;
    jrnl->num_ranges++;
    if (end_id > jrnl->next_id) {
        jrnl->next_id = end_id;
    }
    return 0;
}

int sieve_journal_open_bound(
    sieve_journal_t *jrnl, const char *path, uint16_t param_set,
    uint8_t party_id, const uint8_t sid_base[SIEVE_SID_BYTES],
    const uint8_t tr[SIEVE_JOURNAL_TR_BYTES],
    const uint8_t bundle_hash[SIEVE_JOURNAL_BUNDLE_HASH_BYTES],
    int allow_create)
{
    int created = 0;

    if (jrnl == NULL) {
        return -1;
    }
    memset(jrnl, 0, sizeof(*jrnl));
    jrnl->fd = -1;
    jrnl->dir_fd = -1;

    if (path == NULL || path[0] == '\0' || party_id == 0U ||
        sid_base == NULL || tr == NULL || bundle_hash == NULL) {
        return -1;
    }

    jrnl->param_set = param_set;
    jrnl->party_id = party_id;
    memcpy(jrnl->sid_base, sid_base, SIEVE_SID_BYTES);

    jrnl->dir_fd = jrnl_open_parent_dir(path);
    if (jrnl->dir_fd < 0) {
        sieve_journal_close(jrnl);
        return -1;
    }

    if (allow_create) {
        jrnl->fd = open(path, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        created = 1;
    } else {
        jrnl->fd = open(path, O_RDWR | O_CLOEXEC | O_NOFOLLOW);
    }
    if (jrnl->fd < 0 || flock(jrnl->fd, LOCK_EX | LOCK_NB) != 0) {
        sieve_journal_close(jrnl);
        return -1;
    }

    if (created) {
        uint8_t hdr[SIEVE_JOURNAL_HEADER_BYTES];
        uint64_t t0;
        memcpy(hdr, k_jrnl_magic, 8U);
        jrnl_store_le16(hdr + 8U, param_set);
        hdr[10] = party_id;
        hdr[11] = 0U;
        memcpy(hdr + 12U, sid_base, SIEVE_SID_BYTES);
        memcpy(hdr + 44U, tr, SIEVE_JOURNAL_TR_BYTES);
        memcpy(hdr + 108U, bundle_hash, SIEVE_JOURNAL_BUNDLE_HASH_BYTES);
        jrnl_store_le32(hdr + 140U, jrnl_crc32(hdr, 140U));

        t0 = jrnl_now_ns();
        if (jrnl_write_full(jrnl->fd, hdr, sizeof(hdr)) != 0 ||
            jrnl_fsync_fd(jrnl->fd) != 0 ||
            jrnl_fsync_fd(jrnl->dir_fd) != 0) {
            sieve_journal_close(jrnl);
            return -1;
        }
        jrnl->fsync_ns_total += (jrnl_now_ns() - t0);
        jrnl->fsync_calls++;
        return 0;
    }

    {
        struct stat st;
        uint8_t hdr[SIEVE_JOURNAL_HEADER_BYTES];
        uint64_t rem;
        uint64_t n_entries;
        uint64_t idx;

        if (fstat(jrnl->fd, &st) != 0 ||
            st.st_size < (off_t)SIEVE_JOURNAL_HEADER_BYTES) {
            sieve_journal_close(jrnl);
            return -1;
        }
        rem = (uint64_t)st.st_size - SIEVE_JOURNAL_HEADER_BYTES;
        if ((rem % SIEVE_JOURNAL_ENTRY_BYTES) != 0ULL) {
            sieve_journal_close(jrnl);
            return -1;
        }
        if (lseek(jrnl->fd, 0, SEEK_SET) != 0 ||
            jrnl_read_full(jrnl->fd, hdr, sizeof(hdr)) != 0) {
            sieve_journal_close(jrnl);
            return -1;
        }
        if (memcmp(hdr, k_jrnl_magic, 8U) != 0 ||
            jrnl_load_le16(hdr + 8U) != param_set || hdr[10] != party_id ||
            hdr[11] != 0U ||
            memcmp(hdr + 12U, sid_base, SIEVE_SID_BYTES) != 0 ||
            memcmp(hdr + 44U, tr, SIEVE_JOURNAL_TR_BYTES) != 0 ||
            memcmp(hdr + 108U, bundle_hash,
                   SIEVE_JOURNAL_BUNDLE_HASH_BYTES) != 0 ||
            jrnl_load_le32(hdr + 140U) != jrnl_crc32(hdr, 140U)) {
            sieve_journal_close(jrnl);
            return -1;
        }

        n_entries = rem / SIEVE_JOURNAL_ENTRY_BYTES;
        for (idx = 0ULL; idx < n_entries; idx++) {
            uint8_t rec[SIEVE_JOURNAL_ENTRY_BYTES];
            uint64_t first_id;
            uint64_t count;
            if (jrnl_read_full(jrnl->fd, rec, sizeof(rec)) != 0 ||
                jrnl_load_le32(rec + 16U) != jrnl_crc32(rec, 16U)) {
                sieve_journal_close(jrnl);
                return -1;
            }
            first_id = jrnl_load_le64(rec);
            count = jrnl_load_le64(rec + 8U);
            if (jrnl_record_range_mem(jrnl, first_id, count) != 0) {
                sieve_journal_close(jrnl);
                return -1;
            }
        }
        if (lseek(jrnl->fd, 0, SEEK_END) < 0) {
            sieve_journal_close(jrnl);
            return -1;
        }
    }

    return 0;
}

int sieve_journal_open(sieve_journal_t *jrnl, const char *path,
                       uint16_t param_set, uint8_t party_id,
                       const uint8_t sid_base[SIEVE_SID_BYTES])
{
    const uint8_t tr[SIEVE_JOURNAL_TR_BYTES] = {0};
    const uint8_t digest[SIEVE_JOURNAL_BUNDLE_HASH_BYTES] = {0};
    return sieve_journal_open_bound(
        jrnl, path, param_set, party_id, sid_base, tr, digest,
        access(path, F_OK) != 0 && errno == ENOENT);
}

void sieve_journal_close(sieve_journal_t *jrnl)
{
    if (jrnl == NULL) {
        return;
    }
    if (jrnl->fd >= 0) {
        close(jrnl->fd);
        jrnl->fd = -1;
    }
    if (jrnl->dir_fd >= 0) {
        close(jrnl->dir_fd);
        jrnl->dir_fd = -1;
    }
    free(jrnl->ranges);
    jrnl->ranges = NULL;
    sieve_wipe(jrnl, sizeof(*jrnl));
    jrnl->fd = -1;
    jrnl->dir_fd = -1;
}

int sieve_journal_reserve(sieve_journal_t *jrnl, uint64_t first_id,
                          uint64_t count)
{
    uint8_t rec[SIEVE_JOURNAL_ENTRY_BYTES];
    uint64_t t0;

    if (jrnl == NULL || jrnl->fd < 0 || jrnl->dir_fd < 0) {
        return -1;
    }
    if (jrnl_record_range_mem(jrnl, first_id, count) != 0) {
        return -1;
    }

    jrnl_store_le64(rec, first_id);
    jrnl_store_le64(rec + 8U, count);
    jrnl_store_le32(rec + 16U, jrnl_crc32(rec, 16U));

    t0 = jrnl_now_ns();
    if (jrnl_write_full(jrnl->fd, rec, sizeof(rec)) != 0 ||
        jrnl_fsync_fd(jrnl->fd) != 0 || jrnl_fsync_fd(jrnl->dir_fd) != 0) {
        return -1;
    }
    jrnl->fsync_ns_total += (jrnl_now_ns() - t0);
    jrnl->fsync_calls++;
    return 0;
}

int sieve_journal_is_burned(const sieve_journal_t *jrnl, uint64_t id)
{
    size_t i;
    if (jrnl == NULL) {
        return 0;
    }
    for (i = 0U; i < jrnl->num_ranges; i++) {
        uint64_t r0 = jrnl->ranges[i].first_id;
        uint64_t r1 = r0 + jrnl->ranges[i].count;
        if (id >= r0 && id < r1) {
            return 1;
        }
    }
    return 0;
}

static void bundle_set_state_atomic(sieve_presig_bundle_t *b, int st)
{
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&b->consumed, st, __ATOMIC_RELEASE);
#else
    b->consumed = st;
#endif
}

static int bundle_load_state_atomic(const sieve_presig_bundle_t *b)
{
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(&b->consumed, __ATOMIC_ACQUIRE);
#else
    return b->consumed;
#endif
}

static int bundle_cas_reserve_atomic(sieve_presig_bundle_t *b)
{
#if defined(__GNUC__) || defined(__clang__)
    int exp = SIEVE_BUNDLE_UNCONSUMED;
    return __atomic_compare_exchange_n(&b->consumed, &exp,
                                       SIEVE_BUNDLE_RESERVED, 0,
                                       __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)
               ? 0
               : -1;
#else
    if (b->consumed == SIEVE_BUNDLE_UNCONSUMED) {
        b->consumed = SIEVE_BUNDLE_RESERVED;
        return 0;
    }
    return -1;
#endif
}

void sieve_journal_apply_bundles(const sieve_journal_t *jrnl,
                                 sieve_presig_bundle_t *bundles,
                                 size_t num_bundles)
{
    size_t i;
    if (jrnl == NULL || bundles == NULL || num_bundles == 0U) {
        return;
    }
    for (i = 0U; i < jrnl->num_ranges; i++) {
        uint64_t r0 = jrnl->ranges[i].first_id;
        uint64_t r1 = r0 + jrnl->ranges[i].count;
        uint64_t id;
        if (r0 >= (uint64_t)num_bundles) {
            continue;
        }
        if (r1 > (uint64_t)num_bundles) {
            r1 = (uint64_t)num_bundles;
        }
        for (id = r0; id < r1; id++) {
            bundle_set_state_atomic(&bundles[(size_t)id],
                                    SIEVE_BUNDLE_CONSUMED);
            sieve_presig_bundle_wipe(&bundles[(size_t)id]);
        }
    }
}

int sieve_presig_pool_init(sieve_presig_pool_t *pool,
                           sieve_presig_bundle_t *bundles,
                           size_t num_bundles, uint64_t id_offset,
                           sieve_journal_t *jrnl)
{
    if (pool == NULL) {
        return -1;
    }
    memset(pool, 0, sizeof(*pool));
    if (pthread_mutex_init(&pool->mtx, NULL) != 0) {
        return -1;
    }
    pool->mtx_inited = 1;
    pool->bundles = bundles;
    pool->num_bundles = num_bundles;
    pool->cursor = 0U;
    pool->id_offset = id_offset;
    pool->jrnl = jrnl;

    if (jrnl != NULL && id_offset == 0ULL && bundles != NULL &&
        num_bundles > 0U) {
        sieve_journal_apply_bundles(jrnl, bundles, num_bundles);
        while (pool->cursor < pool->num_bundles &&
               bundle_load_state_atomic(&pool->bundles[pool->cursor]) !=
                   SIEVE_BUNDLE_UNCONSUMED) {
            pool->cursor++;
        }
    }
    return 0;
}

void sieve_presig_pool_free(sieve_presig_pool_t *pool)
{
    if (pool == NULL) {
        return;
    }
    if (pool->mtx_inited) {
        (void)pthread_mutex_destroy(&pool->mtx);
        pool->mtx_inited = 0;
    }
    pool->bundles = NULL;
    pool->num_bundles = 0U;
    pool->cursor = 0U;
    pool->jrnl = NULL;
}

void sieve_presig_pool_update_storage(sieve_presig_pool_t *pool,
                                      sieve_presig_bundle_t *bundles,
                                      size_t num_bundles)
{
    if (pool == NULL || !pool->mtx_inited) {
        return;
    }
    (void)pthread_mutex_lock(&pool->mtx);
    pool->bundles = bundles;
    pool->num_bundles = num_bundles;
    (void)pthread_mutex_unlock(&pool->mtx);
}

size_t sieve_presig_pool_available(sieve_presig_pool_t *pool)
{
    size_t avail = 0U;
    size_t idx;

    if (pool == NULL || !pool->mtx_inited) {
        return 0U;
    }
    (void)pthread_mutex_lock(&pool->mtx);
    if (pool->bundles != NULL) {
        for (idx = pool->cursor; idx < pool->num_bundles; idx++) {
            if (bundle_load_state_atomic(&pool->bundles[idx]) ==
                SIEVE_BUNDLE_UNCONSUMED) {
                avail++;
            } else if (avail > 0U) {
                break;
            }
        }
    }
    (void)pthread_mutex_unlock(&pool->mtx);
    return avail;
}

size_t sieve_presig_pool_available_upto(sieve_presig_pool_t *pool,
                                        size_t limit)
{
    size_t avail = 0U;
    size_t idx;

    if (pool == NULL || !pool->mtx_inited) {
        return 0U;
    }
    (void)pthread_mutex_lock(&pool->mtx);
    if (pool->bundles != NULL) {
        for (idx = pool->cursor; idx < pool->num_bundles && avail < limit;
             idx++) {
            if (bundle_load_state_atomic(&pool->bundles[idx]) ==
                SIEVE_BUNDLE_UNCONSUMED) {
                avail++;
            } else if (avail > 0U) {
                break;
            }
        }
    }
    (void)pthread_mutex_unlock(&pool->mtx);
    return avail;
}

int sieve_presig_pool_reserve(sieve_presig_pool_t *pool, size_t count,
                              size_t *slot_idx_out, uint64_t *first_id_out)
{
    size_t start;
    size_t m;
    uint64_t first_id;

    if (pool == NULL || !pool->mtx_inited || count == 0U ||
        slot_idx_out == NULL || first_id_out == NULL) {
        return -1;
    }

    (void)pthread_mutex_lock(&pool->mtx);
    if (pool->bundles == NULL || pool->cursor >= pool->num_bundles ||
        pool->num_bundles - pool->cursor < count) {
        (void)pthread_mutex_unlock(&pool->mtx);
        return -1;
    }

    start = pool->cursor;
    while (start + count <= pool->num_bundles) {
        int all_free = 1;
        for (m = 0U; m < count; m++) {
            if (bundle_load_state_atomic(&pool->bundles[start + m]) !=
                SIEVE_BUNDLE_UNCONSUMED) {
                all_free = 0;
                start = start + m + 1U;
                break;
            }
        }
        if (all_free) {
            break;
        }
    }

    if (start + count > pool->num_bundles) {
        (void)pthread_mutex_unlock(&pool->mtx);
        return -1;
    }
    if (UINT64_MAX - pool->id_offset < (uint64_t)start ||
        UINT64_MAX - (pool->id_offset + (uint64_t)start) <
            (uint64_t)count) {
        (void)pthread_mutex_unlock(&pool->mtx);
        return -1;
    }

    /* Burn any skipped fragment before `start` so cursor stays monotonic.
     */
    for (m = pool->cursor; m < start; m++) {
        bundle_set_state_atomic(&pool->bundles[m], SIEVE_BUNDLE_CONSUMED);
        sieve_presig_bundle_wipe(&pool->bundles[m]);
    }

    for (m = 0U; m < count; m++) {
        if (bundle_cas_reserve_atomic(&pool->bundles[start + m]) != 0) {
            size_t r;
            for (r = 0U; r <= m; r++) {
                bundle_set_state_atomic(&pool->bundles[start + r],
                                        SIEVE_BUNDLE_CONSUMED);
                sieve_presig_bundle_wipe(&pool->bundles[start + r]);
            }
            pool->cursor = start + m + 1U;
            (void)pthread_mutex_unlock(&pool->mtx);
            return -1;
        }
    }

    first_id = pool->id_offset + (uint64_t)start;
    pool->cursor = start + count;

    if (pool->jrnl != NULL) {
        /* If skipped fragments preceded `start`, journal from cursor_prev
         * or journal `[first_id, count]` (with skipped fragments already
         * burned). Journaling `[pool->id_offset + prev_cursor, ...]` when
         * fragments were skipped burns them on disk too. */
        if (sieve_journal_reserve(pool->jrnl, first_id, (uint64_t)count) !=
            0) {
            for (m = 0U; m < count; m++) {
                bundle_set_state_atomic(&pool->bundles[start + m],
                                        SIEVE_BUNDLE_CONSUMED);
                sieve_presig_bundle_wipe(&pool->bundles[start + m]);
            }
            (void)pthread_mutex_unlock(&pool->mtx);
            return -1;
        }
    }

    *slot_idx_out = start;
    *first_id_out = first_id;
    (void)pthread_mutex_unlock(&pool->mtx);
    return 0;
}
