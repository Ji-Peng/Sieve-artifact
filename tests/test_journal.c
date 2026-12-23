/*
 * Durable presignature reservation journal tests:
 *   1. Header binding, CRC-32 / truncation fail-closed checks, and
 * burned-ID replay + erasure on bundle load.
 *   2. Multi-threaded concurrent reservations on a shared pool: no two
 *      reservations ever overlap in memory or on disk.
 *   3. Multi-process sieve_party crash/restart tests:
 *        - missing --journal refused unless --bench-reuse-pool is passed,
 *        - restart after reservation (before Round 1),
 *        - restart after Round 1 (before completion),
 *        - restart after completion,
 *      verifying that abandoned reservations remain burned and no attempt
 * ID is ever used twice.
 */

#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "apps/bundle_io.h"
#include "protocol/journal.h"
#include "protocol/protocol.h"
#include "test_util.h"

static void pick_ports(uint16_t *ports, size_t count)
{
    int fds[8];
    size_t i;

    TEST_ASSERT(count <= 8U, "port count bound");
    for (i = 0U; i < count; i++) {
        struct sockaddr_in sin;
        socklen_t slen = (socklen_t)sizeof(sin);
        int one = 1;
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        TEST_ASSERT(fd >= 0, "socket");
        (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one,
                         (socklen_t)sizeof(one));
        memset(&sin, 0, sizeof(sin));
        sin.sin_family = AF_INET;
        sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        sin.sin_port = 0;
        TEST_ASSERT(bind(fd, (struct sockaddr *)&sin, slen) == 0, "bind");
        TEST_ASSERT(getsockname(fd, (struct sockaddr *)&sin, &slen) == 0,
                    "getsockname");
        ports[i] = ntohs(sin.sin_port);
        fds[i] = fd;
    }
    for (i = 0U; i < count; i++) {
        close(fds[i]);
    }
}

static int is_all_zero(const void *ptr, size_t len)
{
    const uint8_t *p = (const uint8_t *)ptr;
    size_t i;
    for (i = 0U; i < len; i++) {
        if (p[i] != 0U) {
            return 0;
        }
    }
    return 1;
}

static void test_journal_unit_and_corruption(const char *dir)
{
    char jpath[256];
    uint8_t sid[SIEVE_SID_BYTES];
    uint8_t bad_sid[SIEVE_SID_BYTES];
    sieve_journal_t jrnl;
    size_t i;

    snprintf(jpath, sizeof(jpath), "%s/unit.journal", dir);
    for (i = 0U; i < SIEVE_SID_BYTES; i++) {
        sid[i] = (uint8_t)(0x30U + i);
        bad_sid[i] = (uint8_t)(0x90U + i);
    }

    TEST_ASSERT(sieve_journal_open(&jrnl, jpath,
                                   (uint16_t)MLD_CONFIG_PARAMETER_SET, 1U,
                                   sid) == 0,
                "create fresh journal");
    TEST_ASSERT(jrnl.next_id == 0ULL && jrnl.num_ranges == 0U,
                "fresh journal empty");
    TEST_ASSERT(sieve_journal_reserve(&jrnl, 0ULL, 9ULL) == 0,
                "reserve [0, 9)");
    TEST_ASSERT(sieve_journal_reserve(&jrnl, 9ULL, 3ULL) == 0,
                "reserve [9, 12)");
    /* Overlapping or zero-count reservations must be rejected. */
    TEST_ASSERT(sieve_journal_reserve(&jrnl, 5ULL, 2ULL) != 0,
                "reject overlapping range");
    TEST_ASSERT(sieve_journal_reserve(&jrnl, 11ULL, 1ULL) != 0,
                "reject boundary overlap");
    TEST_ASSERT(sieve_journal_reserve(&jrnl, 12ULL, 0ULL) != 0,
                "reject zero count");
    sieve_journal_close(&jrnl);

    /* Reopen and check replayed ranges. */
    TEST_ASSERT(sieve_journal_open(&jrnl, jpath,
                                   (uint16_t)MLD_CONFIG_PARAMETER_SET, 1U,
                                   sid) == 0,
                "reopen journal");
    TEST_ASSERT(jrnl.num_ranges == 2U && jrnl.next_id == 12ULL,
                "replayed 2 ranges up to 12");
    for (i = 0U; i < 12U; i++) {
        TEST_ASSERT(sieve_journal_is_burned(&jrnl, (uint64_t)i) == 1,
                    "id 0..11 burned");
    }
    TEST_ASSERT(sieve_journal_is_burned(&jrnl, 12ULL) == 0,
                "id 12 unburned");
    sieve_journal_close(&jrnl);

    /* Header mismatch (wrong party_id, param_set, sid_base) must fail
     * closed. */
    TEST_ASSERT(sieve_journal_open(&jrnl, jpath,
                                   (uint16_t)MLD_CONFIG_PARAMETER_SET, 2U,
                                   sid) != 0,
                "reject wrong party_id");
    TEST_ASSERT(sieve_journal_open(&jrnl, jpath, 999U, 1U, sid) != 0,
                "reject wrong param_set");
    TEST_ASSERT(sieve_journal_open(&jrnl, jpath,
                                   (uint16_t)MLD_CONFIG_PARAMETER_SET, 1U,
                                   bad_sid) != 0,
                "reject wrong sid_base");

    /* Bit flip inside an entry must fail CRC-32 check on reopen. */
    {
        int fd = open(jpath, O_RDWR);
        uint8_t byte = 0U;
        TEST_ASSERT(fd >= 0, "open journal for corruption test");
        TEST_ASSERT(pread(fd, &byte, 1U,
                          (off_t)(SIEVE_JOURNAL_HEADER_BYTES + 3U)) == 1,
                    "pread journal byte");
        byte ^= 0x01U;
        TEST_ASSERT(pwrite(fd, &byte, 1U,
                           (off_t)(SIEVE_JOURNAL_HEADER_BYTES + 3U)) == 1,
                    "pwrite corrupted byte");
        close(fd);
        TEST_ASSERT(sieve_journal_open(&jrnl, jpath,
                                       (uint16_t)MLD_CONFIG_PARAMETER_SET,
                                       1U, sid) != 0,
                    "reject CRC-corrupted journal");
    }

    /* Truncated existing journal (including 0-byte truncation) must fail
     * closed. */
    TEST_ASSERT(
        truncate(jpath, (off_t)(SIEVE_JOURNAL_HEADER_BYTES + 7U)) == 0,
        "truncate partial entry");
    TEST_ASSERT(sieve_journal_open(&jrnl, jpath,
                                   (uint16_t)MLD_CONFIG_PARAMETER_SET, 1U,
                                   sid) != 0,
                "reject truncated entry");
    TEST_ASSERT(truncate(jpath, 0) == 0, "truncate to 0 bytes");
    TEST_ASSERT(sieve_journal_open(&jrnl, jpath,
                                   (uint16_t)MLD_CONFIG_PARAMETER_SET, 1U,
                                   sid) != 0,
                "reject 0-byte truncated existing journal");

    (void)unlink(jpath);
    printf(
        "  journal unit, replay, and corruption fail-closed checks: OK\n");
}

#define CONC_POOL_SIZE 240U
#define CONC_THREADS 8U

typedef struct {
    sieve_presig_pool_t *pool;
    size_t thread_idx;
    uint8_t claimed[CONC_POOL_SIZE];
    size_t total_claimed;
} conc_worker_arg_t;

static void *conc_reserve_worker(void *arg_ptr)
{
    conc_worker_arg_t *arg = (conc_worker_arg_t *)arg_ptr;
    static const size_t step_sizes[4] = {1U, 2U, 3U, 4U};
    size_t iter = 0U;

    for (;;) {
        size_t req = step_sizes[(arg->thread_idx + iter) & 3U];
        size_t slot = 0U;
        uint64_t fid = 0ULL;
        size_t m;
        iter++;
        if (sieve_presig_pool_reserve(arg->pool, req, &slot, &fid) != 0) {
            if (req > 1U && sieve_presig_pool_reserve(arg->pool, 1U, &slot,
                                                      &fid) == 0) {
                req = 1U;
            } else {
                break;
            }
        }
        if (fid != (uint64_t)slot || slot + req > CONC_POOL_SIZE) {
            abort();
        }
        for (m = 0U; m < req; m++) {
            arg->claimed[slot + m]++;
            arg->total_claimed++;
        }
    }
    return NULL;
}

static void test_concurrent_reservations(const char *dir)
{
    char jpath[256];
    uint8_t sid[SIEVE_SID_BYTES];
    sieve_journal_t jrnl;
    sieve_presig_pool_t pool;
    sieve_presig_bundle_t *bundles;
    pthread_t tids[CONC_THREADS];
    conc_worker_arg_t args[CONC_THREADS];
    size_t i, t;
    size_t grand_total = 0U;

    snprintf(jpath, sizeof(jpath), "%s/conc.journal", dir);
    memset(sid, 0x42, sizeof(sid));

    bundles =
        (sieve_presig_bundle_t *)calloc(CONC_POOL_SIZE, sizeof(*bundles));
    TEST_ASSERT(bundles != NULL, "alloc concurrent pool");
    for (i = 0U; i < CONC_POOL_SIZE; i++) {
        bundles[i].consumed = SIEVE_BUNDLE_UNCONSUMED;
        bundles[i].y_share[0] = (uint32_t)(i + 1U);
    }

    TEST_ASSERT(sieve_journal_open(&jrnl, jpath,
                                   (uint16_t)MLD_CONFIG_PARAMETER_SET, 1U,
                                   sid) == 0,
                "open conc journal");
    TEST_ASSERT(sieve_presig_pool_init(&pool, bundles, CONC_POOL_SIZE,
                                       0ULL, &jrnl) == 0,
                "init conc pool");

    for (t = 0U; t < CONC_THREADS; t++) {
        memset(&args[t], 0, sizeof(args[t]));
        args[t].pool = &pool;
        args[t].thread_idx = t;
        TEST_ASSERT(pthread_create(&tids[t], NULL, conc_reserve_worker,
                                   &args[t]) == 0,
                    "pthread_create");
    }
    for (t = 0U; t < CONC_THREADS; t++) {
        TEST_ASSERT(pthread_join(tids[t], NULL) == 0, "pthread_join");
        grand_total += args[t].total_claimed;
    }

    TEST_ASSERT(grand_total == CONC_POOL_SIZE,
                "all pool slots reserved exactly once");
    for (i = 0U; i < CONC_POOL_SIZE; i++) {
        size_t owners = 0U;
        for (t = 0U; t < CONC_THREADS; t++) {
            owners += args[t].claimed[i];
        }
        TEST_ASSERT(owners == 1U, "no concurrent overlap on any slot");
        TEST_ASSERT(bundles[i].consumed == SIEVE_BUNDLE_RESERVED,
                    "bundle marked reserved");
    }

    sieve_presig_pool_free(&pool);
    sieve_journal_close(&jrnl);

    /* Reopen journal and verify every ID in [0, CONC_POOL_SIZE) is burned.
     */
    TEST_ASSERT(sieve_journal_open(&jrnl, jpath,
                                   (uint16_t)MLD_CONFIG_PARAMETER_SET, 1U,
                                   sid) == 0,
                "reopen conc journal");
    TEST_ASSERT(jrnl.next_id == CONC_POOL_SIZE,
                "conc journal next_id == CONC_POOL_SIZE");
    for (i = 0U; i < CONC_POOL_SIZE; i++) {
        TEST_ASSERT(sieve_journal_is_burned(&jrnl, (uint64_t)i) == 1,
                    "conc id burned on disk");
    }
    sieve_journal_close(&jrnl);
    sieve_presig_bundles_free(bundles, CONC_POOL_SIZE);
    (void)unlink(jpath);
    printf(
        "  concurrent reservations (%u threads, %u presigs, fsync): OK\n",
        CONC_THREADS, CONC_POOL_SIZE);
}

static void resolve_party_bin(const char *argv0, char *out, size_t out_cap)
{
    const char *slash = strrchr(argv0, '/');
    if (slash != NULL) {
        size_t dlen = (size_t)(slash - argv0);
        snprintf(out, out_cap, "%.*s/sieve_party_%d", (int)dlen, argv0,
                 MLD_CONFIG_PARAMETER_SET);
    } else {
        snprintf(out, out_cap, "./sieve_party_%d",
                 MLD_CONFIG_PARAMETER_SET);
    }
}

static int run_3party_stage(const char *party_bin, const char *dir,
                            uint32_t k_arg, const char *extra_flag,
                            const char *sig_tag, int different_journal)
{
    uint16_t ports[3];
    char cfg_path[256];
    pid_t pids[3];
    int codes[3] = {-1, -1, -1};
    FILE *fp;
    size_t i;

    pick_ports(ports, 3U);
    snprintf(cfg_path, sizeof(cfg_path), "%s/peers.conf", dir);
    fp = fopen(cfg_path, "w");
    TEST_ASSERT(fp != NULL, "write peers.conf");
    for (i = 0U; i < 3U; i++) {
        fprintf(fp, "%zu 127.0.0.1 %u\n", i + 1U, (unsigned int)ports[i]);
    }
    fclose(fp);

    fflush(stdout);
    for (i = 0U; i < 3U; i++) {
        pid_t pid = fork();
        TEST_ASSERT(pid >= 0, "fork party");
        if (pid == 0) {
            char id_s[16], k_s[16], bpath[256], jpath[256], pkpath[256],
                spath[256];
            char *args[26];
            int a = 0;

            snprintf(id_s, sizeof(id_s), "%zu", i + 1U);
            snprintf(k_s, sizeof(k_s), "%" PRIu32, k_arg);
            snprintf(bpath, sizeof(bpath), "%s/party_%zu.bin", dir,
                     i + 1U);
            snprintf(jpath, sizeof(jpath), "%s/party_%zu%s.journal", dir,
                     i + 1U, different_journal ? "_other" : "");
            snprintf(pkpath, sizeof(pkpath), "%s/pk.bin", dir);
            snprintf(spath, sizeof(spath), "%s/party_%zu_%s.sigs", dir,
                     i + 1U, sig_tag);

            args[a++] = (char *)(uintptr_t)party_bin;
            args[a++] = "--insecure-plaintext";
            args[a++] = "--id";
            args[a++] = id_s;
            args[a++] = "--config";
            args[a++] = cfg_path;
            args[a++] = "--bundle";
            args[a++] = bpath;
            args[a++] = "--pk";
            args[a++] = pkpath;
            args[a++] = "--journal";
            args[a++] = jpath;
            args[a++] = "--journal-first-use";
            args[a++] = "-K";
            args[a++] = k_s;
            args[a++] = "--repeats";
            args[a++] = "1";
            args[a++] = "--sig-out";
            args[a++] = spath;
            args[a++] = "-q";
            if (extra_flag != NULL) {
                args[a++] = (char *)(uintptr_t)extra_flag;
            }
            args[a] = NULL;

            execv(party_bin, args);
            _exit(127);
        }
        pids[i] = pid;
    }

    for (i = 0U; i < 3U; i++) {
        int st = 0;
        TEST_ASSERT(waitpid(pids[i], &st, 0) == pids[i], "waitpid party");
        if (WIFEXITED(st)) {
            codes[i] = WEXITSTATUS(st);
        }
    }
    TEST_ASSERT(codes[0] == codes[1] && codes[1] == codes[2],
                "all 3 parties exited with same code");
    return codes[0];
}

static void test_restart_stages(const char *argv0, const char *dir)
{
    const size_t n = 3U;
    const size_t t = 1U;
    const size_t pool_total = 96U;
    static const uint8_t parties[3] = {1U, 2U, 3U};
    char party_bin[512];
    uint8_t key_seed[MLDSA_SEEDBYTES];
    uint8_t share_seed[32];
    uint8_t sid_base[SIEVE_SID_BYTES];
    sieve_dealer_t *dealer;
    sieve_party_key_t *keys;
    sieve_presig_bundle_t *all_p;
    size_t i, m;

    resolve_party_bin(argv0, party_bin, sizeof(party_bin));
    if (access(party_bin, X_OK) != 0) {
        printf(
            "  skipping multi-process CLI restart test (%s not built)\n",
            party_bin);
        return;
    }

    memset(key_seed, 0x11, sizeof(key_seed));
    memset(share_seed, 0x22, sizeof(share_seed));
    memset(sid_base, 0x33, sizeof(sid_base));

    dealer = (sieve_dealer_t *)sieve_alloc_aligned(sizeof(*dealer));
    keys = (sieve_party_key_t *)sieve_alloc_aligned(n * sizeof(*keys));
    all_p =
        (sieve_presig_bundle_t *)calloc(n * pool_total, sizeof(*all_p));
    TEST_ASSERT(dealer != NULL && keys != NULL && all_p != NULL,
                "alloc dealer & pool");
    memset(keys, 0, n * sizeof(*keys));

    TEST_ASSERT(
        sieve_dealer_keygen_ex(dealer, keys, parties, n, t, key_seed,
                               share_seed, SHAMIR_POINTS_SEQ) == 0,
        "dealer keygen");
    for (m = 0U; m < pool_total; m++) {
        sieve_presig_bundle_t step_b[3];
        TEST_ASSERT(sieve_dealer_presign_mode(
                        dealer, step_b, SIEVE_MODE_ABORT, t, NULL) == 0,
                    "dealer presign");
        for (i = 0U; i < n; i++) {
            all_p[i * pool_total + m] = step_b[i];
            sieve_presig_bundle_wipe(&step_b[i]);
        }
    }

    {
        char pk_path[256];
        FILE *fp;
        snprintf(pk_path, sizeof(pk_path), "%s/pk.bin", dir);
        fp = fopen(pk_path, "wb");
        TEST_ASSERT(fp != NULL, "open pk.bin");
        TEST_ASSERT(fwrite(dealer->pk, 1U, MLDSA_CRYPTO_PUBLICKEYBYTES,
                           fp) == MLDSA_CRYPTO_PUBLICKEYBYTES,
                    "write pk.bin");
        fclose(fp);
    }

    for (i = 0U; i < n; i++) {
        char bpath[256];
        snprintf(bpath, sizeof(bpath), "%s/party_%zu.bin", dir, i + 1U);
        TEST_ASSERT(sieve_bundle_save_file(
                        bpath, &keys[i], dealer->sk + MLDSA_SK_T0_OFFSET,
                        sid_base, &all_p[i * pool_total], pool_total) == 0,
                    "save party bundle");
        {
            struct stat st;
            TEST_ASSERT(stat(bpath, &st) == 0, "stat bundle");
            TEST_ASSERT((st.st_mode & 0777) == 0600,
                        "bundle permissions are private");
        }
    }

    /* Missing --journal without --bench-reuse-pool must fail closed. */
    {
        pid_t pid = fork();
        int st = 0;
        TEST_ASSERT(pid >= 0, "fork cli check");
        if (pid == 0) {
            char bpath[256], cpath[256];
            char *args[10];
            int devnull = open("/dev/null", O_WRONLY);
            if (devnull >= 0) {
                (void)dup2(devnull, STDERR_FILENO);
                close(devnull);
            }
            snprintf(bpath, sizeof(bpath), "%s/party_1.bin", dir);
            snprintf(cpath, sizeof(cpath), "%s/peers.conf", dir);
            args[0] = party_bin;
            args[1] = "--id";
            args[2] = "1";
            args[3] = "--config";
            args[4] = cpath;
            args[5] = "--bundle";
            args[6] = bpath;
            args[7] = NULL;
            execv(party_bin, args);
            _exit(127);
        }
        TEST_ASSERT(waitpid(pid, &st, 0) == pid, "waitpid cli check");
        TEST_ASSERT(WIFEXITED(st) && WEXITSTATUS(st) == 1,
                    "refuse missing --journal");
    }

    {
        char bpath[256], jpath[256];
        uint8_t digest[32];
        int created;
        snprintf(bpath, sizeof(bpath), "%s/party_1.bin", dir);
        snprintf(jpath, sizeof(jpath), "%s/party_1.journal", dir);
        TEST_ASSERT(bio_bundle_binding(bpath, jpath, keys[0].tr, digest, 0,
                                       &created) != 0,
                    "reject missing first-use authorization");
    }

    /* Stage 1: crash immediately after durable reservation, before R1. */
    TEST_ASSERT(
        run_3party_stage(party_bin, dir, 4U, "--test-crash-after-reserve",
                         "s1", 0) == 91,
        "crash after reserve exits 91");

    /* Verify [0, 4) is journaled and wiped on reload. */
    for (i = 0U; i < n; i++) {
        char bpath[256], jpath[256];
        sieve_party_key_t *lk =
            (sieve_party_key_t *)sieve_alloc_aligned(sizeof(*lk));
        sieve_presig_bundle_t *lb = NULL;
        size_t lnum = 0U;
        uint8_t lsid[SIEVE_SID_BYTES];
        sieve_journal_t lj;
        size_t idx;

        memset(lk, 0, sizeof(*lk));
        snprintf(bpath, sizeof(bpath), "%s/party_%zu.bin", dir, i + 1U);
        snprintf(jpath, sizeof(jpath), "%s/party_%zu.journal", dir,
                 i + 1U);
        TEST_ASSERT(
            sieve_bundle_load_file_journaled(bpath, lk, NULL, lsid, &lb,
                                             &lnum, &lj, jpath, 0) == 0,
            "load journaled after stage 1");
        TEST_ASSERT(lj.num_ranges == 1U && lj.ranges[0].first_id == 0ULL &&
                        lj.ranges[0].count == 4ULL && lj.next_id == 4ULL,
                    "stage 1 journaled [0, 4)");
        for (idx = 0U; idx < 4U; idx++) {
            TEST_ASSERT(
                lb[idx].consumed == SIEVE_BUNDLE_CONSUMED &&
                    is_all_zero(lb[idx].y_share, sizeof(lb[idx].y_share)),
                "stage 1 burned bundles wiped on load");
        }
        TEST_ASSERT(lb[4].consumed == SIEVE_BUNDLE_UNCONSUMED,
                    "id 4 still unconsumed");
        sieve_journal_close(&lj);
        sieve_presig_bundles_free(lb, lnum);
        sieve_party_key_free(lk);
        free(lk);
    }

    /* Stage 2: restart and crash immediately after Round 1 broadcast. */
    TEST_ASSERT(run_3party_stage(party_bin, dir, 5U,
                                 "--test-crash-after-r1", "s2", 0) == 92,
                "crash after R1 exits 92");

    /* Stage 3: restart and run to full signature completion. */
    TEST_ASSERT(run_3party_stage(party_bin, dir, 12U, NULL, "s3", 0) == 0,
                "run 3 completes cleanly");

    /* Stage 4: restart again after completion and sign another request. */
    TEST_ASSERT(run_3party_stage(party_bin, dir, 12U, NULL, "s4", 0) == 0,
                "run 4 completes cleanly");

    /* Reusing the same bundle with a different fresh journal must not
     * start a second signing run, even with first-use authorization. */
    TEST_ASSERT(
        run_3party_stage(party_bin, dir, 12U, NULL, "alternate", 1) == 1,
        "refuse signing with a second journal");
    for (i = 0U; i < n; i++) {
        char spath[256], jpath[256];
        snprintf(spath, sizeof(spath), "%s/party_%zu_alternate.sigs", dir,
                 i + 1U);
        snprintf(jpath, sizeof(jpath), "%s/party_%zu_other.journal", dir,
                 i + 1U);
        TEST_ASSERT(access(spath, F_OK) != 0,
                    "no alternate signature created");
        TEST_ASSERT(access(jpath, F_OK) != 0,
                    "no alternate journal created");
    }

    /* Verify both completed signatures under mldsa-native and verify that
     * every journaled range across all 4 runs is strictly increasing and
     * disjoint on all 3 parties. */
    {
        uint8_t msg[32];
        static const uint8_t prefix[16] = "SIEVE-SIGN-MSG01";
        uint8_t in[24];
        uint8_t mu_unused[MLDSA_CRHBYTES];
        uint8_t sig3[MLDSA_CRYPTO_BYTES];
        uint8_t sig4[MLDSA_CRYPTO_BYTES];
        char s3_path[256], s4_path[256];
        FILE *fp;

        (void)mu_unused;
        memcpy(in, prefix, 16U);
        memset(in + 16U, 0, 8U);
        mld_shake256(msg, sizeof(msg), in, sizeof(in));

        snprintf(s3_path, sizeof(s3_path), "%s/party_1_s3.sigs", dir);
        snprintf(s4_path, sizeof(s4_path), "%s/party_1_s4.sigs", dir);
        fp = fopen(s3_path, "rb");
        TEST_ASSERT(fp != NULL &&
                        fread(sig3, 1U, sizeof(sig3), fp) == sizeof(sig3),
                    "read sig3");
        fclose(fp);
        fp = fopen(s4_path, "rb");
        TEST_ASSERT(fp != NULL &&
                        fread(sig4, 1U, sizeof(sig4), fp) == sizeof(sig4),
                    "read sig4");
        fclose(fp);

        TEST_ASSERT(mld_sign_verify(sig3, msg, sizeof(msg), NULL, 0U,
                                    dealer->pk, NULL) == 0,
                    "verify sig3");
        TEST_ASSERT(mld_sign_verify(sig4, msg, sizeof(msg), NULL, 0U,
                                    dealer->pk, NULL) == 0,
                    "verify sig4");
        /* Because distinct presignatures were used for the same message,
         * the two signatures must be distinct! */
        TEST_ASSERT(memcmp(sig3, sig4, sizeof(sig3)) != 0,
                    "distinct presignatures yield distinct signatures");
    }

    for (i = 0U; i < n; i++) {
        char jpath[256], bpath[256], spath[256];
        sieve_journal_t lj;
        size_t r;
        uint64_t prev_end = 0ULL;

        snprintf(jpath, sizeof(jpath), "%s/party_%zu.journal", dir,
                 i + 1U);
        {
            uint8_t digest[32];
            int created;
            char wrong[256];
            snprintf(bpath, sizeof(bpath), "%s/party_%zu.bin", dir,
                     i + 1U);
            snprintf(wrong, sizeof(wrong), "%s/other_%zu.journal", dir,
                     i + 1U);
            TEST_ASSERT(bio_bundle_binding(bpath, wrong, keys[i].tr,
                                           digest, 1, &created) != 0,
                        "reject second journal for same bundle");
            TEST_ASSERT(bio_bundle_binding(bpath, jpath, keys[i].tr,
                                           digest, 0, &created) == 0,
                        "check bundle binding");
            TEST_ASSERT(sieve_journal_open_bound(
                            &lj, jpath, (uint16_t)MLD_CONFIG_PARAMETER_SET,
                            (uint8_t)(i + 1U), sid_base, keys[i].tr,
                            digest, 0) == 0,
                        "open final journal");
        }
        TEST_ASSERT(lj.num_ranges >= 4U,
                    "at least 4 reservation waves recorded");
        TEST_ASSERT(
            lj.ranges[0].first_id == 0ULL && lj.ranges[0].count == 4ULL,
            "wave 0 is [0, 4)");
        TEST_ASSERT(
            lj.ranges[1].first_id == 4ULL && lj.ranges[1].count == 5ULL,
            "wave 1 is [4, 9)");
        TEST_ASSERT(lj.ranges[2].first_id == 9ULL,
                    "wave 2 starts at 9 (no burned ID reused)");
        for (r = 0U; r < lj.num_ranges; r++) {
            TEST_ASSERT(lj.ranges[r].count > 0ULL &&
                            lj.ranges[r].first_id >= prev_end,
                        "strictly disjoint monotonic ID reservations");
            prev_end = lj.ranges[r].first_id + lj.ranges[r].count;
        }
        sieve_journal_close(&lj);

        snprintf(bpath, sizeof(bpath), "%s/party_%zu.bin", dir, i + 1U);
        (void)unlink(jpath);
        (void)unlink(bpath);
        snprintf(spath, sizeof(spath), "%s/party_%zu_s1.sigs", dir,
                 i + 1U);
        (void)unlink(spath);
        snprintf(spath, sizeof(spath), "%s/party_%zu_s2.sigs", dir,
                 i + 1U);
        (void)unlink(spath);
        snprintf(spath, sizeof(spath), "%s/party_%zu_s3.sigs", dir,
                 i + 1U);
        (void)unlink(spath);
        snprintf(spath, sizeof(spath), "%s/party_%zu_s4.sigs", dir,
                 i + 1U);
        (void)unlink(spath);
    }

    {
        char p[256];
        snprintf(p, sizeof(p), "%s/pk.bin", dir);
        (void)unlink(p);
        snprintf(p, sizeof(p), "%s/peers.conf", dir);
        (void)unlink(p);
    }

    sieve_presig_bundles_free(all_p, n * pool_total);
    for (i = 0U; i < n; i++) {
        sieve_party_key_free(&keys[i]);
    }
    free(keys);
    sieve_dealer_free(dealer);
    free(dealer);

    printf(
        "  restart after reserve, after R1, and after completion: OK\n");
}

int main(int argc, char **argv)
{
    char dir[128];
    const char *argv0 = (argc > 0 && argv[0] != NULL) ? argv[0] : "";

    printf("test_journal_%d:\n", MLD_CONFIG_PARAMETER_SET);
    snprintf(dir, sizeof(dir), "test_jrnl_tmp_%d_%ld",
             MLD_CONFIG_PARAMETER_SET, (long)getpid());
    TEST_ASSERT(mkdir(dir, 0700) == 0, "mkdir test_jrnl_tmp");

    test_journal_unit_and_corruption(dir);
    test_concurrent_reservations(dir);
    test_restart_stages(argv0, dir);

    (void)rmdir(dir);
    printf("test_journal_%d: PASS\n", MLD_CONFIG_PARAMETER_SET);
    return 0;
}
