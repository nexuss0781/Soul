/* C ABI smoke test for libshort_term_memory_ffi.
 *
 * Exercises the exact functions a C caller would use: in-RAM memory lifecycle,
 * enqueue/peek/rehearse/read/stats, and a full persistent store create/commit/
 * reopen/recovery round-trip. Exits non-zero on any failed check so the
 * ffi-smoke.sh driver can assert success.
 */

#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

#include "short_term_memory.h"

static int failures = 0;

#define CHECK(cond, msg)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__);  \
            failures++;                                                      \
        }                                                                    \
    } while (0)

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <store.stmem>\n", argv[0]);
        return 2;
    }
    const char *path = argv[1];

    stm_config_t cfg;
    CHECK(stm_config_miller(&cfg) == STM_OK, "miller config");
    CHECK(cfg.capacity == 7, "miller capacity 7");
    CHECK(cfg.model == STM_MODEL_PETERSON, "miller model peterson");
    CHECK((cfg.rate_a > 0.099 && cfg.rate_a < 0.101), "miller rate_a 0.10");
    CHECK(stm_config_core(NULL) == STM_ERR_NULL, "core null rejected");

    stm_config_t core;
    CHECK(stm_config_core(&core) == STM_OK, "core config");
    CHECK(core.capacity == 4, "core capacity 4");

    stm_memory_t *mem = NULL;
    CHECK(stm_memory_new(&cfg, &mem) == STM_OK, "memory new");
    CHECK(mem != NULL, "memory non-null");

    uint8_t payload[] = {0x41, 0x42, 0x43};
    stm_slice_t slice = {payload, sizeof(payload)};
    uint64_t id = 0, evicted = 0;
    CHECK(stm_memory_enqueue(mem, &slice, 1, 7, 0, 100, &id, &evicted) == STM_OK,
          "enqueue");
    CHECK(id == 1, "first id is 1");
    CHECK(evicted == 0, "no eviction on empty");

    stm_chunk_info_t info;
    CHECK(stm_memory_peek(mem, 100, &info) == STM_OK, "peek");
    CHECK(info.id == 1, "peek id");
    CHECK(info.source_lo == 7, "source lo");
    CHECK(info.raw_count == 1, "raw count 1");

    CHECK(stm_memory_rehearse(mem, id, 1000) == STM_OK, "rehearse");
    stm_chunk_info_t after;
    CHECK(stm_memory_inspect(mem, id, 1000, &after) == STM_OK, "inspect");
    CHECK(after.retention > 0.999, "retention near 1 after rehearse");

    uint8_t buf[16];
    size_t out_len = 0;
    CHECK(stm_memory_read_item(mem, id, 0, buf, sizeof(buf), &out_len) == STM_OK,
          "read item");
    CHECK(out_len == 3, "read item len");
    CHECK(memcmp(buf, payload, 3) == 0, "read item bytes");

    stm_stats_t stats;
    CHECK(stm_memory_stats(mem, &stats) == STM_OK, "stats");
    CHECK(stats.admissions == 1, "admissions");
    CHECK(stats.rehearsals == 1, "rehearsals");
    CHECK(stats.len == 1, "len 1");

    stm_memory_free(mem);

    /* Persistent store create / commit / recovery. */
    stm_store_t *store = NULL;
    CHECK(stm_store_create(path, &cfg, &store) == STM_OK, "store create");
    CHECK(store != NULL, "store non-null");
    CHECK(stm_store_create(NULL, &cfg, &store) == STM_ERR_NULL, "store create null path");

    stm_memory_t *smem = stm_store_memory_mut(store);
    CHECK(smem != NULL, "store memory mut");
    uint8_t p2[] = {0x10, 0x20};
    stm_slice_t s2 = {p2, sizeof(p2)};
    uint64_t id2 = 0;
    CHECK(stm_memory_enqueue(smem, &s2, 1, 1, 0, 0, &id2, NULL) == STM_OK,
          "store enqueue");
    uint64_t gen = 0;
    CHECK(stm_store_commit(store, &gen) == STM_OK, "commit");
    CHECK(gen == 2, "generation 2");
    stm_recovery_t rec;
    CHECK(stm_store_recovery(store, &rec) == STM_OK, "recovery");
    CHECK(rec.generation == 2, "rec generation 2");
    CHECK(rec.degraded == 0, "not degraded");
    stm_store_close(store);

    /* Reopen and verify recovery. */
    stm_store_t *re = NULL;
    CHECK(stm_store_open(path, &re) == STM_OK, "store reopen");
    stm_recovery_t rec2;
    CHECK(stm_store_recovery(re, &rec2) == STM_OK, "recovery2");
    CHECK(rec2.generation == 2, "reopen generation 2");
    stm_store_close(re);

    if (failures) {
        fprintf(stderr, "%d FAILURES\n", failures);
        return 1;
    }
    printf("C ABI smoke: all checks passed\n");
    return 0;
}
