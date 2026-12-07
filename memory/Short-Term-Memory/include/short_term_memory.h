#ifndef SHORT_TERM_MEMORY_H
#define SHORT_TERM_MEMORY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes */
#define STM_OK                    0
#define STM_ERR_NULL              1
#define STM_ERR_CONFIG            2
#define STM_ERR_CHUNK             3
#define STM_ERR_CLOCK             4
#define STM_ERR_NOT_FOUND         5
#define STM_ERR_EXHAUSTED         6
#define STM_ERR_BUSY              7
#define STM_ERR_CORRUPT           8
#define STM_ERR_POISONED          9
#define STM_ERR_IO               10
#define STM_ERR_BUFFER_TOO_SMALL 11
#define STM_ERR_PANIC           255

/* Decay models */
#define STM_MODEL_PETERSON 0u
#define STM_MODEL_COMBINED 1u

typedef struct stm_memory stm_memory_t;
typedef struct stm_store stm_store_t;

typedef struct stm_config_t {
    uint32_t capacity;
    uint32_t max_bytes;
    uint32_t max_items;
    uint32_t model;
    double rate_a;
    double rate_b;
} stm_config_t;

typedef struct stm_slice_t {
    const uint8_t *ptr;
    size_t len;
} stm_slice_t;

typedef struct stm_chunk_info_t {
    uint64_t id;
    uint64_t inserted_ns;
    uint64_t rehearsed_ns;
    uint64_t intervening_exposures;
    uint64_t source_lo;
    uint64_t source_hi;
    uint32_t raw_count;
    uint32_t encoded_len;
    double retention;
} stm_chunk_info_t;

typedef struct stm_stats_t {
    uint64_t admissions;
    uint64_t evictions;
    uint64_t dequeues;
    uint64_t rehearsals;
    uint64_t external_exposures;
    uint64_t clears;
    uint64_t len;
    uint64_t next_id;
    uint64_t total_exposures;
    uint64_t last_mutation_ns;
} stm_stats_t;

typedef struct stm_recovery_t {
    uint64_t generation;
    uint8_t active_bank;
    uint8_t degraded;
} stm_recovery_t;

const char *stm_status_message(int32_t status);
int32_t stm_config_miller(stm_config_t *out);
int32_t stm_config_core(stm_config_t *out);
int32_t stm_unix_now(uint64_t *out_ns);

int32_t stm_memory_new(const stm_config_t *cfg, stm_memory_t **out_mem);
void stm_memory_free(stm_memory_t *mem);

int32_t stm_memory_enqueue(
    stm_memory_t *mem,
    const stm_slice_t *items,
    size_t item_count,
    uint64_t source_lo,
    uint64_t source_hi,
    uint64_t now_ns,
    uint64_t *out_id,
    uint64_t *out_evicted_id
);

int32_t stm_memory_dequeue(stm_memory_t *mem, uint64_t now_ns, stm_chunk_info_t *out_info);
int32_t stm_memory_peek(const stm_memory_t *mem, uint64_t now_ns, stm_chunk_info_t *out_info);
int32_t stm_memory_inspect(const stm_memory_t *mem, uint64_t id, uint64_t now_ns, stm_chunk_info_t *out_info);

int32_t stm_memory_read_item(
    const stm_memory_t *mem,
    uint64_t id,
    size_t item_index,
    uint8_t *buf,
    size_t buf_cap,
    size_t *out_len
);

int32_t stm_memory_rehearse(stm_memory_t *mem, uint64_t id, uint64_t now_ns);
int32_t stm_memory_rehearse_all(stm_memory_t *mem, uint64_t now_ns, size_t *out_count);
int32_t stm_memory_distract(stm_memory_t *mem, uint64_t exposures, uint64_t now_ns);
int32_t stm_memory_clear(stm_memory_t *mem, uint64_t now_ns);
int32_t stm_memory_stats(const stm_memory_t *mem, stm_stats_t *out_stats);

int32_t stm_store_create(const char *path, const stm_config_t *cfg, stm_store_t **out_store);
int32_t stm_store_open(const char *path, stm_store_t **out_store);
void stm_store_close(stm_store_t *store);

/* Borrowed pointer valid until the next stm_store_* call or stm_store_close(store).
 * Never pass the returned pointer to stm_memory_free(). */
stm_memory_t *stm_store_memory_mut(stm_store_t *store);

int32_t stm_store_commit(stm_store_t *store, uint64_t *out_generation);
int32_t stm_store_recovery(const stm_store_t *store, stm_recovery_t *out_recovery);

#ifdef __cplusplus
}
#endif

#endif /* SHORT_TERM_MEMORY_H */
