/*
 * sensory_memory.h — C ABI of the sensory-memory library (v1).
 *
 * Canonical tri-modal sensory memory (iconic / echoic / haptic):
 * exponential-decay ring buffers with O(1) operations and crash-safe
 * persistence in the .smem binary format.
 *
 * Link with: -lsensory_memory_ffi  (built by `cargo build -p sensory-memory-ffi --release`)
 *
 * Conventions
 *  - Functions return int status codes: SMEM_OK (0), SMEM_NOT_FOUND (1),
 *    negative values are errors. smem_last_error() describes the last error
 *    of the calling thread.
 *  - A handle is thread-safe; smem_close() must be the last call on it.
 *  - Timestamps are nanoseconds on the sensory timeline (UNIX epoch by default).
 */
#ifndef SENSORY_MEMORY_H
#define SENSORY_MEMORY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- status codes ------------------------------------------------------ */
#define SMEM_OK                     0
#define SMEM_NOT_FOUND              1   /* trace empty or decayed below epsilon */
#define SMEM_ERR_INVALID_ARGUMENT  -1   /* null pointer, bad enum, invalid config/intensity */
#define SMEM_ERR_IO                -2
#define SMEM_ERR_CORRUPT           -3   /* bad magic / checksum / unsupported version */
#define SMEM_ERR_LOCKED            -4   /* store locked by another handle/process */
#define SMEM_ERR_PAYLOAD_TOO_LARGE -5
#define SMEM_ERR_BELOW_THRESHOLD   -6   /* intensity < epsilon: never retrievable */
#define SMEM_ERR_BUFFER_TOO_SMALL  -7   /* info->payload_len holds the size needed */
#define SMEM_ERR_TIME_REGRESSION   -8   /* onset earlier than the modality's latest */
#define SMEM_ERR_INCOMPATIBLE      -9   /* file parameters differ from options */
#define SMEM_ERR_ALREADY_EXISTS   -10
#define SMEM_ERR_FILE_NOT_FOUND   -11
#define SMEM_ERR_READ_ONLY        -12
#define SMEM_ERR_PANIC            -99

/* ---- enums --------------------------------------------------------------- */
#define SMEM_ICONIC 0u   /* C = 12, tau = 0.25 s */
#define SMEM_ECHOIC 1u   /* C = 5,  tau = 1.50 s */
#define SMEM_HAPTIC 2u   /* C = 6,  tau = 0.80 s */

#define SMEM_DURABILITY_BUFFERED    0u
#define SMEM_DURABILITY_PERIODIC    1u
#define SMEM_DURABILITY_EVERY_WRITE 2u

#define SMEM_RECOVERY_REALTIME 0u  /* decay continued while offline */
#define SMEM_RECOVERY_RESUME   1u  /* time frozen while offline */

#define SMEM_PRIORITY_SALIENCE 0u
#define SMEM_PRIORITY_RECENCY  1u

#define SMEM_FLAG_ATTENDED 0x0001u

/* ---- types --------------------------------------------------------------- */
typedef struct smem_handle smem_handle;

typedef struct smem_options {
    uint32_t struct_size;          /* sizeof(smem_options) */
    uint32_t durability;           /* SMEM_DURABILITY_* */
    uint32_t periodic_ms;          /* interval for SMEM_DURABILITY_PERIODIC */
    uint32_t recovery;             /* SMEM_RECOVERY_* */
    uint32_t read_only;            /* non-zero: shared lock, no mutation */
    uint32_t adopt_stored_params;  /* non-zero: use parameters stored in the file */
    uint32_t max_payload[3];       /* per modality slot payload bytes; 0 = default */
} smem_options;                    /* 36 bytes */

typedef struct smem_trace_info {
    uint64_t id;
    uint64_t onset_ns;
    uint64_t deadline_ns;          /* last instant at which A(t) >= epsilon */
    uint64_t at_ns;                /* evaluation instant */
    double   activation;           /* A(at) = A0 * exp(-(at - onset) / tau) */
    float    intensity;            /* A0 */
    uint32_t channel;
    uint32_t payload_len;
    uint16_t kind;
    uint16_t flags;                /* SMEM_FLAG_* */
    uint8_t  modality;             /* SMEM_ICONIC / SMEM_ECHOIC / SMEM_HAPTIC */
    uint8_t  reserved[7];
} smem_trace_info;                 /* 64 bytes */

typedef struct smem_modality_stats {
    uint64_t registered;
    uint64_t rejected;
    uint64_t displaced;            /* evicted while still retrievable */
    uint64_t decayed_evictions;    /* evicted after decay */
    uint64_t attended;
    uint32_t capacity;
    uint32_t occupied;
    uint32_t retrievable;
    uint32_t reserved;
} smem_modality_stats;             /* 56 bytes */

/* Attention sink: return non-zero to accept. Runs under the modality lock:
 * copy what you need, return quickly, do not call back into the library. */
typedef int (*smem_sink_fn)(void *user, const smem_trace_info *info,
                            const uint8_t *payload, size_t len);

/* ---- functions ----------------------------------------------------------- */
const char *smem_version(void);
const char *smem_last_error(void);
void smem_options_default(smem_options *out);

int smem_open_memory(const smem_options *opts /* nullable */, smem_handle **out);
int smem_open(const char *path, const smem_options *opts /* nullable */, smem_handle **out);
int smem_close(smem_handle *h);

int smem_register(const smem_handle *h, uint8_t modality, const uint8_t *data, size_t len,
                  uint32_t channel, uint16_t kind, float intensity, uint64_t *out_id);
int smem_register_at(const smem_handle *h, uint8_t modality, const uint8_t *data, size_t len,
                     uint32_t channel, uint16_t kind, float intensity, uint64_t onset_ns,
                     uint64_t *out_id);

int smem_get(const smem_handle *h, uint8_t modality, uint32_t k /* 0 = newest */,
             smem_trace_info *info, uint8_t *buf, size_t cap);
int smem_retrievable_count(const smem_handle *h, uint8_t modality, uint32_t *out);

int smem_attend(const smem_handle *h, uint32_t modality_mask /* 0 = all */,
                int64_t channel /* < 0 = any */, uint32_t limit, uint32_t priority,
                uint32_t mark, smem_sink_fn sink, void *user, uint32_t *out_transferred);

int smem_forget_expired(const smem_handle *h, uint32_t *out_count);
int smem_flush(const smem_handle *h);
uint64_t smem_now_ns(const smem_handle *h);
int smem_stats(const smem_handle *h, uint8_t modality, smem_modality_stats *out);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SENSORY_MEMORY_H */
