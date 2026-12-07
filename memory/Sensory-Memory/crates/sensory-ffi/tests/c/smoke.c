/* C smoke test of the sensory-memory ABI: persistence across handles,
 * retrieval, attention callback, error reporting. Exit 0 on success. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "sensory_memory.h"

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "FAIL %s:%d: %s (last error: %s)\n", __FILE__,       \
                    __LINE__, #cond, smem_last_error());                         \
            exit(1);                                                             \
        }                                                                        \
    } while (0)

static int count_sink(void *user, const smem_trace_info *info, const uint8_t *p, size_t len) {
    (void)p;
    CHECK(info->payload_len == len);
    CHECK(info->flags & SMEM_FLAG_ATTENDED);
    (*(int *)user)++;
    return 1;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "smoke.smem";
    unlink(path);
    CHECK(sizeof(smem_trace_info) == 64);
    CHECK(sizeof(smem_options) == 36);
    CHECK(sizeof(smem_modality_stats) == 56);

    smem_options o;
    smem_options_default(&o);
    o.durability = SMEM_DURABILITY_EVERY_WRITE;
    o.recovery = SMEM_RECOVERY_RESUME;

    smem_handle *h = NULL;
    CHECK(smem_open(path, &o, &h) == SMEM_OK && h != NULL);
    smem_handle *h2 = NULL;
    CHECK(smem_open(path, &o, &h2) == SMEM_ERR_LOCKED);

    uint64_t id = 0;
    const char *img = "retina:frame-42";
    CHECK(smem_register(h, SMEM_ICONIC, (const uint8_t *)img, strlen(img), 3, 1, 1.0f, &id) == SMEM_OK);
    CHECK(id == 1);
    CHECK(smem_register(h, SMEM_ECHOIC, (const uint8_t *)"tone", 4, 0, 0, 0.5f, &id) == SMEM_OK);
    CHECK(smem_register(h, SMEM_HAPTIC, NULL, 0, 0, 0, 0.001f, &id) == SMEM_ERR_BELOW_THRESHOLD);
    CHECK(smem_register(h, 7, NULL, 0, 0, 0, 1.0f, &id) == SMEM_ERR_INVALID_ARGUMENT);
    CHECK(strlen(smem_last_error()) > 0);
    CHECK(smem_close(h) == SMEM_OK);

    /* Reopen: traces persisted (Resume policy freezes offline time). */
    CHECK(smem_open(path, &o, &h) == SMEM_OK);
    smem_trace_info info;
    uint8_t buf[64];
    CHECK(smem_get(h, SMEM_ICONIC, 0, &info, buf, sizeof buf) == SMEM_OK);
    CHECK(info.payload_len == strlen(img) && memcmp(buf, img, info.payload_len) == 0);
    CHECK(info.channel == 3 && info.kind == 1 && info.modality == SMEM_ICONIC);
    CHECK(info.activation > 0.0 && info.activation <= 1.0);
    CHECK(info.deadline_ns > info.onset_ns);
    CHECK(smem_get(h, SMEM_ICONIC, 1, &info, buf, sizeof buf) == SMEM_NOT_FOUND);
    CHECK(smem_get(h, SMEM_ECHOIC, 0, &info, buf, 1) == SMEM_ERR_BUFFER_TOO_SMALL && info.payload_len == 4);

    uint32_t n = 0;
    CHECK(smem_retrievable_count(h, SMEM_ECHOIC, &n) == SMEM_OK && n == 1);

    int seen = 0;
    uint32_t moved = 0;
    CHECK(smem_attend(h, 0, -1, 4, SMEM_PRIORITY_SALIENCE, 1, count_sink, &seen, &moved) == SMEM_OK);
    CHECK(seen == 2 && moved == 2);

    smem_modality_stats st;
    CHECK(smem_stats(h, SMEM_ICONIC, &st) == SMEM_OK);
    CHECK(st.capacity == 12 && st.occupied == 1 && st.attended == 1);
    CHECK(smem_flush(h) == SMEM_OK);
    CHECK(smem_close(h) == SMEM_OK);

    printf("sensory-memory %s C ABI smoke test: OK\n", smem_version());
    unlink(path);
    return 0;
}
