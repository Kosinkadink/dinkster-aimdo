#include "plat.h"
#include "aimdo-time.h"

#if !defined(_WIN32) && !defined(_WIN64)
#include <pthread.h>
#endif

#define DIAG_RING (1 << 16)

static AimdoDiagRecord ring[DIAG_RING];
static volatile int64_t ring_head; /* the last sequence number given out */

typedef struct DiagPoll {
    uint64_t seq;
    uint64_t tick_ms;
    uint32_t method;
    uint64_t budget;
    uint64_t budget_usage;
    uint64_t free_vram;
} DiagPoll;

/* One poll state for the process: the last device polled. Records carry the
 * device they were written for.
 */
static DiagPoll last_poll;

_Thread_local uint32_t diag_site;
_Thread_local uint64_t diag_requester;
_Thread_local uint32_t diag_page_start;
_Thread_local uint32_t diag_page_end;
_Thread_local AimdoDiagDeficit diag_deficit;

static inline uint64_t next_seq(void) {
#if defined(_WIN32) || defined(_WIN64)
    return (uint64_t)InterlockedIncrement64(&ring_head);
#else
    return (uint64_t)__atomic_add_fetch(&ring_head, 1, __ATOMIC_SEQ_CST);
#endif
}

static inline uint32_t thread_id(void) {
#if defined(_WIN32) || defined(_WIN64)
    return (uint32_t)GetCurrentThreadId();
#else
    return (uint32_t)(uintptr_t)pthread_self();
#endif
}

uint64_t diag_poll_seq(void) {
    return last_poll.seq;
}

/* Called by the device poll when it refreshes, after it set deficit_sync. */
void diag_poll(uint32_t method, uint64_t budget, uint64_t budget_usage, uint64_t free_vram) {
    last_poll.tick_ms = GET_TICK();
    last_poll.method = method;
    last_poll.budget = budget;
    last_poll.budget_usage = budget_usage;
    last_poll.free_vram = free_vram;
    last_poll.seq++;
}

void diag_record(uint32_t kind, uint32_t site, void *vbar, uint64_t watermark_before,
                 uint64_t watermark_after, uint64_t pages_unmapped, uint64_t resident_after,
                 int64_t request) {
    AimdoDiagRecord r;
    AimdoDiagRecord *slot;
    uint64_t seq = next_seq();

    memset(&r, 0, sizeof(r));
    r.tick_ms = GET_TICK();
    r.kind = kind;
    r.site = site;
    r.device = g_devctx ? g_devctx->_device_id : -1;
    r.thread = thread_id();
    r.vbar = (uint64_t)(uintptr_t)vbar;
    if (site >= DIAG_SITE_FAULT_ENTRY && site <= DIAG_SITE_FAULT_BACKUP_FREE) {
        r.requester = diag_requester;
        r.page_start = diag_page_start;
        r.page_end = diag_page_end;
    }
    r.watermark_before = (uint32_t)watermark_before;
    r.watermark_after = (uint32_t)watermark_after;
    r.pages_unmapped = (uint32_t)pages_unmapped;
    r.resident_after = (uint32_t)resident_after;
    r.request = request;
    if (g_devctx) {
        r.usage = total_vram_usage;
        r.capacity = vram_capacity;
        r.extra_headroom = extra_vram_headroom;
        r.poll_deficit_sync = (int64_t)deficit_sync;
        r.poll_usage = total_vram_last_check;
    }
    r.headroom = simple_vram_headroom;
    r.deficit_seq = diag_deficit.seq;
    r.deficit_size = diag_deficit.size;
    r.deficit_simple = diag_deficit.simple;
    r.deficit_delta = diag_deficit.delta;
    r.deficit = diag_deficit.deficit;
    r.deficit_polled = diag_deficit.polled;
    r.poll_method = last_poll.method;
    r.poll_seq = last_poll.seq;
    r.poll_tick_ms = last_poll.tick_ms;
    r.poll_budget = last_poll.budget;
    r.poll_budget_usage = last_poll.budget_usage;
    r.poll_free = last_poll.free_vram;

    /* A reader takes a slot only when its seq is the one it expects, so the
     * slot shows 0 until the rest is in place.
     */
    slot = &ring[seq % DIAG_RING];
    slot->seq = 0;
    memcpy((char *)slot + sizeof(slot->seq), (char *)&r + sizeof(r.seq), sizeof(r) - sizeof(r.seq));
    slot->seq = seq;
}

SHARED_EXPORT
uint32_t aimdo_diag_record_size(void) {
    return (uint32_t)sizeof(AimdoDiagRecord);
}

/* The last sequence number written. */
SHARED_EXPORT
uint64_t aimdo_diag_head(void) {
    return (uint64_t)ring_head;
}

/* Copies up to max_records records with sequence numbers above after_seq, oldest
 * first, and returns how many. Records the ring no longer holds are skipped: a
 * first seq above after_seq + 1 says how many were lost. Call it outside the
 * library's hooks. A record written while this runs is left for the next call.
 */
SHARED_EXPORT
uint32_t aimdo_diag_read(uint64_t after_seq, AimdoDiagRecord *out, uint32_t max_records) {
    uint64_t head = (uint64_t)ring_head;
    uint64_t seq = after_seq + 1;
    uint32_t n = 0;

    if (head > DIAG_RING && seq < head - DIAG_RING + 1) {
        seq = head - DIAG_RING + 1;
    }
    for (; seq <= head && n < max_records; seq++) {
        AimdoDiagRecord r = ring[seq % DIAG_RING];

        if (r.seq != seq || ring[seq % DIAG_RING].seq != seq) {
            break;
        }
        out[n++] = r;
    }
    return n;
}
