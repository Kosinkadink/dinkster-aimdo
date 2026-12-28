#pragma once

#include <stdint.h>

/* Diagnostic build only: where a VBAR's watermark changes and why a fault is
 * refused. Records go to a fixed ring. Writing one takes no lock, allocates
 * nothing, logs nothing and calls no owner code, so it is safe inside a hooked
 * allocation. The owner reads the ring with aimdo_diag_read() after its call
 * returns. No decision of the library reads anything declared here.
 */

/* Where the library was when it wrote a record. */
enum {
    DIAG_SITE_NONE = 0,
    DIAG_SITE_FAULT_ENTRY = 1,        /* vbar_fault: vbars_free(budget_deficit(0)) on entry */
    DIAG_SITE_FAULT_ALLOC_CHECK = 2,  /* vbar_fault: vbars_free_for_vbar() before the first absent page */
    DIAG_SITE_FAULT_BACKUP_FREE = 3,  /* vbar_fault: vbars_free(one page) after a page was refused */
    DIAG_SITE_MALLOC = 4,             /* cuMemAlloc hook: vbars_free(budget_deficit(size + headroom)) */
    DIAG_SITE_MALLOC_RETRY = 5,       /* cuMemAlloc hook: vbars_free(size + headroom) after a failure */
    DIAG_SITE_MALLOC_ASYNC = 6,       /* cuMemAllocAsync hook: vbars_free(budget_deficit(min(size, clamp))) */
    DIAG_SITE_MALLOC_ASYNC_RETRY = 7, /* cuMemAllocAsync hook: vbars_free(size) after a failure */
    DIAG_SITE_VRAMBUF = 8,            /* vrambuf_grow: vbars_free(budget_deficit(growth)) */
    DIAG_SITE_VRAMBUF_RETRY = 9,      /* vrambuf_grow: vbars_free(one chunk) after a failure */
    DIAG_SITE_GRAPH = 10,             /* malloc graph page: vbars_free(budget_deficit(page)) */
    DIAG_SITE_GRAPH_RETRY = 11,       /* malloc graph page: vbars_free(page) after a failure */
    DIAG_SITE_FREE_MEMORY = 12,       /* vbar_free_memory() */
    DIAG_SITE_SET_WATERMARK = 13,     /* vbar_set_watermark() */
    DIAG_SITE_PRIORITIZE = 14,        /* vbar_prioritize() resets the watermark to every page */
};

enum {
    DIAG_KIND_WATERMARK = 1,     /* a VBAR's watermark changed */
    DIAG_KIND_FAULT_REFUSED = 2, /* vbar_fault returned 1; site says at which of its three returns */
};

/* How the device poll last decided deficit_sync. */
enum {
    DIAG_POLL_NONE = 0,
    DIAG_POLL_CAPACITY = 1,  /* Windows: neither budget query answered */
    DIAG_POLL_DXCORE = 2,
    DIAG_POLL_WDDM = 3,
    DIAG_POLL_NVML = 4,
    DIAG_POLL_CUMEMGETINFO = 5,
    DIAG_POLL_MEMINFO = 6,   /* Linux integrated device */
};

typedef struct AimdoDiagRecord {
    uint64_t seq;               /* from 1; 0 while the slot is being written */
    uint64_t tick_ms;
    uint32_t kind;
    uint32_t site;
    int32_t device;
    uint32_t thread;

    uint64_t vbar;              /* the VBAR whose watermark changed, or the one refused */
    uint64_t requester;         /* the faulting VBAR at sites 1 to 3, else 0 */
    uint32_t watermark_before;  /* pages */
    uint32_t watermark_after;
    uint32_t pages_unmapped;    /* resident pages this change unmapped; the rest held nothing */
    uint32_t resident_after;    /* resident pages of vbar after the change */
    uint32_t page_start;        /* the fault's range at sites 1 to 3 */
    uint32_t page_end;

    int64_t request;            /* bytes asked of vbars_free(), the surplus given to the
                                 * allocation check, or the bytes asked of vbar_free_memory()
                                 * and vbar_set_watermark() */
    uint64_t usage;             /* total_vram_usage when the record was written */
    uint64_t capacity;          /* vram_capacity */
    int64_t headroom;           /* simple_vram_headroom */
    uint64_t extra_headroom;    /* extra_vram_headroom */

    /* The last budget_deficit() on this thread. It is this record's request when
     * deficit_seq differs from the previous record of the thread at a site that
     * calls it (1, 4, 6, 8, 10).
     */
    uint64_t deficit_seq;
    int64_t deficit_size;       /* its argument */
    int64_t deficit_simple;
    int64_t deficit_delta;
    int64_t deficit;            /* what it returned */
    uint32_t deficit_polled;    /* 1 when that call refreshed the device poll, 0 when it used
                                 * the poll's cached result (younger than 2 seconds) */
    uint32_t poll_method;

    /* The device poll's last refresh. */
    uint64_t poll_seq;
    uint64_t poll_tick_ms;
    int64_t poll_deficit_sync;  /* deficit_sync as the poll left it */
    uint64_t poll_usage;        /* total_vram_usage at the poll (total_vram_last_check) */
    uint64_t poll_budget;       /* Windows: the budget used; else 0 */
    uint64_t poll_budget_usage; /* Windows: the adapter's current usage of that budget; else 0 */
    uint64_t poll_free;         /* free device memory the poll read, 0 when it read none */
} AimdoDiagRecord;

typedef struct AimdoDiagDeficit {
    uint64_t seq;
    int64_t size;
    int64_t simple;
    int64_t delta;
    int64_t deficit;
    uint32_t polled;
} AimdoDiagDeficit;

extern _Thread_local uint32_t diag_site;
extern _Thread_local uint64_t diag_requester;
extern _Thread_local uint32_t diag_page_start;
extern _Thread_local uint32_t diag_page_end;
extern _Thread_local AimdoDiagDeficit diag_deficit;

uint64_t diag_poll_seq(void);
void diag_poll(uint32_t method, uint64_t budget, uint64_t budget_usage, uint64_t free_vram);
void diag_record(uint32_t kind, uint32_t site, void *vbar, uint64_t watermark_before,
                 uint64_t watermark_after, uint64_t pages_unmapped, uint64_t resident_after,
                 int64_t request);
