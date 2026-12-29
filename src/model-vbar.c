#include "plat.h"
#include "thread-plat.h"
#include "xfer-file.h"

#define VBAR_PAGE_SIZE (32 << 20)
#define WRITEBACK_BOUNCE_SIZE (16 << 20)

#define VBAR_GET_PAGE_NR(x) ((x) / VBAR_PAGE_SIZE)
#define VBAR_GET_PAGE_NR_UP(x) VBAR_GET_PAGE_NR((x) + VBAR_PAGE_SIZE - 1)

typedef struct ResidentPage {
    CUmemGenericAllocationHandle handle;
    uint32_t pin_count;
    /* A walk for room has counted the page as pinned, and it has been pinned ever since. */
    bool passed;
    size_t serial;
} ResidentPage;

/* A range whose device copy is the only current copy of its owner's tensor.
 * Before any page it touches is unmapped, the tensor is saved whole to its
 * destination and the registration is dropped.
 */
typedef struct Writeback {
    uint64_t offset;      /* Start of the range in the VBAR. */
    uint64_t range;       /* Bytes of the VBAR the owner tracks residency for. */
    uint64_t size;        /* Bytes of the tensor, from offset. */
    void *host;           /* Destination in host memory, or NULL for the file. */
    XferFileHandle file_handle;
    uint64_t file_offset;
} Writeback;

typedef struct ModelVBAR {
    CUdeviceptr vbar;
    size_t nr_pages;
    size_t watermark;
    size_t watermark_limit;
    /* Positions the watermark was lowered below, for room, without a page being
     * freed there, counted from the first pinned page on: the pinned pages and
     * the absent pages under them. A pinned page goes when it is unpinned, and
     * a page freed further down stood in for it, so the watermark is this much
     * lower than the room cost. vbar_unpin() raises it again by the count. The
     * count is never more than the watermark fell since it was last cleared,
     * and the owner setting the watermark clears it. A page is counted once for
     * as long as it stays pinned: one that outlived a raise does not go, so it
     * earns no second one.
     */
    size_t passed;

    int device;

    void *higher;
    void *lower;

    size_t resident_count;
    uint64_t pageout_size;
    bool (*pageout_callback)(uint64_t offset, uint64_t size);

    Writeback *writebacks;
    size_t nr_writebacks;
    size_t max_writebacks;
    /* The owner registers everything its callback would save. */
    bool writebacks_complete;
    /* Its callback is running, for a page that is unmapped once it returns. */
    bool paging_out;

    ResidentPage residency_map[1]; /* Must be last! */
} ModelVBAR;

/* Two locks let any number of threads use a device.
 *
 * vbars_lock guards the state of the device's VBARs: their order, watermarks,
 * residency, pins and registered ranges. A CUDA allocation that needs room
 * takes it on whatever thread allocates, so it is never held while a page-out
 * callback runs.
 *
 * vbar_calls_lock admits one VBAR call at a time, and is held across the
 * callbacks the call runs. No thread waits for it inside a CUDA allocation.
 * Such a thread can still get in while a callback runs: it leaves alone the
 * VBAR being paged out, and takes its room from the others. A call that ran a
 * callback checks afterwards what it relies on of any other VBAR.
 */
_Thread_local bool vbars_inside_allocation;
/* The device whose page-out callback the thread is inside. */
static _Thread_local AimdoContext *callback_device;

static inline bool callbacks_allowed(void) {
    return !vbars_inside_allocation && !callback_device;
}

bool vbars_callbacks_allowed(void) {
    return callbacks_allowed();
}

static inline void state_enter(void *devctx) {
    set_devctx((AimdoContext *)devctx);
    mutex_lock(vbars_lock);
}

static inline void state_leave(void) {
    mutex_unlock(vbars_lock);
}

/* Inside a callback the thread already has the device's VBAR calls to itself. */
static inline void call_enter(void *devctx) {
    set_devctx((AimdoContext *)devctx);
    if (callback_device != g_devctx) {
        mutex_lock(vbar_calls_lock);
    }
    mutex_lock(vbars_lock);
}

static inline void call_leave(void) {
    mutex_unlock(vbars_lock);
    if (callback_device != g_devctx) {
        mutex_unlock(vbar_calls_lock);
    }
}

bool vbars_init(void) {
    g_devctx->_vbars_lock = mutex_create();
    g_devctx->_vbar_calls_lock = mutex_create();
    return vbars_lock && vbar_calls_lock;
}

void vbars_cleanup(void) {
    mutex_destroy(vbars_lock);
    mutex_destroy(vbar_calls_lock);
    g_devctx->_vbars_lock = g_devctx->_vbar_calls_lock = NULL;
    free(highest_priority_p);
    highest_priority_p = NULL;
}

static inline void one_time_setup() {
    if (!highest_priority_p) {
        highest_priority_p = calloc(2, sizeof(*highest_priority_p));
        if (!highest_priority_p) {
            log(CRITICAL, "Host OOM\n");
            return;
        }
        lowest_priority_p = highest_priority_p + 1;
    }
    if (!highest_priority.lower) {
        assert(!lowest_priority.higher);
        highest_priority.lower = &lowest_priority;
        lowest_priority.higher = &highest_priority;
    }
}

/* A hooked CUDA allocation leaves alone a VBAR whose page-out callback may
 * have to save something the library was not given: the callback is the
 * owner's code, which cannot run under the allocator's lock.
 */
static inline bool left_by_allocations(const ModelVBAR *mv) {
    return mv->pageout_callback && !mv->writebacks_complete;
}

/* Where no callback may run, vbars_free() also leaves alone a VBAR whose
 * callback is running: the callback reads the VBAR's pages, and the call that
 * runs it unmaps one of them next.
 */
static inline bool left_alone(const ModelVBAR *mv) {
    return !callbacks_allowed() && (mv->paging_out || left_by_allocations(mv));
}

/* Returns the resident bytes a CUDA allocation that needs room can take: those
 * of every VBAR but the ones it leaves alone.
 */
SHARED_EXPORT
uint64_t vbars_analyze(void *devctx, bool only_dirty) {
    size_t calculated_total_vram = 0;
    size_t left_vram = 0;

    state_enter(devctx);

    one_time_setup();
    if (only_dirty && !vbars_dirty) {
        state_leave();
        return 0;
    }
    vbars_dirty = false;
    log(DEBUG, "---------------- VBAR Usage ---------------\n")

    for (ModelVBAR *i = lowest_priority.higher; i && i != &highest_priority; i = i->higher) {
        size_t actual_resident_count = 0;

        for (size_t p = 0; p < i->nr_pages; p++) {
            ResidentPage *rp = &i->residency_map[p];

            if (rp->handle) {
                actual_resident_count++;

                if (p >= i->watermark) {
                    log(WARNING, "VBAR %p: Resident page %zu is ABOVE watermark %zu\n",
                        (void*)i, p, i->watermark);
                }

                if (rp->pin_count) {
                    log(WARNING, "VBAR %p: Page %zu pin_count=%u\n", (void*)i, p, rp->pin_count);
                }
            }
        }

        if (actual_resident_count != i->resident_count) {
            log(WARNING, "VBAR %p: resident_count sync error! Struct: %zu, Actual: %zu\n",
                (void*)i, i->resident_count, actual_resident_count);
        }

        if (left_by_allocations(i)) {
            left_vram += (actual_resident_count * VBAR_PAGE_SIZE);
        } else {
            calculated_total_vram += (actual_resident_count * VBAR_PAGE_SIZE);
        }

        log(DEBUG, "VBAR %p: Actual Resident VRAM = %zu MB%s\n",
            (void*)i, (actual_resident_count * VBAR_PAGE_SIZE) / M,
            left_by_allocations(i) ? " (left by allocations)" : "");
    }

    log(DEBUG, "Total VRAM for VBARs: %zu MB, and %zu MB that allocations leave\n",
        calculated_total_vram / M, left_vram / M);
    state_leave();
    return (uint64_t)calculated_total_vram;
}

static bool writeback_save(ModelVBAR *mv, const Writeback *wb) {
    CUdeviceptr source = mv->vbar + wb->offset;
    size_t chunk = MIN(wb->size, (uint64_t)WRITEBACK_BOUNCE_SIZE);
    uint8_t *bounce;
    bool ok = true;

    if (wb->host) {
        return CHECK_CU(cuMemcpyDtoHAsync(wb->host, source, wb->size, NULL)) &&
               CHECK_CU(cuCtxSynchronize());
    }

    if (!(bounce = malloc(chunk))) {
        log(CRITICAL, "Host OOM\n");
        return false;
    }
    for (uint64_t done = 0; ok && done < wb->size; done += chunk) {
        size_t n = MIN(chunk, wb->size - done);

        ok = CHECK_CU(cuMemcpyDtoHAsync(bounce, source + done, n, NULL)) &&
             CHECK_CU(cuCtxSynchronize()) &&
             xfer_file_write(wb->file_handle, wb->file_offset + done, bounce, n);
    }
    free(bounce);
    return ok;
}

/* Saves every registered range that touches the page and that the owner did
 * not save and clear itself. This also runs inside CUDA allocations, under the
 * lock of whoever allocates, so it calls nothing of the owner's: no callback,
 * and none of its locks.
 */
static bool writeback_page(ModelVBAR *mv, size_t page_nr) {
    uint64_t start = (uint64_t)page_nr * VBAR_PAGE_SIZE;
    uint64_t end = start + VBAR_PAGE_SIZE;
    bool synced = false;

    for (size_t i = 0; i < mv->nr_writebacks;) {
        Writeback *wb = &mv->writebacks[i];

        if (wb->offset >= end || wb->offset + wb->range <= start) {
            i++;
            continue;
        }
        /* Also cover eviction while malloc-graph synchronization is paused. */
        if (!synced && !CHECK_CU(cuCtxSynchronize())) {
            return false;
        }
        synced = true;
        if (!writeback_save(mv, wb)) {
            log(AIMDO_LOG_ERROR, "VBAR %p: writeback failed offset=%llu size=%llu\n",
                (void *)mv, (ull)wb->offset, (ull)wb->size);
            return false;
        }
        *wb = mv->writebacks[--mv->nr_writebacks];
    }
    return true;
}

/* -1: writeback failed, 0: retained, 1: freed. */
static inline int mod1(ModelVBAR *mv, size_t page_nr, bool do_free, bool do_unpin) {
    ResidentPage *rp = &mv->residency_map[page_nr];
    CUdeviceptr vaddr = mv->vbar + page_nr * VBAR_PAGE_SIZE;

    do_free = do_free && rp->handle && (do_unpin || rp->pin_count == 0);
    if (do_free) {
        if (mv->pageout_callback && callbacks_allowed()) {
            uint64_t offset = page_nr * VBAR_PAGE_SIZE;
            size_t size = MIN(VBAR_PAGE_SIZE, mv->pageout_size - offset);
            AimdoContext *devctx = g_devctx;
            bool saved;

            /* Also cover eviction while malloc-graph synchronization is paused. */
            if (!CHECK_CU(cuCtxSynchronize())) {
                return -1;
            }
            /* The owner saves complete tensors intersecting this range before
             * unmapping. It runs without vbars_lock, which a CUDA allocation
             * that it makes or waits for takes.
             */
            mv->paging_out = true;
            callback_device = devctx;
            mutex_unlock(vbars_lock);
            saved = mv->pageout_callback(offset, size);
            /* An allocation the callback made may have been for another device. */
            set_devctx(devctx);
            mutex_lock(vbars_lock);
            callback_device = NULL;
            mv->paging_out = false;
            if (!saved) {
                return -1;
            }
        }
        if (!writeback_page(mv, page_nr)) {
            return -1;
        }
        CHECK_CU(cuMemUnmap(vaddr, VBAR_PAGE_SIZE));
        unmap_workaround(vaddr, VBAR_PAGE_SIZE);
        CHECK_CU(cuMemRelease(rp->handle));
        vram_usage_add(-(ssize_t)VBAR_PAGE_SIZE);
        rp->handle = 0;
        mv->resident_count--;
    }
    if (do_unpin) {
        rp->pin_count = 0;
        rp->passed = false;
    }
    return do_free;
}

/* A walk for room lowers the watermark below a page that mod1() just left. */
static inline void count_passed(ModelVBAR *mv, int freed) {
    ResidentPage *rp = &mv->residency_map[mv->watermark - 1];

    if (freed) {
        return;
    }
    if (!rp->handle) {
        mv->passed += mv->passed != 0;
    } else if (!rp->passed) {
        rp->passed = true;
        mv->passed++;
    }
}

static bool vbars_free_locked(ssize_t size) {
    size_t pages_needed;
    bool dirty = false;
    bool sync = !malloc_graph_sync_paused();

    one_time_setup();
    vbars_dirty = true;

    if (size <= 0) {
        return true;
    }

    pages_needed = VBAR_GET_PAGE_NR_UP((size_t)size);

    for (ModelVBAR *i = lowest_priority.higher; pages_needed && i != &highest_priority;
         i = i->higher) {
        if (left_alone(i)) {
            continue;
        }
        for (;pages_needed && i->watermark > i->watermark_limit; i->watermark--) {
            if (!dirty) {
                /* CUDA graph callers must pre-synchronize and pin every VBAR page
                 * referenced by the graph before allowing unsynchronized eviction.
                 */
                if (sync) {
                    CHECK_CU(cuCtxSynchronize());
                }
                dirty = true;
            }
            int freed = mod1(i, i->watermark - 1, true, false);
            if (freed < 0) {
                return false;
            }
            count_passed(i, freed);
            pages_needed -= freed;
        }
    }

    if (dirty && sync) {
        CHECK_CU(cuCtxSynchronize());
    }

    return true;
}

/* Makes room on the current device for whoever is about to take memory there.
 * Where callbacks may run this is a VBAR call like the exported ones.
 */
bool vbars_free(ssize_t size) {
    bool call = callbacks_allowed();
    bool freed;

    if (size <= 0) {
        return true;
    }
    if (call) {
        mutex_lock(vbar_calls_lock);
    }
    mutex_lock(vbars_lock);
    freed = vbars_free_locked(size);
    mutex_unlock(vbars_lock);
    if (call) {
        mutex_unlock(vbar_calls_lock);
    }
    return freed;
}

static inline size_t move_cursor_to_absent(ModelVBAR *mv, size_t cursor) {
    while (cursor < mv->watermark && mv->residency_map[cursor].handle) {
        cursor++;
    }
    return cursor;
}

static inline size_t spend_surplus_on_cursor(ModelVBAR *mv, size_t target, size_t cursor,
                                             ssize_t *surplus) {
    while (*surplus >= (ssize_t)VBAR_PAGE_SIZE && cursor < target && cursor < mv->watermark) {
        *surplus -= (ssize_t)VBAR_PAGE_SIZE;
        cursor = move_cursor_to_absent(mv, cursor + 1);
    }
    return cursor;
}

static bool vbars_free_for_vbar(ModelVBAR *mv, size_t target, ssize_t surplus) {
    size_t cursor = move_cursor_to_absent(mv, 0);
    bool synced = false;

    cursor = spend_surplus_on_cursor(mv, target, cursor, &surplus);

    for (ModelVBAR *i = lowest_priority.higher;
         ((cursor < target && cursor < mv->watermark) || surplus < 0) && i != &highest_priority;
         i = i->higher) {
        for (; ((cursor < target && cursor < mv->watermark) || surplus < 0) &&
               i->watermark > i->watermark_limit;
             i->watermark--) {
            ResidentPage *rp = &i->residency_map[i->watermark - 1];

            if (!synced && rp->handle && rp->pin_count == 0) {
                CHECK_CU(cuCtxSynchronize());
                synced = true;
            }
            int freed = mod1(i, i->watermark - 1, true, false);
            if (freed < 0) {
                return false;
            }
            count_passed(i, freed);
            if (freed) {
                surplus += (ssize_t)VBAR_PAGE_SIZE;
                cursor = spend_surplus_on_cursor(mv, target, cursor, &surplus);
            }
        }
    }

    if (synced) {
        CHECK_CU(cuCtxSynchronize());
    }
    return true;
}

static inline void remove_vbar(ModelVBAR *mv) {
    ((ModelVBAR *)mv->lower)->higher = mv->higher;
    ((ModelVBAR *)mv->higher)->lower = mv->lower;
}

static inline void insert_vbar(ModelVBAR *mv) {
    mv->lower = highest_priority.lower;
    ((ModelVBAR *)highest_priority.lower)->higher = mv;
    mv->higher = &highest_priority;
    highest_priority.lower = mv;
}

static inline void insert_vbar_last(ModelVBAR *mv) {
    mv->higher = lowest_priority.higher;
    ((ModelVBAR *)lowest_priority.higher)->lower = mv;
    mv->lower = &lowest_priority;
    lowest_priority.higher = mv;
}

/* The optional callback completes writeback before returning. The only VBAR
 * calls it may make are vbar_writeback_set(), vbar_writeback_clear() and
 * vbar_writeback_pending(), of any device: its page's registrations are read
 * after it returns. It is called only inside VBAR calls, on whichever thread
 * makes one on the device, and while it runs every other thread's VBAR call on
 * the device waits: it must not wait for such a thread. A CUDA allocation that
 * needs room does not page out a VBAR that has one, unless the owner registers
 * what must be saved with vbar_writeback_set() and says so with
 * vbar_writeback_complete().
 */
SHARED_EXPORT
void *vbar_allocate(void *devctx, uint64_t size, int device,
                    bool (*pageout_callback)(uint64_t, uint64_t)) {
    ModelVBAR *mv;

    call_enter(devctx);

    one_time_setup();
    log_reset_shots();
    log(DEBUG, "%s (start): size=%zuM, device=%d\n", __func__, size / M, device);
    vbars_dirty = true;

    size_t nr_pages = VBAR_GET_PAGE_NR_UP(size);
    size_t nr_pages_max = VBAR_GET_PAGE_NR(vram_capacity);
    if (nr_pages_max < nr_pages) {
        nr_pages = nr_pages_max;
    }

    if (!(mv = calloc(1, sizeof(*mv) + nr_pages * sizeof(mv->residency_map[0])))) {
        log(CRITICAL, "Host OOM\n");
        call_leave();
        return NULL;
    }

    mv->pageout_size = size;
    mv->pageout_callback = pageout_callback;
    size = (uint64_t)nr_pages * VBAR_PAGE_SIZE;

    /* FIXME: Do I care about alignment? Does Cuda just look after itself? */
    if (!CHECK_CU(cuMemAddressReserve(&mv->vbar, size, 0, 0, 0))) {
        log(AIMDO_LOG_ERROR, "Could not reseve Virtual Address space for VBAR\n");
        free(mv);
        call_leave();
        return NULL;
    }

    mv->device = device;
    mv->nr_pages = mv->watermark = nr_pages;
    
    insert_vbar(mv);

    log(DEBUG, "%s (return): vbar=%p\n", __func__, (void *)mv);
    call_leave();
    return mv;
}

SHARED_EXPORT
void vbar_set_watermark_limit(void *devctx, void *vbar, uint64_t size) {
    ModelVBAR *mv = (ModelVBAR *)vbar;

    call_enter(devctx);

    log(DEBUG, "%s: size=%zu\n", __func__, size);
    mv->watermark_limit = VBAR_GET_PAGE_NR_UP(size);
    call_leave();
}

SHARED_EXPORT
bool vbar_set_watermark(void *devctx, void *vbar, uint64_t size) {
    ModelVBAR *mv = (ModelVBAR *)vbar;
    size_t watermark = VBAR_GET_PAGE_NR_UP(size);

    call_enter(devctx);

    log(DEBUG, "%s: size=%zu\n", __func__, size);
    vbars_dirty = true;

    if (watermark > mv->nr_pages) {
        watermark = mv->nr_pages;
    }

    if (watermark < mv->watermark) {
        CHECK_CU(cuCtxSynchronize());
        for (size_t page_nr = watermark; page_nr < mv->watermark; page_nr++) {
            if (mod1(mv, page_nr, true, false) < 0) {
                call_leave();
                return false;
            }
        }
    }

    mv->watermark = watermark;
    mv->passed = 0;
    call_leave();
    return true;
}

SHARED_EXPORT
void vbars_reset_watermark_limits(void *devctx) {
    call_enter(devctx);
    one_time_setup();
    log(VERBOSE, "%s\n", __func__);

    for (ModelVBAR *i = lowest_priority.higher; i && i != &highest_priority; i = i->higher) {
        i->watermark_limit = 0;
    }
    call_leave();
}

SHARED_EXPORT
void vbar_prioritize(void *devctx, void *vbar, uint64_t clamp) {
    ModelVBAR *mv = (ModelVBAR *)vbar;

    call_enter(devctx);
    allocations_lock();
    malloc_async_clamp = clamp;
    allocations_unlock();

    log(DEBUG, "%s vbar=%p\n", __func__, vbar);
    vbars_dirty = true;

    log_reset_shots();

    remove_vbar(mv);
    insert_vbar(mv);

    mv->watermark = mv->nr_pages;
    mv->passed = 0;
    call_leave();
}

SHARED_EXPORT
void vbar_deprioritize(void *devctx, void *vbar) {
    ModelVBAR *mv = (ModelVBAR *)vbar;

    call_enter(devctx);

    log(DEBUG, "%s vbar=%p\n", __func__, vbar);
    vbars_dirty = true;

    log_reset_shots();

    remove_vbar(mv);
    insert_vbar_last(mv);
    call_leave();
}

SHARED_EXPORT
uint64_t vbar_get(void *devctx, void *vbar) {
    set_devctx((AimdoContext *)devctx);
    log(DEBUG, "%s vbar=%p\n", __func__, vbar);
    return (uint64_t)((ModelVBAR *)vbar)->vbar;
}

#define VBAR_FAULT_SUCCESS           0
/* The range is above the VBAR's watermark: it is not to be resident now. */
#define VBAR_FAULT_OOM               1
#define VBAR_FAULT_ERROR             2
/* The driver had no memory for a page once the pages that could be given up were. */
#define VBAR_FAULT_EXHAUSTED         3

static int fault(ModelVBAR *mv, uint64_t offset, uint64_t size, uint32_t *signature) {
    int ret = VBAR_FAULT_SUCCESS;
    size_t signature_index = 0;
    bool miss_alloc_checked = false;

    size_t page_end = VBAR_GET_PAGE_NR_UP(offset + size);

    log(VVERBOSE, "vbar_fault (start): offset=%lldk, size=%lldk\n", (ull)(offset / K), (ull)(size / K));
    vbars_dirty = true;

    /* Stopgap. If the we get a bad shared memory spike, collect it here on the next layer
     * as the allocator is unreliable as it may not actually be called reliably when you
     * really need to know you have spilled.
     */
    if (!vbars_free_locked(budget_deficit(0))) {
        return VBAR_FAULT_ERROR;
    }

    if (page_end > mv->watermark) {
        log(VVERBOSE, "VBAR Allocation is above watermark\n");
        return VBAR_FAULT_OOM;
    }

    for (uint64_t page_nr = VBAR_GET_PAGE_NR(offset); page_nr < page_end; page_nr++) {
        CUresult err = CUDA_ERROR_OUT_OF_MEMORY;
        CUdeviceptr vaddr = mv->vbar + page_nr * VBAR_PAGE_SIZE;
        ResidentPage *rp = &mv->residency_map[page_nr];

        if (rp->handle) {
            signature[signature_index++] = rp->serial;
            continue;
        }

        if (!miss_alloc_checked) {
            if (!vbars_free_for_vbar(mv, page_end,
                                (ssize_t)vram_capacity -
                                ((ssize_t)(vram_usage() +
                                           (page_end - page_nr) * VBAR_PAGE_SIZE) +
                                 (ssize_t)simple_vram_headroom))) {
                return VBAR_FAULT_ERROR;
            }
            miss_alloc_checked = true;

            if (page_end > mv->watermark) {
                log(DEBUG, "VBAR allocation cancelled due to allocation-check watermark reduction\n");
                return VBAR_FAULT_OOM;
            }
        }

        log(VERBOSE, "VBAR needs to allocate VRAM for page %d\n", (int)page_nr);

        if (budget_deficit(VBAR_PAGE_SIZE) > 0 ||
            (err = three_stooges(vaddr, VBAR_PAGE_SIZE, mv->device, &rp->handle)) != CUDA_SUCCESS) {
            if (err != CUDA_ERROR_OUT_OF_MEMORY) {
                log(AIMDO_LOG_ERROR, "VRAM Allocation failed (non OOM)\n");
                return VBAR_FAULT_ERROR;
            }
            log(DEBUG, "VBAR allocator attempt exceeds available VRAM ...\n");
            if (!vbars_free_locked(VBAR_PAGE_SIZE)) {
                return VBAR_FAULT_ERROR;
            }
            if (page_end > mv->watermark) {
                log(DEBUG, "VBAR allocation cancelled due to backup-free watermark reduction\n");
                return VBAR_FAULT_OOM;
            }
            if ((err = three_stooges(vaddr, VBAR_PAGE_SIZE, mv->device, &rp->handle)) != CUDA_SUCCESS) {
                bool exhausted = err == CUDA_ERROR_OUT_OF_MEMORY;

                log(exhausted ? INFO : AIMDO_LOG_ERROR, "VRAM Allocation failed (%s)\n", exhausted ? "OOM" : "error");
                return exhausted ? VBAR_FAULT_EXHAUSTED : VBAR_FAULT_ERROR;
            }
        }
        rp->serial++;
        signature[signature_index++] = rp->serial;
        mv->resident_count++;
    }

    /* We got our allocation */

    for (uint64_t page_nr = VBAR_GET_PAGE_NR(offset); page_nr < page_end; page_nr++) {
        ResidentPage *rp = &mv->residency_map[page_nr];
        rp->pin_count++;
    }

    log(VVERBOSE, "vbar_fault (return) %d\n", ret);
    return ret;
}

SHARED_EXPORT
int vbar_fault(void *devctx, void *vbar, uint64_t offset, uint64_t size, uint32_t *signature) {
    int ret;

    call_enter(devctx);
    ret = fault((ModelVBAR *)vbar, offset, size, signature);
    call_leave();
    return ret;
}

SHARED_EXPORT
bool vbar_unpin(void *devctx, void *vbar, uint64_t offset, uint64_t size) {
    ModelVBAR *mv = (ModelVBAR *)vbar;

    call_enter(devctx);

    log(VVERBOSE, "%s (start): offset=%lldk, size=%lldk\n", __func__, (ull)(offset / K), (ull)(size / K));
    vbars_dirty = true;
    size_t page_end = VBAR_GET_PAGE_NR_UP(offset + size);

    if (page_end > mv->watermark) {
        CHECK_CU(cuCtxSynchronize());
    }

    for (uint64_t page_nr = VBAR_GET_PAGE_NR(offset); page_nr < page_end && page_nr < mv->nr_pages; page_nr++) {
        ResidentPage *rp = &mv->residency_map[page_nr];
        if (rp->pin_count) {
            rp->pin_count--;
        }
        if (!rp->pin_count) {
            rp->passed = false;
        }
    }
    /* Pages a walk for room could not take are being released. Of those it
     * passed, the ones at the top go now in place of the pages it took below,
     * and as many more as the device is still short; the rest stay. This comes
     * before any writeback, so a call that fails has settled it all the same.
     */
    if (mv->passed && page_end > mv->watermark) {
        ssize_t deficit = budget_deficit(0);
        size_t still_short = deficit > 0 ? VBAR_GET_PAGE_NR_UP((size_t)deficit) : 0;

        if (mv->passed > still_short) {
            mv->watermark = MIN(mv->watermark + mv->passed - still_short, mv->nr_pages);
        }
        mv->passed = 0;
    }
    /* Release every consumer pin even if a subsequent writeback fails. */
    for (uint64_t page_nr = VBAR_GET_PAGE_NR(offset); page_nr < page_end && page_nr < mv->nr_pages; page_nr++) {
        if (mod1(mv, page_nr, page_nr >= mv->watermark, false) < 0) {
            call_leave();
            return false;
        }
    }

    if (page_end > mv->watermark) {
        CHECK_CU(cuCtxSynchronize());
    }
    call_leave();
    return true;
}

SHARED_EXPORT
void vbar_free(void *devctx, void *vbar) {
    ModelVBAR *mv = (ModelVBAR *)vbar;

    call_enter(devctx);

    log(DEBUG, "%s: vbar=%p\n", __func__, vbar);
    vbars_dirty = true;

    CHECK_CU(cuCtxSynchronize());

    mv->pageout_callback = NULL; /* Destruction discards rather than pages out. */
    mv->nr_writebacks = 0;
    free(mv->writebacks);
    for (uint64_t page_nr = 0; page_nr < mv->nr_pages; page_nr++) {
        mod1(mv, page_nr, true, true);
    }
    remove_vbar(mv);
    CHECK_CU(cuMemAddressFree(mv->vbar, (size_t)mv->nr_pages * VBAR_PAGE_SIZE));
    CHECK_CU(cuCtxSynchronize());
    free(mv);
    call_leave();
}

static Writeback *writeback_find(ModelVBAR *mv, uint64_t offset) {
    for (size_t i = 0; i < mv->nr_writebacks; i++) {
        if (mv->writebacks[i].offset == offset) {
            return &mv->writebacks[i];
        }
    }
    return NULL;
}

/* Registers [offset, offset + range) as holding the only current copy of a
 * tensor of size bytes that starts at offset, or replaces its registration.
 * Until it is cleared, the tensor is saved whole before any page of the range
 * is unmapped, inside hooked CUDA allocations too: to host when given, else to
 * the file at file_offset. The owner keeps the destination valid for as long.
 * Every page of the range must be resident. False when the range is refused.
 */
SHARED_EXPORT
bool vbar_writeback_set(void *devctx, void *vbar, uint64_t offset, uint64_t range, uint64_t size,
                        void *host, uint64_t file_handle, uint64_t file_offset) {
    ModelVBAR *mv = (ModelVBAR *)vbar;
    Writeback *wb;

    state_enter(devctx);

    if (!size || size > range || offset + range > (uint64_t)mv->nr_pages * VBAR_PAGE_SIZE) {
        log(AIMDO_LOG_ERROR, "%s: bad range offset=%llu range=%llu size=%llu\n", __func__,
            (ull)offset, (ull)range, (ull)size);
        state_leave();
        return false;
    }
    for (size_t page_nr = VBAR_GET_PAGE_NR(offset); page_nr < VBAR_GET_PAGE_NR_UP(offset + range); page_nr++) {
        if (!mv->residency_map[page_nr].handle) {
            log(AIMDO_LOG_ERROR, "%s: page %zu of the range is not resident\n", __func__, page_nr);
            state_leave();
            return false;
        }
    }

    if (!(wb = writeback_find(mv, offset))) {
        if (mv->nr_writebacks == mv->max_writebacks) {
            size_t max_writebacks = mv->max_writebacks ? mv->max_writebacks * 2 : 64;
            Writeback *writebacks = realloc(mv->writebacks, max_writebacks * sizeof(*writebacks));

            if (!writebacks) {
                log(CRITICAL, "Host OOM\n");
                state_leave();
                return false;
            }
            mv->writebacks = writebacks;
            mv->max_writebacks = max_writebacks;
        }
        wb = &mv->writebacks[mv->nr_writebacks++];
    }
    *wb = (Writeback){ .offset = offset, .range = range, .size = size, .host = host,
                       .file_handle = file_handle, .file_offset = file_offset };
    state_leave();
    return true;
}

/* The device copy is no longer the only current one, or is discarded. */
SHARED_EXPORT
void vbar_writeback_clear(void *devctx, void *vbar, uint64_t offset) {
    ModelVBAR *mv = (ModelVBAR *)vbar;
    Writeback *wb;

    state_enter(devctx);

    if ((wb = writeback_find(mv, offset))) {
        *wb = mv->writebacks[--mv->nr_writebacks];
    }
    state_leave();
}

/* The owner declares that every device copy its callback would save is also
 * registered. A hooked CUDA allocation may then take the VBAR's pages: it saves
 * the registered ranges and does not call the callback. VBAR calls still call
 * the callback first, and save what it left registered.
 */
SHARED_EXPORT
void vbar_writeback_complete(void *devctx, void *vbar, bool complete) {
    state_enter(devctx);

    ((ModelVBAR *)vbar)->writebacks_complete = complete;
    state_leave();
}

/* Whether a hooked CUDA allocation that needs room takes this VBAR's pages. */
SHARED_EXPORT
bool vbar_evicted_by_allocations(void *devctx, void *vbar) {
    bool evicted;

    state_enter(devctx);

    evicted = !left_by_allocations((ModelVBAR *)vbar);
    state_leave();
    return evicted;
}

/* False once the range was saved because a page of it was unmapped. */
SHARED_EXPORT
bool vbar_writeback_pending(void *devctx, void *vbar, uint64_t offset) {
    bool pending;

    state_enter(devctx);

    pending = writeback_find((ModelVBAR *)vbar, offset) != NULL;
    state_leave();
    return pending;
}

SHARED_EXPORT
size_t vbar_loaded_size(void *devctx, void *vbar) {
    ModelVBAR *mv = (ModelVBAR *)vbar;
    size_t loaded;

    state_enter(devctx);

    loaded = mv->resident_count * VBAR_PAGE_SIZE;
    state_leave();
    return loaded;
}

SHARED_EXPORT
size_t vbar_get_nr_pages(void *devctx, void *vbar) {
    ModelVBAR *mv = (ModelVBAR *)vbar;
    set_devctx((AimdoContext *)devctx);
    return mv->nr_pages;
}

SHARED_EXPORT
size_t vbar_get_watermark(void *devctx, void *vbar) {
    ModelVBAR *mv = (ModelVBAR *)vbar;
    size_t watermark;

    state_enter(devctx);
    watermark = mv->watermark;
    state_leave();
    return watermark;
}

SHARED_EXPORT
void vbar_get_residency(void *devctx, void *vbar, uint8_t *out, size_t max_pages) {
    ModelVBAR *mv = (ModelVBAR *)vbar;
    size_t n = mv->nr_pages < max_pages ? mv->nr_pages : max_pages;

    state_enter(devctx);
    for (size_t i = 0; i < n; i++) {
        ResidentPage *rp = &mv->residency_map[i];
        /* bit 0: resident, bit 1: pinned */
        out[i] = (rp->handle ? 1 : 0) | (rp->pin_count ? 2 : 0);
    }
    state_leave();
}

SHARED_EXPORT
int64_t vbar_free_memory(void *devctx, void *vbar, uint64_t size) {
    ModelVBAR *mv = (ModelVBAR *)vbar;
    size_t pages_to_free = VBAR_GET_PAGE_NR_UP(size);
    size_t pages_freed = 0;

    call_enter(devctx);

    log(DEBUG, "%s (start): size=%lldk\n", __func__, (ull)size);
    vbars_dirty = true;

    CHECK_CU(cuCtxSynchronize());

    for (;pages_to_free && mv->watermark > mv->watermark_limit; mv->watermark--) {
        /* In theory we should never have pins here, but
         * respect pins if it really comes up.
         */
        int freed = mod1(mv, mv->watermark - 1, true, false);
        if (freed < 0) {
            call_leave();
            return -1;
        }
        count_passed(mv, freed);
        pages_to_free -= freed;
        pages_freed += freed;
    }

    CHECK_CU(cuCtxSynchronize());

    call_leave();
    return (int64_t)pages_freed * VBAR_PAGE_SIZE;
}
