/* Threads that share a device, and devices that do not wait for one another.
 *
 * usage: threads-share-a-device [seconds of the last check]
 * Prints PASS or FAIL per check; the exit code is the number of failures.
 */
#include "driver.h"

#define VBAR_PAGES 8
/* What an owner has saved of a VBAR: its first bytes, whichever page goes. */
#define SAVED 4096

/* A VBAR's pages hold one value each, at both ends. */
static void page_write(void *devctx, void *vbar, size_t page, uint64_t value) {
    uint64_t *first = (uint64_t *)(uintptr_t)(vbar_get(devctx, vbar) + page * PAGE);

    first[0] = value;
    first[PAGE / sizeof(uint64_t) - 1] = value;
}

static bool pages_hold(void *devctx, void *vbar, uint64_t value) {
    for (size_t page = 0; page < VBAR_PAGES; page++) {
        const uint64_t *first = (const uint64_t *)(uintptr_t)(vbar_get(devctx, vbar) + page * PAGE);

        if (first[0] != value || first[PAGE / sizeof(uint64_t) - 1] != value) {
            return false;
        }
    }
    return true;
}

static bool whole(void *devctx, void *vbar, uint32_t *signature) {
    return vbar_fault(devctx, vbar, 0, VBAR_PAGES * PAGE, signature) == 0;
}

static size_t resident_pages(void *devctx, void *vbar) {
    return vbar_loaded_size(devctx, vbar) / PAGE;
}

/* ---- A callback that waits, and what may and may not go on meanwhile ---- */

static void *ctx0, *ctx1;
static void *paged, *spare, *faulted;
static sem_t callback_entered, callback_released, other_device_done, allocation_done, call_done;
static int waiting_callbacks, other_device_callbacks;
static CUdeviceptr taken;
static int faulted_result, call_result;

static bool waiting_callback(uint64_t offset, uint64_t size) {
    if (!waiting_callbacks++) {
        sem_post(&callback_entered);
        sem_wait(&callback_released);
    }
    return true;
}

static bool counting_callback(uint64_t offset, uint64_t size) {
    other_device_callbacks++;
    return true;
}

static void *fault_thread(void *argument) {
    uint32_t signature[VBAR_PAGES];

    current_device = 0;
    faulted_result = vbar_fault(ctx0, faulted, 0, VBAR_PAGES * PAGE, signature);
    return NULL;
}

static void *other_device_thread(void *argument) {
    uint32_t signature[VBAR_PAGES];
    void *vbar;
    CUdeviceptr address;

    current_device = 1;
    vbar = vbar_allocate(ctx1, VBAR_PAGES * PAGE, 1, counting_callback);
    if (vbar && whole(ctx1, vbar, signature) && vbar_unpin(ctx1, vbar, 0, VBAR_PAGES * PAGE) &&
        vbar_set_watermark(ctx1, vbar, 0) && (address = allocate(PAGE))) {
        release(address);
        vbar_free(ctx1, vbar);
        sem_post(&other_device_done);
    }
    return NULL;
}

static void *allocation_thread(void *argument) {
    current_device = 0;
    taken = allocate(12 * PAGE);
    sem_post(&allocation_done);
    return NULL;
}

static void *call_thread(void *argument) {
    uint32_t signature[1];

    current_device = 0;
    call_result = vbar_fault(ctx0, spare, 0, PAGE, signature);
    if (call_result == 0) {
        vbar_unpin(ctx0, spare, 0, PAGE);
    }
    sem_post(&call_done);
    return NULL;
}

static void check_callback_that_waits(void) {
    uint32_t signature[VBAR_PAGES];
    uint8_t residency[VBAR_PAGES];
    pthread_t fault, other, allocation, call;
    bool whole_and_pinned = true;

    current_device = 0;
    /* Lowest priority first: the VBAR whose callback waits, a spare one, and the
     * one a thread faults. Half of the last is resident, and the other half only
     * fits once pages of the first are paged out.
     */
    paged = vbar_allocate(ctx0, VBAR_PAGES * PAGE, 0, waiting_callback);
    spare = vbar_allocate(ctx0, VBAR_PAGES * PAGE, 0, NULL);
    faulted = vbar_allocate(ctx0, VBAR_PAGES * PAGE, 0, NULL);
    check(paged && spare && faulted && whole(ctx0, paged, signature) &&
          vbar_unpin(ctx0, paged, 0, VBAR_PAGES * PAGE) && whole(ctx0, spare, signature) &&
          vbar_unpin(ctx0, spare, 0, VBAR_PAGES * PAGE) &&
          vbar_fault(ctx0, faulted, 0, VBAR_PAGES / 2 * PAGE, signature) == 0 &&
          vbar_unpin(ctx0, faulted, 0, VBAR_PAGES / 2 * PAGE),
          "three VBARs fill the device");
    /* A CUDA allocation may take its pages, were it not being paged out. */
    vbar_writeback_complete(ctx0, paged, true);

    pthread_create(&fault, NULL, fault_thread, NULL);
    check(wait_for(&callback_entered, 10000), "a VBAR call runs another VBAR's callback");

    pthread_create(&other, NULL, other_device_thread, NULL);
    check(wait_for(&other_device_done, 10000) && other_device_callbacks == VBAR_PAGES,
          "meanwhile another device's calls, callbacks and allocations finish");

    pthread_create(&allocation, NULL, allocation_thread, NULL);
    check(wait_for(&allocation_done, 10000) && taken,
          "meanwhile a CUDA allocation on the device finds room");
    check(resident_pages(ctx0, paged) == VBAR_PAGES, "and leaves alone the VBAR being paged out");
    check(resident_pages(ctx0, spare) == 0 && resident_pages(ctx0, faulted) == VBAR_PAGES / 2,
          "and takes the room from the lowest priority VBAR it may");

    pthread_create(&call, NULL, call_thread, NULL);
    check(!wait_for(&call_done, 300), "meanwhile another VBAR call on the device waits");

    sem_post(&callback_released);
    pthread_join(fault, NULL);
    pthread_join(other, NULL);
    pthread_join(allocation, NULL);
    pthread_join(call, NULL);
    check(wait_for(&call_done, 0), "and runs once the callback returned");

    vbar_get_residency(ctx0, faulted, residency, VBAR_PAGES);
    for (size_t page = 0; page < VBAR_PAGES; page++) {
        whole_and_pinned = whole_and_pinned && residency[page] == 3;
    }
    check(faulted_result == 0 && whole_and_pinned, "the call that ran the callback faults its range");
    for (size_t page = 0; page < VBAR_PAGES; page++) {
        page_write(ctx0, faulted, page, page);
    }
    vbar_unpin(ctx0, faulted, 0, VBAR_PAGES * PAGE);

    release(taken);
    vbar_free(ctx0, paged);
    vbar_free(ctx0, spare);
    vbar_free(ctx0, faulted);
    check(!driver_misuse, "no page is unmapped or released twice");
    check(!driver_used[0] && !get_total_vram_usage(ctx0) && !driver_used[1] && !get_total_vram_usage(ctx1),
          "both devices end empty, and the library counts them so");
}

/* ---- A callback that allocates on the device ---- */

static int allocating_callbacks;

static bool allocating_callback(uint64_t offset, uint64_t size) {
    /* Needs four pages more than the device has to spare. */
    CUdeviceptr address = allocate(20 * PAGE);

    allocating_callbacks++;
    if (address) {
        release(address);
    }
    /* And leaves the thread on another device. */
    current_device = 1;
    if ((address = allocate(PAGE))) {
        release(address);
    }
    current_device = 0;
    return true;
}

static void check_callback_that_allocates(void) {
    uint32_t signature[VBAR_PAGES];
    int misuse = driver_misuse;
    CUdeviceptr address;
    void *vbar;

    current_device = 0;
    vbar = vbar_allocate(ctx0, VBAR_PAGES * PAGE, 0, allocating_callback);
    if (!vbar || !whole(ctx0, vbar, signature) || !vbar_unpin(ctx0, vbar, 0, VBAR_PAGES * PAGE)) {
        check(false, "one more VBAR");
        return;
    }
    /* An allocation may take its pages: here the one its callback makes. */
    vbar_writeback_complete(ctx0, vbar, true);
    check(vbar_free_memory(ctx0, vbar, PAGE) == (int64_t)PAGE && allocating_callbacks == 1,
          "a callback allocates on its device while its page is paged out");
    check(resident_pages(ctx0, vbar) == VBAR_PAGES - 1 && driver_misuse == misuse &&
          driver_used[0] == (VBAR_PAGES - 1) * PAGE,
          "and the allocation leaves its VBAR alone: one page goes, once");
    check(get_total_vram_usage(ctx0) == driver_used[0] && !get_total_vram_usage(ctx1),
          "and the page is counted off its own device, whichever the callback used last");
    address = allocate(20 * PAGE);
    check(address && resident_pages(ctx0, vbar) == VBAR_PAGES - 4,
          "afterwards an allocation takes the VBAR's pages again");
    release(address);
    vbar_free(ctx0, vbar);
}

/* ---- Threads that keep taking the device from one another ---- */

static bool stop;

static bool stopped(void) {
    return __atomic_load_n(&stop, __ATOMIC_RELAXED);
}
static void *registered, *called_back;
static uint64_t registered_host[SAVED / sizeof(uint64_t)], called_back_host[SAVED / sizeof(uint64_t)];
static pthread_mutex_t called_back_lock = PTHREAD_MUTEX_INITIALIZER;
static uint64_t called_back_value;
static bool called_back_saved;
static long written, saved_by_library, kept, saved_by_callback, allocations;
static long registered_mistakes, called_back_mistakes;

static bool same(const uint32_t *a, const uint32_t *b) {
    return !memcmp(a, b, VBAR_PAGES * sizeof(*a));
}

/* Its device copy is registered, so the library saves it wherever a page goes:
 * to a CUDA allocation on another thread, or to the other owner's fault.
 */
static void *registered_owner(void *argument) {
    uint32_t signature[VBAR_PAGES], last[VBAR_PAGES] = {0};
    uint64_t value = 0;

    current_device = 0;
    while (!stopped()) {
        vbar_prioritize(ctx0, registered, UINT64_MAX);
        if (!whole(ctx0, registered, signature)) {
            continue;
        }
        if (value) {
            if (!vbar_writeback_pending(ctx0, registered, 0)) {
                saved_by_library++;
                registered_mistakes += registered_host[0] != value;
            } else if (same(signature, last)) {
                kept++;
                registered_mistakes += !pages_hold(ctx0, registered, value);
            } else {
                registered_mistakes++;
            }
            vbar_writeback_clear(ctx0, registered, 0);
        }
        value = (uint64_t)++written;
        for (size_t page = 0; page < VBAR_PAGES; page++) {
            page_write(ctx0, registered, page, value);
        }
        registered_mistakes += !vbar_writeback_set(ctx0, registered, 0, VBAR_PAGES * PAGE, SAVED, registered_host, 0, 0);
        memcpy(last, signature, sizeof(last));
        vbar_unpin(ctx0, registered, 0, VBAR_PAGES * PAGE);
        usleep(100);
    }
    return NULL;
}

/* Only its callback can save it, on whichever thread pages it out. */
static bool saving_callback(uint64_t offset, uint64_t size) {
    pthread_mutex_lock(&called_back_lock);
    if (called_back_value && !called_back_saved) {
        memcpy(called_back_host, (void *)(uintptr_t)vbar_get(ctx0, called_back), SAVED);
        called_back_saved = true;
        saved_by_callback++;
    }
    pthread_mutex_unlock(&called_back_lock);
    return true;
}

static void *called_back_owner(void *argument) {
    uint32_t signature[VBAR_PAGES], last[VBAR_PAGES] = {0};
    uint64_t value = 1ull << 32;

    current_device = 0;
    while (!stopped()) {
        vbar_prioritize(ctx0, called_back, UINT64_MAX);
        if (!whole(ctx0, called_back, signature)) {
            continue;
        }
        pthread_mutex_lock(&called_back_lock);
        if (called_back_value) {
            if (called_back_saved) {
                called_back_mistakes += called_back_host[0] != called_back_value;
            } else if (same(signature, last)) {
                called_back_mistakes += !pages_hold(ctx0, called_back, called_back_value);
            } else {
                called_back_mistakes++;
            }
        }
        called_back_value = ++value;
        called_back_saved = false;
        for (size_t page = 0; page < VBAR_PAGES; page++) {
            page_write(ctx0, called_back, page, value);
        }
        pthread_mutex_unlock(&called_back_lock);
        memcpy(last, signature, sizeof(last));
        vbar_unpin(ctx0, called_back, 0, VBAR_PAGES * PAGE);
        usleep(100);
    }
    return NULL;
}

static void *allocating(void *argument) {
    current_device = 0;
    while (!stopped()) {
        CUdeviceptr address = allocate(20 * PAGE);

        if (address) {
            __atomic_add_fetch(&allocations, 1, __ATOMIC_RELAXED);
            release(address);
        }
        usleep(100);
    }
    return NULL;
}

static void *watching(void *argument) {
    uint8_t residency[VBAR_PAGES];

    current_device = 0;
    while (!stopped()) {
        vbars_analyze(ctx0, false);
        vbar_get_residency(ctx0, registered, residency, VBAR_PAGES);
        vbar_writeback_pending(ctx0, registered, 0);
        get_total_vram_usage(ctx0);
    }
    return NULL;
}

static void check_threads_taking_turns(unsigned seconds) {
    pthread_t threads[5];
    int misuse = driver_misuse;

    current_device = 0;
    registered = vbar_allocate(ctx0, VBAR_PAGES * PAGE, 0, NULL);
    called_back = vbar_allocate(ctx0, VBAR_PAGES * PAGE, 0, saving_callback);
    if (!registered || !called_back) {
        check(false, "two more VBARs");
        return;
    }

    pthread_create(&threads[0], NULL, registered_owner, NULL);
    pthread_create(&threads[1], NULL, called_back_owner, NULL);
    pthread_create(&threads[2], NULL, allocating, NULL);
    pthread_create(&threads[3], NULL, allocating, NULL);
    pthread_create(&threads[4], NULL, watching, NULL);
    sleep(seconds);
    __atomic_store_n(&stop, true, __ATOMIC_RELAXED);
    for (int i = 0; i < 5; i++) {
        pthread_join(threads[i], NULL);
    }
    printf("written %ld, saved by the library %ld, kept %ld, saved by a callback %ld, allocations %ld\n",
           written, saved_by_library, kept, saved_by_callback, allocations);

    check(!registered_mistakes && !called_back_mistakes, "every value two owners wrote is found again, on the device or saved");
    check(saved_by_library && saved_by_callback && allocations,
          "while allocations and the owners' faults took their pages");
    vbar_free(ctx0, registered);
    vbar_free(ctx0, called_back);
    check(driver_misuse == misuse, "no page is unmapped or released twice");
    check(!driver_used[0] && !get_total_vram_usage(ctx0), "the device ends empty, and the library counts it so");
}

int main(int argc, char **argv) {
    sem_init(&callback_entered, 0, 0);
    sem_init(&callback_released, 0, 0);
    sem_init(&other_device_done, 0, 0);
    sem_init(&allocation_done, 0, 0);
    sem_init(&call_done, 0, 0);

    if (!start() || !(ctx0 = get_devctx(0)) || !(ctx1 = get_devctx(1))) {
        check(false, "the library starts on two devices");
        return failures;
    }
    check_callback_that_waits();
    check_callback_that_allocates();
    check_threads_taking_turns(argc > 1 ? (unsigned)atoi(argv[1]) : 3);
    cleanup();
    return failures;
}
