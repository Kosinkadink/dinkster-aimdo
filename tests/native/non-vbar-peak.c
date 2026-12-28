/* The high-water mark of what a device counts beside its VBARs' resident pages.
 *
 * Prints PASS or FAIL per check; the exit code is the number of failures.
 */
#include "driver.h"

#define VBAR_PAGES 8
#define ROUNDS 2000

static void *ctx0, *ctx1;

static bool reads(void *ctx, uint64_t current, uint64_t baseline, uint64_t peak) {
    uint64_t now, since, most;

    get_non_vbar_vram_usage(ctx, &now, &since, &most);
    if (now != current || since != baseline || most != peak) {
        printf("     read %llu %llu %llu pages, expected %llu %llu %llu\n", (ull)(now / PAGE), (ull)(since / PAGE),
               (ull)(most / PAGE), (ull)(current / PAGE), (ull)(baseline / PAGE), (ull)(peak / PAGE));
        return false;
    }
    return true;
}

static void check_one_thread(void) {
    uint32_t signature[VBAR_PAGES];
    void *vbar = vbar_allocate(ctx0, VBAR_PAGES * PAGE, 0, NULL);
    void *buffer = vrambuf_create(0, 16 * PAGE);
    CUdeviceptr first, second;

    check(reads(ctx0, 0, 0, 0), "nothing is counted on a device nothing used");

    check(vbar && vbar_fault(ctx0, vbar, 0, VBAR_PAGES * PAGE, signature) == 0 && vbar_unpin(ctx0, vbar, 0, VBAR_PAGES * PAGE) &&
          get_total_vram_usage(ctx0) == VBAR_PAGES * PAGE && reads(ctx0, 0, 0, 0),
          "a VBAR's resident pages are in the total and not in this count");

    first = allocate(3 * PAGE);
    check(first && reads(ctx0, 3 * PAGE, 0, 3 * PAGE), "an allocation is counted and raises the peak");
    release(first);
    check(reads(ctx0, 0, 0, 3 * PAGE), "the peak stays when the allocation is given back");

    /* Two peaks that are not at the same moment: their sum never was in use. */
    check(buffer && vrambuf_grow(buffer, 2 * PAGE) && reads(ctx0, 2 * PAGE, 0, 3 * PAGE),
          "a buffer that grows after the allocation went is counted, and the peak is not the sum of the two");
    first = allocate(3 * PAGE);
    check(first && reads(ctx0, 5 * PAGE, 0, 5 * PAGE), "and it is their sum once both are held together");
    release(first);

    reset_non_vbar_vram_peak(ctx0);
    check(reads(ctx0, 2 * PAGE, 2 * PAGE, 2 * PAGE), "a reset starts the peak from what is counted now, as the baseline");
    first = allocate(PAGE);
    second = allocate(2 * PAGE);
    release(first);
    check(second && reads(ctx0, 4 * PAGE, 2 * PAGE, 5 * PAGE), "the peak after it is absolute, the baseline what the reset saw");
    release(second);

    /* An allocation that only fits by taking a VBAR's pages. */
    reset_non_vbar_vram_peak(ctx0);
    first = allocate(18 * PAGE);
    check(first && vbar_loaded_size(ctx0, vbar) < VBAR_PAGES * PAGE && reads(ctx0, 20 * PAGE, 2 * PAGE, 20 * PAGE) &&
          get_total_vram_usage(ctx0) == 20 * PAGE + vbar_loaded_size(ctx0, vbar),
          "pages an allocation takes from a VBAR leave the total and do not move this count");
    release(first);
    check(vbar_set_watermark(ctx0, vbar, 0) && !vbar_loaded_size(ctx0, vbar) && reads(ctx0, 2 * PAGE, 2 * PAGE, 20 * PAGE),
          "nor do pages a VBAR gives up itself");

    check(reads(ctx1, 0, 0, 0), "another device counts none of it");
    current_device = 1;
    first = allocate(PAGE);
    reset_non_vbar_vram_peak(ctx1);
    check(first && reads(ctx1, PAGE, PAGE, PAGE) && reads(ctx0, 2 * PAGE, 2 * PAGE, 20 * PAGE),
          "and its own allocation and reset leave the first device's count as it was");
    release(first);
    current_device = 0;

    vbar_free(ctx0, vbar);
    vrambuf_destroy(buffer);
    check(reads(ctx0, 0, 2 * PAGE, 20 * PAGE) && !get_total_vram_usage(ctx0), "everything given back is counted so");
}

/* ---- Threads that allocate beside each other and beside a VBAR's faults ---- */

static bool stop;
static long mistakes;

static void *allocating(void *argument) {
    size_t size = (size_t)(uintptr_t)argument * PAGE;

    current_device = 0;
    for (int round = 0; round < ROUNDS; round++) {
        release(allocate(size));
    }
    return NULL;
}

static void *faulting(void *argument) {
    uint32_t signature[VBAR_PAGES];

    current_device = 0;
    for (int round = 0; round < ROUNDS; round++) {
        if (vbar_fault(ctx0, argument, 0, VBAR_PAGES * PAGE, signature) == 0) {
            vbar_unpin(ctx0, argument, 0, VBAR_PAGES * PAGE);
        }
        vbar_set_watermark(ctx0, argument, 0);
        vbar_set_watermark(ctx0, argument, VBAR_PAGES * PAGE);
    }
    return NULL;
}

static void *reading(void *argument) {
    uint64_t now, since, most, last = 0;

    current_device = 0;
    while (!__atomic_load_n(&stop, __ATOMIC_RELAXED)) {
        get_non_vbar_vram_usage(ctx0, &now, &since, &most);
        /* One and two pages at a time: never more than three, whatever the VBAR does. */
        mistakes += now > most || since || most < last || most > 3 * PAGE;
        last = most;
    }
    return NULL;
}

static void check_threads(void) {
    pthread_t threads[4];
    void *vbar = vbar_allocate(ctx0, VBAR_PAGES * PAGE, 0, NULL);
    uint64_t now, since, most;

    reset_non_vbar_vram_peak(ctx0);
    pthread_create(&threads[0], NULL, allocating, (void *)(uintptr_t)1);
    pthread_create(&threads[1], NULL, allocating, (void *)(uintptr_t)2);
    pthread_create(&threads[2], NULL, faulting, vbar);
    pthread_create(&threads[3], NULL, reading, NULL);
    for (int i = 0; i < 3; i++) {
        pthread_join(threads[i], NULL);
    }
    __atomic_store_n(&stop, true, __ATOMIC_RELAXED);
    pthread_join(threads[3], NULL);

    get_non_vbar_vram_usage(ctx0, &now, &since, &most);
    printf("     peak of two threads allocating one and two pages: %llu pages\n", (ull)(most / PAGE));
    check(!mistakes && !now && !since && most >= 2 * PAGE && most <= 3 * PAGE,
          "beside a VBAR's faults, two threads' allocations peak between the larger one and both");
    vbar_free(ctx0, vbar);
    check(!driver_misuse && !driver_used[0] && !get_total_vram_usage(ctx0), "the device ends empty, and the library counts it so");
}

int main(void) {
    if (!start() || !(ctx0 = get_devctx(0)) || !(ctx1 = get_devctx(1))) {
        check(false, "the library starts on two devices");
        return failures;
    }
    current_device = 0;
    /* What the library makes room for ahead of the driver then depends on its own count alone. */
    driver_reports_free = CAPACITY;
    check_one_thread();
    check_threads();
    cleanup();
    return failures;
}
