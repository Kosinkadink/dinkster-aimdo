/* What the library reports when it cannot give memory: exhaustion only when the
 * driver said so, and every other failure as what it was.
 *
 * Prints PASS or FAIL per check; the exit code is the number of failures.
 */
#include "driver.h"

#define VBAR_PAGES 8
/* With these resident beside a buffer of four, eight more exceed what the library lets itself use. */
#define BUDGET_PAGES 16
#define CUDA_ERROR_INVALID_DEVICE 101

/* vbar_fault() */
#define ABOVE_WATERMARK 1
#define FAILED 2
#define EXHAUSTED 3

static void *ctx;
static bool callback_saves = true;

static bool callback(uint64_t offset, uint64_t size) {
    return callback_saves;
}

/* Another process holds all of the device but this much, or lets go of it. */
static uint64_t held_by_others;

static void others_leave(uint64_t bytes) {
    pthread_mutex_lock(&driver_lock);
    driver_used[0] -= held_by_others;
    held_by_others = bytes == CAPACITY ? 0 : CAPACITY - driver_used[0] - bytes;
    driver_used[0] += held_by_others;
    pthread_mutex_unlock(&driver_lock);
}

static void *resident_vbar_of(size_t pages, bool (*pageout)(uint64_t, uint64_t)) {
    uint32_t signature[1];
    void *vbar = vbar_allocate(ctx, pages * PAGE, 0, pageout);

    /* A page at a time: a fault wants room to spare for its whole range. */
    for (size_t page = 0; page < pages; page++) {
        if (!vbar || vbar_fault(ctx, vbar, page * PAGE, PAGE, signature) || !vbar_unpin(ctx, vbar, page * PAGE, PAGE)) {
            check(false, "a VBAR is made resident");
            break;
        }
    }
    return vbar;
}

static void *resident_vbar(bool (*pageout)(uint64_t, uint64_t)) {
    return resident_vbar_of(VBAR_PAGES, pageout);
}

static void check_buffer(void) {
    void *buffer = vrambuf_create(0, 16 * PAGE);
    void *vbar;

    check(buffer && vrambuf_grow_status(buffer, PAGE) == CUDA_SUCCESS, "a buffer grows while the device has memory");
    check(vrambuf_grow_status(buffer, 17 * PAGE) == CUDA_ERROR_INVALID_VALUE && vrambuf_grow_status(NULL, PAGE) == CUDA_ERROR_INVALID_VALUE,
          "a size beyond its reservation, or no buffer, is an invalid value");

    others_leave(PAGE);
    check(vrambuf_grow_status(buffer, 4 * PAGE) == CUDA_ERROR_OUT_OF_MEMORY && !vrambuf_grow(buffer, 4 * PAGE),
          "a full device with nothing to give up is out of memory");

    driver_refuses = CUDA_ERROR_INVALID_DEVICE;
    check(vrambuf_grow_status(buffer, 4 * PAGE) == CUDA_ERROR_INVALID_DEVICE, "another failure of the driver is reported as it was");
    driver_refuses_after = 1;
    check(vrambuf_grow_status(buffer, 4 * PAGE) == CUDA_ERROR_INVALID_DEVICE, "also when the driver was out of memory first");
    driver_refuses = CUDA_SUCCESS;

    /* The same request fits once a VBAR's pages are there to take. */
    others_leave(CAPACITY);
    vbar = resident_vbar(callback);
    others_leave(0);
    callback_saves = false;
    check(vrambuf_grow_status(buffer, 4 * PAGE) == CUDA_ERROR_UNKNOWN,
          "pages that could not be saved are a failure, not exhaustion");
    callback_saves = true;
    check(vrambuf_grow_status(buffer, 4 * PAGE) == CUDA_SUCCESS && vbar_loaded_size(ctx, vbar) < VBAR_PAGES * PAGE,
          "and no failure once they can be: the buffer takes them");

    vbar_free(ctx, vbar);

    /* The library holds so much itself that it makes room before it asks the driver. */
    others_leave(CAPACITY);
    vbar = resident_vbar_of(BUDGET_PAGES, callback);
    callback_saves = false;
    check(vrambuf_grow_status(buffer, 12 * PAGE) == CUDA_ERROR_UNKNOWN && vbar_loaded_size(ctx, vbar) == BUDGET_PAGES * PAGE,
          "nor are they exhaustion when the room was wanted ahead of the driver");
    callback_saves = true;

    vbar_free(ctx, vbar);
    vrambuf_destroy(buffer);
}

static void check_fault(void) {
    uint32_t signature[VBAR_PAGES];
    void *vbar = vbar_allocate(ctx, VBAR_PAGES * PAGE, 0, NULL);
    void *other;

    /* Without a limit the VBAR gives up the range itself: its watermark drops below it. */
    vbar_set_watermark_limit(ctx, vbar, PAGE);
    others_leave(0);
    check(vbar_fault(ctx, vbar, 0, PAGE, signature) == EXHAUSTED,
          "a fault on a full device, of a range the VBAR is to keep, is exhaustion");

    others_leave(CAPACITY);
    driver_refuses = CUDA_ERROR_INVALID_DEVICE;
    check(vbar_fault(ctx, vbar, 0, PAGE, signature) == FAILED, "another failure of the driver is a failed fault");
    others_leave(0);
    driver_refuses_after = 1;
    check(vbar_fault(ctx, vbar, 0, PAGE, signature) == FAILED, "also when the driver was out of memory first");
    driver_refuses = CUDA_SUCCESS;
    others_leave(CAPACITY);

    check(vbar_set_watermark(ctx, vbar, 2 * PAGE) && vbar_fault(ctx, vbar, 0, 4 * PAGE, signature) == ABOVE_WATERMARK,
          "a range above the watermark is neither");
    vbar_free(ctx, vbar);

    /* The page would fit by paging out another VBAR, whose callback fails. */
    other = resident_vbar(callback);
    vbar = vbar_allocate(ctx, VBAR_PAGES * PAGE, 0, NULL);
    others_leave(0);
    callback_saves = false;
    check(vbar_fault(ctx, vbar, 0, PAGE, signature) == FAILED, "pages that could not be saved are a failed fault, not exhaustion");
    callback_saves = true;
    check(vbar_fault(ctx, vbar, 0, PAGE, signature) == 0 && vbar_unpin(ctx, vbar, 0, PAGE), "and the fault succeeds once they can be");

    vbar_free(ctx, vbar);
    vbar_free(ctx, other);
    others_leave(CAPACITY);
}

int main(void) {
    if (!start() || !(ctx = get_devctx(0))) {
        check(false, "the library starts");
        return failures;
    }
    current_device = 0;
    /* What the library makes room for ahead of the driver then depends on its own count alone. */
    driver_reports_free = CAPACITY;
    check_buffer();
    check_fault();
    check(!driver_misuse && !get_total_vram_usage(ctx), "nothing is left mapped or counted");
    cleanup();
    return failures;
}
