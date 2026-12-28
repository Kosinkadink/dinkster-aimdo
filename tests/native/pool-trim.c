/* Memory PyTorch's pool keeps for reuse, given back to one device for a caller
 * that is short of it there.
 *
 * Prints PASS or FAIL per check; the exit code is the number of failures.
 */
#include "driver.h"

/* aimdo_pool_trim() */
#define TRIMMED 0
#define NOT_NEEDED 1
#define NOTHING_CACHED 2
#define CAPTURING 3
#define WRONG_CONTEXT 4
#define INSIDE_ALLOCATION 5
#define UNSUPPORTED 6
#define FAILED 7
#define NOTHING_RELEASED 8

#define BLOCK (2 * PAGE)
#define VBAR_PAGES 4

static void *ctx[DEVICES];
static uint64_t released, cached;
int aimdo_graph_pool_trim(void *devctx);

static int graph_trims[DEVICES];
static bool graph_trim_fails;

static CUresult CUDAAPI trim_graph(CUdevice device) {
    graph_trims[device]++;
    return graph_trim_fails ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
}

static size_t device_free(int device) {
    size_t bytes;

    pthread_mutex_lock(&driver_lock);
    bytes = CAPACITY - driver_used[device];
    pthread_mutex_unlock(&driver_lock);
    return bytes;
}

static uint64_t pool(int device, CUmemPool_attribute attribute) {
    cuuint64_t bytes;

    fake_pool_attribute((CUmemoryPool)(uintptr_t)(device + 1), attribute, &bytes);
    return bytes;
}

static uint64_t reserved(int device) {
    return pool(device, CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT);
}

/* A value no poll leaves, where a poll puts what it read: whether the library has polled the device since. */
#define UNPOLLED ((ssize_t)12345)

static void unpolled(int device) {
    set_devctx(ctx[device]);
    deficit_sync = UNPOLLED;
}

static bool polled(int device) {
    set_devctx(ctx[device]);
    return deficit_sync != UNPOLLED;
}

/* PyTorch allocates `count` blocks on the calling thread's device and frees them: the pool keeps them. */
static void use_and_free(int count, size_t size) {
    CUdeviceptr blocks[16];

    for (int i = 0; i < count; i++) {
        blocks[i] = allocate(size);
    }
    for (int i = 0; i < count; i++) {
        release(blocks[i]);
    }
}

/* Leaves a device's pool with nothing, by the driver itself. */
static void empty(int device) {
    int here = current_device;

    current_device = device;
    fake_synchronize();
    fake_pool_trim((CUmemoryPool)(uintptr_t)(device + 1), 0);
    current_device = here;
}

static void check_bytes(void) {
    CUdeviceptr in_use;
    size_t free_before, other_before;
    int other_trims, waits, trims;

    current_device = 1;
    use_and_free(2, BLOCK);
    current_device = 0;
    in_use = allocate(BLOCK);
    use_and_free(4, BLOCK);
    free_before = device_free(0);
    other_before = device_free(1);
    other_trims = driver_trims[1];
    unpolled(1);

    check(reserved(0) == 5 * BLOCK && free_before == CAPACITY - 5 * BLOCK, "the pool keeps what PyTorch freed, and the device does not get it back");
    waits = driver_waits[0];
    check(aimdo_pool_trim(ctx[0], 0, &released, &cached) == NOT_NEEDED && !released && driver_waits[0] == waits && !driver_trims[0],
          "with no shortfall nothing is trimmed and the device is not waited for");
    check(aimdo_pool_trim(ctx[0], 2 * BLOCK, &released, &cached) == TRIMMED && driver_waits[0] == waits + 1,
          "a shortfall is trimmed once the device has been waited for: only then are the frees complete");
    check(released == 2 * BLOCK && device_free(0) == free_before + 2 * BLOCK, "the bytes reported are the bytes the device got back, and no more than the shortfall");
    check(cached == 2 * BLOCK && reserved(0) == 3 * BLOCK, "the rest stays in the pool for PyTorch");
    check(device_free(1) == other_before && reserved(1) == 2 * BLOCK && driver_trims[1] == other_trims && !polled(1),
          "the other device's pool is not trimmed, waited for or polled");
    check(driver_waits[1] == 0, "the other device is not waited for");

    check(aimdo_pool_trim(ctx[0], CAPACITY, &released, &cached) == TRIMMED && released == 2 * BLOCK && !cached && reserved(0) == BLOCK,
          "a larger shortfall takes all the pool keeps for reuse, and never a block in use");
    check(driver_trim_keeps[0] == BLOCK, "the pool is asked to keep what is in use, whatever the shortfall");
    check(aimdo_pool_trim(ctx[0], BLOCK, &released, &cached) == NOTHING_CACHED && !released,
          "a pool with nothing but blocks in use has nothing to give");
    release(in_use);

    /* Blocks of three pages against a shortfall of four: the pool can give back three or six. */
    empty(0);
    use_and_free(2, 3 * PAGE);
    trims = driver_trims[0];
    check(aimdo_pool_trim(ctx[0], 4 * PAGE, &released, &cached) == TRIMMED && released == 3 * PAGE && cached == 3 * PAGE,
          "a pool that cannot give back the shortfall exactly gives back less");
    check(aimdo_pool_trim(ctx[0], 2 * PAGE, &released, &cached) == NOTHING_RELEASED && !released && cached == 3 * PAGE,
          "and a block larger than the shortfall stays in the pool");
    check(driver_trims[0] == trims + 2, "the pool is asked once a call: the rest is not trimmed to make up the shortfall");
    empty(0);
    empty(1);
}

/* ---- Where nothing is trimmed ---- */

static int inside_callback = -1;

static bool trimming_callback(uint64_t offset, uint64_t size) {
    uint64_t gave, keeps;

    if (inside_callback < 0) {
        inside_callback = aimdo_pool_trim(ctx[0], BLOCK, &gave, &keeps);
    }
    return true;
}

static sem_t graph_active, graph_may_end, graph_ended;

static void *graph_thread(void *argument) {
    int device = (int)(intptr_t)argument;
    void *graph;

    current_device = device;
    graph = malloc_graph_create(ctx[device], NULL, false);
    sem_post(&graph_active);
    sem_wait(&graph_may_end);
    if (graph) {
        malloc_graph_pop(graph);
        malloc_graph_destroy(graph);
    }
    sem_post(&graph_ended);
    return graph;
}

static pthread_t graph_owner;

static void graph_begins(int device) {
    pthread_create(&graph_owner, NULL, graph_thread, (void *)(intptr_t)device);
    sem_wait(&graph_active);
}

static bool graph_ends(void) {
    void *graph;

    sem_post(&graph_may_end);
    sem_wait(&graph_ended);
    pthread_join(graph_owner, &graph);
    return graph != NULL;
}

/* An allocation graph is active on `device` on another thread while the call
 * returns. `waited` is whether the call waited for device 0.
 */
static int trim_beside_a_graph(int device, bool *waited) {
    int result, waits;

    graph_begins(device);
    waits = driver_waits[0];
    result = aimdo_pool_trim(ctx[0], BLOCK, &released, &cached);
    *waited = driver_waits[0] != waits;
    return graph_ends() ? result : -1;
}

/* A graph becomes active on device 0 while the caller waits for the device. */
static void graph_begins_meanwhile(void) {
    pthread_mutex_lock(&driver_lock);
    driver_while_waiting = NULL;
    pthread_mutex_unlock(&driver_lock);
    graph_begins(0);
}

static void check_refusals(void) {
    PFN_cuMemPoolTrimTo trim = g_cuda.p_cuMemPoolTrimTo;
    uint32_t signature[VBAR_PAGES];
    size_t free_before;
    void *vbar;
    int waits, other_waits, trims, result;
    bool waited;

    current_device = 0;
    use_and_free(2, BLOCK);
    fake_synchronize();
    free_before = device_free(0);
    waits = driver_waits[0];
    other_waits = driver_waits[1];
    trims = driver_trims[0];

    current_device = 1;
    check(aimdo_pool_trim(ctx[0], BLOCK, &released, &cached) == WRONG_CONTEXT, "a thread whose context is another device's trims nothing");
    current_device = 0;
    driver_no_context = true;
    check(aimdo_pool_trim(ctx[0], BLOCK, &released, &cached) == WRONG_CONTEXT, "nor does a thread with no context");
    driver_no_context = false;

    vbars_inside_allocation = true;
    check(aimdo_pool_trim(ctx[0], BLOCK, &released, &cached) == INSIDE_ALLOCATION, "nor a thread inside a CUDA allocation");
    vbars_inside_allocation = false;

    g_cuda.p_cuMemPoolTrimTo = NULL;
    check(aimdo_pool_trim(ctx[0], BLOCK, &released, &cached) == UNSUPPORTED, "nor a driver without memory pools");
    g_cuda.p_cuMemPoolTrimTo = trim;
    check(driver_waits[0] == waits && driver_waits[1] == other_waits, "and none of these waited for a device");

    vbar = vbar_allocate(ctx[0], VBAR_PAGES * PAGE, 0, trimming_callback);
    check(vbar && !vbar_fault(ctx[0], vbar, 0, PAGE, signature) && vbar_unpin(ctx[0], vbar, 0, PAGE) &&
          vbar_free_memory(ctx[0], vbar, PAGE) == (int64_t)PAGE && inside_callback == INSIDE_ALLOCATION,
          "nor a page-out callback");
    vbar_free(ctx[0], vbar);

    check(trim_beside_a_graph(0, &waited) == CAPTURING && !waited,
          "nor any thread while another has an allocation graph active on the device, which is not waited for either");
    driver_while_waiting = graph_begins_meanwhile;
    result = aimdo_pool_trim(ctx[0], BLOCK, &released, &cached);
    check(graph_ends() && result == CAPTURING, "nor a call during whose wait a graph became active there");

    driver_wait_fails = true;
    check(aimdo_pool_trim(ctx[0], BLOCK, &released, &cached) == FAILED, "nor a call whose wait for the device failed");
    driver_wait_fails = false;

    check(device_free(0) == free_before && reserved(0) == 2 * BLOCK && driver_trims[0] == trims,
          "and in none of these was the pool trimmed");

    check(trim_beside_a_graph(1, &waited) == TRIMMED && released == BLOCK, "a graph on the other device, and a graph that has ended, stop nothing");
    empty(0);
}

/* ---- No lock is held while the device is waited for ---- */

static sem_t waiting, waited;
static int waiting_result;

static void wait_long(void) {
    sem_post(&waiting);
    sem_wait(&waited);
}

static void *trimming_thread(void *argument) {
    uint64_t gave, keeps;

    current_device = 0;
    waiting_result = aimdo_pool_trim(ctx[0], BLOCK, &gave, &keeps);
    return NULL;
}

static void check_wait(void) {
    uint32_t signature[VBAR_PAGES];
    pthread_t thread;
    CUdeviceptr address = 0;
    void *vbar;
    bool went_on;

    current_device = 0;
    vbar = vbar_allocate(ctx[0], VBAR_PAGES * PAGE, 0, NULL);
    use_and_free(1, BLOCK);
    driver_while_waiting = wait_long;
    pthread_create(&thread, NULL, trimming_thread, NULL);
    sem_wait(&waiting);
    driver_while_waiting = NULL;

    /* Each of these takes a lock of the device's: a VBAR call, a hooked allocation, the count. */
    went_on = vbar && !vbar_fault(ctx[0], vbar, 0, VBAR_PAGES * PAGE, signature) && vbar_unpin(ctx[0], vbar, 0, VBAR_PAGES * PAGE) &&
              (address = allocate(PAGE)) && get_total_vram_usage(ctx[0]) == (VBAR_PAGES + 1) * PAGE &&
              vbar_free_memory(ctx[0], vbar, PAGE) == (int64_t)PAGE;
    release(address);
    check(went_on, "while a trim waits for the device, other threads fault, allocate and evict there");
    sem_post(&waited);
    pthread_join(thread, NULL);
    check(waiting_result == TRIMMED, "and the trim goes on when the wait is over");
    vbar_free(ctx[0], vbar);
    empty(0);
}

/* ---- The budget poll ---- */

/* The library polls device 0 now, and returns what it is short of there. */
static ssize_t poll_now(void) {
    set_devctx(ctx[0]);
    control_timestamp_last_check -= 2000;
    return budget_deficit(0);
}

/* Another process takes this much of device 0, or lets go of it. */
static void others_take(ssize_t bytes) {
    pthread_mutex_lock(&driver_lock);
    driver_used[0] += bytes;
    pthread_mutex_unlock(&driver_lock);
}

/* A VBAR is resident, what PyTorch freed is kept by the pool, and another
 * process has left the device with less free than the library keeps free. The
 * library has just polled that. Returns the VBAR.
 */
static void *short_and_polled(void) {
    uint32_t signature[VBAR_PAGES];
    void *vbar = vbar_allocate(ctx[0], VBAR_PAGES * PAGE, 0, NULL);

    if (!vbar || vbar_fault(ctx[0], vbar, 0, VBAR_PAGES * PAGE, signature) || !vbar_unpin(ctx[0], vbar, 0, VBAR_PAGES * PAGE)) {
        return NULL;
    }
    use_and_free(9, 2 * PAGE);
    fake_synchronize();
    others_take(6 * PAGE);
    return poll_now() == (ssize_t)(4 * PAGE) ? vbar : NULL;
}

static size_t resident_after_a_fault(void *vbar) {
    uint32_t signature[1];
    size_t pages;

    vbar_fault(ctx[0], vbar, 0, PAGE, signature);
    vbar_unpin(ctx[0], vbar, 0, PAGE);
    pages = vbar_loaded_size(ctx[0], vbar) / PAGE;
    vbar_free(ctx[0], vbar);
    others_take(-(ssize_t)(6 * PAGE));
    empty(0);
    poll_now();
    return pages;
}

static void check_poll(void) {
    void *vbar;

    current_device = 0;
    /* What the poll is for: memory comes back behind the library, and its next fault still evicts. */
    vbar = short_and_polled();
    check(vbar != NULL, "the library has polled a device that is short of free memory");
    fake_pool_trim((CUmemoryPool)(uintptr_t)1, 0);
    check(vbar && resident_after_a_fault(vbar) == 0, "memory given back behind the library leaves it evicting for room that is there");

    vbar = short_and_polled();
    unpolled(0);
    check(vbar && aimdo_pool_trim(ctx[0], 4 * PAGE, &released, &cached) == TRIMMED && released == 4 * PAGE && polled(0),
          "a trim that gives memory back polls the device again");
    check(vbar && resident_after_a_fault(vbar) == VBAR_PAGES, "and the next fault evicts nothing");

    /* A trim that gives nothing back has changed nothing the poll reads. */
    unpolled(0);
    check(aimdo_pool_trim(ctx[0], PAGE, &released, &cached) == NOTHING_CACHED && !polled(0), "a trim that gives nothing back polls nothing");
    poll_now();
}

static void check_graph_trim(void) {
    int waits = driver_waits[0];

    current_device = 0;
    check(aimdo_graph_pool_trim(ctx[0]) == UNSUPPORTED && driver_waits[0] == waits,
          "missing graph trim support does not wait or call another allocator");
    g_cuda.p_cuDeviceGraphMemTrim = trim_graph;
    current_device = 1;
    check(aimdo_graph_pool_trim(ctx[0]) == WRONG_CONTEXT, "graph trim refuses the wrong context");
    current_device = 0;
    vbars_inside_allocation = true;
    check(aimdo_graph_pool_trim(ctx[0]) == INSIDE_ALLOCATION, "graph trim refuses allocator callbacks");
    vbars_inside_allocation = false;
    graph_begins(0);
    check(aimdo_graph_pool_trim(ctx[0]) == CAPTURING && driver_waits[0] == waits,
          "graph trim never waits inside capture");
    graph_ends();
    driver_while_waiting = graph_begins_meanwhile;
    check(aimdo_graph_pool_trim(ctx[0]) == CAPTURING && !graph_trims[0],
          "graph trim rechecks capture after the fence");
    graph_ends();
    driver_wait_fails = true;
    check(aimdo_graph_pool_trim(ctx[0]) == FAILED && !graph_trims[0],
          "an unproven fence does not reach graph trim");
    driver_wait_fails = false;
    graph_trim_fails = true;
    check(aimdo_graph_pool_trim(ctx[0]) == FAILED, "a driver graph trim error stays a failure");
    graph_trim_fails = false;
    waits = driver_waits[0];
    check(aimdo_graph_pool_trim(ctx[0]) == TRIMMED && graph_trims[0] == 2 && !graph_trims[1]
          && driver_waits[0] == waits + 1, "graph trim fences and touches only its target, without default pool stats");
}

int main(void) {
    if (!start() || !(ctx[0] = get_devctx(0)) || !(ctx[1] = get_devctx(1))) {
        check(false, "the library starts");
        return failures;
    }
    sem_init(&graph_active, 0, 0);
    sem_init(&graph_may_end, 0, 0);
    sem_init(&graph_ended, 0, 0);
    sem_init(&waiting, 0, 0);
    sem_init(&waited, 0, 0);
    driver_pool_keeps = true;

    check_bytes();
    check_refusals();
    check_wait();
    check_poll();
    check_graph_trim();
    current_device = 0;
    check(!driver_misuse && !get_total_vram_usage(ctx[0]) && !get_total_vram_usage(ctx[1]) && device_free(0) == CAPACITY && device_free(1) == CAPACITY,
          "nothing is left mapped, counted or held");
    cleanup();
    return failures;
}
