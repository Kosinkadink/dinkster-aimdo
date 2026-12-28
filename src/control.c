#include "plat.h"
#include "aimdo-time.h"
#include "xfer-file.h"

#if !defined(_WIN32) && !defined(_WIN64)
#define INTEGRATED_RAM_HEADROOM_MIN (2ULL * G)
#define INTEGRATED_RAM_HEADROOM_MAX (8ULL * G)
#define INTEGRATED_SIMPLE_ONLY_DEFICIT (-(ssize_t)(1ULL << 60))

static size_t calculate_integrated_ram_headroom(size_t total_bytes) {
    size_t headroom = total_bytes / 16;

    if (headroom < INTEGRATED_RAM_HEADROOM_MIN) {
        return INTEGRATED_RAM_HEADROOM_MIN;
    }
    if (headroom > INTEGRATED_RAM_HEADROOM_MAX) {
        return INTEGRATED_RAM_HEADROOM_MAX;
    }

    return headroom;
}

static bool is_integrated_cuda_device(CUdevice dev) {
    int integrated = 0;

    return CHECK_CU(cuDeviceGetAttribute(&integrated, CU_DEVICE_ATTRIBUTE_INTEGRATED, dev)) &&
           integrated;
}

static bool read_mem_available_bytes(size_t *mem_available_bytes) {
    char line[256];
    FILE *handle;

    if (!mem_available_bytes || !(handle = fopen("/proc/meminfo", "r"))) {
        return false;
    }

    while (fgets(line, sizeof(line), handle)) {
        unsigned long long mem_available_kib;

        if (sscanf(line, "MemAvailable: %llu kB", &mem_available_kib) == 1) {
            fclose(handle);
            *mem_available_bytes = (size_t)(mem_available_kib * K);
            return true;
        }
    }

    fclose(handle);
    return false;
}
#endif

_Thread_local AimdoContext *g_devctx;
int64_t simple_vram_headroom = VRAM_HEADROOM;
static bool nvml_pressure;

static AimdoContext *g_all_devctxs;
static size_t g_all_devctx_count;

void hostbuf_file_reader_cleanup(void);

SHARED_EXPORT
void set_simple_vram_headroom(int64_t bytes) {
    simple_vram_headroom = bytes;
}

SHARED_EXPORT
int64_t get_simple_vram_headroom(void) {
    return simple_vram_headroom;
}

SHARED_EXPORT
void set_nvml_pressure(bool enabled) {
    nvml_pressure = enabled;
}

SHARED_EXPORT
void *get_devctx(int device_id) {
    for (size_t i = 0; i < g_all_devctx_count; i++) {
        if (g_all_devctxs[i]._device_id == device_id) {
            return &g_all_devctxs[i];
        }
    }

    return NULL;
}

bool set_devctx_for_device(int device_id) {
    for (size_t i = 0; i < g_all_devctx_count; i++) {
        if (g_all_devctxs[i]._device_id == device_id) {
            set_devctx(&g_all_devctxs[i]);
            return true;
        }
    }
    set_devctx(NULL);
    return false;
}

bool set_devctx_for_current_cuda_device(void) {
    CUdevice device;

    if (!CHECK_CU(cuCtxGetDevice(&device))) {
        set_devctx(NULL);
        return false;
    }

    return set_devctx_for_device((int)device);
}

SHARED_EXPORT
bool plat_init() {
    log_reset_shots();
    if (!aimdo_cuda_runtime_init()) {
        return false;
    }
    if (!xfer_file_init()) {
        aimdo_cuda_runtime_cleanup();
        return false;
    }
    if (aimdo_setup_hooks()) {
        return true;
    }

    xfer_file_cleanup();
    aimdo_cuda_runtime_cleanup();
    return false;
}

SHARED_EXPORT
void plat_cleanup() {
    xfer_file_cleanup();
    aimdo_teardown_hooks();
    aimdo_cuda_runtime_cleanup();
}

bool cuda_budget_deficit(const char **prevailing_deficit_method) {
    uint64_t now = GET_TICK();
    size_t free_vram = 0;
    size_t total_vram = 0;
    bool used_nvml = false;

    if (now - control_timestamp_last_check < 2000) {
        return true;
    }
    control_timestamp_last_check = now;
    total_vram_last_check = total_vram_usage;

#if !defined(_WIN32) && !defined(_WIN64)
    if (integrated_device) {
        size_t mem_available = 0;

        if (!read_mem_available_bytes(&mem_available)) {
            deficit_sync = INTEGRATED_SIMPLE_ONLY_DEFICIT;
            return false;
        }

        deficit_sync = (ssize_t)integrated_ram_headroom - (ssize_t)mem_available;
        *prevailing_deficit_method = "/proc/meminfo (integrated RAM)";
        log(DEBUG,
            "%s: MemAvailable poll available=%zu MB headroom=%zu MB deficit_sync=%zd MB recorded=%zu MB\n",
            __func__, mem_available / M, integrated_ram_headroom / M,
            deficit_sync / (ssize_t)M, total_vram_usage / M);
        log(DEBUG, "%s: prevailing method %s\n", __func__, *prevailing_deficit_method);
        return true;
    }
#endif

#if (defined(_WIN32) || defined(_WIN64)) && defined(AIMDO_CUDA)
    used_nvml = nvml_device && aimdo_nvml_memory_info(nvml_device, &free_vram, &total_vram);
#endif
    if (!used_nvml && !CHECK_CU(cuMemGetInfo(&free_vram, &total_vram))) {
        return false;
    }
    deficit_sync = (ssize_t)VRAM_HEADROOM - (ssize_t)free_vram;
    log(DEBUG,
        "%s: device memory poll free=%zu MB total=%zu MB deficit_sync=%zd MB recorded=%zu MB\n",
        __func__, free_vram / M, total_vram / M, deficit_sync / (ssize_t)M, total_vram_usage / M);
    *prevailing_deficit_method = used_nvml ? "NVML" : "cuMemGetInfo";
    log(DEBUG, "%s: prevailing method %s\n", __func__, *prevailing_deficit_method);
    return true;
}

SHARED_EXPORT
void aimdo_analyze(void *devctx) {
    size_t free_bytes = 0, total_bytes = 0;

    set_devctx((AimdoContext *)devctx);

    log(DEBUG, "--- VRAM Stats ---\n");

#if (defined(_WIN32) || defined(_WIN64)) && defined(AIMDO_CUDA)
    if (!nvml_device || !aimdo_nvml_memory_info(nvml_device, &free_bytes, &total_bytes)) {
        CHECK_CU(cuMemGetInfo(&free_bytes, &total_bytes));
    }
#else
    CHECK_CU(cuMemGetInfo(&free_bytes, &total_bytes));
#endif
    log(DEBUG, "  Aimdo Recorded Usage:  %7zu MB\n", (size_t)(vram_usage() / M));
    log(DEBUG, "  Device: %7zu MB / %7zu MB Free\n", free_bytes / M, total_bytes / M);

    vbars_analyze(devctx, true);
    allocations_analyze(true);
}

SHARED_EXPORT
uint64_t get_total_vram_usage(void *devctx) {
    set_devctx((AimdoContext *)devctx);
    return vram_usage();
}

/* aimdo_pool_trim() */
#define POOL_TRIM_TRIMMED           0
#define POOL_TRIM_NOT_NEEDED        1
#define POOL_TRIM_NOTHING_CACHED    2
#define POOL_TRIM_CAPTURING         3
#define POOL_TRIM_WRONG_CONTEXT     4
#define POOL_TRIM_INSIDE_ALLOCATION 5
#define POOL_TRIM_UNSUPPORTED       6
#define POOL_TRIM_FAILED            7
#define POOL_TRIM_NOTHING_RELEASED  8

static bool pool_sizes(CUmemoryPool pool, cuuint64_t *reserved, cuuint64_t *used) {
    return CHECK_CU(cuMemPoolGetAttribute(pool, CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT, reserved)) &&
           CHECK_CU(cuMemPoolGetAttribute(pool, CU_MEMPOOL_ATTR_USED_MEM_CURRENT, used));
}

/* Gives memory that one device's default memory pool keeps for reuse back to
 * the driver, for a caller that is `shortfall` bytes short of driver memory
 * there. PyTorch's cudaMallocAsync backend allocates from that pool and never
 * lets it shrink, and what the pool keeps is room for PyTorch alone: a VBAR
 * page or a VRAM buffer cannot use it.
 *
 * The pool is asked once, to keep what is in use and of the rest all but the
 * shortfall. It gives back whole blocks, so it can give back less than the
 * shortfall, or nothing where every block it keeps is larger; the rest is
 * never trimmed to make up for that. `released` is by how much the pool's
 * reservation fell, as the pool reports it, and `cached` what it keeps for
 * reuse afterwards.
 *
 * Only frees that have completed can be released, so the device is waited for
 * first, with no lock of the library held: every other thread goes on. Nothing
 * else of the library's changes but the budget poll, which is taken again once
 * memory was released, so that nothing is evicted for room that is there now.
 *
 * Nothing is trimmed, and the result says why:
 * - on a thread inside a CUDA allocation or a page-out callback, where the
 *   allocator's lock or a VBAR's pages are in use;
 * - while an allocation graph is active on the device, on any thread: the
 *   device must not be waited for while a graph is captured;
 * - on a thread whose current context is not this device's, since the wait is
 *   for the current context;
 * - where the driver has no memory pools.
 */
SHARED_EXPORT
int aimdo_pool_trim(void *devctx, uint64_t shortfall, uint64_t *released, uint64_t *cached) {
    cuuint64_t reserved = 0, used = 0, before, after;
    CUmemoryPool pool = NULL;
    CUdevice device, current;
    bool failed;

    *released = *cached = 0;
    set_devctx((AimdoContext *)devctx);

    if (!cuDeviceGetDefaultMemPool || !cuMemPoolGetAttribute || !cuMemPoolTrimTo) {
        return POOL_TRIM_UNSUPPORTED;
    }
    if (!shortfall) {
        return POOL_TRIM_NOT_NEEDED;
    }
    if (!vbars_callbacks_allowed()) {
        return POOL_TRIM_INSIDE_ALLOCATION;
    }
    if (malloc_graph_device_active()) {
        return POOL_TRIM_CAPTURING;
    }
    if (cuDeviceGet(&device, g_devctx->_device_id) != CUDA_SUCCESS ||
        cuCtxGetDevice(&current) != CUDA_SUCCESS || current != device) {
        return POOL_TRIM_WRONG_CONTEXT;
    }
    if (!CHECK_CU(cuDeviceGetDefaultMemPool(&pool, device)) || !CHECK_CU(cuCtxSynchronize())) {
        return POOL_TRIM_FAILED;
    }
    /* A graph can have begun during the wait. */
    if (malloc_graph_device_active()) {
        return POOL_TRIM_CAPTURING;
    }
    if (!pool_sizes(pool, &reserved, &used)) {
        return POOL_TRIM_FAILED;
    }
    before = after = reserved;
    if (reserved <= used) {
        return POOL_TRIM_NOTHING_CACHED;
    }

    failed = !CHECK_CU(cuMemPoolTrimTo(pool, (size_t)MAX(used, reserved - MIN(reserved, shortfall)))) ||
             !pool_sizes(pool, &after, &used);

    *released = before - MIN(before, after);
    *cached = after - MIN(after, used);
    /* Also where the pool could not be read afterwards: it may have given memory back. */
    if (*released || failed) {
        budget_poll_again();
    }
    log(DEBUG, "%s: device %d short of %zu MB, pool gave back %zu MB and keeps %zu MB for reuse\n", __func__,
        g_devctx->_device_id, (size_t)(shortfall / M), (size_t)(*released / M), (size_t)(*cached / M));
    return failed ? POOL_TRIM_FAILED : *released ? POOL_TRIM_TRIMMED : POOL_TRIM_NOTHING_RELEASED;
}

/* The caller excludes new capture and replay submissions across this entire
 * operation, including the unlocked device wait. CUDA keeps blocks needed by
 * executable graphs; no graph handles or allocation owners are destroyed.
 * Success says nothing about bytes returned: admission must reread driver free.
 */
SHARED_EXPORT
int aimdo_graph_pool_trim(void *devctx) {
#ifdef AIMDO_CUDA
    CUdevice device, current;

    set_devctx((AimdoContext *)devctx);
    if (!cuDeviceGraphMemTrim) {
        return POOL_TRIM_UNSUPPORTED;
    }
    if (!vbars_callbacks_allowed()) {
        return POOL_TRIM_INSIDE_ALLOCATION;
    }
    if (malloc_graph_device_active()) {
        return POOL_TRIM_CAPTURING;
    }
    if (cuDeviceGet(&device, g_devctx->_device_id) != CUDA_SUCCESS ||
        cuCtxGetDevice(&current) != CUDA_SUCCESS || current != device) {
        return POOL_TRIM_WRONG_CONTEXT;
    }
    if (!CHECK_CU(cuCtxSynchronize())) {
        return POOL_TRIM_FAILED;
    }
    if (malloc_graph_device_active()) {
        return POOL_TRIM_CAPTURING;
    }
    if (!CHECK_CU(cuDeviceGraphMemTrim(device))) {
        budget_poll_again();
        return POOL_TRIM_FAILED;
    }
    budget_poll_again();
    return POOL_TRIM_TRIMMED;
#else
    (void)devctx;
    return POOL_TRIM_UNSUPPORTED;
#endif
}

SHARED_EXPORT
void cleanup(void) {
    for (size_t i = 0; i < g_all_devctx_count; i++) {
        set_devctx(&g_all_devctxs[i]);
        hostbuf_file_reader_cleanup();
        aimdo_wddm_cleanup();
        va_pool_cleanup();
        vbars_cleanup();
        allocations_cleanup();
    }

    free(g_all_devctxs);
    g_all_devctxs = NULL;
    g_all_devctx_count = 0;
    set_devctx(NULL);
}

SHARED_EXPORT
bool init(const int *cuda_device_ids, const uint64_t *extra_vram_headrooms, size_t num_devices) {
    size_t i;

    if (g_all_devctxs ||
        !(g_all_devctxs = calloc(num_devices, sizeof(*g_all_devctxs)))) {
        return false;
    }
    g_all_devctx_count = num_devices;

    for (i = 0; i < num_devices; i++) {
        CUdevice dev;
        char dev_name[256];
        AimdoContext *devctx = &g_all_devctxs[i];

        devctx->_device_id = cuda_device_ids[i];
        devctx->_extra_vram_headroom = extra_vram_headrooms[i];
        devctx->_malloc_async_clamp = UINT64_MAX;
        devctx->_hostbuf_file_reader_active = -1;
        set_devctx(devctx);

        if (!allocations_init() ||
            !vbars_init() ||
            !va_pool_init() ||
            !CHECK_CU(cuDeviceGet(&dev, cuda_device_ids[i])) ||
            !CHECK_CU(cuDeviceTotalMem(&vram_capacity, dev))) {
            goto fail;
        }

#if !defined(_WIN32) && !defined(_WIN64)
        devctx->_integrated_device = is_integrated_cuda_device(dev);
        if (devctx->_integrated_device) {
            devctx->_integrated_ram_headroom = calculate_integrated_ram_headroom(vram_capacity);
            log(INFO, "dinkster-aimdo integrated Linux GPU RAM headroom: %zu MB\n",
                integrated_ram_headroom / M);
        }
#endif

#if (defined(_WIN32) || defined(_WIN64)) && defined(AIMDO_CUDA)
        if (!integrated_device && nvml_pressure) {
            if (aimdo_nvml_device_init(dev, &devctx->_nvml_device)) {
                log(INFO, "dinkster-aimdo NVML pressure enabled\n");
            } else {
                log(WARNING, "dinkster-aimdo NVML pressure unavailable; falling back to cuMemGetInfo\n");
            }
        }
#endif
        if (!aimdo_wddm_init(dev)) {
            goto fail;
        }

        if (!CHECK_CU(cuDeviceGetName(dev_name, sizeof(dev_name), dev))) {
            sprintf(dev_name, "<unknown>");
        }

        log(INFO, "dinkster-aimdo inited for GPU: %s (VRAM: %zu MB)\n",
            dev_name, (size_t)(vram_capacity / (1024 * 1024)));
    }

    set_devctx(NULL);
    return true;

fail:
    cleanup();
    return false;
}
