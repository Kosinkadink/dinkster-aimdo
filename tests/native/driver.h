/* A driver in place of CUDA, and what the native tests share.
 *
 * A test includes this once and is built with the library's own sources, so it
 * needs no GPU; tests/test_native.py builds and runs every test here. The
 * driver gives each device a capacity, and backs a mapped page with host memory
 * that faults once the page is unmapped, as an access to the device does. It
 * counts the calls no correct caller makes: unmapping a page that is not
 * mapped, releasing a handle twice.
 *
 * PyTorch's allocations come from a memory pool of the device. When the test
 * says so the pool keeps what is freed, as PyTorch has it do: a freed block
 * counts as in use until the device has been waited for, is then kept for
 * reuse, and goes back to the device only when the pool is trimmed, a whole
 * block at a time.
 */
#define _GNU_SOURCE

#include "plat.h"

#include <errno.h>
#include <pthread.h>
#include <semaphore.h>
#include <signal.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define PAGE (32ull << 20)
#define DEVICES 2
#define CAPACITY (32 * PAGE)
#define HANDLES 1024

/* What the tests call of the library. */
bool init(const int *cuda_device_ids, const uint64_t *extra_vram_headrooms, size_t num_devices);
void cleanup(void);
void *get_devctx(int device_id);
uint64_t get_total_vram_usage(void *devctx);
void *vbar_allocate(void *devctx, uint64_t size, int device, bool (*pageout)(uint64_t, uint64_t));
void vbar_free(void *devctx, void *vbar);
uint64_t vbar_get(void *devctx, void *vbar);
void vbar_prioritize(void *devctx, void *vbar, uint64_t clamp);
bool vbar_set_watermark(void *devctx, void *vbar, uint64_t size);
void vbar_set_watermark_limit(void *devctx, void *vbar, uint64_t size);
int vbar_fault(void *devctx, void *vbar, uint64_t offset, uint64_t size, uint32_t *signature);
bool vbar_unpin(void *devctx, void *vbar, uint64_t offset, uint64_t size);
size_t vbar_loaded_size(void *devctx, void *vbar);
int64_t vbar_free_memory(void *devctx, void *vbar, uint64_t size);
void vbar_get_residency(void *devctx, void *vbar, uint8_t *out, size_t max_pages);
bool vbar_writeback_set(void *devctx, void *vbar, uint64_t offset, uint64_t range, uint64_t size,
                        void *host, uint64_t file_handle, uint64_t file_offset);
void vbar_writeback_clear(void *devctx, void *vbar, uint64_t offset);
void vbar_writeback_complete(void *devctx, void *vbar, bool complete);
bool vbar_writeback_pending(void *devctx, void *vbar, uint64_t offset);
void *vrambuf_create(int device, size_t max_size);
int vrambuf_grow_status(void *buffer, size_t required_size);
bool vrambuf_grow(void *buffer, size_t required_size);
bool vrambuf_destroy(void *buffer);
int aimdo_pool_trim(void *devctx, uint64_t shortfall, uint64_t *released, uint64_t *cached);
void *malloc_graph_create(void *devctx, CUstream stream, bool assert_breaks);
int malloc_graph_pop(void *handle);
void malloc_graph_destroy(void *handle);

/* ---- The driver ---- */

AimdoCudaDispatch g_cuda;
PFN_deviceGetProperties g_device_get_properties;

bool aimdo_cuda_runtime_init(void) { return true; }
void aimdo_cuda_runtime_cleanup(void) {}
bool aimdo_setup_hooks(void) { return true; }
void aimdo_teardown_hooks(void) {}

static pthread_mutex_t driver_lock = PTHREAD_MUTEX_INITIALIZER;
static uint64_t driver_used[DEVICES];
static int driver_misuse;
/* What creating memory returns instead of trying, when set, once it has
 * answered this many more requests as usual.
 */
static CUresult driver_refuses;
static int driver_refuses_after;
/* The free memory a device reports instead of what it has, when set. */
static size_t driver_reports_free;
static struct {
    size_t size;
    int device;
    CUdeviceptr mapped_at;
} driver_handles[HANDLES];
static _Thread_local int current_device;

#define CUDA_ERROR_INVALID_CONTEXT 201
#define BLOCKS 64
enum { BLOCK_NONE, BLOCK_USED, BLOCK_FREED, BLOCK_KEPT };
static struct {
    size_t size;
    int device;
    int state;
} driver_blocks[BLOCKS];
/* Whether the pools keep what is freed. */
static bool driver_pool_keeps;
/* Waits for a device and trims of its pool, counted. */
static int driver_waits[DEVICES];
static int driver_trims[DEVICES];
/* What the last trim of a device's pool was asked to keep. */
static size_t driver_trim_keeps[DEVICES];
/* The thread has no current context; the wait fails. */
static bool driver_no_context;
static bool driver_wait_fails;
/* What the thread that waits for a device does meanwhile, when set. */
static void (*driver_while_waiting)(void);

static CUresult fake_synchronize(void) {
    void (*meanwhile)(void);

    if (driver_wait_fails) {
        return CUDA_ERROR_UNKNOWN;
    }
    pthread_mutex_lock(&driver_lock);
    driver_waits[current_device]++;
    meanwhile = driver_while_waiting;
    pthread_mutex_unlock(&driver_lock);
    if (meanwhile) {
        meanwhile();
    }
    pthread_mutex_lock(&driver_lock);
    for (int i = 0; i < BLOCKS; i++) {
        if (driver_blocks[i].device == current_device && driver_blocks[i].state == BLOCK_FREED) {
            driver_blocks[i].state = BLOCK_KEPT;
        }
    }
    pthread_mutex_unlock(&driver_lock);
    return CUDA_SUCCESS;
}

static CUresult fake_default_pool(CUmemoryPool *pool, CUdevice device) {
    *pool = (CUmemoryPool)(uintptr_t)(device + 1);
    return CUDA_SUCCESS;
}

static CUresult fake_pool_attribute(CUmemoryPool pool, CUmemPool_attribute attribute, void *value) {
    int device = (int)(uintptr_t)pool - 1;
    cuuint64_t bytes = 0;

    pthread_mutex_lock(&driver_lock);
    for (int i = 0; i < BLOCKS; i++) {
        if (driver_blocks[i].state != BLOCK_NONE && driver_blocks[i].device == device &&
            (attribute == CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT || driver_blocks[i].state != BLOCK_KEPT)) {
            bytes += driver_blocks[i].size;
        }
    }
    pthread_mutex_unlock(&driver_lock);
    *(cuuint64_t *)value = bytes;
    return CUDA_SUCCESS;
}

static CUresult fake_pool_trim(CUmemoryPool pool, size_t keep) {
    int device = (int)(uintptr_t)pool - 1;
    size_t reserved = 0;

    pthread_mutex_lock(&driver_lock);
    driver_trims[device]++;
    driver_trim_keeps[device] = keep;
    for (int i = 0; i < BLOCKS; i++) {
        if (driver_blocks[i].state != BLOCK_NONE && driver_blocks[i].device == device) {
            reserved += driver_blocks[i].size;
        }
    }
    for (int i = 0; i < BLOCKS; i++) {
        if (driver_blocks[i].state == BLOCK_KEPT && driver_blocks[i].device == device &&
            reserved - driver_blocks[i].size >= keep) {
            reserved -= driver_blocks[i].size;
            driver_used[device] -= driver_blocks[i].size;
            driver_blocks[i].state = BLOCK_NONE;
        }
    }
    pthread_mutex_unlock(&driver_lock);
    return CUDA_SUCCESS;
}

static CUresult fake_error_string(CUresult error, const char **text) {
    *text = error == CUDA_ERROR_OUT_OF_MEMORY ? "out of memory" : "error";
    return CUDA_SUCCESS;
}

static CUresult fake_ctx_get_device(CUdevice *device) {
    if (driver_no_context) {
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    *device = current_device;
    return CUDA_SUCCESS;
}

static CUresult fake_device_get(CUdevice *device, int ordinal) {
    *device = ordinal;
    return CUDA_SUCCESS;
}

static CUresult fake_device_attribute(int *value, CUdevice_attribute attribute, CUdevice device) {
    *value = 0;
    return CUDA_SUCCESS;
}

static CUresult fake_device_total(size_t *bytes, CUdevice device) {
    *bytes = CAPACITY;
    return CUDA_SUCCESS;
}

static CUresult fake_device_name(char *name, int length, CUdevice device) {
    snprintf(name, length, "driver of the test, device %d", device);
    return CUDA_SUCCESS;
}

static CUresult fake_mem_info(size_t *free_bytes, size_t *total_bytes) {
    pthread_mutex_lock(&driver_lock);
    *free_bytes = driver_reports_free ? driver_reports_free : CAPACITY - driver_used[current_device];
    pthread_mutex_unlock(&driver_lock);
    *total_bytes = CAPACITY;
    return CUDA_SUCCESS;
}

static CUresult fake_reserve(CUdeviceptr *address, size_t size, size_t alignment, CUdeviceptr at,
                             unsigned long long flags) {
    void *range = mmap(NULL, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);

    if (range == MAP_FAILED) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    *address = (CUdeviceptr)(uintptr_t)range;
    return CUDA_SUCCESS;
}

static CUresult fake_address_free(CUdeviceptr address, size_t size) {
    return munmap((void *)(uintptr_t)address, size) ? CUDA_ERROR_UNKNOWN : CUDA_SUCCESS;
}

static CUresult fake_create(CUmemGenericAllocationHandle *handle, size_t size,
                            const CUmemAllocationProp *prop, unsigned long long flags) {
    CUresult result = CUDA_ERROR_OUT_OF_MEMORY;
    int device = prop->location.id;

    if (driver_refuses && !driver_refuses_after--) {
        driver_refuses_after = 0;
        return driver_refuses;
    }
    pthread_mutex_lock(&driver_lock);
    if (driver_used[device] + size <= CAPACITY) {
        for (int i = 0; i < HANDLES; i++) {
            if (!driver_handles[i].size) {
                driver_handles[i].size = size;
                driver_handles[i].device = device;
                driver_handles[i].mapped_at = 0;
                driver_used[device] += size;
                *handle = (CUmemGenericAllocationHandle)i + 1;
                result = CUDA_SUCCESS;
                break;
            }
        }
    }
    pthread_mutex_unlock(&driver_lock);
    return result;
}

static CUresult fake_map(CUdeviceptr address, size_t size, size_t offset,
                         CUmemGenericAllocationHandle handle, unsigned long long flags) {
    CUresult result = CUDA_SUCCESS;

    pthread_mutex_lock(&driver_lock);
    if (!handle || handle > HANDLES || driver_handles[handle - 1].size != size ||
        driver_handles[handle - 1].mapped_at) {
        driver_misuse++;
        result = CUDA_ERROR_UNKNOWN;
    } else {
        driver_handles[handle - 1].mapped_at = address;
    }
    pthread_mutex_unlock(&driver_lock);
    if (result == CUDA_SUCCESS && mprotect((void *)(uintptr_t)address, size, PROT_READ | PROT_WRITE)) {
        result = CUDA_ERROR_UNKNOWN;
    }
    return result;
}

static CUresult fake_set_access(CUdeviceptr address, size_t size, const CUmemAccessDesc *access,
                                size_t count) {
    return CUDA_SUCCESS;
}

static CUresult fake_unmap(CUdeviceptr address, size_t size) {
    size_t unmapped = 0;

    pthread_mutex_lock(&driver_lock);
    for (int i = 0; i < HANDLES; i++) {
        if (driver_handles[i].size && driver_handles[i].mapped_at >= address &&
            driver_handles[i].mapped_at < address + size) {
            driver_handles[i].mapped_at = 0;
            unmapped += driver_handles[i].size;
        }
    }
    if (unmapped != size) {
        driver_misuse++;
    }
    pthread_mutex_unlock(&driver_lock);
    /* The contents go with the mapping, and the range faults again. */
    mmap((void *)(uintptr_t)address, size, PROT_NONE,
         MAP_PRIVATE | MAP_FIXED | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return unmapped == size ? CUDA_SUCCESS : CUDA_ERROR_UNKNOWN;
}

static CUresult fake_release(CUmemGenericAllocationHandle handle) {
    CUresult result = CUDA_SUCCESS;

    pthread_mutex_lock(&driver_lock);
    if (!handle || handle > HANDLES || !driver_handles[handle - 1].size) {
        driver_misuse++;
        result = CUDA_ERROR_UNKNOWN;
    } else {
        driver_used[driver_handles[handle - 1].device] -= driver_handles[handle - 1].size;
        driver_handles[handle - 1].size = 0;
    }
    pthread_mutex_unlock(&driver_lock);
    return result;
}

static CUresult fake_copy_to_host(void *host, CUdeviceptr source, size_t size, CUstream stream) {
    memcpy(host, (void *)(uintptr_t)source, size);
    return CUDA_SUCCESS;
}

/* What PyTorch's allocator reaches through the library's hooks: a block of the
 * device's pool, one the pool kept of that size where it has one.
 */
static CUresult true_alloc_async(CUdeviceptr *address, size_t size, CUstream stream) {
    CUresult result = CUDA_ERROR_OUT_OF_MEMORY;
    int block = -1;

    pthread_mutex_lock(&driver_lock);
    for (int i = 0; i < BLOCKS; i++) {
        if (driver_blocks[i].state == BLOCK_KEPT && driver_blocks[i].device == current_device &&
            driver_blocks[i].size == size) {
            block = i;
            break;
        }
    }
    for (int i = 0; block < 0 && i < BLOCKS; i++) {
        if (driver_blocks[i].state == BLOCK_NONE && driver_used[current_device] + size <= CAPACITY) {
            driver_used[current_device] += size;
            driver_blocks[i].size = size;
            driver_blocks[i].device = current_device;
            block = i;
        }
    }
    if (block >= 0) {
        driver_blocks[block].state = BLOCK_USED;
        *address = (CUdeviceptr)(uintptr_t)&driver_blocks[block];
        result = CUDA_SUCCESS;
    }
    pthread_mutex_unlock(&driver_lock);
    return result;
}

static CUresult true_free_async(CUdeviceptr address, CUstream stream) {
    int block = (int)(((uintptr_t)address - (uintptr_t)driver_blocks) / sizeof(driver_blocks[0]));

    pthread_mutex_lock(&driver_lock);
    if (driver_pool_keeps) {
        driver_blocks[block].state = BLOCK_FREED;
    } else {
        driver_used[driver_blocks[block].device] -= driver_blocks[block].size;
        driver_blocks[block].state = BLOCK_NONE;
    }
    pthread_mutex_unlock(&driver_lock);
    return CUDA_SUCCESS;
}

static inline CUdeviceptr allocate(size_t size) {
    CUdeviceptr address = 0;

    vbars_inside_allocation = true;
    if (aimdo_cuda_malloc_async(&address, size, NULL, true_alloc_async) != CUDA_SUCCESS) {
        address = 0;
    }
    vbars_inside_allocation = false;
    return address;
}

static inline void release(CUdeviceptr address) {
    if (address) {
        aimdo_cuda_free_async(address, NULL, true_free_async);
    }
}

static inline void install_driver(void) {
    g_cuda.p_cuGetErrorString = fake_error_string;
    g_cuda.p_cuCtxGetDevice = fake_ctx_get_device;
    g_cuda.p_cuCtxSynchronize = fake_synchronize;
    g_cuda.p_cuDeviceGet = fake_device_get;
    g_cuda.p_cuDeviceGetAttribute = fake_device_attribute;
    g_cuda.p_cuDeviceTotalMem = fake_device_total;
    g_cuda.p_cuDeviceGetName = fake_device_name;
    g_cuda.p_cuMemGetInfo = fake_mem_info;
    g_cuda.p_cuMemAddressReserve = fake_reserve;
    g_cuda.p_cuMemAddressFree = fake_address_free;
    g_cuda.p_cuMemCreate = fake_create;
    g_cuda.p_cuMemMap = fake_map;
    g_cuda.p_cuMemSetAccess = fake_set_access;
    g_cuda.p_cuMemUnmap = fake_unmap;
    g_cuda.p_cuMemRelease = fake_release;
    g_cuda.p_cuMemcpyDtoHAsync = fake_copy_to_host;
    g_cuda.p_cuDeviceGetDefaultMemPool = fake_default_pool;
    g_cuda.p_cuMemPoolGetAttribute = fake_pool_attribute;
    g_cuda.p_cuMemPoolTrimTo = fake_pool_trim;
}

/* ---- The checks ---- */

static int failures;

static inline void check(bool ok, const char *what) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    fflush(stdout);
    failures += !ok;
}

static inline void on_illegal_access(int signal_number) {
    static const char text[] = "FAIL a page was read or written while it was not mapped\n";

    if (write(STDOUT_FILENO, text, sizeof(text) - 1)) {
    }
    _exit(100);
}

static inline void on_timeout(int signal_number) {
    static const char text[] = "FAIL the checks did not finish: a thread waits forever\n";

    if (write(STDOUT_FILENO, text, sizeof(text) - 1)) {
    }
    _exit(101);
}

static inline bool wait_for(sem_t *semaphore, long milliseconds) {
    struct timespec until;

    clock_gettime(CLOCK_REALTIME, &until);
    until.tv_sec += milliseconds / 1000;
    until.tv_nsec += (milliseconds % 1000) * 1000000;
    if (until.tv_nsec >= 1000000000) {
        until.tv_sec++;
        until.tv_nsec -= 1000000000;
    }
    while (sem_timedwait(semaphore, &until)) {
        if (errno != EINTR) {
            return false;
        }
    }
    return true;
}

/* Starts the library on the driver's devices. False when it does not start. */
static inline bool start(void) {
    const int devices[DEVICES] = {0, 1};
    const uint64_t headrooms[DEVICES] = {0, 0};

    setvbuf(stdout, NULL, _IOLBF, 0);
    signal(SIGSEGV, on_illegal_access);
    signal(SIGBUS, on_illegal_access);
    signal(SIGALRM, on_timeout);
    alarm(120);
    /* Lines the tests cause on purpose would bury the results. */
    log_level = CRITICAL;
    install_driver();
    return init(devices, headrooms, DEVICES);
}
