/* Native VBAR tests with an in-memory driver dispatch, never a GPU driver. */
#include "../src/plat.h"
#include "../src/model-vbar.c"

AimdoCudaDispatch g_cuda;
_Thread_local AimdoContext *g_devctx;
_Thread_local uint32_t diag_site;
_Thread_local uint64_t diag_requester;
_Thread_local uint32_t diag_page_start;
_Thread_local uint32_t diag_page_end;
_Thread_local AimdoDiagDeficit diag_deficit;
int64_t simple_vram_headroom;
int log_level = -1;
uint64_t log_shot_counter;

static AimdoContext ctx;
static uint64_t next_address = 1ULL << 36;
static uint64_t next_handle = 1;
static uint64_t budget_bytes;
static uint64_t budget_headroom;
static bool writeback_ok;
static unsigned int writebacks;

void aimdo_log(int level, const char *file, int line, const char *format, ...) {}
void log_reset_shots(void) {}
bool malloc_graph_sync_paused(void) { return false; }
void diag_record(uint32_t kind, uint32_t site, void *vbar, uint64_t before,
                 uint64_t after, uint64_t unmapped, uint64_t resident, int64_t request) {}
uint64_t diag_poll_seq(void) { return 0; }

bool poll_budget_deficit(const char **method) {
    *method = "CPU fixture budget";
    total_vram_last_check = total_vram_usage;
    deficit_sync = (ssize_t)total_vram_usage + (ssize_t)budget_headroom - (ssize_t)budget_bytes;
    return true;
}

static CUresult CUDAAPI sync_mock(void) { return CUDA_SUCCESS; }
static CUresult CUDAAPI reserve_mock(CUdeviceptr *address, size_t size, size_t alignment,
                                    CUdeviceptr hint, unsigned long long flags) {
    *address = next_address;
    next_address += size + VBAR_PAGE_SIZE;
    return CUDA_SUCCESS;
}
static CUresult CUDAAPI free_address_mock(CUdeviceptr address, size_t size) { return CUDA_SUCCESS; }
static CUresult CUDAAPI create_mock(CUmemGenericAllocationHandle *handle, size_t size,
                                   const CUmemAllocationProp *prop, unsigned long long flags) {
    if (total_vram_usage + size > vram_capacity) return CUDA_ERROR_OUT_OF_MEMORY;
    *handle = next_handle++;
    return CUDA_SUCCESS;
}
static CUresult CUDAAPI map_mock(CUdeviceptr address, size_t size, size_t offset,
                                CUmemGenericAllocationHandle handle, unsigned long long flags) {
    return CUDA_SUCCESS;
}
static CUresult CUDAAPI access_mock(CUdeviceptr address, size_t size,
                                   const CUmemAccessDesc *desc, size_t count) { return CUDA_SUCCESS; }
static CUresult CUDAAPI unmap_mock(CUdeviceptr address, size_t size) { return CUDA_SUCCESS; }
static CUresult CUDAAPI release_mock(CUmemGenericAllocationHandle handle) { return CUDA_SUCCESS; }
static CUresult CUDAAPI error_mock(CUresult error, const char **message) {
    *message = "mock error";
    return CUDA_SUCCESS;
}

static bool writeback(uint64_t offset, uint64_t size) {
    writebacks++;
    return writeback_ok;
}

static void setup(size_t capacity_pages) {
    memset(&ctx, 0, sizeof(ctx));
    set_devctx(&ctx);
    vram_capacity = capacity_pages * (uint64_t)VBAR_PAGE_SIZE;
    simple_vram_headroom = VBAR_PAGE_SIZE;
    budget_bytes = vram_capacity;
    budget_headroom = 0;
    writeback_ok = true;
    writebacks = 0;
    extra_vram_headroom = 0;
}

static ModelVBAR *model(size_t pages, bool pageout) {
    ModelVBAR *m = vbar_allocate(&ctx, pages * (uint64_t)VBAR_PAGE_SIZE, 0, pageout ? writeback : NULL);
    assert(m != NULL);
    return m;
}

static int fault(ModelVBAR *m, uint64_t offset, uint64_t bytes) {
    uint32_t signatures[1024];
    int result = vbar_fault(&ctx, m, offset, bytes, signatures);
    assert(total_vram_usage <= vram_capacity);
    return result;
}

static void seed(ModelVBAR *m, size_t first, size_t count, bool pinned) {
    assert(fault(m, first * (uint64_t)VBAR_PAGE_SIZE, count * (uint64_t)VBAR_PAGE_SIZE) == VBAR_FAULT_SUCCESS);
    if (!pinned) assert(vbar_unpin(&ctx, m, first * (uint64_t)VBAR_PAGE_SIZE,
                                 count * (uint64_t)VBAR_PAGE_SIZE));
}

static void finish(ModelVBAR *a, ModelVBAR *b) {
    if (b) vbar_free(&ctx, b);
    vbar_free(&ctx, a);
    free(highest_priority_p);
    highest_priority_p = lowest_priority_p = NULL;
}

static void exact_room_and_boundary(void) {
    setup(4);
    ModelVBAR *m = model(4, false);
    /* Three touched pages, despite the non-aligned byte range. */
    assert(fault(m, VBAR_PAGE_SIZE-1, VBAR_PAGE_SIZE+2) == VBAR_FAULT_SUCCESS);
    assert(vbar_loaded_size(&ctx, m) == 3ULL*VBAR_PAGE_SIZE);
    assert(vbar_get_watermark(&ctx, m) == 4);
    finish(m, NULL);
}

static void partially_resident_range(void) {
    setup(12);
    ModelVBAR *m = model(6, false);
    seed(m, 0, 1, false);
    seed(m, 2, 1, false);
    seed(m, 4, 1, false);
    vram_capacity = 6ULL*VBAR_PAGE_SIZE;
    budget_bytes = vram_capacity;
    assert(fault(m, VBAR_PAGE_SIZE+7, 2ULL*VBAR_PAGE_SIZE) == VBAR_FAULT_SUCCESS);
    assert(vbar_loaded_size(&ctx, m) == 5ULL*VBAR_PAGE_SIZE);
    assert(vbar_get_watermark(&ctx, m) == 6);
    finish(m, NULL);
}

static void lower_priority_eviction(void) {
    setup(12);
    ModelVBAR *lower = model(3, true);
    seed(lower, 0, 3, false);
    ModelVBAR *target = model(3, false);
    vram_capacity = 5ULL*VBAR_PAGE_SIZE;
    budget_bytes = vram_capacity;
    assert(fault(target, 0, 3ULL*VBAR_PAGE_SIZE) == VBAR_FAULT_SUCCESS);
    assert(vbar_loaded_size(&ctx, lower) == VBAR_PAGE_SIZE);
    assert(vbar_loaded_size(&ctx, target) == 3ULL*VBAR_PAGE_SIZE);
    assert(writebacks == 2);
    finish(lower, target);
}

static void genuine_capacity_limit(void) {
    setup(4);
    ModelVBAR *m = model(4, false);
    assert(fault(m, 0, 4ULL*VBAR_PAGE_SIZE) == VBAR_FAULT_OOM);
    assert(vbar_get_watermark(&ctx, m) == 3);
    assert(vbar_loaded_size(&ctx, m) == 0);
    finish(m, NULL);
}

static void pinned_and_limited_eviction(void) {
    for (int pinned = 0; pinned <= 1; pinned++) {
        setup(12);
        ModelVBAR *lower = model(3, true);
        seed(lower, 0, 3, pinned != 0);
        if (!pinned) vbar_set_watermark_limit(&ctx, lower, 3ULL*VBAR_PAGE_SIZE);
        ModelVBAR *target = model(3, false);
        vram_capacity = 5ULL*VBAR_PAGE_SIZE;
        budget_bytes = vram_capacity;
        assert(fault(target, 0, 3ULL*VBAR_PAGE_SIZE) == VBAR_FAULT_OOM);
        assert(vbar_loaded_size(&ctx, lower) == 3ULL*VBAR_PAGE_SIZE);
        assert(vbar_loaded_size(&ctx, target) == 0);
        assert(writebacks == 0);
        finish(lower, target);
    }
}

static void failed_writeback_retains_pages(void) {
    setup(12);
    ModelVBAR *lower = model(3, true);
    seed(lower, 0, 3, false);
    ModelVBAR *target = model(3, false);
    vram_capacity = 5ULL*VBAR_PAGE_SIZE;
    budget_bytes = vram_capacity;
    writeback_ok = false;
    assert(fault(target, 0, 3ULL*VBAR_PAGE_SIZE) == VBAR_FAULT_ERROR);
    assert(vbar_loaded_size(&ctx, lower) == 3ULL*VBAR_PAGE_SIZE);
    assert(vbar_loaded_size(&ctx, target) == 0);
    finish(lower, target);
}

static void tighter_budget_admission(void) {
    for (int extra = 0; extra <= 1; extra++) {
        for (int boundary = -1; boundary <= 1; boundary++) {
            setup(8);
            ModelVBAR *m = model(4, false);
            budget_headroom = VBAR_PAGE_SIZE;
            extra_vram_headroom = extra * (uint64_t)VBAR_PAGE_SIZE;
            budget_bytes = (5ULL + extra)*VBAR_PAGE_SIZE + boundary;
            int result = fault(m, 0, 4ULL*VBAR_PAGE_SIZE);
            if (boundary < 0) {
                assert(result == VBAR_FAULT_OOM);
                assert(vbar_loaded_size(&ctx, m) == 0);
                assert(vbar_get_watermark(&ctx, m) == 3);
            } else {
                assert(result == VBAR_FAULT_SUCCESS);
                assert(vbar_loaded_size(&ctx, m) == 4ULL*VBAR_PAGE_SIZE);
            }
            finish(m, NULL);
        }
    }
}

int main(void) {
    g_cuda.p_cuCtxSynchronize = sync_mock;
    g_cuda.p_cuMemAddressReserve = reserve_mock;
    g_cuda.p_cuMemAddressFree = free_address_mock;
    g_cuda.p_cuMemCreate = create_mock;
    g_cuda.p_cuMemMap = map_mock;
    g_cuda.p_cuMemSetAccess = access_mock;
    g_cuda.p_cuMemUnmap = unmap_mock;
    g_cuda.p_cuMemRelease = release_mock;
    g_cuda.p_cuGetErrorString = error_mock;
    exact_room_and_boundary();
    partially_resident_range();
    lower_priority_eviction();
    genuine_capacity_limit();
    pinned_and_limited_eviction();
    failed_writeback_retains_pages();
    tighter_budget_admission();
    puts("PASS: native VBAR admission, partial residency, boundaries, eviction and writeback safety");
    return 0;
}
