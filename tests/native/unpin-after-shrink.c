/* What a VBAR is left with when room is made while some of its pages are
 * pinned, and the pins are released afterwards.
 *
 * A model of 22 pages runs the same forward several times. Each forward faults
 * its pages a page at a time, as layers do, and two blocks keep theirs pinned
 * until the block is done. Inside the second block something else needs 7
 * pages, 4 more than the library's budget has left: an allocation of PyTorch's,
 * or the pages of another model. The pages the forward does not find resident
 * it has to send again: a page above the watermark is refused, and its weights
 * are sent for that use alone; an absent page below it is brought back.
 *
 * The reference for every shape is the same forward with the pins released
 * before the allocation asks, which no caller may do: it shows what the
 * 4 pages cost when nothing is in the way.
 *
 * The checks hold whatever the library does with the pinned pages: the
 * allocation gets its room, the library stays within its budget, a pinned page
 * stays mapped, a registered page is saved before it goes. The figures are
 * printed. With the argument "strict" a shape must also end where its
 * reference does.
 *
 * Prints PASS or FAIL per check; the exit code is the number of failures.
 */
#include "driver.h"

int64_t get_simple_vram_headroom(void);
void set_simple_vram_headroom(int64_t bytes);
size_t vbar_get_watermark(void *devctx, void *vbar);

#define VBAR_PAGES 22
/* Two pages the forward uses first, at the top of the model, above one it never uses. */
#define TOP 20
/* The blocks share a page, as two layers do whose weights meet inside one. */
#define FIRST_BLOCK 3
#define SECOND_BLOCK 11
#define AFTER_BLOCKS 19
#define PAGES_ASKED 7
/* Asked for once a forward is over, in the check of later pressure. */
#define LATER_ALLOCATION (12 * PAGE)
#define FORWARDS 4

#define ABOVE_WATERMARK 1

typedef struct {
    const char *name;
    /* The first block's pins outlive the second block's allocation. */
    bool first_block_held;
    /* Of the two releases, the second block's comes first. */
    bool second_block_first;
    /* The reference: nothing is pinned when the allocation asks. */
    bool released_before;
    /* The second block's pins are never released, as those of a captured graph are not. */
    bool never_released;
    /* Every resident page holds the only copy of a tensor, registered with the library. */
    bool writable;
    /* The room is for another model's pages, faulted inside the block, not for an allocation. */
    bool asked_by_fault;
    /* Pages asked for, when not PAGES_ASKED. */
    size_t pages_asked;
} Shape;

typedef struct {
    int brought_back;
    int refused;
    int for_room;
    int at_unpin;
    int saved_for_room;
    int saved_at_unpin;
    int called_back;
    size_t watermark;
    size_t resident;
} Forward;

static void *ctx;
static void *vbar;
/* What asked for room inside the second block. */
static void *other_model;
static CUdeviceptr allocation;
static bool held[2][VBAR_PAGES];
static bool registered[VBAR_PAGES];
static uint64_t saved_to[VBAR_PAGES];
static int callbacks;

static int unhonored;
static int over_budget;
static int faults_failed;
static int saved_wrongly;

static bool callback(uint64_t offset, uint64_t size) {
    callbacks++;
    return true;
}

static uint64_t *on_device(size_t page) {
    return (uint64_t *)(uintptr_t)(vbar_get(ctx, vbar) + page * PAGE);
}

static size_t resident_pages(void) {
    return vbar_loaded_size(ctx, vbar) / PAGE;
}

static bool is_resident(size_t page) {
    uint8_t pages[VBAR_PAGES];

    vbar_get_residency(ctx, vbar, pages, VBAR_PAGES);
    return pages[page] & 1;
}

static void count_budget(void) {
    over_budget += get_total_vram_usage(ctx) + (uint64_t)get_simple_vram_headroom() > CAPACITY;
}

/* Registrations the library dropped since the last count: each was saved first. */
static int count_saved(void) {
    int saved = 0;

    for (size_t page = 0; page < VBAR_PAGES; page++) {
        if (registered[page] && !vbar_writeback_pending(ctx, vbar, page * PAGE)) {
            registered[page] = false;
            saved++;
            saved_wrongly += saved_to[page] != page + 1 || is_resident(page);
        }
    }
    return saved;
}

/* A layer's use of one page. False when the page is refused. */
static bool use(const Shape *shape, Forward *forward, size_t page) {
    uint32_t signature[1];
    bool was_resident = is_resident(page);
    int result = vbar_fault(ctx, vbar, page * PAGE, PAGE, signature);

    if (result == ABOVE_WATERMARK) {
        forward->refused++;
        return false;
    }
    if (result) {
        faults_failed++;
        return false;
    }
    forward->brought_back += !was_resident;
    count_budget();
    if (shape->writable && !registered[page]) {
        *on_device(page) = page + 1;
        saved_to[page] = 0;
        registered[page] = vbar_writeback_set(ctx, vbar, page * PAGE, PAGE, sizeof(uint64_t), &saved_to[page], 0, 0);
        faults_failed += !registered[page];
    }
    return true;
}

static void use_and_release(const Shape *shape, Forward *forward, size_t page) {
    if (use(shape, forward, page)) {
        vbar_unpin(ctx, vbar, page * PAGE, PAGE);
    }
}

static void release_block(int block) {
    for (size_t page = 0; page < VBAR_PAGES; page++) {
        if (held[block][page]) {
            held[block][page] = false;
            vbar_unpin(ctx, vbar, page * PAGE, PAGE);
        }
    }
}

/* The forward up to the allocation inside its second block. */
static void run_to_allocation(const Shape *shape, Forward *forward, bool first_forward) {
    use_and_release(shape, forward, TOP);
    use_and_release(shape, forward, TOP + 1);
    for (size_t page = 0; page < FIRST_BLOCK; page++) {
        use_and_release(shape, forward, page);
    }
    for (size_t page = FIRST_BLOCK; page <= SECOND_BLOCK; page++) {
        held[0][page] = use(shape, forward, page);
    }
    if (!shape->first_block_held) {
        release_block(0);
    }
    for (size_t page = SECOND_BLOCK; page < AFTER_BLOCKS && (first_forward || !shape->never_released); page++) {
        held[1][page] = use(shape, forward, page);
    }
    if (shape->released_before) {
        release_block(0);
        release_block(1);
    }
    count_saved();
}

static void ask_inside_block(const Shape *shape, Forward *forward) {
    size_t pages = shape->pages_asked ? shape->pages_asked : PAGES_ASKED;
    size_t before = resident_pages();
    uint32_t signature[1];

    if (shape->asked_by_fault) {
        other_model = vbar_allocate(ctx, pages * PAGE, 0, NULL);
        for (size_t page = 0; page < pages; page++) {
            if (!other_model || vbar_fault(ctx, other_model, page * PAGE, PAGE, signature) ||
                !vbar_unpin(ctx, other_model, page * PAGE, PAGE)) {
                unhonored++;
                break;
            }
        }
    } else {
        allocation = allocate(pages * PAGE);
        unhonored += !allocation;
    }
    count_budget();
    forward->for_room = (int)(before - resident_pages());
    forward->saved_for_room = count_saved();
    /* A pinned page is still there to read. */
    for (size_t page = 0; page < VBAR_PAGES; page++) {
        if (held[0][page] || held[1][page]) {
            (void)*(volatile uint64_t *)on_device(page);
        }
    }
}

static void give_back(void) {
    if (other_model) {
        vbar_free(ctx, other_model);
        other_model = NULL;
    }
    release(allocation);
    allocation = 0;
}

static void release_pins(const Shape *shape, Forward *forward) {
    size_t before = resident_pages();

    callbacks = 0;
    if (shape->second_block_first && !shape->never_released) {
        release_block(1);
    }
    release_block(0);
    if (!shape->never_released) {
        release_block(1);
    }
    forward->at_unpin = (int)(before - resident_pages());
    forward->saved_at_unpin = count_saved();
    forward->called_back = callbacks;
    forward->watermark = vbar_get_watermark(ctx, vbar);
    forward->resident = resident_pages();
}

static Forward run_forward(const Shape *shape, bool first_forward) {
    Forward forward = {0};

    run_to_allocation(shape, &forward, first_forward);
    ask_inside_block(shape, &forward);
    give_back();
    release_pins(shape, &forward);
    return forward;
}

static void begin(const Shape *shape) {
    vbar = vbar_allocate(ctx, VBAR_PAGES * PAGE, 0, shape->writable ? callback : NULL);
    if (shape->writable) {
        vbar_writeback_complete(ctx, vbar, true);
    }
    memset(held, 0, sizeof(held));
    memset(registered, 0, sizeof(registered));
}

static void end(void) {
    release_block(0);
    release_block(1);
    vbar_free(ctx, vbar);
}

/* The last forward of a shape, after printing each; and what its first gave up for room. */
static Forward run_shape(const Shape *shape, int *for_room) {
    Forward forward = {0};
    int sent_again = 0;

    printf("%s\n", shape->name);
    begin(shape);
    for (int i = 0; i < FORWARDS; i++) {
        forward = run_forward(shape, !i);
        if (!i && for_room) {
            *for_room = forward.for_room;
        }
        sent_again += i ? forward.brought_back + forward.refused : 0;
        printf("  forward %d: brought back %2d, refused %2d; given up for room %d, at unpin %2d; watermark %2zu, resident %2zu",
               i + 1, forward.brought_back, forward.refused, forward.for_room, forward.at_unpin, forward.watermark, forward.resident);
        if (shape->writable) {
            printf("; saved for room %d, at unpin %d, called back %d", forward.saved_for_room, forward.saved_at_unpin,
                   forward.called_back);
        }
        printf("\n");
    }
    printf("  pages sent again in forwards 2 to %d: %d\n", FORWARDS, sent_again);
    end();
    return forward;
}

static void compare(const Shape *shape, bool strict) {
    Shape reference = *shape;
    Forward last, expected;
    int short_by = 0;
    char what[160];

    last = run_shape(shape, NULL);
    reference.name = "  the same with the pins released before the allocation";
    reference.released_before = true;
    reference.never_released = false;
    expected = run_shape(&reference, &short_by);
    printf("  MEASURED %s: %d pages short gave up %d more than the reference; watermark %zu against %zu; a later forward sends %d pages again against %d\n",
           shape->name, short_by, (int)expected.resident - (int)last.resident, last.watermark, expected.watermark,
           last.brought_back + last.refused, expected.brought_back + expected.refused);
    if (strict) {
        /* Pages pinned for good cannot be the ones given up, so only the count is the reference's. */
        bool same = last.resident == expected.resident && !last.brought_back && !last.for_room && !last.at_unpin;

        if (!shape->never_released) {
            same = same && last.watermark == expected.watermark && last.refused == expected.refused;
        }
        snprintf(what, sizeof(what), "%s: ends with what the reference keeps, and settled", shape->name);
        check(same, what);
    }
}

/* Room asked for again once the pins are gone is found among the pages that were kept. */
static void check_later_pressure(void) {
    const Shape shape = {.name = "later pressure"};
    size_t before;
    int before_unhonored = unhonored, before_over = over_budget;

    begin(&shape);
    run_forward(&shape, true);
    before = resident_pages();
    allocation = allocate(LATER_ALLOCATION);
    unhonored += !allocation;
    count_budget();
    printf("later pressure: %zu resident after the first forward; an allocation of 12 pages then takes %zu\n", before,
           before - resident_pages());
    check(unhonored == before_unhonored && over_budget == before_over, "room asked for after the pins are released is given, within the budget");
    give_back();
    end();
}

/* The library is still short when the pins are released: other memory grew meanwhile. */
static void check_deficit_at_unpin(void) {
    const Shape shape = {.name = "short at unpin"};
    Forward forward = {0};
    int64_t headroom = get_simple_vram_headroom();

    begin(&shape);
    run_to_allocation(&shape, &forward, true);
    ask_inside_block(&shape, &forward);
    set_simple_vram_headroom(headroom + 2 * (int64_t)PAGE);
    release_pins(&shape, &forward);
    printf("short at unpin: 2 pages short when the pins are released, which gives up %d\n", forward.at_unpin);
    check(get_total_vram_usage(ctx) + (uint64_t)get_simple_vram_headroom() <= CAPACITY,
          "pins released while the library is short leave it within its budget");
    set_simple_vram_headroom(headroom);
    give_back();
    end();
}

/* The owner lowers the watermark itself while pages above it are pinned. */
static void check_lowered_by_owner(void) {
    const Shape shape = {.name = "lowered by the owner"};
    Forward forward = {0};

    begin(&shape);
    run_to_allocation(&shape, &forward, true);
    check(vbar_set_watermark(ctx, vbar, 9 * PAGE) && resident_pages() == 9 + (AFTER_BLOCKS - SECOND_BLOCK),
          "a watermark the owner lowers keeps only the pinned pages above it");
    release_block(1);
    check(resident_pages() == 9 && vbar_get_watermark(ctx, vbar) == 9, "and they go when their pins are released");
    end();
}

int main(int argc, char **argv) {
    const Shape shapes[] = {
        {.name = "second block pinned"},
        {.name = "both blocks pinned, first released first", .first_block_held = true},
        {.name = "both blocks pinned, second released first", .first_block_held = true, .second_block_first = true},
        {.name = "second block pinned, pages registered", .writable = true},
        {.name = "second block pinned, more pages short than it pins", .pages_asked = 13},
        {.name = "second block pinned, room for another model's pages", .asked_by_fault = true},
        {.name = "second block pinned for good", .never_released = true},
    };
    bool strict = argc > 1 && !strcmp(argv[1], "strict");

    if (!start() || !(ctx = get_devctx(0))) {
        check(false, "the library starts");
        return failures;
    }
    current_device = 0;
    /* What the library makes room for then depends on its own count alone. */
    driver_reports_free = CAPACITY;

    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
        compare(&shapes[i], strict);
    }
    check(!unhonored, "every allocation got its room");
    check(!over_budget, "the library stayed within its budget");
    check(!faults_failed, "no fault failed");
    check(!saved_wrongly, "every registered page that went was saved first");
    check_later_pressure();
    check_deficit_at_unpin();
    check_lowered_by_owner();
    check(!driver_misuse && !get_total_vram_usage(ctx), "nothing is left mapped or counted");
    cleanup();
    return failures;
}
