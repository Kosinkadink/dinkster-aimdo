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
 * before the room is asked for, which no caller may do: it shows what the
 * pages cost when nothing is in the way. A shape must end where its reference
 * does, with nothing more given up or brought back.
 *
 * Prints PASS or FAIL per check; the exit code is the number of failures.
 */
#include "driver.h"

int64_t get_simple_vram_headroom(void);
void set_simple_vram_headroom(int64_t bytes);
size_t vbar_get_watermark(void *devctx, void *vbar);

#define VBAR_PAGES 22
/* Two pages the forward uses first, at the top of the model. */
#define TOP 20
/* The blocks share a page, as two layers do whose weights meet inside one. */
#define FIRST_BLOCK 3
#define SECOND_BLOCK 11
#define AFTER_BLOCKS 19
/* A page no forward uses, between the blocks and the top. */
#define UNUSED (1u << AFTER_BLOCKS)
#define PAGES_ASKED 7
/* Asked for once a forward is over, in the check of later pressure. */
#define LATER_ALLOCATION (12 * PAGE)
#define FORWARDS 4

#define ABOVE_WATERMARK 1

typedef struct {
    const char *name;
    /* The first block's pins outlive what the second block asks for. */
    bool first_block_held;
    /* Of the two releases, the second block's comes first. */
    bool second_block_first;
    /* The reference: nothing is pinned when the room is asked for. */
    bool released_before;
    /* The second block's pins are never released, as those of a captured graph are not. */
    bool never_released;
    /* Every resident page holds the only copy of a tensor, registered with the library. */
    bool writable;
    /* The room is for another model's pages, faulted inside the block, not for an allocation. */
    bool asked_by_fault;
    /* Pages asked for, when not PAGES_ASKED, and pages asked for again before anything is released. */
    size_t pages_asked;
    size_t pages_asked_again;
    /* More pages no forward uses. */
    unsigned unused;
    /* Before the pins are released, ranges that hold none are: one below the watermark, one above. */
    bool stray_unpins;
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
static CUdeviceptr allocation[2];
static bool held[2][VBAR_PAGES];
static bool registered[VBAR_PAGES];
static uint64_t saved_to[VBAR_PAGES];
static int callbacks;
/* The page whose callback fails, when set. */
static uint64_t callback_fails_at = UINT64_MAX;

static int unhonored;
static int over_budget;
static int faults_failed;
static int saved_wrongly;
static int moved_by_stray_unpin;

static bool callback(uint64_t offset, uint64_t size) {
    callbacks++;
    return offset != callback_fails_at;
}

static uint64_t *on_device(size_t page) {
    return (uint64_t *)(uintptr_t)(vbar_get(ctx, vbar) + page * PAGE);
}

static size_t resident_pages(void) {
    return vbar_loaded_size(ctx, vbar) / PAGE;
}

static uint8_t state_of(size_t page) {
    uint8_t pages[VBAR_PAGES];

    vbar_get_residency(ctx, vbar, pages, VBAR_PAGES);
    return pages[page];
}

static bool is_resident(size_t page) {
    return state_of(page) & 1;
}

static bool is_pinned(size_t page) {
    return state_of(page) & 2;
}

static bool within_budget(void) {
    return get_total_vram_usage(ctx) + (uint64_t)get_simple_vram_headroom() <= CAPACITY;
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
    over_budget += !within_budget();
    if (shape->writable && !registered[page]) {
        *on_device(page) = page + 1;
        saved_to[page] = 0;
        registered[page] = vbar_writeback_set(ctx, vbar, page * PAGE, PAGE, sizeof(uint64_t), &saved_to[page], 0, 0);
        faults_failed += !registered[page];
    }
    return true;
}

static bool used(const Shape *shape, size_t page) {
    return !((shape->unused | UNUSED) & (1u << page));
}

static void use_and_release(const Shape *shape, Forward *forward, size_t page) {
    if (used(shape, page) && use(shape, forward, page)) {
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

/* The forward up to what its second block asks for. */
static void run_to_asking(const Shape *shape, Forward *forward, bool first_forward) {
    use_and_release(shape, forward, TOP);
    use_and_release(shape, forward, TOP + 1);
    for (size_t page = 0; page < FIRST_BLOCK; page++) {
        use_and_release(shape, forward, page);
    }
    for (size_t page = FIRST_BLOCK; page <= SECOND_BLOCK; page++) {
        held[0][page] = used(shape, page) && use(shape, forward, page);
    }
    if (!shape->first_block_held) {
        release_block(0);
    }
    for (size_t page = SECOND_BLOCK; page < AFTER_BLOCKS && (first_forward || !shape->never_released); page++) {
        held[1][page] = used(shape, page) && use(shape, forward, page);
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
        allocation[0] = allocate(pages * PAGE);
        unhonored += !allocation[0];
    }
    if (shape->pages_asked_again) {
        allocation[1] = allocate(shape->pages_asked_again * PAGE);
        unhonored += !allocation[1];
    }
    over_budget += !within_budget();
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
    release(allocation[0]);
    release(allocation[1]);
    allocation[0] = allocation[1] = 0;
}

static void release_pins(const Shape *shape, Forward *forward) {
    size_t before = resident_pages();
    size_t watermark = vbar_get_watermark(ctx, vbar);

    callbacks = 0;
    if (shape->stray_unpins) {
        vbar_unpin(ctx, vbar, 0, PAGE);
        moved_by_stray_unpin += vbar_get_watermark(ctx, vbar) != watermark || resident_pages() != before;
        vbar_unpin(ctx, vbar, AFTER_BLOCKS * PAGE, PAGE);
    }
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

    run_to_asking(shape, &forward, first_forward);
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

static void compare(const Shape *shape) {
    Shape reference = *shape;
    Forward last, expected;
    int short_by = 0;
    bool same;
    char what[160];

    last = run_shape(shape, NULL);
    reference.name = "  the same with the pins released before the room is asked for";
    reference.released_before = true;
    reference.never_released = false;
    expected = run_shape(&reference, &short_by);
    printf("  %d pages short gave up %d more than the reference; watermark %zu against %zu; a later forward sends %d pages again against %d\n",
           short_by, (int)expected.resident - (int)last.resident, last.watermark, expected.watermark,
           last.brought_back + last.refused, expected.brought_back + expected.refused);
    same = last.resident == expected.resident && !last.brought_back && !last.for_room && !last.at_unpin;
    /* Pages pinned for good cannot be the ones given up, so only the count is the reference's. */
    if (!shape->never_released) {
        same = same && last.watermark == expected.watermark && last.refused == expected.refused;
    }
    snprintf(what, sizeof(what), "%s: ends with what the reference keeps, and settled", shape->name);
    check(same, what);
}

/* Room asked for again once the pins are gone is found among the pages that were kept. */
static void check_later_pressure(void) {
    const Shape shape = {.name = "later pressure"};
    size_t before;
    int before_unhonored = unhonored, before_over = over_budget;

    begin(&shape);
    run_forward(&shape, true);
    before = resident_pages();
    allocation[0] = allocate(LATER_ALLOCATION);
    unhonored += !allocation[0];
    over_budget += !within_budget();
    printf("later pressure: %zu resident after the first forward; an allocation of 12 pages then takes %zu\n", before,
           before - resident_pages());
    check(before - resident_pages() == 3 && unhonored == before_unhonored && over_budget == before_over,
          "room asked for after the pins are released comes from the pages that were kept");
    give_back();
    end();
}

/* The library is still short when the pins are released: other memory grew meanwhile. */
static Forward release_while_short(int64_t short_by, bool *in_budget) {
    const Shape shape = {.name = "short at unpin"};
    Forward forward = {0};
    int64_t headroom = get_simple_vram_headroom();

    begin(&shape);
    run_to_asking(&shape, &forward, true);
    ask_inside_block(&shape, &forward);
    set_simple_vram_headroom(headroom + short_by);
    release_pins(&shape, &forward);
    *in_budget = within_budget();
    set_simple_vram_headroom(headroom);
    give_back();
    end();
    return forward;
}

static void check_short_at_unpin(void) {
    bool in_budget;
    Forward forward = release_while_short((int64_t)(PAGE + PAGE / 2), &in_budget);

    printf("short at unpin: a page and a half short when the pins are released, which gives up %d\n", forward.at_unpin);
    check(in_budget && forward.at_unpin == 4 && forward.watermark == 15,
          "pins released while the library is short give up that much more, in whole pages");
    forward = release_while_short(9 * (int64_t)PAGE, &in_budget);
    check(forward.at_unpin == 8 && forward.watermark == 9, "and all of the pinned pages when it is short of more than those");
}

/* The owner lowers the watermark itself while pages above it are pinned. */
static void check_lowered_by_owner(void) {
    const Shape shape = {.name = "lowered by the owner"};
    Forward forward = {0};

    begin(&shape);
    run_to_asking(&shape, &forward, true);
    check(vbar_set_watermark(ctx, vbar, 9 * PAGE) && resident_pages() == 9 + (AFTER_BLOCKS - SECOND_BLOCK),
          "a watermark the owner lowers keeps only the pinned pages above it");
    release_block(1);
    check(resident_pages() == 9 && vbar_get_watermark(ctx, vbar) == 9, "and they go when their pins are released");
    end();
}

/* The owner's watermark is a ceiling for what is kept, whether it was set
 * before room was made past the pins or after.
 */
static void check_owner_ceiling(void) {
    const Shape shape = {.name = "the owner's ceiling"};
    Forward forward = {0};
    bool below = true;

    /* Set first: pages 15 to 18 are pinned above it, and room is then made past 11 to 14. */
    begin(&shape);
    run_to_asking(&shape, &forward, true);
    vbar_set_watermark(ctx, vbar, 15 * PAGE);
    ask_inside_block(&shape, &forward);
    below = below && vbar_get_watermark(ctx, vbar) == 9 && forward.for_room == 2;
    give_back();
    release_pins(&shape, &forward);
    check(below && forward.watermark == 13 && forward.resident == 11 && !is_resident(13) && !is_resident(18),
          "pages pinned above a watermark the owner set earn nothing back, and go");
    use_and_release(&shape, &forward, 9);
    use_and_release(&shape, &forward, 10);
    check(resident_pages() == 13 && vbar_get_watermark(ctx, vbar) == 13,
          "and the model ends where the room alone would have left it under that watermark");
    end();

    /* Set afterwards, below where the pins' release would have raised it to. */
    begin(&shape);
    run_to_asking(&shape, &forward, true);
    ask_inside_block(&shape, &forward);
    give_back();
    vbar_set_watermark(ctx, vbar, 12 * PAGE);
    release_pins(&shape, &forward);
    check(forward.watermark == 12 && forward.resident == 10 && is_resident(11) && !is_resident(12),
          "a watermark the owner sets after room was made is not raised by the release");
    end();

    /* Made first again by the owner: what earlier walks passed is forgotten. */
    begin(&shape);
    run_to_asking(&shape, &forward, true);
    ask_inside_block(&shape, &forward);
    give_back();
    vbar_prioritize(ctx, vbar, UINT64_MAX);
    release_block(1);
    allocation[0] = allocate(LATER_ALLOCATION);
    forward.watermark = vbar_get_watermark(ctx, vbar);
    give_back();
    vbar_unpin(ctx, vbar, AFTER_BLOCKS * PAGE, PAGE);
    check(forward.watermark == 14 && vbar_get_watermark(ctx, vbar) == 14, "nor is one the owner reset, by pages passed before the reset");
    end();
}

/* A model the owner tells to give up pages itself, past pinned ones. */
static void check_freed_by_owner(void) {
    const Shape shape = {.name = "freed by the owner"};
    Forward forward = {0};

    begin(&shape);
    run_to_asking(&shape, &forward, true);
    check(vbar_free_memory(ctx, vbar, 4 * PAGE) == (int64_t)(4 * PAGE) && vbar_get_watermark(ctx, vbar) == 9,
          "pages the owner frees are taken below the pinned ones");
    release_pins(&shape, &forward);
    check(forward.watermark == 17 && forward.resident == 15, "and the release gives up the top ones in their place");
    end();
}

/* A release whose callback fails part way: one multi-page unpin of the second
 * block, of which page 11 has another holder.
 */
static void check_failed_writeback(void) {
    const Shape shape = {.name = "failed writeback", .writable = true};
    Forward forward = {0};
    uint32_t signature[1];
    bool pins = true;

    begin(&shape);
    run_to_asking(&shape, &forward, true);
    vbar_fault(ctx, vbar, SECOND_BLOCK * PAGE, PAGE, signature);
    ask_inside_block(&shape, &forward);
    give_back();
    memset(held, 0, sizeof(held));

    callback_fails_at = 18 * PAGE;
    check(!vbar_unpin(ctx, vbar, SECOND_BLOCK * PAGE, (AFTER_BLOCKS - SECOND_BLOCK) * PAGE), "a release whose writeback fails says so");
    callback_fails_at = UINT64_MAX;
    for (size_t page = SECOND_BLOCK + 1; page < AFTER_BLOCKS; page++) {
        pins = pins && !is_pinned(page);
    }
    check(pins && is_pinned(SECOND_BLOCK), "it released each of its pins once: a page with another holder is still pinned");
    check(vbar_get_watermark(ctx, vbar) == 17 && !is_resident(17) && is_resident(18) && resident_pages() == 16,
          "and settled the watermark, with the page that was not saved still resident");
    check(vbar_unpin(ctx, vbar, 18 * PAGE, PAGE) && vbar_get_watermark(ctx, vbar) == 17 && resident_pages() == 15,
          "releasing that page again frees it and raises nothing a second time");
    check(vbar_unpin(ctx, vbar, SECOND_BLOCK * PAGE, PAGE) && is_resident(SECOND_BLOCK) && !is_pinned(SECOND_BLOCK),
          "and the other holder's release finds its page kept");
    count_saved();
    end();
}

/* Two models: the older one's pages are all pinned or too few, so the newer one gives up the rest. */
static void check_two_models(void) {
    uint32_t signature[1];
    void *older = vbar_allocate(ctx, 10 * PAGE, 0, NULL);
    void *newer = vbar_allocate(ctx, 11 * PAGE, 0, NULL);
    bool loaded = older && newer;

    for (size_t page = 0; loaded && page < 10; page++) {
        loaded = !vbar_fault(ctx, older, page * PAGE, PAGE, signature) && (page >= 2 || vbar_unpin(ctx, older, page * PAGE, PAGE));
    }
    for (size_t page = 0; loaded && page < 11; page++) {
        loaded = !vbar_fault(ctx, newer, page * PAGE, PAGE, signature) && vbar_unpin(ctx, newer, page * PAGE, PAGE);
    }
    allocation[0] = allocate(PAGES_ASKED * PAGE);
    check(loaded && allocation[0] && within_budget() && vbar_get_watermark(ctx, older) == 0 &&
          vbar_loaded_size(ctx, older) == 8 * PAGE && vbar_loaded_size(ctx, newer) == 9 * PAGE,
          "with the older model's pages pinned, the newer model gives up what the older could not");
    give_back();
    for (size_t page = 2; page < 10; page++) {
        vbar_unpin(ctx, older, page * PAGE, PAGE);
    }
    printf("two models: 4 pages short; the older ends with watermark %zu and %zu resident, the newer with %zu and %zu\n",
           vbar_get_watermark(ctx, older), (size_t)(vbar_loaded_size(ctx, older) / PAGE), vbar_get_watermark(ctx, newer),
           (size_t)(vbar_loaded_size(ctx, newer) / PAGE));
    check(vbar_get_watermark(ctx, older) == 8 && vbar_loaded_size(ctx, older) == 6 * PAGE &&
          vbar_get_watermark(ctx, newer) == 9 && vbar_loaded_size(ctx, newer) == 9 * PAGE,
          "the release keeps the older model's lower pages and leaves the newer model's watermark alone");
    for (size_t page = 0; loaded && page < 2; page++) {
        loaded = !vbar_fault(ctx, older, page * PAGE, PAGE, signature) && vbar_unpin(ctx, older, page * PAGE, PAGE);
    }
    check(loaded && (vbar_loaded_size(ctx, older) + vbar_loaded_size(ctx, newer)) / PAGE == 10 + 11 - 4 && within_budget(),
          "and between them the models are down by what the room cost");
    vbar_free(ctx, newer);
    vbar_free(ctx, older);
}

int main(void) {
    const Shape shapes[] = {
        {.name = "second block pinned"},
        {.name = "both blocks pinned, first released first", .first_block_held = true},
        {.name = "both blocks pinned, second released first", .first_block_held = true, .second_block_first = true},
        {.name = "second block pinned, pages registered", .writable = true},
        {.name = "second block pinned, more pages short than it pins", .pages_asked = 13},
        {.name = "second block pinned, room for another model's pages", .asked_by_fault = true},
        {.name = "second block pinned, room asked for twice", .pages_asked_again = 3},
        {.name = "second block pinned, an unused page among those taken below", .unused = 1u << 10},
        {.name = "second block pinned, an unused page inside it", .unused = 1u << 17, .pages_asked = 8},
        {.name = "second block pinned, ranges without pins released first", .stray_unpins = true},
        {.name = "second block pinned for good", .never_released = true},
        {.name = "second block pinned for good, first block pinned too", .never_released = true, .first_block_held = true},
    };

    if (!start() || !(ctx = get_devctx(0))) {
        check(false, "the library starts");
        return failures;
    }
    current_device = 0;
    /* What the library makes room for then depends on its own count alone. */
    driver_reports_free = CAPACITY;

    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
        compare(&shapes[i]);
    }
    check(!unhonored, "every allocation got its room");
    check(!over_budget, "the library stayed within its budget");
    check(!faults_failed, "no fault failed");
    check(!saved_wrongly, "every registered page that went was saved first");
    check(!moved_by_stray_unpin, "a release below the watermark changes nothing");
    check_later_pressure();
    check_short_at_unpin();
    check_lowered_by_owner();
    check_owner_ceiling();
    check_freed_by_owner();
    check_failed_writeback();
    check_two_models();
    check(!driver_misuse && !get_total_vram_usage(ctx), "nothing is left mapped or counted");
    cleanup();
    return failures;
}
