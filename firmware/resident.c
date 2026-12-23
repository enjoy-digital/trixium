/* SPDX-License-Identifier: BSD-2-Clause
 *
 * TriXium resident FP32 projections and descriptor list builder
 *
 * Two lists per projection group:
 *
 *   prepare:  FETCH src -> [4] per-block Q8 + e8 -> [3] raw int32 rotation + absmax
 *             -> [5] whole-vector Q8 + e8            (or [4] alone when not rotated)
 *   matvec:   [1] engine matvec per K-segment -> [2] int32 segment sum -> [8] FP32 restore
 *             -> STORE dst
 *
 * The scratchpad map below is the 27B hybrid's own. Regions the resident lists only use
 * transiently may overlap the legacy 27B regions (SP_X, SP_Y..SP_H, SP_FET), which other
 * hybrid ops (LM head, embeddings) keep using between lists; what must survive between a
 * prepare and its matvecs (the Q8 vector, its exponent) and across the forward (the sign
 * bits) sits where no legacy hybrid op writes: [0x32000, 0x3D000).
 *
 * This file is part of TriXium.
 *
 * Copyright (c) 2026 Enjoy-Digital <enjoy-digital.fr>
 *
 */

#include <stdio.h>
#include <string.h>

#include <generated/csr.h>
#include <generated/soc.h>
#include <generated/mem.h>

#include <system.h>

#include "resident.h"
#include "engine.h"
#include "model.h"
#include "perf.h"
#include "infer.h"
#include "seq.h"
#include "trixium_sequence.h"
#include "progs.h"
#include "static_memory.h"
#include "fastmath.h"

/* Parameters */
/*------------*/

#if defined(TRIXIUM_HAS_HADAMARD) && defined(TRIXIUM_HAS_ACTIVATION_QUANTIZE) && \
    defined(TRIXIUM_HAS_PROJECTION_RESTORE) && defined(HAS_INVD_CPU_DCACHE_RANGE) && \
    defined(HAS_FLUSH_CPU_DCACHE_RANGE) && defined(HAS_CLEAN_CPU_DCACHE_RANGE)
#define RESIDENT_BUILT 1
#else
#define RESIDENT_BUILT 0
#endif

// The hybrid lists' prefetch descriptors (desc_prefetch), off by default: console `prefetch
// hybrid on|off`. Defined in every build (the console refers to it).
int hybrid_pf_use = 0;

#define RS_Q8B   0x00000u  // Per-block Q8, [4] out / [3] in (transient, <= 17,408 B).
#define RS_Y     0x04800u  // int32 engine results, 96 KB: one chunk of <= 24,576 rows.
#define RS_F     0x1C800u  // FP32 src, then raw int32 rotation, then FP32 result (68 KB).
#define RS_XW    0x32000u  // Whole-vector Q8 (persists from prepare to its matvecs).
#define RS_E8    0x36400u  // Its exponent beat (int32 in lane 0).
#define RS_EXP   0x36440u  // Per-block e8 (int32 per block, <= 32 blocks).
#define RS_MAX   0x364C0u  // Per-block raw absmax.
#define RS_SIGN  0x3C000u  // Sign bits, 128 B per Hadamard block, all widths (persists).
#define RS_SIGN_END 0x3D000u   // = SP_DESC.
#define RS_SP_END   0x32000u   // RS_F's region ends where the persistent Q8 vector starts.

#define RS_ROWS_MAX  24576u    // int32 results per chunk that fit RS_Y.
#define RS_WIDTH_MAX 17408u    // FP32 source that fits RS_F (and Q8 that fits RS_Q8B/RS_XW).
#define RS_DESC0     0         // First descriptor slot: the hybrid path builds no other list.
#define RS_DESC_MAX  64u       // Slots used, of the 192 in SP_DESC.

// Unit 11 (SiLU-multiply). The FFN activation runs gate -> RS_F, up -> RS_Y (restored in
// place), SiLU in place over RS_F; its fixup bitmap lands in RS_Q8B, which only a prepare
// uses. The 1,025-beat table image is staged in RS_F once, at init.
#if defined(TRIXIUM_HAS_SILU)
#define SILU_BUILT RESIDENT_BUILT
#else
#define SILU_BUILT 0
#endif
#define RS_FIXMAP RS_Q8B

/* State */
/*-------*/

void resident_listprof_reset(void);
void resident_listcache_reset(void);
static uint8_t initialized;   // The window struct is not BSS: zero it once, here.

_Static_assert(sizeof(struct resident_state) <= 256, "resident_state window is 256 bytes");

struct resident_state *resident_state(void)
{
    struct resident_state *R = (struct resident_state *)TRIXIUM_RESIDENT_STATE_ADDR;
    if (!initialized) {
        memset(R, 0, sizeof *R);
        // The list state too: main_ram's static area is not .bss, and on a card it holds
        // whatever the last run (or the BIOS memtest) left - a stale `active` with a junk
        // name and invalidate spans hung the first run_list_wait (the sim's DRAM starts zero).
        memset((void *)TRIXIUM_RL_STATE_ADDR, 0, 1024);
        R->enabled = 1;
        R->silu_enabled = 1;
        initialized = 1;
    }
    return R;
}

void resident_stats_reset(void)
{
    struct resident_state *R = resident_state();
    R->prepare_cycles = R->matvec_cycles = 0;
    R->prepares = R->matvecs = R->fallbacks = 0;
    R->silu_cycles = 0;
    resident_listprof_reset();
    R->silu_lists = R->silu_fixups = 0;
    resident_listcache_reset();
}

void resident_enable(int on) { resident_state()->enabled = on ? 1 : 0; }
void resident_silu_enable(int on) { resident_state()->silu_enabled = on ? 1 : 0; }
void resident_mark_act(void) { resident_state()->act_resident = 1; }
void resident_keep_rsf(const void *dst) { resident_state()->keep_dst = dst; }

// Half-block descriptor flags (units 3/5) of the resident model.
static inline uint32_t had_flags(const struct resident_state *R) { return R->half ? BNS_SEQ_HAD_HALF : 0; }
// The projections' transform: x' = H (s*x), or s*(H x) (HYB_ROT_POST: the unit's inverse mode).
static inline uint32_t rot_flags(const struct resident_state *R)
{
    return had_flags(R) | (R->rot_post ? 1u : 0u);
}
static inline uint32_t req_flags(const struct resident_state *R) { return R->half ? BNS_SEQ_REQ_HALF : 0; }

// Restore ABI 1.1: the unit sums two K-segment partials (bns_seq_desc_restore_sum).
static int restore_has_sum(void)
{
#if RESIDENT_BUILT
    static int has = -1;
    if (has < 0)
        has = (trixium_seq_projection_restore_abi_read() & 0xffff) >= 1;
    return has;
#else
    return 0;
#endif
}

int resident_available(void)
{
#if RESIDENT_BUILT
    // ABI majors 1; the requantizer (unit 5) needs activation_quantize minor >= 1.
    return (trixium_seq_hadamard_abi_read() >> 16) == 1 &&
           (trixium_seq_activation_quantize_abi_read() >> 16) == 1 &&
           (trixium_seq_activation_quantize_abi_read() & 0xffff) >= 1 &&
           (trixium_seq_projection_restore_abi_read() >> 16) == 1;
#else
    return 0;
#endif
}

int resident_active(void)
{
    struct resident_state *R = resident_state();
    return R->ready && R->enabled && !R->disabled;
}

#if RESIDENT_BUILT

/* Descriptors */
/*-------------*/

static inline uint32_t eng_addr(const void *p)
{
    return (uint32_t)((uintptr_t)p - MAIN_RAM_BASE + TRIXIUM_MEM_CPU_OFFSET);
}

// Descriptor slots: two banks of RS_DESC_MAX, so the CPU builds the next list while the
// sequencer runs the other (rl_post, resident.h). `RLS->bbase` is the bank being built.
// A list is built in main RAM (TRIXIUM_LIST_STAGE_ADDR, cached: ~2 cycles a word against
// ~20 for a scratchpad word over the CPU bus) at the slots it will occupy, and slot bbase
// holds a resident loader: an engine fetch of the staged descriptors into slots bbase+1..,
// run as the list's first descriptor (the sequencer reads each descriptor only when it
// reaches it, and a fetch's done waits for its scratchpad writes). Building a 30-descriptor
// list this way costs ~4k cycles instead of ~13k; the loader itself ~400.
#define STAGE ((volatile uint32_t *)TRIXIUM_LIST_STAGE_ADDR)   // [2*RS_DESC_MAX][16]
static void desc_words(uint32_t idx, const struct bns_seq_descriptor *d);
static void desc_engine(uint32_t idx, const struct engine_op *op);
static void desc_vec(uint32_t idx, uint16_t pc, const int32_t *args, int n);
static void desc_stop(uint32_t idx);

static void desc_fetch(uint32_t idx, uint32_t addr, uint32_t beats, uint32_t sp_dst)
{
    struct engine_op op = {0};
    op.kind = ENGINE_KIND_FETCH; op.wbase = addr; op.wlen = beats; op.dst = sp_dst;
    desc_engine(idx, &op);
}

static void desc_store(uint32_t idx, uint32_t addr, uint32_t beats, uint32_t sp_src)
{
    struct engine_op op = {0};
    op.kind = ENGINE_KIND_STORE; op.wbase = addr; op.wlen = beats; op.xsrc = sp_src;
    desc_engine(idx, &op);
}

/* List Profile */
/*--------------*/

// Per-descriptor list profile (console `stats`): cycles from one completed descriptor to
// the next, accumulated per list name (the `what` pointer) and descriptor index (0 is the
// bank's loader: the fetch of the staged list, see STAGE). The
// completion poll reads the sequencer anyway; one timer read per poll is the cost. `build`
// is the CPU's time building the list (from its first descriptor to its start, the wait
// for a list still in flight excluded), `post` its time after the list ended (cache
// maintenance, fixups) until the caller moves on.
struct list_prof {
    const char *what;
    uint32_t calls, n;
    uint64_t cyc[RS_DESC_MAX];
    uint64_t build, post;
    uint32_t waits;     // starts that found the previous list still running (build hidden)
};
#define LISTPROF_N 16
#define LP ((struct list_prof *)TRIXIUM_LISTPROF_ADDR)

// The same intervals by descriptor kind (`unitprof`): the unit (word 0: 3 Hadamard, 4 quantize,
// 5 requantize, 8 restore, 11 SiLU, 12 norm, 13 conv/add, 14 softmax), or 16 + the engine op's
// kind (word 1: 16 ternary matvec, 18 fetch, 19 store, 21 DeltaNet stream, 22 attention);
// 31: the bank's loader (descriptor 0). A posted list's descriptors are seen only when the CPU
// polls, so an interval may hold several descriptors: it goes to the last one's kind.
#define UP ((uint64_t *)TRIXIUM_UNITPROF_ADDR)

static uint32_t up_kind(const volatile uint32_t *words, uint32_t d)
{
    if (!words || d == 0) return 31;
    const volatile uint32_t *w = words + (d - 1)*16;
    uint32_t k = w[0] & 0xff;
    if (k == 1) return 16 + (w[1] & 0xf);
    return k < 16 ? k : 15;
}

void resident_listprof_reset(void)
{
    memset(LP, 0, sizeof(struct list_prof)*LISTPROF_N);
    memset(UP, 0, 32*sizeof(uint64_t));
}

void resident_unitprof_print(uint32_t forwards)
{
    static const char *const names[32] = {
        [0] = "stop", [3] = "hadamard", [4] = "quantize", [5] = "requantize", [8] = "restore",
        [11] = "silu", [12] = "norm", [13] = "conv/add", [14] = "softmax", [15] = "other",
        [16] = "matvec", [17] = "matvec-q8", [18] = "fetch", [19] = "store", [21] = "dnstream",
        [22] = "attnstream", [23] = "prefetch", [31] = "loader"};
    if (!forwards) return;
    printf("unitprof (cycles/fwd):");
    for (int k = 0; k < 32; k++)
        if (UP[k])
            printf(" %s %lu", names[k] ? names[k] : "?", (unsigned long)(UP[k]/forwards));
    puts("");
}

void resident_listprof_print(uint32_t forwards)
{
    for (int i = 0; i < LISTPROF_N && LP[i].what; i++) {
        struct list_prof *p = &LP[i];
        if (!p->calls || !forwards) continue;
        uint64_t total = 0;
        for (uint32_t d = 0; d < p->n; d++) total += p->cyc[d];
        // waited: the share of starts that found the previous list still running - the
        // build (and the previous list's post) was hidden; the rest were on the critical path.
        printf("listprof %s: %lu calls/fwd, %lu cycles/call (build %lu, post %lu, waited %lu%%):",
               p->what, (unsigned long)(p->calls/forwards), (unsigned long)(total/p->calls),
               (unsigned long)(p->build/p->calls), (unsigned long)(p->post/p->calls),
               (unsigned long)(100u*p->waits/p->calls));
        for (uint32_t d = 0; d < p->n; d++)
            printf(" %lu", (unsigned long)(p->cyc[d]/p->calls));
        puts("");
    }
}

// The trace's list names: `TPL <slot> <name>` (software/lab/tprof.py).
void resident_listprof_names(void)
{
    for (int i = 0; i < LISTPROF_N && LP[i].what; i++)
        printf("TPL %d %s\n", i, LP[i].what);
}

static struct list_prof *listprof_slot(const char *what)
{
    for (int i = 0; i < LISTPROF_N; i++) {
        if (LP[i].what == what) return &LP[i];
        if (!LP[i].what) { LP[i].what = what; return &LP[i]; }
    }
    return 0;
}

/* List Run */
/*----------*/

// At most one list in flight (run_list_start .. run_list_wait) while the CPU builds the next
// one in the other descriptor bank: a list started with rl_post (or a posted resident_*
// call) runs on while the caller builds its successor, whose start first waits for it. A
// posted list's failure is reported by the next start or join. Between a post and that join
// the CPU may work on anything but the posted list's scratchpad regions and main-RAM
// buffers, and must not use the engine (resident_join() first). In the main_ram static
// window: the SRAM .bss is at its stack floor.
struct rl_state {
    // The list in flight.
    struct list_prof *prof;
    const char *what;
    uint32_t count, last_d, base, active;
    uint64_t last_t, end_t;
    const volatile uint32_t *words; // its descriptors 1.. (the staged build or the image)
    uint32_t ninv;                 // its stores' main-RAM spans, invalidated when it ends
    void *inv[16];
    uint32_t inv_bytes[16];
    // The list being built (rl_begin, or a resident_* call).
    uint32_t loaders;               // both banks' loaders are in their slots
    uint32_t bbase;                 // its bank's first slot
    uint64_t t0;                    // its build start (0: not timed)
    uint32_t n, nbinv, bad;
    void *binv[16];
    uint32_t binv_bytes[16];
    // The list image cache (below).
    struct rl_image *images;        // RLC_SLOTS images in the heap (0: none yet)
    struct rl_image *img;           // the list being built: its slot (0: not cached)
    uint32_t replay;                // ... is a replay: desc_* write nothing
    uint32_t key[4];
    uint32_t cmode;                 // 0 off, 1 on, 2 verify (build anyway, compare)
    uint32_t nslots;                // images allocated (RLC_SLOTS, or fewer in a small heap)
    uint32_t chits, crecords, cevict, cmism, cfall;
    uint32_t salt;                  // the names' fourth word (resident_listcache_salt)
};
#define RLS ((struct rl_state *)TRIXIUM_RL_STATE_ADDR)
_Static_assert(sizeof(struct rl_state) <= 1024, "rl_state window is 1 KB");

/* List Image Cache */
/*------------------*/

// A list whose descriptors do not change between two calls - the same layer, the same
// buffers, the same scratchpad state - is built once; later calls replay its image: the
// rl_*/desc_* calls run as before (cache maintenance, bookkeeping, the descriptor count) but
// write no descriptor, and the bank's loader fetches the image from main RAM instead of the
// staging area. Building is CPU time on the critical path when the previous list has ended
// (listprof's `waited`): ~1.6k cycles for a prepare, ~5-8k for a layer's projections.
// The caller names the list (cache_begin: everything its descriptors depend on - the layer,
// the entries, which buffers are present, whether RS_F already holds the source). A key
// that misses a dependency replays a wrong list: `listcache verify` builds every list anyway
// and compares it with its image (the simulation gate runs with it), and a replay whose
// descriptor count differs from the image's is dropped and the list declined (the caller's
// fallback). Keys are direct-mapped by hash; a collision evicts (a rebuild, nothing more).
#define RLC_DESCS 48                      // descriptors per image (the 27B's DeltaNet conv: ~39)
#define RLC_SLOTS 1024                    // 4-way sets by key hash (~165 names on the 2B);
                                          // a small heap (the simulation) gets 256 or 64
struct rl_image {
    uint32_t key[4];                      // key[0] zero: empty; key[3] the salt
    uint32_t count;                       // descriptors, the stop included
    uint32_t pad[11];                     // the words on their own cache lines
    uint32_t words[RLC_DESCS*16];         // the staged descriptors, clean in memory
};
_Static_assert(sizeof(struct rl_image) % 64 == 0, "list images are cache-line multiples");

static uint32_t rlc_hash(const uint32_t *k)
{
    uint32_t h = k[0]*0x9E3779B1u ^ k[1]*0x85EBCA6Bu ^ k[2]*0xC2B2AE35u;
    return (h ^ (h >> 16)) & (RLS->nslots - 1);
}

// Name the list being built (after build_begin/rl_begin): with the cache on and an image of
// this name, the build becomes a replay.
static void cache_begin(uint32_t a, uint32_t b, uint32_t c)
{
    struct rl_state *L = RLS;
    L->img = 0;
    L->replay = 0;
    if (!L->cmode || !a)
        return;
    if (!L->images) {
        uint8_t *p = 0;
        for (L->nslots = RLC_SLOTS; L->nslots >= 64 && !p; L->nslots /= 4)
            p = infer_halloc(sizeof(struct rl_image)*L->nslots + 64, 0);
        if (!p) {
            puts("resident: no heap for the list images - list cache off");
            L->cmode = 0;
            return;
        }
        L->nslots *= 4;                     // the loop's last division undone
        L->images = (struct rl_image *)(((uintptr_t)p + 63) & ~(uintptr_t)63);
        memset(L->images, 0, sizeof(struct rl_image)*L->nslots);
    }
    uint32_t d = L->salt;
    L->key[0] = a; L->key[1] = b; L->key[2] = c; L->key[3] = d;
    // The key's 4-way set: its image, or the way to fill (an empty one, else round-robin;
    // 2-way sets still evicted 3 names per forward on the 2B).
    struct rl_image *set = &L->images[rlc_hash(L->key) & ~3u], *img = 0;
    for (int w = 0; w < 4; w++)
        if (set[w].key[0] == a && set[w].key[1] == b && set[w].key[2] == c && set[w].key[3] == d)
            img = &set[w];
    for (int w = 0; w < 4 && !img; w++)
        if (!set[w].key[0])
            img = &set[w];
    if (!img) {
        img = &set[set[0].pad[0] & 3u];
        set[0].pad[0] = (set[0].pad[0] + 1u) & 3u;
    }
    L->img = img;
    if (L->cmode == 1 && img->key[0] == a && img->key[1] == b && img->key[2] == c && img->key[3] == d) {
        L->replay = 1;
        L->chits++;
    }
}

int rl_replaying(void) { return RLS->replay; }

void resident_listcache_mode(int mode)
{
    RLS->cmode = (uint32_t)mode;
    if (RLS->images && mode)               // every image rebuilt under the new mode
        memset(RLS->images, 0, sizeof(struct rl_image)*RLS->nslots);
}

void resident_listcache_reset(void)
{
    RLS->chits = RLS->crecords = RLS->cevict = RLS->cmism = RLS->cfall = 0;
}

// The path back on after a list failed on corrupt data (the read eye scan's bad tap offsets).
void resident_reenable(void)
{
    resident_state()->disabled = 0;
}

void resident_listcache_print(void)
{
    const struct rl_state *L = RLS;
    printf("listcache: %s (%lu images), %lu replays, %lu records, %lu evictions, %lu mismatches, %lu dropped\n",
           L->cmode == 2 ? "verify" : L->cmode ? "on" : "off", (unsigned long)(L->images ? L->nslots : 0),
           (unsigned long)L->chits,
           (unsigned long)L->crecords, (unsigned long)L->cevict, (unsigned long)L->cmism,
           (unsigned long)L->cfall);
}

// Start building a list: the bank the list in flight does not use.
static void build_begin(void)
{
    RLS->bbase = (RLS->active && RLS->base == 0) ? RS_DESC_MAX : 0;
    RLS->t0 = perf_now64();
    RLS->img = 0;
    RLS->replay = 0;
}

// A list the CPU waits for at once (init, self-tests): nothing in flight first.
static void build_sync(void)
{
    resident_join();
    build_begin();
}

// The staged copy of the list's descriptor idx: scratchpad slot bbase + 1 + idx once loaded.
static volatile uint32_t *stage_w(uint32_t idx)
{
    return STAGE + (RLS->bbase + 1 + idx)*16;
}

// A replay (list image cache) counts the descriptors and writes none.
static void desc_words(uint32_t idx, const struct bns_seq_descriptor *d)
{
    if (RLS->replay) return;
    volatile uint32_t *w = stage_w(idx);
    for (int i = 0; i < 16; i++) w[i] = d->word[i];
}

static void desc_engine(uint32_t idx, const struct engine_op *op)
{
    if (RLS->replay) return;
    seq_desc_engine_at(stage_w(idx), op);
}

static void desc_vec(uint32_t idx, uint16_t pc, const int32_t *args, int n)
{
    if (RLS->replay) return;
    seq_desc_vec_seed_at(stage_w(idx), pc, args, n, 0, 0);
}

static void desc_stop(uint32_t idx)
{
    if (RLS->replay) return;
    volatile uint32_t *w = stage_w(idx);
    for (int i = 0; i < 16; i++) w[i] = 0;   // all 16: the list's image is deterministic
}

// Bank `bbase`'s loader, in scratchpad slot bbase: fetches the staged slots bbase+1.. into
// place. wlen (word 5) is patched to the list's length at every start.
static void loader_write(uint32_t bbase)
{
    struct engine_op op = {0};
    op.kind  = ENGINE_KIND_FETCH;
    op.wbase = eng_addr((const void *)(STAGE + (bbase + 1)*16));
    op.dst   = SP_DESC + (bbase + 1)*64;
    seq_desc_engine(bbase, &op);
}

// Report the resident units' failures at once instead of after the sequencer's stall
// timeout: a failed unit parks the list busy until the engine reset. Waits for the list in
// flight (none: 0), then invalidates its stores.
// Whether run_list_wait's first poll found the list still running (the start that follows
// "waited": its build was hidden behind the list, listprof's `waits`).
static int rl_wait_busy;

static uint32_t rl_beats0[TRIXIUM_N_CHANNELS];  // `engdiag on`: the readers' counters at a list's start.

static int run_list_wait(void)
{
    struct rl_state *L = RLS;
    if (!L->active)
        return 0;
    L->active = 0;
    struct resident_state *R = resident_state();
    struct list_prof *prof = L->prof;
    const char *what = L->what;
    uint32_t count = L->count, last_d = L->last_d;
    uint64_t last_t = L->last_t;
    uint32_t spins = 0;
    for (;;) {
        uint32_t st = trixium_seq_status_read();
        if (spins == 0)
            rl_wait_busy = st & 1;
        if (prof) {
            uint32_t dc = st >> 8;
            if (dc != last_d && dc < RS_DESC_MAX) {
                uint64_t now = perf_now64();
                prof->cyc[last_d] += now - last_t;       // descriptor last_d (and any skipped)
                UP[up_kind(L->words, last_d)] += now - last_t;
                last_t = now; last_d = dc;
            }
        }
        if (!(st & 1)) {
            L->end_t = perf_now64();
            if (prof) {
                if (last_d < RS_DESC_MAX) {
                    prof->cyc[last_d] += L->end_t - last_t;
                    UP[up_kind(L->words, last_d)] += L->end_t - last_t;
                }
                prof->calls++;
                if (count > prof->n) prof->n = count;
            }
            break;
        }
        // One status read per spin; the units' error CSRs (six reads, ~70 cycles each) every 32
        // spins: a failed unit parks the list busy, so its error is still there a round later,
        // and a completed list is seen within one read instead of up to seven.
        if (++spins & 31u)
            continue;
        uint32_t eq = trixium_seq_activation_quantize_error_read(), eh = trixium_seq_hadamard_error_read(),
                 er = trixium_seq_projection_restore_error_read(), es = 0;
#if SILU_BUILT
        es = trixium_seq_silu_error_read();
#endif
#ifdef CSR_TRIXIUM_SEQ_NORM_ERROR_ADDR
        es |= trixium_seq_norm_error_read();
#endif
#ifdef CSR_TRIXIUM_SEQ_CONV_ERROR_ADDR
        es |= trixium_seq_conv_error_read();
#endif
        if ((eq | eh | er | es) || spins > 4000000u) {
            printf("resident: %s list failed at dcount %lu (quantize %08lx hadamard %08lx "
                   "restore %08lx silu/norm/conv %08lx eng %02lx)%s - engine soft reset, resident path off\n",
                   what, (unsigned long)(st >> 8), (unsigned long)eq, (unsigned long)eh,
                   (unsigned long)er, (unsigned long)es, (unsigned long)trixium_engine_csr_status_read(),
                   (eq | eh | er | es) ? "" : " [timeout]");
            // A timeout names the channel that fell behind: read beats delivered, AR and R
            // handshakes per channel (free-running counters), and the loader's state.
            if (!(eq | eh | er | es)) {
                printf("resident: loader %08lx, beats/ar/r per channel:", (unsigned long)trixium_loader_status_read());
                for (int c = 0; c < TRIXIUM_N_CHANNELS; c++) {
                    trixium_engine_csr_perf_chan_write(c);
                    printf(" ch%d=%lu/%lu/%lu", c, (unsigned long)(trixium_engine_csr_perf_beats_read() - rl_beats0[c]),
                           (unsigned long)trixium_engine_csr_perf_ar_read(), (unsigned long)trixium_engine_csr_perf_r_read());
                }
                printf("\n");
            }
            R->disabled = 1;
            engine_recover();
            return -1;
        }
    }
    for (uint32_t i = 0; i < L->ninv; i++)
        invd_cpu_dcache_range(L->inv[i], L->inv_bytes[i]);
    return 0;
}

// The CPU's work after the list ended (cache maintenance, fixups) until the caller resumes.
static void lp_post(void)
{
    struct rl_state *L = RLS;
    if (L->prof && L->end_t) L->prof->post += perf_now64() - L->end_t;
    L->end_t = 0;
}

// Start the list built in slots [bbase, bbase + count): first waits for the list still in
// flight (a posted one), then starts this one, which is in flight on return.
static int run_list_start(uint32_t count, const char *what)
{
    struct rl_state *L = RLS;
    struct resident_state *R = resident_state();
    struct list_prof *prof = listprof_slot(what);
    uint64_t now = perf_now64();
    if (prof && L->t0) prof->build += now - L->t0;
    L->t0 = 0;
    int waited = L->active;            // ... and still running at run_list_wait's first poll
    if (run_list_wait())
        return -1;
    waited = waited && rl_wait_busy;
    if (prof && waited) prof->waits++;
    lp_post();
    if (seq_wedged) {
        R->disabled = 1;
        return -1;
    }
    R->act_resident = 0;   // Every list may rewrite RS_F; resident_ffn_act re-arms it.
    R->rsf_src = 0;
    if (count + 1 > RS_DESC_MAX) {    // rl_room keeps rl_* lists short enough; resident_* are
        printf("resident: %s list of %lu descriptors does not fit its bank - resident path off\n",
               what, (unsigned long)count);
        R->disabled = 1;
        return -1;
    }
    if (!L->loaders) {
        loader_write(0);
        loader_write(RS_DESC_MAX);
        L->loaders = 1;
    }
    // The staged descriptors to memory for the loader (slot bbase: its source and length),
    // which is the list's descriptor 0 (listprof's and rl_wait_desc's counts include it) -
    // or the list's image (the cache), recorded here from the staged build.
    const volatile uint32_t *src = STAGE + (L->bbase + 1)*16;
    struct rl_image *img = L->img;
    L->img = 0;
    if (L->replay) {
        L->replay = 0;
        if (img->count != count || count > RLC_DESCS) {
            // The caller's inputs changed under a reused key: no list (the caller's fallback).
            printf("resident: %s list image of %lu descriptors, %lu counted - dropped\n",
                   what, (unsigned long)img->count, (unsigned long)count);
            memset(img->key, 0, sizeof img->key);
            L->cfall++;
            return -1;
        }
        src = img->words;
    } else {
        clean_cpu_dcache_range((void *)src, count*64);
        if (img && count <= RLC_DESCS) {
            if (img->key[0] == L->key[0] && img->key[1] == L->key[1] && img->key[2] == L->key[2] &&
                img->key[3] == L->key[3]) {
                // Verify: the same name built again must give the same list.
                uint32_t bad = img->count != count;
                for (uint32_t i = 0; !bad && i < count*16; i++)
                    bad |= img->words[i] != src[i];
                if (bad) {
                    L->cmism++;
                    printf("resident: %s list differs from its image (key %08lx %08lx %08lx)\n",
                           what, (unsigned long)L->key[0], (unsigned long)L->key[1],
                           (unsigned long)L->key[2]);
                }
            } else if (img->key[0]) {
                L->cevict++;
            }
            for (uint32_t i = 0; i < count*16; i++) img->words[i] = src[i];
            img->count = count;
            img->key[0] = L->key[0]; img->key[1] = L->key[1]; img->key[2] = L->key[2];
            img->key[3] = L->key[3];
            clean_cpu_dcache_range(img->words, count*64);
            L->crecords++;
        }
    }
    seq_patch(L->bbase, 4, eng_addr((const void *)src));
    seq_patch(L->bbase, 5, count*2);
    count++;
    L->prof = prof;
    L->what = what;
    L->words = src;
    L->count = count;
    L->last_d = 0;
    L->base = L->bbase;
    L->ninv = L->nbinv;
    for (uint32_t i = 0; i < L->nbinv; i++) { L->inv[i] = L->binv[i]; L->inv_bytes[i] = L->binv_bytes[i]; }
    L->nbinv = 0;
    L->active = 1;
    L->last_t = perf_now64();
    // The trace's list start: its listprof slot (the name, `tprof dump`'s TPL lines) and
    // whether the start waited for the previous list (its build was hidden).
    seq_list_tag = ((uint32_t)(prof ? prof - LP : LISTPROF_N - 1) << 17) | ((uint32_t)waited << 16);
    seq_list_start(L->base, count);
    return 0;
}

static int run_list(uint32_t count, const char *what)
{
    if (run_list_start(count, what))
        return -1;
    return run_list_wait();
}

int resident_join(void)
{
    uint64_t t = perf_now64();
    int rc = run_list_wait();
    lp_post();
    if (RLS->t0)                       // a list being built: the wait is not its build time
        RLS->t0 += perf_now64() - t;
    return rc;
}

/* Projections */
/*-------------*/

static int width_index(const struct bons_header *H, uint32_t width)
{
    const struct resident_state *R = resident_state();
    for (int i = 0; i < 4; i++)
        if (H->hadamard_widths[i] == width && R->sign_base[i])
            return i;
    return -1;
}

/* Embedding Rotation */
/*--------------------*/

// The rotated embedding rows of an image without the int16 table (infer_bfp.c
// embed_row_restore): out[k] = s*(H chunks[k]) per Hadamard block for nchunks int8 vectors of
// `width` - unit 3 in inverse mode, exact int32, the sign bits of the width's rotation already
// resident (resident_init). The caller splits a row into the chunks and recombines them
// exactly. chunks and out are 32-byte aligned main RAM buffers, out is valid on return.
// -1: no resident path or it failed (the caller restores on the CPU).
int resident_embed_rotate(const int8_t *chunks, uint32_t nchunks, uint32_t width, int32_t *out)
{
    struct resident_state *R = resident_state();
    const struct bons_header *H = model_header();
    int wi = resident_active() ? width_index(H, width) : -1;
    uint32_t B = H->hadamard_block;
    if (wi < 0 || !nchunks || width % B || nchunks*width > RS_F - RS_Q8B ||
        nchunks*width*4u > RS_F - RS_Y)
        return -1;
    uint32_t blocks = width/B;
    rl_begin_keyed(0x0E000000u | nchunks << 16 | width/32u, (uint32_t)(uintptr_t)chunks,
                   (uint32_t)(uintptr_t)out);
    rl_fetch(chunks, nchunks*width, RS_Q8B);
    for (uint32_t k = 0; k < nchunks; k++) {   // (the per-block absmax is not used: RS_MAX each time)
        struct bns_seq_descriptor d;
        bns_seq_desc_hadamard(&d, RS_Q8B + k*width, R->sign_base[wi], RS_Y + k*width*4u,
                              RS_MAX, blocks, 1u | had_flags(R));
        rl_desc(&d);
    }
    rl_store(out, nchunks*width*4u, RS_Y);
    return rl_run("embedding rotate");
}

int resident_init(void)
{
    struct resident_state *R = resident_state();
    const struct bons_header *H = model_header();
    R->n_ch = (uint8_t)H->n_channels;
    R->ready = R->disabled = 0;
    RLS->loaders = 0;                  // the slots may hold another model's lists
    if (!initialized || !RLS->cmode) RLS->cmode = 1;
    // Another model's images sit in the previous load's heap, which infer_init reset and this
    // load reuses for its own buffers: forget them (cache_begin allocates afresh), never write
    // into them (a reload without a reboot once replayed and recorded images over live data:
    // a unit error on the first list, the engine wedged).
    RLS->images = 0;
    RLS->nslots = 0;
    memset(R->sign_base, 0, sizeof R->sign_base);
    if (!resident_available())
        return -1;
    int B = H->hadamard_block;
    // Half blocks (the Bonsai 2 2B/4B's 512 on the 1,024 unit): Hadamard ABI >= 1.1 and the
    // 512-block requantize (activation_quantize >= 1.2).
    R->rot_post = (H->hyb_flags & HYB_ROT_POST) != 0;
    R->half = 2*B == (int)TRIXIUM_HADAMARD_BLOCK &&
              (trixium_seq_hadamard_abi_read() & 0xffff) >= 1 &&
              (trixium_seq_activation_quantize_abi_read() & 0xffff) >= 2;
    if (B != (int)TRIXIUM_HADAMARD_BLOCK && !R->half) {
        printf("resident: image block %d, hardware %d - off\n", B, (int)TRIXIUM_HADAMARD_BLOCK);
        return -1;
    }
    // The dense rotation tensors of the image are H*diag(sign) (+-1, scale 1/32): row 0 of
    // the Sylvester matrix is all +1, so its codes are sign+1: 2 for +1, 0 for negate. Read
    // that row (channel 0's first row of every block tensor) once, keep the packed sign
    // bits resident, and the integer FWHT of unit 3 reproduces the dense rotation exactly.
    // HYB_ROT_POST: the tensors are diag(sign)*H, the signs their column 0 (row i's first code):
    // each channel's rows of a block in one fetch.
    uint32_t off = RS_SIGN;
    for (int wi = 0; wi < 4; wi++) {
        uint32_t width = H->hadamard_widths[wi];
        if (!width || width % (uint32_t)B)
            continue;
        if (off + (width/(uint32_t)B)*((uint32_t)B/8) > RS_SIGN_END) {
            printf("resident: no room for the %lu-wide sign bits - off\n", (unsigned long)width);
            return -1;
        }
        R->sign_base[wi] = off;
        for (uint32_t b = 0; b < width/(uint32_t)B; b++) {
            const struct bons_entry *e = model_entry(ROLE_HADAMARD, HADAMARD_LAYER(wi, (int)b));
            if (!e || e->kind != KIND_TERNARY || e->cols != (uint32_t)B) {
                printf("resident: rotation tensor %d/%lu missing - off\n", wi, (unsigned long)b);
                return -1;
            }
            uint32_t rb = bons_row_beats(e->cols, e->kind, e->group);
            uint32_t sb = bons_scale_beats(e->cols, e->group);
            if (R->rot_post) {
                uint32_t rpc = e->rows/R->n_ch, w = 0;
                volatile uint32_t *signs = (volatile uint32_t *)(SCRATCHPAD_BASE + off);
                for (uint32_t i = 0; i < (uint32_t)B; i++) {
                    if (i % rpc == 0)
                        engine_fetch((uint8_t)(i/rpc), TRIXIUM_CHAN_WEIGHT_BASE + e->chan_base_beats*32,
                                     rpc*rb, RS_Y);
                    uint32_t code = *(const volatile uint32_t *)(SCRATCHPAD_BASE + RS_Y +
                                                                 (i % rpc*rb + sb)*32) & 3u;
                    w |= (uint32_t)(code == 0) << (i & 31);
                    if ((i & 31) == 31) { signs[i/32] = w; w = 0; }
                }
                off += (uint32_t)B/8;
                continue;
            }
            engine_fetch(0, TRIXIUM_CHAN_WEIGHT_BASE + e->chan_base_beats*32, rb, RS_Y);
            const volatile uint32_t *codes = (const volatile uint32_t *)(SCRATCHPAD_BASE + RS_Y + sb*32);
            volatile uint32_t *signs = (volatile uint32_t *)(SCRATCHPAD_BASE + off);
            for (int j = 0; j < B; j += 32) {
                // 32 codes = two words of sixteen 2-bit codes; code 0 (weight -1) negates.
                uint32_t word = 0, lo = codes[j/16], hi = codes[j/16 + 1];
                for (int k = 0; k < 16; k++) {
                    if (((lo >> (2*k)) & 3u) == 0) word |= 1u << k;
                    if (((hi >> (2*k)) & 3u) == 0) word |= 1u << (16 + k);
                }
                signs[j/32] = word;
            }
            off += (uint32_t)B/8;   // Back to back: the unit reads block b's at b*B/8.
        }
    }
    R->ready = 1;
    return 0;
}

int resident_prepare(const float *src, uint32_t width, int rotate)
{
    struct resident_state *R = resident_state();
    const struct bons_header *H = model_header();
    if (!resident_active() || width > RS_WIDTH_MAX || width % 32 || ((uintptr_t)src & 31) ||
        (!src && !R->act_resident)) {
        R->fallbacks++;
        resident_join();               // the caller's fallback may use the engine
        return -1;
    }
    int wi = -1;
    uint32_t B = (uint32_t)H->hadamard_block;
    if (rotate) {
        wi = width_index(H, width);
        if (wi < 0 || width/B > 32) {
            R->fallbacks++;
            resident_join();
            return -1;
        }
    }
    uint64_t t0 = perf_now64();
    build_begin();
    int fetch = src && src != R->rsf_src;
    // The list's name: the source and whether it is fetched, the width and the rotation.
    cache_begin(0x01000000u | (width/32u) << 8 | (uint32_t)rotate << 1 | (uint32_t)fetch,
                (uint32_t)(uintptr_t)src, 0);
    struct bns_seq_descriptor d;
    uint32_t n = 0;
    if (fetch) {
        // The CPU wrote src through its write-back L1: make it visible to the engine's
        // FETCH. Clean, not flush: a clean line cannot clobber what the engine reads back.
        clean_cpu_dcache_range((void *)src, width*4);
        desc_fetch(n++, eng_addr(src), width*4/32, RS_F);
    }
    // src == rsf_src: the list that produced src left it in RS_F (resident_rsf_set).
    // src == NULL: the FP32 source is already in RS_F (resident_ffn_act) - consumed here.
    R->act_resident = 0;
    if (RLS->replay) {
        n += rotate ? 3u : 1u;
    } else if (rotate) {
        // unit 4's `elements` is PER BLOCK (gateware: total = elements*blocks), so the
        // rotated form asks for width/B independent 1,024-element exponents, one per
        // Hadamard block. Passing the whole width here quantizes width*blocks elements
        // with the wrong block boundaries and reads past the vector.
        uint32_t blocks = width/B;
        bns_seq_desc_quantize(&d, RS_F, RS_Q8B, RS_EXP, B, blocks);          desc_words(n++, &d);
        bns_seq_desc_hadamard(&d, RS_Q8B, R->sign_base[wi], RS_F, RS_MAX, blocks, rot_flags(R)); desc_words(n++, &d);
        bns_seq_desc_requantize(&d, RS_F, RS_XW, RS_EXP, RS_MAX, RS_E8, blocks | req_flags(R)); desc_words(n++, &d);
    } else {
        bns_seq_desc_quantize(&d, RS_F, RS_XW, RS_E8, width, 1);              desc_words(n++, &d);
    }
    desc_stop(n++);
    // Posted: only lists consume the prepared vector, and the next one waits for this.
    int rc = run_list_start(n, "prepare");
    R->prepare_cycles += perf_now64() - t0;
    R->prepares++;
    return rc;
}

// Descriptors for dst_sp = FP32(e * resident Q8): engine matvec per K-segment, int32
// segment sum, restore into dst_sp (RS_F, or RS_Y in place). Appends at *n; -1 = the
// tensor or its results do not fit the resident map (nothing is run).
static int build_matvec_rows(uint32_t *n, const struct bons_entry *e, uint32_t row0,
                             uint32_t rows, uint32_t ystage, uint32_t dst_sp);
static int build_matvec_at(uint32_t *n, const struct bons_entry *e, uint32_t ystage, uint32_t dst_sp)
{
    return e ? build_matvec_rows(n, e, 0, e->rows, ystage, dst_sp) : -1;
}
static int build_matvec(uint32_t *n, const struct bons_entry *e, uint32_t dst_sp)
{
    return build_matvec_at(n, e, RS_Y, dst_sp);
}

// The engine op of K-segment `seg` of a matvec's rows [row0, row0 + rows) (rpc per channel,
// x at RS_XW + xoff, results at dst): the matvec's, or its weight reads alone with the kind
// set to ENGINE_KIND_PREFETCH (desc_prefetch).
static void matvec_seg_op(struct engine_op *op, const struct bons_entry *seg, uint32_t row0,
                          uint32_t rpc, uint32_t xoff, uint32_t dst)
{
    struct resident_state *R = resident_state();
    uint32_t rb = bons_row_beats(seg->cols, seg->kind, seg->group);
    *op = (struct engine_op){0};
    op->kind   = (seg->kind == KIND_Q8) ? ENGINE_KIND_Q8 : ENGINE_KIND_TERNARY;
    op->rows   = rpc;
    op->cols   = seg->cols;
    op->wbase  = TRIXIUM_CHAN_WEIGHT_BASE + (seg->chan_base_beats + (row0/(uint32_t)R->n_ch)*rb)*32;
    op->wlen   = rpc*rb;
    op->sbeats = bons_scale_beats(seg->cols, seg->group);
    op->cbeats = bons_code_beats(seg->cols, seg->kind);
    op->pk     = (seg->kind == KIND_TERNARY5);
    op->bias   = seg->bias;
    op->rshift = seg->rshift;
    op->xsrc   = RS_XW + xoff;
    op->dst    = dst;
}
// The weight reads of e's first K-segment (rows [row0, row0 + rows)) issued now (engine op 7,
// TRIXIUM_HAS_PREFETCH): the beats wait in the readers' FIFOs (TRIXIUM_READER_FIFO_DEPTH per
// channel) while the list's units work, and the matvec that follows starts on buffered beats.
// That matvec must be the list's next engine read op (unit descriptors and STOREs may sit in
// between, never a FETCH: the engine's pf_mismatch); as every list begins with the loader's
// FETCH, a prefetch and its matvec always share a list. A list that declines never runs, so
// its prefetch is never issued. Nothing is emitted for an entry the matvec builder would
// refuse, without the hardware, or with the prefetch off (engine_pf_use: part of the list's
// name, so `prefetch on|off` images differ).
// The hybrid lists' prefetch is opt-in (`prefetch hybrid on`, hybrid_pf_use below the build
// guards: the console names it in every build): measured on the YPCB's 2B (hyb9, 2026-10-19) it
// cost 0.3% - the engine is datapath-bound there (one 128-trit pipe beat per clock; a trit5
// memory beat carries 32/26 of one, so memory runs at 0.81 beats per clock with slack), and
// beats buffered ahead do not shorten a matvec. It pays once the pipe outruns the memory (a
// wider pipe, or a faster engine clock).
static inline int pf_on(void) { return engine_pf_use && hybrid_pf_use; }
static void desc_prefetch(uint32_t *n, const struct bons_entry *e, uint32_t row0, uint32_t rows)
{
#ifdef TRIXIUM_HAS_PREFETCH
    struct resident_state *R = resident_state();
    if (!pf_on() || !e || !rows || rows % (uint32_t)R->n_ch || row0 % (uint32_t)R->n_ch ||
        row0 + rows > e->rows ||
        (e->kind != KIND_TERNARY && e->kind != KIND_TERNARY5 && e->kind != KIND_Q8))
        return;
    int nseg = (e->flags & FLAG_KSEG) ? model_entry_nkseg(e) : 1;
    if (nseg < 1 || nseg > 4)
        return;
    if (RLS->replay) {
        (*n)++;
        return;
    }
    const struct bons_entry *seg = nseg > 1 ? model_entry_kseg(e, 0) : e;
    struct engine_op op;
    matvec_seg_op(&op, seg, row0, rows/(uint32_t)R->n_ch, 0, RS_Y);
    op.kind = ENGINE_KIND_PREFETCH;
    desc_engine((*n)++, &op);
#else
    (void)n; (void)e; (void)row0; (void)rows;
#endif
}
// Local rows [row0/n_ch, (row0 + rows)/n_ch) of every channel's block of e (the image shards
// rows in blocks - layout.shard_rows - so the result is channel-major, see resident.h).
// ystage: where the int32 segment partials go (RS_Y, or another region the caller keeps
// clear of RS_F and the persistent map); dst_sp: RS_F, or ystage itself (restore in place).
static int build_matvec_rows(uint32_t *n, const struct bons_entry *e, uint32_t row0,
                             uint32_t rows, uint32_t ystage, uint32_t dst_sp)
{
    struct resident_state *R = resident_state();
    if (!e || rows % 8 || rows > RS_ROWS_MAX || rows % (uint32_t)R->n_ch || row0 % (uint32_t)R->n_ch ||
        row0 + rows > e->rows || (e->kind != KIND_TERNARY && e->kind != KIND_TERNARY5 && e->kind != KIND_Q8))
        return -1;
    int nseg = (e->flags & FLAG_KSEG) ? model_entry_nkseg(e) : 1;
    if (nseg < 1 || nseg > 4)
        return -1;
    // Two segments: the restore sums them (ABI 1.1), one descriptor and no vector unit;
    // more: a vector program per extra segment.
    int rsum = nseg == 2 && restore_has_sum();
#ifndef CSR_TRIXIUM_VECUNIT_PROG_ADDR
    if (nseg > 1 && !rsum)
        return -1;
#endif
    if (RLS->replay) {                           // A replay: the image holds the descriptors.
        *n += 2u*(uint32_t)nseg - (uint32_t)rsum;
        return 0;
    }
    uint32_t ystride = ((rows*4 + 31) & ~31u);   // One int32 result stream per segment.
    if (ystage % 32 || ystage + (uint64_t)nseg*ystride > RS_F)   // The partials fit below RS_F,
        return -1;
    if (dst_sp == RS_F ? rows*4 > RS_SP_END - RS_F : dst_sp != ystage)   // the result its region,
        return -1;
    if (*n + 2u*(uint32_t)nseg > RS_DESC_MAX - 1u)                       // and the list its slots.
        return -1;
    uint32_t rpc = rows/(uint32_t)R->n_ch;
    uint32_t xoff = 0;
    for (int k = 0; k < nseg; k++) {
        const struct bons_entry *seg = nseg > 1 ? model_entry_kseg(e, k) : e;
        struct engine_op op;
        matvec_seg_op(&op, seg, row0, rpc, xoff, ystage + (uint32_t)k*ystride);
        desc_engine((*n)++, &op);
        if (k && !rsum) {
            // Wrapping int32 sum of the segment partials, as the fused path's reduce_acc.
            int32_t a[4] = {(int32_t)ystage, (int32_t)(ystage + (uint32_t)k*ystride),
                            (int32_t)ystage, (int32_t)((rows + 7)/8)};
            desc_vec((*n)++, PROG_REDUCE_ACC, a, 4);
        }
        xoff += seg->cols;
    }
    struct bns_seq_descriptor d;
    int32_t adj = (int32_t)e->rshift - (int32_t)e->bias;
    if (rsum ? bns_seq_desc_restore_sum(&d, ystage, ystage + ystride, dst_sp, RS_E8, rows, adj)
             : bns_seq_desc_restore(&d, ystage, dst_sp, RS_E8, rows, adj))
        return -1;
    desc_words((*n)++, &d);
    return 0;
}

// The destination is an ordinary hybrid buffer the CPU wrote on earlier forwards, so it
// can hold DIRTY lines. One evicted while the engine's STORE is in flight would overwrite
// the result in DDR, and the invalidate after the list would then expose the stale value -
// rare, data-dependent corruption. Clean AND invalidate before the store, so the CPU holds
// no copy of this span at all. (infer_float.c's i32_stage needs only the invalidate: nothing but
// the engine ever writes it.)
static void store_out(uint32_t *n, float *dst, uint32_t rows, uint32_t sp_src)
{
    flush_cpu_dcache_range(dst, rows*4);
    desc_store((*n)++, eng_addr(dst), (rows*4 + 31)/32, sp_src);
}

int resident_matvec(const struct bons_entry *e, float *dst)
{
    struct resident_state *R = resident_state();
    uint32_t n = 0;
    int keep = R->keep_dst == dst;
    R->keep_dst = 0;
    build_begin();
    cache_begin(0x02000000u | (uint32_t)keep, (uint32_t)(uintptr_t)e, (uint32_t)(uintptr_t)dst);
    if (!resident_active() || ((uintptr_t)dst & 31) || build_matvec(&n, e, RS_F)) {
        R->fallbacks++;
        resident_join();               // the caller's fallback may use the engine
        return -1;
    }
    uint64_t t0 = perf_now64();
    int rc;
    if (keep) {
        // The result stays in RS_F for the caller's next list: posted, no store.
        desc_stop(n++);
        rc = run_list_start(n, "matvec");
        if (!rc)
            R->rsf_src = dst;
    } else {
        store_out(&n, dst, e->rows, RS_F);
        desc_stop(n++);
        rc = run_list(n, "matvec");
        if (!rc) {
            invd_cpu_dcache_range(dst, e->rows*4);
            R->rsf_src = dst;             // the FP32 result stays in RS_F (natural order)
            lp_post();
        }
    }
    R->matvec_cycles += perf_now64() - t0;
    R->matvecs++;
    return rc;
}

int resident_prepare_matvec(const float *src, uint32_t width, int rotate, const struct bons_entry *e, float *dst)
{
    struct resident_state *R = resident_state();
    const struct bons_header *H = model_header();
    int keep = R->keep_dst == dst;
    R->keep_dst = 0;
    // width is e's K (the matvec consumes the whole prepared vector): the list's name carries
    // e, not the width.
    if (!resident_active() || !e || width != infer_matvec_cols(e) || width > RS_WIDTH_MAX || width % 32 ||
        ((uintptr_t)src & 31) || (!src && !R->act_resident) || ((uintptr_t)dst & 31)) {
        R->fallbacks++;
        resident_join();               // the caller's fallback may use the engine
        return -1;
    }
    int wi = -1;
    uint32_t B = (uint32_t)H->hadamard_block;
    if (rotate) {
        wi = width_index(H, width);
        if (wi < 0 || width/B > 32) {
            R->fallbacks++;
            resident_join();
            return -1;
        }
    }
    uint64_t t0 = perf_now64();
    build_begin();
    int fetch = src && src != R->rsf_src;
    // The list's name: the source's address (main RAM, 32-byte units: 24 bits cover it), the
    // entry (its two low bits free: keep, prefetch) and the destination (32-byte aligned: the
    // fetch and rotation bits) - every input of the descriptors.
    cache_begin(0x0C000000u | (src ? (uint32_t)(((uintptr_t)src - MAIN_RAM_BASE) >> 5) & 0xFFFFFFu : 0u),
                (uint32_t)(uintptr_t)e | (uint32_t)keep | (uint32_t)pf_on() << 1,
                (uint32_t)(uintptr_t)dst | (uint32_t)fetch | (uint32_t)rotate << 1);
    struct bns_seq_descriptor d;
    uint32_t n = 0;
    if (fetch) {
        clean_cpu_dcache_range((void *)src, width*4);
        desc_fetch(n++, eng_addr(src), width*4/32, RS_F);
    }
    desc_prefetch(&n, e, 0, e->rows);
    R->act_resident = 0;
    if (RLS->replay) {
        n += rotate ? 3u : 1u;
    } else if (rotate) {
        uint32_t blocks = width/B;
        bns_seq_desc_quantize(&d, RS_F, RS_Q8B, RS_EXP, B, blocks);          desc_words(n++, &d);
        bns_seq_desc_hadamard(&d, RS_Q8B, R->sign_base[wi], RS_F, RS_MAX, blocks, rot_flags(R)); desc_words(n++, &d);
        bns_seq_desc_requantize(&d, RS_F, RS_XW, RS_EXP, RS_MAX, RS_E8, blocks | req_flags(R)); desc_words(n++, &d);
    } else {
        bns_seq_desc_quantize(&d, RS_F, RS_XW, RS_E8, width, 1);              desc_words(n++, &d);
    }
    if (build_matvec(&n, e, RS_F)) {
        R->fallbacks++;
        resident_join();
        return -1;
    }
    int rc;
    if (keep) {
        desc_stop(n++);
        rc = run_list_start(n, "prepare+matvec");
        if (!rc)
            R->rsf_src = dst;
    } else {
        store_out(&n, dst, e->rows, RS_F);
        desc_stop(n++);
        rc = run_list(n, "prepare+matvec");
        if (!rc) {
            invd_cpu_dcache_range(dst, e->rows*4);
            R->rsf_src = dst;
            lp_post();
        }
    }
    R->matvec_cycles += perf_now64() - t0;
    R->prepares++;
    R->matvecs++;
    return rc;
}

/* List Builder */
/*--------------*/

// General lists (resident.h, "list builder"): hybrid.c composes whole-layer lists from
// these. Every main-RAM transfer does its own cache maintenance; stores are invalidated
// when the list ends.
void rl_begin(void)
{
    resident_state()->keep_dst = 0;
    RLS->n = RLS->nbinv = RLS->bad = 0;
    resident_state()->rsf_list = resident_state()->rsf_src;
    build_begin();
}

int rl_begin_keyed(uint32_t a, uint32_t b, uint32_t c)
{
    rl_begin();
    cache_begin(a, b, c);
    return RLS->replay;
}
void resident_rsf_set(const void *src) { resident_state()->rsf_src = src; }
// Whether `src` is the vector RS_F holds: during a build the list's view (rsf_list, lost once a
// descriptor may write RS_F), between lists the last list's result (rsf_src: what rl_begin will
// copy into rsf_list) - a list's name computed before its rl_begin_keyed sees the same answer
// as the build.
int rl_rsf_is(const void *src)
{
    const struct resident_state *R = resident_state();
    return src && (RLS->t0 ? R->rsf_list : R->rsf_src) == src;
}
// A descriptor that may write RS_F: the list no longer holds rsf_src there.
static void rl_rsf_lost(void) { resident_state()->rsf_list = 0; }

static int rl_room(uint32_t k)
{
    if (RLS->n + k + 2 > RS_DESC_MAX) RLS->bad = 1;   // + stop + the loader
    return !RLS->bad;
}

void rl_fetch(const void *src, uint32_t bytes, uint32_t sp)
{
    if (!rl_room(1) || ((uintptr_t)src & 31) || bytes % 32 || sp % 32) { RLS->bad = 1; return; }
    clean_cpu_dcache_range((void *)src, bytes);
    desc_fetch(RLS->n++, eng_addr(src), bytes/32, sp);
    if (sp < RS_SP_END && sp + bytes > RS_F) rl_rsf_lost();
}

void rl_fetch_raw(const void *src, uint32_t bytes, uint32_t sp)
{
    if (!rl_room(1) || ((uintptr_t)src & 31) || bytes % 32 || sp % 32) { RLS->bad = 1; return; }
    desc_fetch(RLS->n++, eng_addr(src), bytes/32, sp);
    if (sp < RS_SP_END && sp + bytes > RS_F) rl_rsf_lost();
}

void rl_store_raw(void *dst, uint32_t bytes, uint32_t sp)
{
    if (!rl_room(1) || ((uintptr_t)dst & 31) || bytes % 32 || sp % 32) { RLS->bad = 1; return; }
    desc_store(RLS->n++, eng_addr(dst), bytes/32, sp);
}

void rl_store(void *dst, uint32_t bytes, uint32_t sp)
{
    if (!rl_room(1) || ((uintptr_t)dst & 31) || bytes % 32 || sp % 32 || RLS->nbinv >= 16) { RLS->bad = 1; return; }
    flush_cpu_dcache_range(dst, bytes);
    desc_store(RLS->n++, eng_addr(dst), bytes/32, sp);
    RLS->binv[RLS->nbinv] = dst; RLS->binv_bytes[RLS->nbinv++] = bytes;
}

void rl_store_packets(void *dst, uint32_t packet_bytes, uint32_t packets, uint32_t dst_stride,
                      uint32_t sp, uint32_t sp_stride, void *inv, uint32_t inv_bytes)
{
    struct engine_op op = {0};
    if (!rl_room(1) || ((uintptr_t)dst & 31) || packet_bytes % 32 || dst_stride % 32 ||
        sp % 32 || sp_stride % 32 || packets < 1 || packets > 31 || sp_stride/32 > 255 ||
        dst_stride/32 >= (1u << 24) || (inv && RLS->nbinv >= 16)) { RLS->bad = 1; return; }
    if (inv)
        flush_cpu_dcache_range(inv, inv_bytes);
    op.kind = ENGINE_KIND_STORE; op.wbase = eng_addr(dst); op.wlen = packet_bytes/32;
    op.xsrc = sp; op.rep = (uint8_t)packets; op.dstride = dst_stride/32;
    op.sstride = (uint8_t)(sp_stride/32);
    desc_engine(RLS->n++, &op);
    if (inv) { RLS->binv[RLS->nbinv] = inv; RLS->binv_bytes[RLS->nbinv++] = inv_bytes; }
}

void rl_matvec(const struct bons_entry *e, uint32_t ystage, uint32_t dst_sp)
{
    if (!rl_room(9) || build_matvec_at(&RLS->n, e, ystage, dst_sp)) RLS->bad = 1;
    if (dst_sp == RS_F) rl_rsf_lost();   // partials stay below RS_F (build_matvec_rows)
}

void rl_matvec_beside(const struct bons_entry *e, uint32_t ystage, uint32_t dst_sp,
                      const struct bns_seq_descriptor *unit)
{
    if (!e || ((e->flags & FLAG_KSEG) && model_entry_nkseg(e) > 1)) {
        rl_matvec(e, ystage, dst_sp);
        rl_desc(unit);
        return;
    }
    // [engine, restore] as build_matvec_rows emits them for one segment; the unit goes between.
    uint32_t k = RLS->n;
    rl_matvec(e, ystage, dst_sp);
    if (RLS->bad || RLS->n != k + 2u)
        return;
    if (RLS->replay) {                   // the image holds the three descriptors
        RLS->n++;
        return;
    }
    uint32_t restore[16];
    for (int i = 0; i < 16; i++) restore[i] = stage_w(k + 1u)[i];
    stage_w(k)[0] |= 1u << 9;            // the engine op NOWAIT
    RLS->n = k + 1u;
    rl_desc_overlap(unit);               // the unit beside it (OVERLAP)
    if (!rl_room(1)) return;
    for (int i = 0; i < 16; i++) stage_w(RLS->n)[i] = restore[i];   // the restore waits for the op
    RLS->n++;
}

void rl_nowait(void)
{
    if (RLS->n && !RLS->replay)
        stage_w(RLS->n - 1)[0] = 1u | (1u << 9);
}

void rl_desc_overlap(const struct bns_seq_descriptor *d)
{
    struct bns_seq_descriptor o = *d;
    o.word[0] |= 1u << 9;
    rl_desc(&o);
}

void rl_matvec_rows(const struct bons_entry *e, uint32_t row0, uint32_t rows, uint32_t ystage,
                    uint32_t dst_sp)
{
    if (!rl_room(9) || build_matvec_rows(&RLS->n, e, row0, rows, ystage, dst_sp)) RLS->bad = 1;
    if (dst_sp == RS_F) rl_rsf_lost();
}

void rl_desc(const struct bns_seq_descriptor *d)
{
    if (!rl_room(1)) return;
    desc_words(RLS->n++, d);
    rl_rsf_lost();                        // any unit may write RS_F
}

void rl_engine(const struct engine_op *op)
{
    if (!rl_room(1)) return;
    desc_engine(RLS->n++, op);
    rl_rsf_lost();
}

static void rl_prepare_to(const float *src, uint32_t width, int rotate, uint32_t xw, uint32_t e8,
                          const struct bons_entry *pf, uint32_t pf_row0, uint32_t pf_rows);
void rl_prepare(const float *src, uint32_t width, int rotate)
{
    rl_prepare_to(src, width, rotate, RS_XW, RS_E8, 0, 0, 0);
}
void rl_prepare_pf(const float *src, uint32_t width, int rotate, const struct bons_entry *pf,
                   uint32_t pf_row0, uint32_t pf_rows)
{
    rl_prepare_to(src, width, rotate, RS_XW, RS_E8, pf, pf_row0, pf_rows);
}
void rl_prefetch(const struct bons_entry *e, uint32_t row0, uint32_t rows)
{
    if (!rl_room(1)) { RLS->bad = 1; return; }
    desc_prefetch(&RLS->n, e, row0, rows);
}

// rl_prepare with the Q8 vector at xw and its exponent beat at e8 (a batched op's slot b); pf:
// the matvec consuming the vector, its weights prefetched after the source's FETCH.
static void rl_prepare_to(const float *src, uint32_t width, int rotate, uint32_t xw, uint32_t e8,
                          const struct bons_entry *pf, uint32_t pf_row0, uint32_t pf_rows)
{
    struct resident_state *R = resident_state();
    const struct bons_header *H = model_header();
    uint32_t B = (uint32_t)H->hadamard_block;
    struct bns_seq_descriptor d;
    if (!rl_room(5) || width > RS_WIDTH_MAX || width % 32) { RLS->bad = 1; return; }
    const float *vec = src ? src : (const float *)R->rsf_list;
    if (src && src == R->rsf_list)
        src = 0;                          // already in RS_F: resident_rsf_set, nothing since
    if (src)
        rl_fetch(src, width*4, RS_F);
    if (pf)
        desc_prefetch(&RLS->n, pf, pf_row0, pf_rows);
    if (rotate) {
        int wi = width_index(H, width);
        if (wi < 0 || width/B > 32) { RLS->bad = 1; return; }
        uint32_t blocks = width/B;
        if (RLS->replay) {
            RLS->n += 3;
        } else {
            bns_seq_desc_quantize(&d, RS_F, RS_Q8B, RS_EXP, B, blocks);          desc_words(RLS->n++, &d);
            bns_seq_desc_hadamard(&d, RS_Q8B, R->sign_base[wi], RS_F, RS_MAX, blocks, rot_flags(R)); desc_words(RLS->n++, &d);
            bns_seq_desc_requantize(&d, RS_F, xw, RS_EXP, RS_MAX, e8, blocks | req_flags(R)); desc_words(RLS->n++, &d);
        }
        rl_rsf_lost();                    // the Hadamard wrote RS_F
    } else {
        if (RLS->replay) {
            RLS->n++;
        } else {
            bns_seq_desc_quantize(&d, RS_F, xw, e8, width, 1);              desc_words(RLS->n++, &d);
        }
        R->rsf_list = vec;                // a plain quantize leaves the source in RS_F
    }
}

/* Multi-row Matvec (batched prefill) */
/*------------------------------------*/

// The rotated (or plain) prepare of the FP32 vector at scratchpad src_sp into the Q8 slot xw
// and the exponent beat e8 (doc/plan-multirow.md 2.5): rl_prepare_to's descriptors with the
// quantize reading src_sp instead of RS_F. The Hadamard writes RS_F (width*4 bytes), so a second
// source above that span survives a first row's prepare.
void rl_prepare_sp(uint32_t src_sp, uint32_t width, int rotate, uint32_t xw, uint32_t e8)
{
    struct resident_state *R = resident_state();
    const struct bons_header *H = model_header();
    uint32_t B = (uint32_t)H->hadamard_block;
    struct bns_seq_descriptor d;
    if (!rl_room(3) || width > RS_WIDTH_MAX || width % 32 || src_sp % 32 || xw % 32 || e8 % 32) {
        RLS->bad = 1;
        return;
    }
    if (RLS->replay) {                    // the image holds the descriptors: nothing to encode
        RLS->n += rotate ? 3u : 1u;
        rl_rsf_lost();
        return;
    }
    if (rotate) {
        int wi = width_index(H, width);
        if (wi < 0 || width/B > 32) { RLS->bad = 1; return; }
        uint32_t blocks = width/B;
        bns_seq_desc_quantize(&d, src_sp, RS_Q8B, RS_EXP, B, blocks);          desc_words(RLS->n++, &d);
        bns_seq_desc_hadamard(&d, RS_Q8B, R->sign_base[wi], RS_F, RS_MAX, blocks, rot_flags(R)); desc_words(RLS->n++, &d);
        bns_seq_desc_requantize(&d, RS_F, xw, RS_EXP, RS_MAX, e8, blocks | req_flags(R)); desc_words(RLS->n++, &d);
    } else {
        bns_seq_desc_quantize(&d, src_sp, xw, e8, width, 1);                    desc_words(RLS->n++, &d);
    }
    rl_rsf_lost();
}

// One weight pass of e for two activation rows (the engine's nr = 1, TRIXIUM_MATVEC_ROWS >= 2):
// row r's Q8 at xw0 + r*xstride bytes, its int32 results at ystage + r*4*rows (channel-major as a
// single-row op's; the staging may reach into RS_F, up to the persistent Q8), each restored with
// its own exponent beat e8[r] into dst[r] (in place allowed). e: one K-segment,
// ternary (Q8 stays single-row in the engine), rows multiples of 8 and of the channels.
void rl_matvec2(const struct bons_entry *e, uint32_t xw0, uint32_t xstride, const uint32_t e8[2],
                uint32_t ystage, const uint32_t dst[2])
{
    rl_matvec2_rows(e, 0, e ? e->rows : 0, xw0, xstride, e8, ystage, dst, 3u);
}

// rl_matvec2 over the rows [row0, row0 + rows) of every channel's block (the LM head's chunks:
// channel-major as rl_matvec_rows), restoring only the rows in `restore` (bit r: row r; the
// others stay int32 at ystage + 4*r*rows for a later rl_restore_rows).
void rl_matvec2_rows(const struct bons_entry *e, uint32_t row0, uint32_t rows, uint32_t xw0,
                     uint32_t xstride, const uint32_t e8[2], uint32_t ystage, const uint32_t dst[2],
                     uint32_t restore)
{
#ifdef CSR_TRIXIUM_ENGINE_CSR_NR_ADDR
    struct resident_state *R = resident_state();
    uint32_t nres = (restore & 1u) + (restore >> 1 & 1u);
    if (!rl_room(1 + nres) || !e || (e->flags & FLAG_KSEG) ||
        (e->kind != KIND_TERNARY && e->kind != KIND_TERNARY5) || !rows ||
        rows % 8 || rows % (uint32_t)R->n_ch || row0 % (uint32_t)R->n_ch || row0 + rows > e->rows ||
        rows > 0xFFFFu || xstride % 32 ||
        xstride/32 > 0xFFFu || xw0 % 32 || ystage % 32 ||
        ystage + 2u*4u*rows > RS_SP_END || xw0 + xstride + e->cols > RS_E8) {
        RLS->bad = 1;
        return;
    }
    if (RLS->replay) {                    // the engine op and the restores are in the image
        RLS->n += 1 + nres;
        rl_rsf_lost();
        return;
    }
    struct engine_op op;
    matvec_seg_op(&op, e, row0, rows/(uint32_t)R->n_ch, 0, ystage);
    op.xsrc    = xw0;
    op.nr      = 1;
    op.xstride = (uint16_t)(xstride/32);
    op.qstride = (uint16_t)rows;                 // row r's results at dst + 4*r*qstride
    desc_engine(RLS->n++, &op);
    for (int r = 0; r < 2; r++) {
        if (!(restore >> r & 1u))
            continue;
        struct bns_seq_descriptor d;
        if (bns_seq_desc_restore(&d, ystage + 4u*rows*(uint32_t)r, dst[r], e8[r], rows,
                                 (int32_t)e->rshift - (int32_t)e->bias)) {
            RLS->bad = 1;
            return;
        }
        desc_words(RLS->n++, &d);
    }
    rl_rsf_lost();
#else
    (void)e; (void)row0; (void)rows; (void)xw0; (void)xstride; (void)e8; (void)ystage; (void)dst;
    (void)restore;
    RLS->bad = 1;
#endif
}

// The restore of `rows` int32 results of e at src into FP32 at dst with the exponent beat e8.
void rl_restore_rows(const struct bons_entry *e, uint32_t src, uint32_t dst, uint32_t e8, uint32_t rows)
{
    struct bns_seq_descriptor d;
    if (!rl_room(1) || !e) { RLS->bad = 1; return; }
    if (RLS->replay) {
        RLS->n++;
        rl_rsf_lost();
        return;
    }
    if (bns_seq_desc_restore(&d, src, dst, e8, rows, (int32_t)e->rshift - (int32_t)e->bias)) {
        RLS->bad = 1;
        return;
    }
    desc_words(RLS->n++, &d);
    rl_rsf_lost();
}

// The list image cache's fourth key word for the lists built from here on (0: none): the
// batched prefill's second row builds the same lists as the first on another residual slot.
void resident_listcache_salt(uint32_t salt) { RLS->salt = salt; }

int rl_run(const char *what)
{
    if (rl_start(what))
        return -1;
    return rl_wait();
}

int rl_start(const char *what)
{
    if (RLS->bad || !resident_active()) {
        resident_join();               // the caller's fallback may use the engine
        return -1;
    }
    if (engine_diag)
        for (int c = 0; c < TRIXIUM_N_CHANNELS; c++) {
            trixium_engine_csr_perf_chan_write(c);
            rl_beats0[c] = trixium_engine_csr_perf_beats_read();
        }
    desc_stop(RLS->n++);
    return run_list_start(RLS->n, what);
}

int rl_post(const char *what)
{
    return rl_start(what);
}

uint32_t rl_count(void) { return RLS->n; }

// The first k descriptors of the started list have completed (the sequencer's dcount, which
// counts the loader too; the serialized units advance it only once done), or the list
// stopped: 0; -1 on a timeout. Errors are rl_wait's to report.
int rl_wait_desc(uint32_t k)
{
    k++;
    for (uint32_t spins = 0; spins < 20000000u; spins++) {
        uint32_t st = trixium_seq_status_read();
        if (((st >> 8) & 0xFFFFu) >= k || !(st & 1))
            return 0;
    }
    return -1;
}

int rl_wait(void)
{
    return resident_join();
}

// A started list still running (one status read): lets the CPU's work between rl_start and
// rl_wait start the next list as soon as this one ends.
int rl_busy(void)
{
    return RLS->active && (trixium_seq_status_read() & 1);
}

/* SiLU Unit */
/*-----------*/

#if SILU_BUILT

// Recompute the lanes the unit flagged (they hold g): the firmware's own expression, into
// RS_F and, when given, the main-RAM copy.
static uint32_t silu_patch(uint32_t rows, float *act)
{
    struct resident_state *R = resident_state();
    const volatile uint32_t *bits = (const volatile uint32_t *)(SCRATCHPAD_BASE + RS_FIXMAP);
    volatile float *f = (volatile float *)(SCRATCHPAD_BASE + RS_F);
    const volatile float *m = (const volatile float *)(SCRATCHPAD_BASE + RS_Y);
    uint32_t patched = 0;
    for (uint32_t w = 0; w < (rows + 31)/32; w++) {
        uint32_t word = bits[w];
        while (word) {
            uint32_t i = 32*w + (uint32_t)__builtin_ctz(word);
            word &= word - 1;
            float r = m[i]*trixium_silu_lookup(f[i], R->silu_lut);
            f[i] = r;
            if (act) act[i] = r;
            patched++;
        }
    }
    return patched;
}

// The general form for list builders (resident.h): g at g_sp, m at m_sp (0: m = 1.0), the
// result at dst_sp with the unit's optional segment permutation, the bitmap at fixmap_sp.
uint32_t resident_silu_patch(uint32_t g_sp, uint32_t m_sp, uint32_t dst_sp, uint32_t fixmap_sp,
                             uint32_t n, uint32_t seg, uint32_t perm_a, uint32_t perm_b)
{
    struct resident_state *R = resident_state();
    const volatile uint32_t *bits = (const volatile uint32_t *)(SCRATCHPAD_BASE + fixmap_sp);
    const volatile float *g = (const volatile float *)(SCRATCHPAD_BASE + g_sp);
    const volatile float *m = (const volatile float *)(SCRATCHPAD_BASE + m_sp);
    volatile float *dst = (volatile float *)(SCRATCHPAD_BASE + dst_sp);
    uint32_t patched = 0;
    for (uint32_t w = 0; w < (n + 31)/32; w++) {
        uint32_t word = bits[w];
        while (word) {
            uint32_t i = 32*w + (uint32_t)__builtin_ctz(word);
            word &= word - 1;
            uint32_t o = i;
            if (perm_a > 1) {
                uint32_t sg = i/seg, within = i - sg*seg;
                o = ((sg % perm_a)*perm_b + sg/perm_a)*seg + within;
            }
            float mv = m_sp ? m[i] : 1.0f;
            dst[o] = mv*trixium_silu_lookup(g[i], R->silu_lut);
            patched++;
        }
    }
    return patched;
}

// End-to-end check at boot: gates across every range (table, both polynomial tails, 16,
// the pass-through and -0 ranges, specials) times ordinary, huge and subnormal
// multipliers, through the unit and the fixup patch, against the CPU element by element.
#define SILU_SELFTEST_N 640u
static int silu_selftest(void)
{
    struct resident_state *R = resident_state();
    volatile uint32_t *g = (volatile uint32_t *)(SCRATCHPAD_BASE + RS_F);
    volatile uint32_t *m = (volatile uint32_t *)(SCRATCHPAD_BASE + RS_Y);
    union { float f; uint32_t u; } a, b, c;
    static const uint32_t special[8] = {0x7f800000u, 0xff800000u, 0x7fc00000u, 0x00000001u,
                                        0x80000000u, 0x41800000u, 0xc1800000u, 0xc2a00000u};
    static const uint32_t mult[8] = {0x3f800000u, 0xbfa00000u, 0x40490fdbu, 0x3a83126fu,
                                     0x7e967699u, 0x00000003u, 0x0da24260u, 0x80000000u};
    for (uint32_t i = 0; i < SILU_SELFTEST_N; i++) {
        a.f = -100.0f + (float)i*0.3125f;             // -100 .. 99.7: every range
        g[i] = (i % 61 == 7) ? special[(i/61) % 8] : a.u;
        m[i] = mult[i % 8];
    }
    uint32_t lost = 0;
    for (uint32_t i = 0; i < SILU_SELFTEST_N; i++) {
        a.f = -100.0f + (float)i*0.3125f;
        if (g[i] != ((i % 61 == 7) ? special[(i/61) % 8] : a.u) || m[i] != mult[i % 8])
            lost++;
    }
    if (lost)
        printf("resident: silu self-test inputs: %lu of %lu CPU-written elements read back wrong\n",
               (unsigned long)lost, (unsigned long)SILU_SELFTEST_N);
    struct bns_seq_descriptor d;
    uint32_t n = 0;
    build_sync();
    bns_seq_desc_silu(&d, RS_F, RS_Y, RS_F, RS_FIXMAP, SILU_SELFTEST_N);
    desc_words(n++, &d);
    desc_stop(n++);
    // The inputs are regenerated below; RS_F is overwritten in place.
    if (run_list(n, "silu self-test"))
        return -1;
    uint32_t fixups = trixium_seq_silu_fixups_read(), patched = silu_patch(SILU_SELFTEST_N, NULL);
    uint32_t bad = 0;
    for (uint32_t i = 0; i < SILU_SELFTEST_N; i++) {
        a.f = -100.0f + (float)i*0.3125f;
        a.u = (i % 61 == 7) ? special[(i/61) % 8] : a.u;
        b.u = mult[i % 8];
        c.f = b.f*trixium_silu_lookup(a.f, R->silu_lut);
        if (g[i] != c.u && bad++ < 4)
            printf("resident: silu self-test element %lu g=%08lx m=%08lx: unit %08lx, cpu %08lx\n",
                   (unsigned long)i, (unsigned long)a.u, (unsigned long)b.u,
                   (unsigned long)g[i], (unsigned long)c.u);
    }
    printf("resident: silu self-test %lu elements, %lu fixups (%lu patched), %lu mismatches\n",
           (unsigned long)SILU_SELFTEST_N, (unsigned long)fixups, (unsigned long)patched,
           (unsigned long)bad);
    return (bad || fixups != patched || !fixups) ? -1 : 0;
}

#define SILU_IMAGE_WORDS (1025u*8u)

// The table image (resident_silu_init): values lut[0..N] from word 0, slopes lut[i+1] - lut[i]
// from beat 513, zeros in between and after. Each word is written once: a zero pass over the
// whole 32 KB first would take every line through a main_ram miss twice.
static void silu_image_build(uint32_t *image, const float *lut)
{
    union { float f; uint32_t u; } v;
    for (int i = 0; i <= TRIXIUM_SILU_LUT_N; i++) { v.f = lut[i]; image[i] = v.u; }
    for (uint32_t i = TRIXIUM_SILU_LUT_N + 1; i < 513u*8u; i++) image[i] = 0;
    for (int i = 0; i < TRIXIUM_SILU_LUT_N; i++) { v.f = lut[i + 1] - lut[i]; image[513*8 + i] = v.u; }
    for (uint32_t i = 513u*8u + TRIXIUM_SILU_LUT_N; i < SILU_IMAGE_WORDS; i++) image[i] = 0;
}

// Diagnostic, run when the self-test fails: every table node g = -16 + k/128 (F = 0, so
// the unit must return lut[k] exactly for m = 1) and every midpoint (F = 1/2, the slopes),
// inputs DMA-staged, results against the CPU. Prints which indices fail and their pattern.
static void silu_probe(uint32_t *stage, int half)
{
    struct resident_state *R = resident_state();
    const uint32_t N = TRIXIUM_SILU_LUT_N;           // k = 0 (g = -16) is a fixup; skipped.
    union { float f; uint32_t u; } a, c;
    for (uint32_t k = 0; k < N; k++) {
        a.f = -16.0f + ((float)k + (half ? 0.5f : 0.0f))*(1.0f/128.0f);
        stage[k] = a.u;
        stage[N + k] = 0x3f800000u;
    }
    clean_cpu_dcache_range(stage, 2*N*4);
    struct bns_seq_descriptor d;
    uint32_t n = 0;
    build_sync();
    desc_fetch(n++, eng_addr(stage), N*4/32, RS_F);
    desc_fetch(n++, eng_addr(stage + N), N*4/32, RS_Y);
    bns_seq_desc_silu(&d, RS_F, RS_Y, RS_F, RS_FIXMAP, N);
    desc_words(n++, &d);
    desc_stop(n++);
    if (run_list(n, "silu probe"))
        return;
    const volatile uint32_t *r = (const volatile uint32_t *)(SCRATCHPAD_BASE + RS_F);
    uint32_t bad = 0, lo = 0, hi = 0, lane[8] = {0}, printed = 0;
    for (uint32_t k = 1; k < N; k++) {
        a.f = -16.0f + ((float)k + (half ? 0.5f : 0.0f))*(1.0f/128.0f);
        c.f = trixium_silu_lookup(a.f, R->silu_lut);
        if (r[k] == c.u)
            continue;
        if (!bad++) lo = k;
        hi = k;
        lane[k % 8]++;
        if (printed++ < 6)
            printf("  probe%s k=%lu g=%08lx: unit %08lx, cpu %08lx\n", half ? "-mid" : "",
                   (unsigned long)k, (unsigned long)a.u, (unsigned long)r[k], (unsigned long)c.u);
    }
    printf("resident: silu probe %s: %lu of %lu wrong, k %lu..%lu, per lane %lu %lu %lu %lu %lu %lu %lu %lu\n",
           half ? "midpoints" : "nodes", (unsigned long)bad, (unsigned long)(N - 1),
           (unsigned long)lo, (unsigned long)hi,
           (unsigned long)lane[0], (unsigned long)lane[1], (unsigned long)lane[2], (unsigned long)lane[3],
           (unsigned long)lane[4], (unsigned long)lane[5], (unsigned long)lane[6], (unsigned long)lane[7]);
}

int resident_silu_init(const float *lut, uint32_t *stage)
{
    struct resident_state *R = resident_state();
    R->silu_ready = 0;
    R->silu_lut = lut;
    if (!R->ready || !stage || ((uintptr_t)stage & 31) || (trixium_seq_silu_abi_read() >> 16) != 1)
        return -1;
    // The table image the unit loads: lut[0..4096] (lut[4096] alone in beat 512) and the
    // interpolation slopes lut[i+1] - lut[i], one FP32 subtraction each - exactly what
    // trixium_silu_lookup computes per element. Built in main RAM and DMA-fetched into RS_F
    // in the same list as the LOAD, like every other bulk transfer (not over the CSR bus),
    // then read back: a bad image is reported as such instead of as self-test mismatches.
    silu_image_build(stage, lut);
    clean_cpu_dcache_range(stage, SILU_IMAGE_WORDS*4);
    struct bns_seq_descriptor d;
    uint32_t n = 0;
    build_sync();
    desc_fetch(n++, eng_addr(stage), SILU_IMAGE_WORDS/8, RS_F);
    bns_seq_desc_silu_load(&d, RS_F);
    desc_words(n++, &d);
    desc_stop(n++);
    if (run_list(n, "silu table load"))
        return -1;
    // What the unit read must be the image: compare the scratchpad copy word for word.
    const volatile uint32_t *w = (const volatile uint32_t *)(SCRATCHPAD_BASE + RS_F);
    uint32_t bad = 0, first = 0;
#ifndef TRIXIUM_SIM
    for (uint32_t i = 0; i < SILU_IMAGE_WORDS; i++)
        if (w[i] != stage[i] && !bad++) first = i;
#else
    // Simulation: 8,200 uncached reads (~0.27M cycles, ~13 s of Verilator) skipped. This
    // only names a bad DMA as such: the self-test below still fails on a bad table, and the
    // gate's FFN activations run through it.
    (void)w;
#endif
    if (bad) {
        printf("resident: silu table image in the scratchpad differs in %lu words (first %lu) - off\n",
               (unsigned long)bad, (unsigned long)first);
        return -1;
    }
    if (silu_selftest()) {
        silu_probe(stage, 0);
        silu_probe(stage, 1);
        return -1;
    }
    R->silu_ready = 1;
    R->silu_image = stage;          // kept: rl_gate restores the SiLU table from it
    return 0;
}

int resident_silu_active(void)
{
    struct resident_state *R = resident_state();
    return resident_active() && R->silu_ready && R->silu_enabled;
}

/* Attention Gate */
/*----------------*/

int resident_gate_init(const float *sig_lut, uint32_t *image)
{
    struct resident_state *R = resident_state();
    R->gate_ready = 0;
    if (!R->silu_ready || !R->silu_image || !sig_lut || !image || ((uintptr_t)image & 31) ||
        (trixium_seq_silu_abi_read() >> 16) != 1 || (trixium_seq_silu_abi_read() & 0xffff) < 2)
        return -1;
    // The SiLU image's layout (resident_silu_init) on the canonical sigmoid table.
    silu_image_build(image, sig_lut);
    clean_cpu_dcache_range(image, SILU_IMAGE_WORDS*4);
    R->sig_image = image;
    R->sig_lut = sig_lut;
    R->gate_set = 0;
    if ((trixium_seq_silu_abi_read() & 0xffff) >= 3) {
        // A second resident table pair: load the sigmoid once, runs select it (no swaps).
        struct bns_seq_descriptor d;
        uint32_t n = 0;
        build_sync();
        desc_fetch(n++, eng_addr(image), SILU_IMAGE_WORDS/8, RS_F);
        bns_seq_desc_silu_load_set(&d, RS_F, 1);
        desc_words(n++, &d);
        desc_stop(n++);
        if (run_list(n, "sigmoid table load"))
            return -1;
        R->gate_set = 1;
    }
    R->gate_ready = 1;
    return 0;
}

int resident_silu_restore(void)
{
    // After a failed gated list the unit may still hold the sigmoid table.
    struct resident_state *R = resident_state();
    struct bns_seq_descriptor d;
    uint32_t n = 0;
    build_sync();
    if (!R->silu_ready || !R->silu_image)
        return -1;
    desc_fetch(n++, eng_addr(R->silu_image), SILU_IMAGE_WORDS/8, RS_F);
    bns_seq_desc_silu_load(&d, RS_F);
    desc_words(n++, &d);
    desc_stop(n++);
    if (run_list(n, "silu table restore")) {
        R->silu_enabled = 0;
        puts("resident: the SiLU table could not be restored - unit 11 off");
        return -1;
    }
    return 0;
}

int resident_gate_active(void)
{
    return resident_silu_active() && resident_state()->gate_ready;
}

static void rl_table(const uint32_t *image, uint32_t img_sp)
{
    struct bns_seq_descriptor d;
    if (!resident_gate_active()) { RLS->bad = 1; return; }
    if (resident_state()->gate_set)
        return;                        // Both tables resident: nothing to swap.
    if (!rl_room(2)) return;
    desc_fetch(RLS->n++, eng_addr(image), SILU_IMAGE_WORDS/8, img_sp);
    bns_seq_desc_silu_load(&d, img_sp);
    desc_words(RLS->n++, &d);
}

void rl_gate_begin(uint32_t img_sp) { rl_table(resident_state()->sig_image, img_sp); }
void rl_gate_end(uint32_t img_sp)   { rl_table(resident_state()->silu_image, img_sp); }

void rl_gate_seg(uint32_t g_sp, uint32_t m_sp, uint32_t dst_sp, uint32_t fixmap_sp, uint32_t n)
{
    struct bns_seq_descriptor d;
    if (!rl_room(1) || bns_seq_desc_silu_table_set(&d, g_sp, m_sp, dst_sp, fixmap_sp, n,
                                                   resident_state()->gate_set)) { RLS->bad = 1; return; }
    desc_words(RLS->n++, &d);
}

uint32_t resident_gate_patch(uint32_t fixmap_sp, uint32_t g_sp, uint32_t m_sp, float *dst,
                             uint32_t n)
{
    struct resident_state *R = resident_state();
    const volatile uint32_t *bits = (const volatile uint32_t *)(SCRATCHPAD_BASE + fixmap_sp);
    const volatile float *g = (const volatile float *)(SCRATCHPAD_BASE + g_sp);
    const volatile float *m = (const volatile float *)(SCRATCHPAD_BASE + m_sp);
    uint32_t patched = 0;
    for (uint32_t w = 0; w < (n + 31)/32; w++) {
        uint32_t word = bits[w];
        while (word) {
            uint32_t i = 32*w + (uint32_t)__builtin_ctz(word);
            word &= word - 1;
            dst[i] = m[i]*trixium_sigmoid_lookup(g[i], R->sig_lut);
            patched++;
        }
    }
    R->gate_fixups += patched;
    return patched;
}

/* FFN Activation */
/*----------------*/

// The posted activation list's leftovers for resident_ffn_act_finish().
static struct { uint32_t rows; float *act, *gate_out, *up_out; uint64_t t0; int pending; } ffn_post;

int resident_ffn_act_post(const struct bons_entry *gate, const struct bons_entry *up,
                          const float *x, uint32_t width, float *act, float *gate_out, float *up_out)
{
    struct resident_state *R = resident_state();
    const struct bons_header *H = model_header();
    uint32_t n = 0;
    // x: the FP32 input prepared (rotated and quantized) at the head of the list itself, the
    // gate's weights prefetched under that work; NULL: the caller prepared it (RS_XW).
    uint32_t B = (uint32_t)H->hadamard_block;
    int wi = x ? width_index(H, width) : -1;
    if (!resident_silu_active() || !gate || !up || gate->rows != up->rows ||
        gate->rows > RS_WIDTH_MAX || ((uintptr_t)act & 31) ||
        ((uintptr_t)gate_out & 31) || ((uintptr_t)up_out & 31) ||
        (x && (width != infer_matvec_cols(gate) || width > RS_WIDTH_MAX || width % 32 || ((uintptr_t)x & 31) ||
               wi < 0 || width/B > 32))) {
        R->fallbacks++;
        resident_join();
        return -1;
    }
    uint32_t rows = gate->rows;
    uint64_t t0 = perf_now64();
    build_begin();
    R->keep_dst = 0;
    int fetch = x && x != R->rsf_src;
    // The list's name: the entries, which outputs go to main RAM (act, gate_out, up_out are
    // the caller's fixed buffers: their presence, not their addresses), the in-list prepare
    // (its source's address in 32-byte units, 16 bits: fetched or RS_F's; the width is gate's K),
    // the prefetch.
    cache_begin(0x03000000u | (act != 0) | (gate_out != 0) << 1 | (up_out != 0) << 2 | (x != 0) << 3 |
                (uint32_t)fetch << 4 | (uint32_t)pf_on() << 5 |
                (x ? (uint32_t)(((uintptr_t)x - MAIN_RAM_BASE) >> 5) & 0xFFFFu : 0u) << 8,
                (uint32_t)(uintptr_t)gate, (uint32_t)(uintptr_t)up);
    struct bns_seq_descriptor d;
    if (x) {
        if (fetch) {
            clean_cpu_dcache_range((void *)x, width*4);
            desc_fetch(n++, eng_addr(x), width*4/32, RS_F);
        }
        desc_prefetch(&n, gate, 0, gate->rows);
        R->act_resident = 0;
        if (RLS->replay) {
            n += 3;
        } else {
            uint32_t blocks = width/B;
            bns_seq_desc_quantize(&d, RS_F, RS_Q8B, RS_EXP, B, blocks);          desc_words(n++, &d);
            bns_seq_desc_hadamard(&d, RS_Q8B, R->sign_base[wi], RS_F, RS_MAX, blocks, rot_flags(R)); desc_words(n++, &d);
            bns_seq_desc_requantize(&d, RS_F, RS_XW, RS_EXP, RS_MAX, RS_E8, blocks | req_flags(R)); desc_words(n++, &d);
        }
    }
    if (build_matvec(&n, gate, RS_F) || (gate_out && n > RS_DESC_MAX - 6u)) goto decline;
    if (gate_out) store_out(&n, gate_out, rows, RS_F);
    if (build_matvec(&n, up, RS_Y) || n + (up_out ? 4u : 3u) > RS_DESC_MAX) goto decline;
    if (up_out) store_out(&n, up_out, rows, RS_Y);
    if (RLS->replay) {
        n++;
    } else {
        bns_seq_desc_silu(&d, RS_F, RS_Y, RS_F, RS_FIXMAP, rows);
        desc_words(n++, &d);
    }
    // act != NULL: the activation also goes to main RAM (the traces, and a caller that wants
    // the CPU fallback's input); fixup lanes are patched in both copies below. NULL: it
    // stays in RS_F only, saving the store (70 KB per 27B layer: cache flush, invalidate, DMA).
    if (act)
        store_out(&n, act, rows, RS_F);
    desc_stop(n++);
    // Posted: the caller builds the list that follows (the down projection) while it runs,
    // then resident_ffn_act_finish() joins it and patches the fixups.
    int rc = run_list_start(n, "ffn activation");
    if (!rc) {
        ffn_post.rows = rows; ffn_post.act = act; ffn_post.gate_out = gate_out;
        ffn_post.up_out = up_out; ffn_post.t0 = t0; ffn_post.pending = 1;
    } else {
        R->silu_cycles += perf_now64() - t0;
    }
    return rc;
decline:
    R->fallbacks++;
    resident_join();
    return -1;
}

int resident_ffn_act_finish(void)
{
    struct resident_state *R = resident_state();
    if (!ffn_post.pending)
        return 0;
    ffn_post.pending = 0;
    int rc = resident_join();
    if (!rc) {
        uint32_t rows = ffn_post.rows;
        if (ffn_post.act) invd_cpu_dcache_range(ffn_post.act, rows*4);
        if (ffn_post.gate_out) invd_cpu_dcache_range(ffn_post.gate_out, rows*4);
        if (ffn_post.up_out) invd_cpu_dcache_range(ffn_post.up_out, rows*4);
        // Elements outside the unit's exact range (|gate| tails, specials, non-normal
        // products) kept g in RS_F; recompute them with the firmware's own function.
        uint32_t fixups = trixium_seq_silu_fixups_read();
        R->silu_fixups += fixups;
        if (fixups)
            silu_patch(rows, ffn_post.act);
        R->act_resident = 1;
    }
    R->silu_cycles += perf_now64() - ffn_post.t0;
    R->silu_lists++;
    return rc;
}

int resident_ffn_act(const struct bons_entry *gate, const struct bons_entry *up,
                     const float *x, uint32_t width, float *act, float *gate_out, float *up_out)
{
    int rc = resident_ffn_act_post(gate, up, x, width, act, gate_out, up_out);
    return rc ? rc : resident_ffn_act_finish();
}

#else  // !SILU_BUILT

/* Stubs */
/*-------*/

int resident_silu_init(const float *lut, uint32_t *stage)
{
    (void)stage; resident_state()->silu_lut = lut; return -1;
}
int resident_silu_active(void) { return 0; }
uint32_t resident_silu_patch(uint32_t g_sp, uint32_t m_sp, uint32_t dst_sp, uint32_t fixmap_sp,
                             uint32_t n, uint32_t seg, uint32_t perm_a, uint32_t perm_b)
{
    (void)g_sp; (void)m_sp; (void)dst_sp; (void)fixmap_sp; (void)n; (void)seg; (void)perm_a; (void)perm_b;
    return 0;
}
int resident_ffn_act(const struct bons_entry *gate, const struct bons_entry *up,
                     const float *x, uint32_t width, float *act, float *gate_out, float *up_out)
{
    (void)gate; (void)up; (void)x; (void)width; (void)act; (void)gate_out; (void)up_out;
    resident_state()->fallbacks++;
    return -1;
}
int resident_gate_init(const float *sig_lut, uint32_t *image)
{
    (void)sig_lut; (void)image; resident_state()->gate_ready = 0; return -1;
}
int resident_gate_active(void) { return 0; }
int resident_silu_restore(void) { return -1; }
void rl_gate_begin(uint32_t img_sp) { (void)img_sp; }
void rl_gate_end(uint32_t img_sp) { (void)img_sp; }
void rl_gate_seg(uint32_t g_sp, uint32_t m_sp, uint32_t dst_sp, uint32_t fixmap_sp, uint32_t n)
{
    (void)g_sp; (void)m_sp; (void)dst_sp; (void)fixmap_sp; (void)n;
}
uint32_t resident_gate_patch(uint32_t fixmap_sp, uint32_t g_sp, uint32_t m_sp, float *dst,
                             uint32_t n)
{
    (void)fixmap_sp; (void)g_sp; (void)m_sp; (void)dst; (void)n; return 0;
}

#endif  // SILU_BUILT

#else  // !RESIDENT_BUILT

/* Stubs */
/*-------*/

void resident_listprof_reset(void) {}
void resident_listprof_print(uint32_t forwards) { (void)forwards; }
void resident_unitprof_print(uint32_t forwards) { (void)forwards; }
void resident_listprof_names(void) {}
void resident_listcache_mode(int mode) { (void)mode; }
void resident_listcache_print(void) {}
void resident_listcache_reset(void) {}
void resident_listcache_salt(uint32_t salt) { (void)salt; }
void rl_prepare_sp(uint32_t src_sp, uint32_t width, int rotate, uint32_t xw, uint32_t e8)
{
    (void)src_sp; (void)width; (void)rotate; (void)xw; (void)e8;
}
void rl_matvec2(const struct bons_entry *e, uint32_t xw0, uint32_t xstride, const uint32_t e8[2],
                uint32_t ystage, const uint32_t dst[2])
{
    (void)e; (void)xw0; (void)xstride; (void)e8; (void)ystage; (void)dst;
}
void rl_matvec2_rows(const struct bons_entry *e, uint32_t row0, uint32_t rows, uint32_t xw0,
                     uint32_t xstride, const uint32_t e8[2], uint32_t ystage, const uint32_t dst[2],
                     uint32_t restore)
{
    (void)e; (void)row0; (void)rows; (void)xw0; (void)xstride; (void)e8; (void)ystage; (void)dst;
    (void)restore;
}
void rl_restore_rows(const struct bons_entry *e, uint32_t src, uint32_t dst, uint32_t e8, uint32_t rows)
{
    (void)e; (void)src; (void)dst; (void)e8; (void)rows;
}
void resident_reenable(void) {}
int  rl_begin_keyed(uint32_t a, uint32_t b, uint32_t c) { (void)a; (void)b; (void)c; return 0; }
int  rl_replaying(void) { return 0; }

void rl_begin(void) {}
void rl_fetch(const void *src, uint32_t bytes, uint32_t sp) { (void)src; (void)bytes; (void)sp; }
void rl_store(void *dst, uint32_t bytes, uint32_t sp) { (void)dst; (void)bytes; (void)sp; }
void rl_matvec(const struct bons_entry *e, uint32_t ystage, uint32_t dst_sp) { (void)e; (void)ystage; (void)dst_sp; }
void rl_matvec_beside(const struct bons_entry *e, uint32_t ystage, uint32_t dst_sp, const struct bns_seq_descriptor *unit) { (void)e; (void)ystage; (void)dst_sp; (void)unit; }
void rl_nowait(void) {}
void rl_desc_overlap(const struct bns_seq_descriptor *d) { (void)d; }
void rl_matvec_rows(const struct bons_entry *e, uint32_t row0, uint32_t rows, uint32_t ystage, uint32_t dst_sp)
{ (void)e; (void)row0; (void)rows; (void)ystage; (void)dst_sp; }
void rl_prepare(const float *src, uint32_t width, int rotate) { (void)src; (void)width; (void)rotate; }
void rl_prepare_pf(const float *src, uint32_t width, int rotate, const struct bons_entry *pf,
                   uint32_t pf_row0, uint32_t pf_rows)
{ (void)src; (void)width; (void)rotate; (void)pf; (void)pf_row0; (void)pf_rows; }
void rl_prefetch(const struct bons_entry *e, uint32_t row0, uint32_t rows) { (void)e; (void)row0; (void)rows; }
int resident_prepare_matvec(const float *src, uint32_t width, int rotate, const struct bons_entry *e, float *dst)
{
    (void)src; (void)width; (void)rotate; (void)e; (void)dst; resident_state()->fallbacks++; return -1;
}
void rl_desc(const struct bns_seq_descriptor *d) { (void)d; }
void rl_engine(const struct engine_op *op) { (void)op; }
void rl_fetch_raw(const void *src, uint32_t bytes, uint32_t sp) { (void)src; (void)bytes; (void)sp; }
void rl_store_raw(void *dst, uint32_t bytes, uint32_t sp) { (void)dst; (void)bytes; (void)sp; }
void rl_store_packets(void *dst, uint32_t packet_bytes, uint32_t packets, uint32_t dst_stride,
                      uint32_t sp, uint32_t sp_stride, void *inv, uint32_t inv_bytes)
{
    (void)dst; (void)packet_bytes; (void)packets; (void)dst_stride; (void)sp; (void)sp_stride;
    (void)inv; (void)inv_bytes;
}
int  rl_run(const char *what) { (void)what; return -1; }
int  rl_start(const char *what) { (void)what; return -1; }
int  rl_wait(void) { return -1; }
int  rl_busy(void) { return 0; }
int  rl_post(const char *what) { (void)what; return -1; }
int  resident_join(void) { return 0; }
uint32_t rl_count(void) { return 0; }
int  rl_wait_desc(uint32_t k) { (void)k; return -1; }
void resident_rsf_set(const void *src) { (void)src; }
int  rl_rsf_is(const void *src) { (void)src; return 0; }

int resident_init(void) { resident_state()->ready = 0; return -1; }
int resident_embed_rotate(const int8_t *chunks, uint32_t nchunks, uint32_t width, int32_t *out)
{ (void)chunks; (void)nchunks; (void)width; (void)out; return -1; }
int resident_prepare(const float *src, uint32_t width, int rotate)
{
    (void)src; (void)width; (void)rotate; resident_state()->fallbacks++; return -1;
}
int resident_matvec(const struct bons_entry *e, float *dst)
{
    (void)e; (void)dst; resident_state()->fallbacks++; return -1;
}
int resident_silu_init(const float *lut, uint32_t *stage)
{
    (void)stage; resident_state()->silu_lut = lut; return -1;
}
int resident_silu_active(void) { return 0; }
uint32_t resident_silu_patch(uint32_t g_sp, uint32_t m_sp, uint32_t dst_sp, uint32_t fixmap_sp,
                             uint32_t n, uint32_t seg, uint32_t perm_a, uint32_t perm_b)
{
    (void)g_sp; (void)m_sp; (void)dst_sp; (void)fixmap_sp; (void)n; (void)seg; (void)perm_a; (void)perm_b;
    return 0;
}
int resident_ffn_act(const struct bons_entry *gate, const struct bons_entry *up,
                     const float *x, uint32_t width, float *act, float *gate_out, float *up_out)
{
    (void)gate; (void)up; (void)x; (void)width; (void)act; (void)gate_out; (void)up_out;
    resident_state()->fallbacks++;
    return -1;
}
int resident_ffn_act_post(const struct bons_entry *gate, const struct bons_entry *up, const float *x,
                          uint32_t width, float *act, float *gate_out, float *up_out)
{ (void)gate; (void)up; (void)x; (void)width; (void)act; (void)gate_out; (void)up_out; return -1; }
int resident_ffn_act_finish(void) { return 0; }
int resident_gate_init(const float *sig_lut, uint32_t *image)
{
    (void)sig_lut; (void)image; resident_state()->gate_ready = 0; return -1;
}
int resident_gate_active(void) { return 0; }
int resident_silu_restore(void) { return -1; }
void rl_gate_begin(uint32_t img_sp) { (void)img_sp; }
void rl_gate_end(uint32_t img_sp) { (void)img_sp; }
void rl_gate_seg(uint32_t g_sp, uint32_t m_sp, uint32_t dst_sp, uint32_t fixmap_sp, uint32_t n)
{
    (void)g_sp; (void)m_sp; (void)dst_sp; (void)fixmap_sp; (void)n;
}
uint32_t resident_gate_patch(uint32_t fixmap_sp, uint32_t g_sp, uint32_t m_sp, float *dst,
                             uint32_t n)
{
    (void)fixmap_sp; (void)g_sp; (void)m_sp; (void)dst; (void)n; return 0;
}

#endif  // RESIDENT_BUILT
