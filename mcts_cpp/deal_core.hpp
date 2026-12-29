#pragma once
// Unified C++17 / CUDA Monopoly Deal v6.2 rules engine.
// Exact 1:1 port of deal/engine_v62.py.
// Zero heap allocations, zero STL dynamic containers, zero recursion.
// Compiles identically under host C++17 (clang++/g++/MSVC) and CUDA nvcc.

#include <cstdint>

#ifdef __CUDACC__
#define DEAL_HD __host__ __device__
#define DEAL_FORCEINLINE __forceinline__
#else
#define DEAL_HD
#define DEAL_FORCEINLINE inline
#endif

namespace deal {

// ---- Colours -------------------------------------------------------------------------------
constexpr int N_COLORS = 10;
constexpr int BROWN = 0;
constexpr int LBLUE = 1;
constexpr int PINK = 2;
constexpr int ORANGE = 3;
constexpr int RED = 4;
constexpr int YELLOW = 5;
constexpr int GREEN = 6;
constexpr int DBLUE = 7;
constexpr int RAIL = 8;
constexpr int UTIL = 9;

constexpr uint8_t SIZE[N_COLORS] = {2, 3, 3, 3, 3, 3, 3, 2, 4, 2};
constexpr uint8_t RENT[N_COLORS][4] = {
    {1, 2, 0, 0},  // brown
    {1, 2, 3, 0},  // light blue
    {1, 2, 4, 0},  // pink
    {1, 3, 5, 0},  // orange
    {2, 3, 6, 0},  // red
    {2, 4, 6, 0},  // yellow
    {2, 4, 7, 0},  // green
    {3, 8, 0, 0},  // dark blue
    {1, 2, 3, 4},  // railroad
    {1, 2, 0, 0},  // utility
};

// ---- Card kinds ----------------------------------------------------------------------------
constexpr int N_KINDS = 40;
constexpr int DECK_SIZE = 106;
constexpr int MAX_PLAYERS = 5;
constexpr int MAX_OPP = 4;

constexpr int PROP0 = 6;
constexpr int W_ANY = 16;
constexpr int PASS_GO = 24;
constexpr int DEAL_BREAKER = 25;
constexpr int JSN = 26;
constexpr int SLY = 27;
constexpr int FORCED = 28;
constexpr int DEBT = 29;
constexpr int BIRTHDAY = 30;
constexpr int HOUSE = 31;
constexpr int HOTEL = 32;
constexpr int DOUBLE_RENT = 33;
constexpr int R_ANY = 39;

constexpr uint8_t COUNTS[N_KINDS] = {
    6, 5, 3, 3, 2, 1,                 // money 0..5 ($1,$2,$3,$4,$5,$10)
    2, 3, 3, 3, 3, 3, 3, 2, 4, 2,     // plain props 6..15
    2, 2, 2, 1, 1, 1, 1, 1,           // wilds 16..23
    10, 2, 3, 3, 3, 3, 3, 3, 2, 2,    // actions 24..33
    2, 2, 2, 2, 2, 3                  // rents 34..39
};

constexpr uint8_t VALUE[N_KINDS] = {
    1, 2, 3, 4, 5, 10,                // money
    1, 1, 2, 2, 3, 3, 4, 4, 2, 2,     // plain props (PVAL)
    0, 2, 3, 4, 4, 4, 1, 2,           // wilds
    1, 5, 4, 3, 3, 3, 2, 3, 4, 1,     // actions
    1, 1, 1, 1, 1, 3                  // rents
};

// Wild colour bitmasks indexed by slot kind j = 1..8 (card kind 15 + j).
constexpr uint16_t WCOL_MASK[9] = {
    0,                                   // j=0 (plain, handled per colour)
    0x3FF,                               // j=1 (16: any-colour wild)
    (1u << PINK) | (1u << ORANGE),       // j=2 (17: pink/orange)
    (1u << RED) | (1u << YELLOW),        // j=3 (18: red/yellow)
    (1u << DBLUE) | (1u << GREEN),       // j=4 (19: darkblue/green)
    (1u << GREEN) | (1u << RAIL),        // j=5 (20: green/railroad)
    (1u << LBLUE) | (1u << RAIL),        // j=6 (21: lightblue/railroad)
    (1u << LBLUE) | (1u << BROWN),       // j=7 (22: lightblue/brown)
    (1u << RAIL) | (1u << UTIL),         // j=8 (23: railroad/utility)
};

// Two-colour rent cards k = 34..38 -> index k - 34.
constexpr uint8_t RENT2[5][2] = {
    {DBLUE, GREEN},   // 34
    {RED, YELLOW},    // 35
    {PINK, ORANGE},   // 36
    {LBLUE, BROWN},   // 37
    {RAIL, UTIL},     // 38
};

// ---- Slots ---------------------------------------------------------------------------------
constexpr int N_SLOTS = 90;

DEAL_HD constexpr uint8_t slot_kind(int s) {
    return (s % 9 == 0) ? static_cast<uint8_t>(PROP0 + s / 9) : static_cast<uint8_t>(15 + (s % 9));
}

constexpr uint8_t slot_val(int s) {
    return VALUE[slot_kind(s)];
}

constexpr bool slot_ok(int s) {
    int c = s / 9;
    int j = s % 9;
    return (j == 0) || (((WCOL_MASK[j] >> c) & 1u) != 0u);
}

constexpr bool is_pay_slot(int s) {
    return slot_ok(s) && ((s % 9) != 1);
}

constexpr bool is_wild_slot(int s) {
    return slot_ok(s) && ((s % 9) != 0);
}

DEAL_HD constexpr bool is_bankable(int k) {
    return (k < 6) || (k >= 24);
}

// ---- Phases & Pending Types ----------------------------------------------------------------
constexpr uint8_t PLAY = 0;
constexpr uint8_t GIVE = 1;
constexpr uint8_t RESPOND = 2;
constexpr uint8_t PAY = 3;
constexpr uint8_t DISCARD = 4;

constexpr int8_t MONEY_T = 0;
constexpr int8_t SLY_T = 1;
constexpr int8_t FORCED_T = 2;
constexpr int8_t DEALB_T = 3;

// ---- Action Layout (exact match to engine_v62.py) ------------------------------------------
constexpr int A_END = 0;
constexpr int A_BANK = 1;
constexpr int A_PROP = A_BANK + N_KINDS;                // 41
constexpr int A_MOVE = A_PROP + N_SLOTS;                // 131
constexpr int A_PASSGO = A_MOVE + N_SLOTS * 10;         // 1031
constexpr int A_HOUSE = A_PASSGO + 1;                   // 1032
constexpr int A_HOTEL = A_HOUSE + 10;                   // 1042
constexpr int A_DEBT = A_HOTEL + 10;                    // 1052
constexpr int A_BDAY = A_DEBT + MAX_OPP;                // 1056
constexpr int A_SLY = A_BDAY + 1;                       // 1057
constexpr int A_FORCED = A_SLY + MAX_OPP * N_SLOTS;     // 1417
constexpr int A_GIVE = A_FORCED + MAX_OPP * N_SLOTS;    // 1777
constexpr int A_DEALB = A_GIVE + N_SLOTS;               // 1867
constexpr int A_RENT2 = A_DEALB + MAX_OPP * 10;         // 1907
constexpr int A_RENTANY = A_RENT2 + 30;                 // 1937
constexpr int A_JSN = A_RENTANY + 120;                  // 2057
constexpr int A_ACCEPT = A_JSN + 1;                     // 2058
constexpr int A_PAYBANK = A_ACCEPT + 1;                 // 2059
constexpr int A_PAYSLOT = A_PAYBANK + N_KINDS;          // 2099
constexpr int A_PAYHOUSE = A_PAYSLOT + N_SLOTS;         // 2189
constexpr int A_PAYHOTEL = A_PAYHOUSE + 10;             // 2199
constexpr int A_DISCARD = A_PAYHOTEL + 10;              // 2209
constexpr int V5_ACTIONS = A_DISCARD + N_KINDS;         // 2249
constexpr int A_PLHOUSE = V5_ACTIONS;                   // 2249
constexpr int A_PLHOTEL = A_PLHOUSE + 10;               // 2259
constexpr int A_PAYLHOUSE = A_PLHOTEL + 10;             // 2269
constexpr int A_PAYLHOTEL = A_PAYLHOUSE + 1;            // 2270
constexpr int A_SLYL = A_PAYLHOTEL + 1;                 // 2271
constexpr int A_FORCEDL = A_SLYL + MAX_OPP * 2;         // 2279
constexpr int V6_ACTIONS = A_FORCEDL + MAX_OPP * 2;     // 2287
constexpr int LOOSE_ARG = N_SLOTS;                      // 90
constexpr int A_MOVEB = V6_ACTIONS;                     // 2287
constexpr int A_PAYSLOTB = A_MOVEB + N_SLOTS * 10;      // 3187
constexpr int A_PAYHOUSEB = A_PAYSLOTB + N_SLOTS;       // 3277
constexpr int A_PAYHOTELB = A_PAYHOUSEB + 10;           // 3287
constexpr int A_HOUSEB = A_PAYHOTELB + 10;              // 3297
constexpr int A_HOTELB = A_HOUSEB + 10;                 // 3307
constexpr int A_PLHOUSEB = A_HOTELB + 10;               // 3317
constexpr int A_PLHOTELB = A_PLHOUSEB + 10;             // 3327
constexpr int A_DEALBB = A_PLHOTELB + 10;               // 3337
constexpr int A_SWAP = A_DEALBB + MAX_OPP * 10;         // 3377
constexpr int N_SWAPS = 86;
constexpr int V62_ACTIONS = A_SWAP + N_SWAPS;             // 3463
constexpr int N_MOVE_BLDG = 56;                           // 8 * 7 ordered pairs (c1 != c2) in 0..7
constexpr int A_MOVE_HOUSE = V62_ACTIONS;                 // 3463
constexpr int A_MOVE_HOTEL = A_MOVE_HOUSE + N_MOVE_BLDG;  // 3519
constexpr int A_LAY_HOMELESS = A_MOVE_HOTEL + N_MOVE_BLDG;      // 3575 (PlayMDeal Classic lay W_ANY homeless)
constexpr int A_ATTACH_HOMELESS = A_LAY_HOMELESS + 1;           // 3576..3585 (+ c: attach homeless W_ANY -> occupied c)
constexpr int A_RELEASE_WANY = A_ATTACH_HOMELESS + N_COLORS;    // 3586..3595 (+ c: release W_ANY from c -> homeless)
constexpr int A_SLY_HOMELESS = A_RELEASE_WANY + N_COLORS;       // 3596..3599 (+ r: steal opp homeless W_ANY)
constexpr int A_FORCED_HOMELESS = A_SLY_HOMELESS + MAX_OPP;     // 3600..3603 (+ r: swap opp homeless W_ANY)
constexpr int A_GIVE_HOMELESS = A_FORCED_HOMELESS + MAX_OPP;    // 3604: in GIVE phase, offer own homeless W_ANY
constexpr int NUM_ACTIONS = A_GIVE_HOMELESS + 1;                // 3605

static_assert(V5_ACTIONS == 2249, "V5_ACTIONS mismatch");
static_assert(V6_ACTIONS == 2287, "V6_ACTIONS mismatch");
static_assert(A_SWAP == 3377, "A_SWAP mismatch");
static_assert(V62_ACTIONS == 3463, "V62_ACTIONS mismatch");
static_assert(A_MOVE_HOUSE == 3463, "A_MOVE_HOUSE mismatch");
static_assert(A_MOVE_HOTEL == 3519, "A_MOVE_HOTEL mismatch");
static_assert(A_LAY_HOMELESS == 3575, "A_LAY_HOMELESS mismatch");
static_assert(A_ATTACH_HOMELESS == 3576, "A_ATTACH_HOMELESS mismatch");
static_assert(A_RELEASE_WANY == 3586, "A_RELEASE_WANY mismatch");
static_assert(A_SLY_HOMELESS == 3596, "A_SLY_HOMELESS mismatch");
static_assert(A_FORCED_HOMELESS == 3600, "A_FORCED_HOMELESS mismatch");
static_assert(A_GIVE_HOMELESS == 3604, "A_GIVE_HOMELESS mismatch");
static_assert(NUM_ACTIONS == 3605, "NUM_ACTIONS mismatch");

DEAL_HD DEAL_FORCEINLINE void decode_move_bldg(int idx, int& c1, int& c2) {
    c1 = idx / 7;
    int r = idx % 7;
    c2 = (r >= c1) ? (r + 1) : r;
}

// Compile-time SWAPS lookup table matching engine_v62.py:111-113 exactly.
struct SwapEntry {
    uint8_t c;
    uint8_t ja;
    uint8_t jb;
};

struct SwapTable {
    SwapEntry entries[N_SWAPS];
    uint8_t color_start[N_COLORS];
    uint8_t color_end[N_COLORS];
    int count;
};

DEAL_HD constexpr SwapTable build_swap_table() {
    SwapTable st{};
    int idx = 0;
    for (int c = 0; c < N_COLORS; ++c) {
        st.color_start[c] = static_cast<uint8_t>(idx);
        for (int ja = 0; ja < 9; ++ja) {
            if (!slot_ok(c * 9 + ja)) continue;
            for (int jb = 0; jb < 9; ++jb) {
                if (ja == jb || !slot_ok(c * 9 + jb)) continue;
                st.entries[idx] = {static_cast<uint8_t>(c), static_cast<uint8_t>(ja), static_cast<uint8_t>(jb)};
                ++idx;
            }
        }
        st.color_end[c] = static_cast<uint8_t>(idx);
    }
    st.count = idx;
    return st;
}

constexpr SwapTable SWAPS_TBL = build_swap_table();
static_assert(SWAPS_TBL.count == N_SWAPS, "SWAPS count mismatch");

constexpr uint8_t REFILL_ORDER[9] = {0, 2, 3, 4, 5, 6, 7, 8, 1};
constexpr uint8_t OVERFLOW_ORDER[9] = {1, 2, 3, 4, 5, 6, 7, 8, 0};

// Device constant-memory mirrors for CUDA nvcc 12.2 + MSVC portability & single-cycle warp broadcast.
#ifdef __CUDACC__
static __device__ __constant__ const uint8_t D_SIZE[N_COLORS] = {2, 3, 3, 3, 3, 3, 3, 2, 4, 2};
static __device__ __constant__ const uint8_t D_RENT[N_COLORS][4] = {
    {1, 2, 0, 0}, {1, 2, 3, 0}, {1, 2, 4, 0}, {1, 3, 5, 0}, {2, 3, 6, 0},
    {2, 4, 6, 0}, {2, 4, 7, 0}, {3, 8, 0, 0}, {1, 2, 3, 4}, {1, 2, 0, 0},
};
static __device__ __constant__ const uint8_t D_COUNTS[N_KINDS] = {
    6, 5, 3, 3, 2, 1, 2, 3, 3, 3, 3, 3, 3, 2, 4, 2, 2, 2, 2, 1, 1, 1, 1, 1,
    10, 2, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 3
};
static __device__ __constant__ const uint8_t D_VALUE[N_KINDS] = {
    1, 2, 3, 4, 5, 10, 1, 1, 2, 2, 3, 3, 4, 4, 2, 2, 0, 2, 3, 4, 4, 4, 1, 2,
    1, 5, 4, 3, 3, 3, 2, 3, 4, 1, 1, 1, 1, 1, 1, 3
};
static __device__ __constant__ const uint16_t D_WCOL_MASK[9] = {
    0, 0x3FF, (1u << PINK) | (1u << ORANGE), (1u << RED) | (1u << YELLOW),
    (1u << DBLUE) | (1u << GREEN), (1u << GREEN) | (1u << RAIL), (1u << LBLUE) | (1u << RAIL),
    (1u << LBLUE) | (1u << BROWN), (1u << RAIL) | (1u << UTIL),
};
static __device__ __constant__ const uint8_t D_RENT2[5][2] = {
    {DBLUE, GREEN}, {RED, YELLOW}, {PINK, ORANGE}, {LBLUE, BROWN}, {RAIL, UTIL},
};
static __device__ __constant__ const uint8_t D_REFILL_ORDER[9] = {0, 2, 3, 4, 5, 6, 7, 8, 1};
static __device__ __constant__ const uint8_t D_OVERFLOW_ORDER[9] = {1, 2, 3, 4, 5, 6, 7, 8, 0};
static __device__ __constant__ const SwapTable D_SWAPS_TBL = build_swap_table();
#endif

DEAL_HD DEAL_FORCEINLINE uint8_t tbl_size(int c) {
#ifdef __CUDA_ARCH__
    return D_SIZE[c];
#else
    return SIZE[c];
#endif
}

DEAL_HD DEAL_FORCEINLINE uint8_t tbl_rent(int c, int i) {
#ifdef __CUDA_ARCH__
    return D_RENT[c][i];
#else
    return RENT[c][i];
#endif
}

DEAL_HD DEAL_FORCEINLINE uint8_t tbl_count(int k) {
#ifdef __CUDA_ARCH__
    return D_COUNTS[k];
#else
    return COUNTS[k];
#endif
}

DEAL_HD DEAL_FORCEINLINE uint8_t tbl_value(int k) {
#ifdef __CUDA_ARCH__
    return D_VALUE[k];
#else
    return VALUE[k];
#endif
}

DEAL_HD DEAL_FORCEINLINE uint16_t tbl_wcol_mask(int j) {
#ifdef __CUDA_ARCH__
    return D_WCOL_MASK[j];
#else
    return WCOL_MASK[j];
#endif
}

DEAL_HD DEAL_FORCEINLINE uint8_t tbl_rent2(int ki, int side) {
#ifdef __CUDA_ARCH__
    return D_RENT2[ki][side];
#else
    return RENT2[ki][side];
#endif
}

DEAL_HD DEAL_FORCEINLINE uint8_t tbl_refill(int i) {
#ifdef __CUDA_ARCH__
    return D_REFILL_ORDER[i];
#else
    return REFILL_ORDER[i];
#endif
}

DEAL_HD DEAL_FORCEINLINE uint8_t tbl_overflow(int i) {
#ifdef __CUDA_ARCH__
    return D_OVERFLOW_ORDER[i];
#else
    return OVERFLOW_ORDER[i];
#endif
}

DEAL_HD DEAL_FORCEINLINE SwapEntry tbl_swap(int idx) {
#ifdef __CUDA_ARCH__
    return D_SWAPS_TBL.entries[idx];
#else
    return SWAPS_TBL.entries[idx];
#endif
}

DEAL_HD DEAL_FORCEINLINE uint8_t tbl_swap_start(int c) {
#ifdef __CUDA_ARCH__
    return D_SWAPS_TBL.color_start[c];
#else
    return SWAPS_TBL.color_start[c];
#endif
}

DEAL_HD DEAL_FORCEINLINE uint8_t tbl_swap_end(int c) {
#ifdef __CUDA_ARCH__
    return D_SWAPS_TBL.color_end[c];
#else
    return SWAPS_TBL.color_end[c];
#endif
}

DEAL_HD DEAL_FORCEINLINE uint8_t rt_slot_val(int s) {
    return tbl_value(slot_kind(s));
}

DEAL_HD DEAL_FORCEINLINE bool rt_slot_ok(int s) {
    int c = s / 9;
    int j = s % 9;
    return (j == 0) || (((tbl_wcol_mask(j) >> c) & 1u) != 0u);
}

DEAL_HD DEAL_FORCEINLINE bool rt_is_pay_slot(int s) {
    return rt_slot_ok(s) && ((s % 9) != 1);
}

DEAL_HD DEAL_FORCEINLINE bool rt_is_wild_slot(int s) {
    return rt_slot_ok(s) && ((s % 9) != 0);
}

// ---- Observation Layout (exact match to engine_v62.py) -------------------------------------
constexpr int SEAT_OBS = 153;
constexpr int O_DISC = 40 + 5 * SEAT_OBS;       // 805
constexpr int O_TAIL = O_DISC + 40;             // 845
constexpr int O_MISC = O_DISC + 41;             // 846
constexpr int O_PEND = O_MISC + 10;             // 856
constexpr int V5_OBS_SIZE = 1059;
constexpr int O_LOOSE = V5_OBS_SIZE;            // 1059
constexpr int O_PEND_LOOSE = O_LOOSE + 10;      // 1069
constexpr int V6_OBS_SIZE = O_PEND_LOOSE + 2;   // 1071
constexpr int SEAT_B = 110;
constexpr int O_PILEB = V6_OBS_SIZE;            // 1071
constexpr int O_PEND_DBB = O_PILEB + 5 * SEAT_B;// 1621
constexpr int V61_OBS_SIZE = O_PEND_DBB + 1;    // 1622
constexpr int O_PEND_TGT = V61_OBS_SIZE;        // 1622
constexpr int O_PEND_Q = O_PEND_TGT + 5;        // 1627
constexpr int OBS_SIZE = O_PEND_Q + 1;          // 1628

constexpr int PRIV_OBS_SIZE = 220;
constexpr int PRIV_DECK_OFF = 160;
constexpr int PRIV_THREAT_OFF = 200;

static_assert(O_DISC == 805, "O_DISC mismatch");
static_assert(O_PEND == 856, "O_PEND mismatch");
static_assert(OBS_SIZE == 1628, "OBS_SIZE mismatch");
static_assert(PRIV_OBS_SIZE == 220, "PRIV_OBS_SIZE mismatch");

// Fill OBS_SCALE[1628] and PRIV_OBS_SCALE[220] identically to engine_v62.py.
DEAL_HD inline void fill_obs_scale(float out[OBS_SIZE]) {
    for (int i = 0; i < OBS_SIZE; ++i) out[i] = 1.0f;
    for (int i = 0; i < 5; ++i) {
        out[40 + i * SEAT_OBS + 150] = 7.0f;
        out[40 + i * SEAT_OBS + 152] = 3.0f;
        out[O_LOOSE + i * 2] = 3.0f;
        out[O_LOOSE + i * 2 + 1] = 2.0f;
    }
    out[O_DISC + 40] = 106.0f;
    out[O_MISC + 0] = 3.0f;
    out[O_MISC + 1] = 4.0f;
    out[O_MISC + 2] = 200.0f;
    out[O_PEND + 10] = 10.0f;
    out[O_PEND + 11] = 3.0f;
    out[O_PEND_Q] = 4.0f;
}

DEAL_HD inline void fill_priv_obs_scale(float out[PRIV_OBS_SIZE]) {
    for (int b = 0; b < 5; ++b) {
        for (int k = 0; k < N_KINDS; ++k) {
            out[b * N_KINDS + k] = static_cast<float>(tbl_count(k));
        }
    }
    for (int i = 0; i < 20; ++i) {
        out[PRIV_THREAT_OFF + i] = 1.0f;
    }
}

// ---- Deterministic PCG32 PRNG (host & device) ----------------------------------------------
struct PCG32 {
    uint64_t state;
    uint64_t inc;

    DEAL_HD void seed(uint64_t initstate, uint64_t initseq = 0xda3e39cb94b95bdbULL) {
        state = 0U;
        inc = (initseq << 1u) | 1u;
        next_u32();
        state += initstate;
        next_u32();
    }

    DEAL_HD DEAL_FORCEINLINE uint32_t next_u32() {
        uint64_t oldstate = state;
        state = oldstate * 6364136223846793005ULL + inc;
        uint32_t xorshifted = static_cast<uint32_t>(((oldstate >> 18u) ^ oldstate) >> 27u);
        uint32_t rot = static_cast<uint32_t>(oldstate >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
    }

    DEAL_HD DEAL_FORCEINLINE uint32_t bounded(uint32_t bound) {
        if (bound <= 1u) return 0u;
        uint32_t threshold = (-bound) % bound;
        for (;;) {
            uint32_t r = next_u32();
            if (r >= threshold) return r % bound;
        }
    }
};

// ---- 64-byte Public Action History Ring Buffer ---------------------------------------------
constexpr int HIST_CAP = 16;
constexpr int HIST_BYTES = HIST_CAP * 4;  // 64 bytes

struct HistEntry {
    uint8_t seat;    // acting player 0..4
    uint8_t kind;    // public action category (0..21)
    uint8_t target;  // target seat 0..4, or 255 if none
    uint8_t aux;     // public card/colour/amount/pile info (255 for hidden discard)
};
static_assert(sizeof(HistEntry) == 4, "HistEntry must be 4 bytes");

// ---- Tiny host/device string helper for check_invariants -----------------------------------
namespace detail {
DEAL_HD inline void append_str(char* buf, int cap, int& pos, const char* s) {
    if (!buf || cap <= 0) return;
    while (*s && pos < cap - 1) {
        buf[pos++] = *s++;
    }
    buf[pos] = '\0';
}

DEAL_HD inline void append_int(char* buf, int cap, int& pos, int v) {
    if (!buf || cap <= 0) return;
    if (v < 0) {
        if (pos < cap - 1) buf[pos++] = '-';
        v = -v;
    }
    char tmp[16];
    int n = 0;
    do {
        tmp[n++] = static_cast<char>('0' + (v % 10));
        v /= 10;
    } while (v > 0 && n < 16);
    while (n > 0 && pos < cap - 1) {
        buf[pos++] = tmp[--n];
    }
    buf[pos] = '\0';
}
}  // namespace detail

// ---- Flat POD DealState --------------------------------------------------------------------
struct DealState {
    // Player-indexed zones
    uint8_t hand[MAX_PLAYERS][N_KINDS];
    uint8_t bank[MAX_PLAYERS][N_KINDS];
    uint8_t tab[MAX_PLAYERS][2 * N_SLOTS];  // pile A: 0..89, pile B: 90..179
    uint8_t house[MAX_PLAYERS][20];         // pile A: 0..9, pile B: 10..19
    uint8_t hotel[MAX_PLAYERS][20];         // pile A: 0..9, pile B: 10..19
    uint8_t loose[MAX_PLAYERS][2];          // [0]=House, [1]=Hotel

    // Shared piles
    uint8_t deck[DECK_SIZE];
    uint8_t disc[N_KINDS];
    uint8_t deck_len;
    uint8_t n_disc;

    // Rule options & game scalars
    uint8_t n;
    uint8_t wild_cap;
    uint8_t min_plain;
    uint8_t double_any;
    uint8_t playmdeal_classic;
    uint16_t max_turns;
    uint16_t turn_count;

    uint8_t turn;
    uint8_t plays;
    uint8_t wild_left;
    uint8_t phase;
    uint8_t to_act;
    uint8_t done;
    int8_t winner;

    // Pending action state
    int8_t ptype;
    int8_t actor;
    int8_t pt;
    int16_t parg0;      // MONEY: amt, SLY: slot/LOOSE_ARG+b, FORCED: s, DEALB: col
    int16_t parg1;      // FORCED: s2, else -1
    int16_t owed;
    uint8_t jsn_n;

    // Forced deal first-half target
    int8_t f_target_p;  // -1 when None
    int16_t f_target_s;

    // Fixed-size pending queue (max 4 targets)
    uint8_t q_len;
    uint8_t q_tgt[MAX_OPP];
    int16_t q_arg0[MAX_OPP];
    int16_t q_arg1[MAX_OPP];

    // Per-player cached set count, column totals, pile-B occupancy
    int8_t cache_sets[MAX_PLAYERS];         // -1 = dirty
    uint8_t cache_tots[MAX_PLAYERS][20];
    uint8_t cache_has_b[MAX_PLAYERS];

    // 64-byte public action history ring buffer (never alters OBS_SIZE/PRIV_OBS_SIZE)
    HistEntry hist[HIST_CAP];
    uint8_t hist_head;
    uint8_t hist_len;

    // Deterministic reshuffle override buffer (for bitwise diff-testing against Python)
    uint8_t reshuffle_buf[DECK_SIZE];
    uint8_t reshuffle_len;

    // Per-env deterministic RNG
    PCG32 rng;

    // ---- Initialization --------------------------------------------------------------------
    DEAL_HD void init_empty(int n_players, uint64_t seed_val, int max_t = 200, int wild_moves = -1,
                            bool all_wild_sets = false, bool double_any_rent = true,
                            bool playmdeal_classic_ = false) {
        n = static_cast<uint8_t>(n_players);
        max_turns = static_cast<uint16_t>(max_t);
        playmdeal_classic = playmdeal_classic_ ? 1u : 0u;
        if (wild_moves < 0) wild_moves = playmdeal_classic_ ? 6 : 4;
        wild_cap = static_cast<uint8_t>(wild_moves);
        min_plain = all_wild_sets ? 0u : 1u;
        double_any = double_any_rent ? 1u : 0u;

        for (int p = 0; p < MAX_PLAYERS; ++p) {
            for (int k = 0; k < N_KINDS; ++k) {
                hand[p][k] = 0;
                bank[p][k] = 0;
            }
            for (int s = 0; s < 2 * N_SLOTS; ++s) tab[p][s] = 0;
            for (int c = 0; c < 20; ++c) {
                house[p][c] = 0;
                hotel[p][c] = 0;
                cache_tots[p][c] = 0;
            }
            loose[p][0] = 0;
            loose[p][1] = 0;
            cache_sets[p] = -1;
            cache_has_b[p] = 0;
        }
        for (int k = 0; k < N_KINDS; ++k) disc[k] = 0;
        n_disc = 0;
        deck_len = 0;
        for (int k = 0; k < N_KINDS; ++k) {
            for (int c = 0; c < tbl_count(k); ++c) {
                deck[deck_len++] = static_cast<uint8_t>(k);
            }
        }
        turn = 0;
        turn_count = 0;
        plays = 0;
        wild_left = 0;
        phase = PLAY;
        to_act = 0;
        done = 0;
        winner = -1;
        ptype = -1;
        actor = -1;
        pt = -1;
        parg0 = -1;
        parg1 = -1;
        owed = 0;
        jsn_n = 0;
        f_target_p = -1;
        f_target_s = -1;
        q_len = 0;
        for (int i = 0; i < MAX_OPP; ++i) {
            q_tgt[i] = 0;
            q_arg0[i] = -1;
            q_arg1[i] = -1;
        }
        for (int i = 0; i < HIST_CAP; ++i) {
            hist[i] = {0, 0, 255, 255};
        }
        hist_head = 0;
        hist_len = 0;
        reshuffle_len = 0;
        rng.seed(seed_val);
    }

    DEAL_HD void reset(int n_players, uint64_t seed_val, int max_t = 200, int wild_moves = -1,
                       bool all_wild_sets = false, bool double_any_rent = true,
                       bool playmdeal_classic_ = false) {
        init_empty(n_players, seed_val, max_t, wild_moves, all_wild_sets, double_any_rent, playmdeal_classic_);
        shuffle_deck();
        for (int p = 0; p < n; ++p) {
            _draw(p, 5);
        }
        _start_turn();
    }

    // Exact Python list.pop() match: deck106[105] is drawn first.
    DEAL_HD void set_deck_and_deal(const uint8_t deck106[DECK_SIZE]) {
        uint64_t keep_state = rng.state;
        uint64_t keep_inc = rng.inc;
        init_empty(n, 0, max_turns, wild_cap, min_plain == 0, double_any != 0, playmdeal_classic != 0);
        rng.state = keep_state;
        rng.inc = keep_inc;
        for (int i = 0; i < DECK_SIZE; ++i) {
            deck[i] = deck106[i];
        }
        deck_len = DECK_SIZE;
        for (int p = 0; p < n; ++p) {
            _draw(p, 5);
        }
        _start_turn();
    }

    DEAL_HD void set_next_reshuffle(const uint8_t* cards, int len) {
        if (len < 0) len = 0;
        if (len > DECK_SIZE) len = DECK_SIZE;
        for (int i = 0; i < len; ++i) {
            reshuffle_buf[i] = cards[i];
        }
        reshuffle_len = static_cast<uint8_t>(len);
    }

    DEAL_HD void shuffle_deck() {
        for (int i = static_cast<int>(deck_len) - 1; i > 0; --i) {
            uint32_t j = rng.bounded(static_cast<uint32_t>(i + 1));
            uint8_t tmp = deck[i];
            deck[i] = deck[j];
            deck[j] = tmp;
        }
    }

    // ---- Helpers ---------------------------------------------------------------------------
    DEAL_HD DEAL_FORCEINLINE int hand_sum(int p) const {
        int s = 0;
        for (int k = 0; k < N_KINDS; ++k) s += hand[p][k];
        return s;
    }

    DEAL_HD DEAL_FORCEINLINE int opp(int r) const {
        int t = static_cast<int>(to_act) + 1 + r;
        return (t >= n) ? (t - n) : t;
    }

    DEAL_HD DEAL_FORCEINLINE int pile_total(int p, int col) const {
        const uint8_t* t = tab[p] + col * 9;
        return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7] + t[8];
    }

    DEAL_HD DEAL_FORCEINLINE int total(int p, int c) const {
        return pile_total(p, c) + pile_total(p, 10 + c);
    }

    DEAL_HD DEAL_FORCEINLINE bool complete(int p, int c) const {
        int ta = pile_total(p, c);
        return ta >= tbl_size(c) && (ta - tab[p][c * 9 + 1]) >= min_plain;
    }

    DEAL_HD DEAL_FORCEINLINE bool pile_complete(int p, int col) const {
        int c = (col >= 10) ? (col - 10) : col;
        int tb = pile_total(p, col);
        return tb >= tbl_size(c) && (tb - tab[p][col * 9 + 1]) >= min_plain;
    }

    // Returns 0 (pile A), 1 (pile B), or -1 (both complete).
    DEAL_HD DEAL_FORCEINLINE int free_pile(int p, int c) const {
        if (!complete(p, c)) return 0;
        return pile_complete(p, 10 + c) ? -1 : 1;
    }

    DEAL_HD DEAL_FORCEINLINE bool can_take(int p, int s) const {
        int pile = free_pile(p, s / 9);
        return (pile >= 0) && (tab[p][pile * 90 + s] > 0);
    }

    DEAL_HD void _refresh(int p) const {
        auto* self = const_cast<DealState*>(this);
        const uint8_t* t = tab[p];
        uint8_t hb = 0;
        for (int s = 90; s < 180; ++s) {
            if (t[s]) {
                hb = 1;
                break;
            }
        }
        self->cache_has_b[p] = hb;
        int k = 0;
        for (int c = 0; c < N_COLORS; ++c) {
            int ta = pile_total(p, c);
            self->cache_tots[p][c] = static_cast<uint8_t>(ta);
            if (ta >= tbl_size(c) && (ta - t[c * 9 + 1]) >= min_plain) ++k;
            self->cache_tots[p][10 + c] = hb ? static_cast<uint8_t>(pile_total(p, 10 + c)) : 0;
        }
        self->cache_sets[p] = static_cast<int8_t>(k);
    }

    DEAL_HD DEAL_FORCEINLINE int sets(int p) const {
        if (cache_sets[p] < 0) _refresh(p);
        return cache_sets[p];
    }

    DEAL_HD int count_sets(int p) const {
        int k = 0;
        for (int c = 0; c < N_COLORS; ++c) {
            if (complete(p, c)) ++k;
        }
        return k;
    }

    DEAL_HD int _pile_rent(int p, int col) const {
        const uint8_t* t = tab[p] + col * 9;
        int c = (col >= 10) ? (col - 10) : col;
        int tot = t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7] + t[8];
        if (tot - t[1] < 1) return 0;  // empty or only any-colour wilds
        if (tot >= tbl_size(c)) {
            int r = tbl_rent(c, tbl_size(c) - 1);
            if ((tot - t[1]) >= min_plain) {
                r += 3 * house[p][col] + 4 * hotel[p][col];
            }
            return r;
        }
        return tbl_rent(c, tot - 1);
    }

    DEAL_HD int rent(int p, int c) const {
        int ra = _pile_rent(p, c);
        int rb = _pile_rent(p, 10 + c);
        return (ra >= rb) ? ra : rb;
    }

    DEAL_HD bool _payable(int p) const {
        for (int k = 0; k < N_KINDS; ++k) {
            if (bank[p][k]) return true;
        }
        for (int c = 0; c < 20; ++c) {
            if (house[p][c] || hotel[p][c]) return true;
        }
        if (!playmdeal_classic && (loose[p][0] || loose[p][1])) return true;
        const uint8_t* t = tab[p];
        bool hb = false;
        if (cache_sets[p] >= 0) {
            hb = (cache_has_b[p] != 0);
        } else {
            for (int s = 90; s < 180; ++s) {
                if (t[s]) {
                    hb = true;
                    break;
                }
            }
        }
        if (hb) {
            for (int s = 0; s < N_SLOTS; ++s) {
                if (rt_is_pay_slot(s) && (t[s] || t[s + 90])) return true;
            }
        } else {
            for (int s = 0; s < N_SLOTS; ++s) {
                if (rt_is_pay_slot(s) && t[s]) return true;
            }
        }
        return false;
    }

    // ---- Table Normalization & Transfers ---------------------------------------------------
    DEAL_HD void _norm(int p, int c) {
        uint8_t* t = tab[p];
        int a = c * 9;
        int b = a + 90;
        int sz = tbl_size(c);
        int mp = min_plain;
        int ta = t[a] + t[a + 1] + t[a + 2] + t[a + 3] + t[a + 4] + t[a + 5] + t[a + 6] + t[a + 7] + t[a + 8];
        int nra = ta - t[a + 1];
        bool has_bc = false;
        for (int j = 0; j < 9; ++j) {
            if (t[b + j]) {
                has_bc = true;
                break;
            }
        }
        if (!(nra >= mp && ta >= sz) && has_bc) {
            for (int idx = 0; idx < 9; ++idx) {
                int j = tbl_refill(idx);
                while (t[b + j] && !(nra >= mp && ta >= sz)) {
                    --t[b + j];
                    ++t[a + j];
                    ++ta;
                    if (j != 1) ++nra;
                }
            }
        }
        if (ta > sz && nra >= mp) {
            for (int idx = 0; idx < 9; ++idx) {
                int j = tbl_overflow(idx);
                while (ta > sz && t[a + j] && (j == 1 || nra > mp)) {
                    --t[a + j];
                    ++t[b + j];
                    --ta;
                    if (j != 1) --nra;
                }
            }
        }
        if (playmdeal_classic && nra == 0 && (t[a + 1] || t[b + 1])) {
            loose[p][0] = static_cast<uint8_t>(loose[p][0] + t[a + 1] + t[b + 1]);
            t[a + 1] = 0;
            t[b + 1] = 0;
        }
        uint8_t* hs = house[p];
        uint8_t* ht = hotel[p];
        for (int pass = 0; pass < 2; ++pass) {
            int col = (pass == 0) ? c : (c + 10);
            if ((hs[col] || ht[col]) && !pile_complete(p, col)) {
                if (playmdeal_classic) {
                    bank[p][HOUSE] = static_cast<uint8_t>(bank[p][HOUSE] + hs[col]);
                    bank[p][HOTEL] = static_cast<uint8_t>(bank[p][HOTEL] + ht[col]);
                } else {
                    loose[p][0] = static_cast<uint8_t>(loose[p][0] + hs[col]);
                    loose[p][1] = static_cast<uint8_t>(loose[p][1] + ht[col]);
                }
                hs[col] = 0;
                ht[col] = 0;
            }
        }
        cache_sets[p] = -1;
    }

    DEAL_HD void _land(int p, int c, int j) {
        uint8_t* t = tab[p];
        int a = c * 9;
        int ta = t[a] + t[a + 1] + t[a + 2] + t[a + 3] + t[a + 4] + t[a + 5] + t[a + 6] + t[a + 7] + t[a + 8];
        if ((ta - t[a + 1]) >= min_plain && ta >= tbl_size(c)) {
            ++t[a + 90 + j];
            cache_sets[p] = -1;
        } else {
            ++t[a + j];
            bool need_norm = (ta + 1 > tbl_size(c));
            if (!need_norm) {
                for (int s = 90; s < 180; ++s) {
                    if (t[s]) {
                        need_norm = true;
                        break;
                    }
                }
            }
            if (need_norm) {
                _norm(p, c);
            } else {
                cache_sets[p] = -1;
            }
        }
    }

    DEAL_HD void _take(int p, int s) {
        int pile = free_pile(p, s / 9);
        --tab[p][pile * 90 + s];
        _norm(p, s / 9);
    }

    DEAL_HD void _draw(int p, int k) {
        uint8_t* h = hand[p];
        for (int step_i = 0; step_i < k; ++step_i) {
            if (deck_len == 0) {
                if (n_disc == 0) return;
                if (reshuffle_len > 0) {
                    for (int i = 0; i < reshuffle_len; ++i) {
                        deck[i] = reshuffle_buf[i];
                    }
                    deck_len = reshuffle_len;
                    reshuffle_len = 0;
                    for (int kind = 0; kind < N_KINDS; ++kind) disc[kind] = 0;
                    n_disc = 0;
                } else {
                    for (int kind = 0; kind < N_KINDS; ++kind) {
                        uint8_t cnt = disc[kind];
                        for (uint8_t m = 0; m < cnt; ++m) {
                            deck[deck_len++] = static_cast<uint8_t>(kind);
                        }
                        disc[kind] = 0;
                    }
                    n_disc = 0;
                    shuffle_deck();
                }
            }
            uint8_t card = deck[--deck_len];
            ++h[card];
        }
    }

    DEAL_HD void _start_turn() {
        int p = turn;
        if (sets(p) >= 3) {
            done = 1;
            winner = static_cast<int8_t>(p);
            return;
        }
        _draw(p, (hand_sum(p) == 0) ? 5 : 2);
        plays = 3;
        wild_left = wild_cap;
        phase = PLAY;
        to_act = static_cast<uint8_t>(p);
    }

    DEAL_HD void _next_turn() {
        ++turn_count;
        if (turn_count >= max_turns) {
            done = 1;
            return;
        }
        turn = static_cast<uint8_t>((turn + 1) % n);
        _start_turn();
    }

    DEAL_HD DEAL_FORCEINLINE void _use(int p, int k) {
        --hand[p][k];
        ++disc[k];
        ++n_disc;
    }

    // ---- Pending Actions & Resolution ------------------------------------------------------
    DEAL_HD void _begin_single(int8_t typ, int act_p, uint8_t tgt, int16_t arg0, int16_t arg1 = -1) {
        ptype = typ;
        actor = static_cast<int8_t>(act_p);
        q_len = 1;
        q_tgt[0] = tgt;
        q_arg0[0] = arg0;
        q_arg1[0] = arg1;
        _next_target();
    }

    DEAL_HD void _begin_all_opps(int8_t typ, int act_p, int16_t amt) {
        ptype = typ;
        actor = static_cast<int8_t>(act_p);
        q_len = static_cast<uint8_t>(n - 1);
        for (int i = 1; i < n; ++i) {
            q_tgt[i - 1] = static_cast<uint8_t>((act_p + i) % n);
            q_arg0[i - 1] = amt;
            q_arg1[i - 1] = -1;
        }
        _next_target();
    }

    DEAL_HD void _next_target() {
        while (q_len > 0) {
            uint8_t t = q_tgt[0];
            int16_t a0 = q_arg0[0];
            int16_t a1 = q_arg1[0];
            --q_len;
            for (int i = 0; i < q_len; ++i) {
                q_tgt[i] = q_tgt[i + 1];
                q_arg0[i] = q_arg0[i + 1];
                q_arg1[i] = q_arg1[i + 1];
            }
            pt = static_cast<int8_t>(t);
            parg0 = a0;
            parg1 = a1;
            if (ptype == MONEY_T && !_payable(t)) {
                continue;
            }
            phase = RESPOND;
            to_act = t;
            jsn_n = 0;
            return;
        }
        ptype = -1;
        actor = -1;
        pt = -1;
        parg0 = -1;
        parg1 = -1;
        owed = 0;
        jsn_n = 0;
        phase = PLAY;
        to_act = turn;
    }

    DEAL_HD void _deal_breaker(int act_p, int t, int col) {
        int c = (col >= 10) ? (col - 10) : col;
        uint8_t* tt = tab[t];
        uint8_t* ta = tab[act_p];
        int b = col * 9;
        uint8_t cards[9];
        for (int j = 0; j < 9; ++j) {
            cards[j] = tt[b + j];
            tt[b + j] = 0;
        }
        uint8_t h_in = house[t][col];
        uint8_t t_in = hotel[t][col];
        house[t][col] = 0;
        hotel[t][col] = 0;
        _norm(t, c);

        int a = c * 9;
        bool a_empty = true;
        for (int j = 0; j < 9; ++j) {
            if (ta[a + j]) {
                a_empty = false;
                break;
            }
        }
        int dest;
        if (a_empty) {
            dest = 0;
            for (int j = 0; j < 9; ++j) ta[a + j] = cards[j];
        } else if (!complete(act_p, c)) {
            dest = 0;
            for (int j = 0; j < 9; ++j) {
                ta[a + 90 + j] = ta[a + j];
                ta[a + j] = cards[j];
            }
        } else {
            dest = 1;
            for (int j = 0; j < 9; ++j) {
                ta[a + 90 + j] = static_cast<uint8_t>(ta[a + 90 + j] + cards[j]);
            }
        }
        int dcol = dest * 10 + c;
        if (h_in) {
            if (pile_complete(act_p, dcol) && !house[act_p][dcol]) {
                house[act_p][dcol] = 1;
            } else if (playmdeal_classic) {
                ++bank[act_p][HOUSE];
            } else {
                ++loose[act_p][0];
            }
        }
        if (t_in) {
            if (pile_complete(act_p, dcol) && (house[act_p][dcol] || playmdeal_classic) && !hotel[act_p][dcol]) {
                hotel[act_p][dcol] = 1;
            } else if (playmdeal_classic) {
                ++bank[act_p][HOTEL];
            } else {
                ++loose[act_p][1];
            }
        }
        _norm(act_p, c);
    }

    DEAL_HD bool _resolve() {
        int typ = ptype;
        int act_p = actor;
        int t = pt;
        if (typ == MONEY_T) {
            phase = PAY;
            to_act = static_cast<uint8_t>(t);
            owed = parg0;
            return true;
        }
        if (typ == SLY_T) {
            int arg = parg0;
            if (arg >= LOOSE_ARG) {
                --loose[t][arg - LOOSE_ARG];
                ++loose[act_p][arg - LOOSE_ARG];
            } else {
                _take(t, arg);
                if (playmdeal_classic && (arg % 9) == 1) {
                    ++loose[act_p][0];
                } else {
                    _land(act_p, arg / 9, arg % 9);
                }
            }
        } else if (typ == FORCED_T) {
            int s = parg0;
            int s2 = parg1;
            if (s >= LOOSE_ARG) {
                --loose[t][s - LOOSE_ARG];
            } else {
                _take(t, s);
            }
            if (s2 >= LOOSE_ARG) {
                --loose[act_p][s2 - LOOSE_ARG];
            } else {
                _take(act_p, s2);
            }
            if (s >= LOOSE_ARG) {
                ++loose[act_p][s - LOOSE_ARG];
            } else if (playmdeal_classic && (s % 9) == 1) {
                ++loose[act_p][0];
            } else {
                _land(act_p, s / 9, s % 9);
            }
            if (s2 >= LOOSE_ARG) {
                ++loose[t][s2 - LOOSE_ARG];
            } else if (playmdeal_classic && (s2 % 9) == 1) {
                ++loose[t][0];
            } else {
                int c_land = s2 / 9;
                int j2 = s2 % 9;
                if (playmdeal_classic && j2 >= 2) {
                    uint16_t alt_m = tbl_wcol_mask(j2) & static_cast<uint16_t>(~(1u << c_land));
                    int c_alt = 0;
                    while (c_alt < N_COLORS && !((alt_m >> c_alt) & 1u)) ++c_alt;
                    if (c_alt < N_COLORS) {
                        int ta_o = pile_total(t, c_land);
                        bool comp_o = (!complete(t, c_land) && (ta_o + 1) >= tbl_size(c_land)
                                       && (ta_o - static_cast<int>(tab[t][c_land * 9 + 1]) + 1) >= min_plain);
                        if (comp_o) {
                            int ta_a = pile_total(t, c_alt);
                            bool comp_a = (!complete(t, c_alt) && (ta_a + 1) >= tbl_size(c_alt)
                                           && (ta_a - static_cast<int>(tab[t][c_alt * 9 + 1]) + 1) >= min_plain);
                            if (!comp_a) {
                                c_land = c_alt;
                            }
                        }
                    }
                }
                _land(t, c_land, j2);
            }
        } else {
            _deal_breaker(act_p, t, parg0);
        }
        return false;
    }

    DEAL_HD void _chain_end() {
        if ((jsn_n & 1u) != 0u || !_resolve()) {
            _next_target();
        }
    }

    DEAL_HD void _pay(int p, int a) {
        int payee = actor;
        int v = 0;
        if (a < A_PAYSLOT) {
            int k = a - A_PAYBANK;
            --bank[p][k];
            ++bank[payee][k];
            v = tbl_value(k);
        } else if (a < A_PAYHOUSE || (a >= A_PAYSLOTB && a < A_PAYHOUSEB)) {
            int s = (a < A_PAYHOUSE) ? (a - A_PAYSLOT) : (a - A_PAYSLOTB);
            int pile = (a < A_PAYHOUSE) ? 0 : 1;
            --tab[p][pile * 90 + s];
            _norm(p, s / 9);
            _land(payee, s / 9, s % 9);
            v = rt_slot_val(s);
        } else if (a < A_PAYHOTEL || (a >= A_PAYHOUSEB && a < A_PAYHOTELB)) {
            int col = (a < A_PAYHOTEL) ? (a - A_PAYHOUSE) : (10 + a - A_PAYHOUSEB);
            house[p][col] = 0;
            if (!playmdeal_classic && hotel[p][col]) {
                hotel[p][col] = 0;
                ++loose[p][1];
            }
            ++bank[payee][HOUSE];
            v = 3;
        } else if (a < A_DISCARD || (a >= A_PAYHOTELB && a < A_HOUSEB)) {
            int col = (a < A_DISCARD) ? (a - A_PAYHOTEL) : (10 + a - A_PAYHOTELB);
            hotel[p][col] = 0;
            ++bank[payee][HOTEL];
            v = 4;
        } else if (a == A_PAYLHOUSE) {
            --loose[p][0];
            ++bank[payee][HOUSE];
            v = 3;
        } else {
            --loose[p][1];
            ++bank[payee][HOTEL];
            v = 4;
        }
        owed = static_cast<int16_t>(owed - v);
        if (owed <= 0 || !_payable(p)) {
            owed = 0;
            _next_target();
        }
    }

    // ---- Public History Ring Buffer Helper -------------------------------------------------
    DEAL_HD DEAL_FORCEINLINE void record_hist(uint8_t seat, uint8_t kind, uint8_t target, uint8_t aux) {
        hist[hist_head] = {seat, kind, target, aux};
        hist_head = static_cast<uint8_t>((hist_head + 1) & (HIST_CAP - 1));
        if (hist_len < HIST_CAP) ++hist_len;
    }

    // ---- Legal Mask (returns number of legal actions) --------------------------------------
    // Writes 0/1 to mask[0..NUM_ACTIONS-1]. If single_action != nullptr and count == 1, stores it.
    DEAL_HD int legal_mask(uint8_t mask[NUM_ACTIONS], int* single_action = nullptr) const {
        for (int i = 0; i < NUM_ACTIONS; ++i) mask[i] = 0;
        if (done) return 0;

        int cnt = 0;
        int last_a = -1;
#define DEAL_MARK(act_id)          \
    do {                           \
        int _a = (act_id);         \
        mask[_a] = 1;              \
        ++cnt;                     \
        last_a = _a;               \
    } while (0)

        int p = to_act;
        const uint8_t* h = hand[p];
        uint8_t ph = phase;

        if (ph == PLAY) {
            DEAL_MARK(A_END);
            const uint8_t* tb = tab[p];
            int mp = min_plain;
            bool tots_ready = false;
            const uint8_t* tots = nullptr;
            bool has_b = false;

            if (wild_left > 0) {
                if (cache_sets[p] < 0) _refresh(p);
                tots = cache_tots[p];
                has_b = (cache_has_b[p] != 0);
                tots_ready = true;

                int sum_a = 0, sum_plain_a = 0;
                for (int c = 0; c < N_COLORS; ++c) {
                    sum_a += tots[c];
                    sum_plain_a += tb[c * 9];
                }
                if (sum_a != sum_plain_a) {
                    for (int s = 0; s < N_SLOTS; ++s) {
                        if (rt_is_wild_slot(s) && tb[s]) {
                            int c_src = s / 9;
                            int j = s % 9;
                            uint16_t cm = tbl_wcol_mask(j);
                            for (int c2 = 0; c2 < N_COLORS; ++c2) {
                                if (c2 != c_src && ((cm >> c2) & 1u)) {
                                    if (playmdeal_classic && j == 1 &&
                                        (static_cast<int>(tots[c2]) - static_cast<int>(tb[c2 * 9 + 1])) <= 0) {
                                        continue;
                                    }
                                    DEAL_MARK(A_MOVE + s * 10 + c2);
                                }
                            }
                        }
                    }
                }
                if (has_b) {
                    int sum_b = 0, sum_plain_b = 0;
                    for (int c = 0; c < N_COLORS; ++c) {
                        sum_b += tots[10 + c];
                        sum_plain_b += tb[90 + c * 9];
                    }
                    if (sum_b != sum_plain_b) {
                        for (int s = 0; s < N_SLOTS; ++s) {
                            if (rt_is_wild_slot(s) && tb[90 + s]) {
                                int c_src = s / 9;
                                int j = s % 9;
                                uint16_t cm = tbl_wcol_mask(j);
                                for (int c2 = 0; c2 < N_COLORS; ++c2) {
                                    if (c2 != c_src && ((cm >> c2) & 1u)) {
                                        if (playmdeal_classic && j == 1 &&
                                            (static_cast<int>(tots[c2]) - static_cast<int>(tb[c2 * 9 + 1])) <= 0) {
                                            continue;
                                        }
                                        DEAL_MARK(A_MOVEB + s * 10 + c2);
                                    }
                                }
                            }
                        }
                    }
                    for (int c = 0; c < N_COLORS; ++c) {
                        if (!tots[10 + c]) continue;
                        int a9 = c * 9;
                        int nra = static_cast<int>(tots[c]) - static_cast<int>(tb[a9 + 1]);
                        for (int idx = tbl_swap_start(c); idx < tbl_swap_end(c); ++idx) {
                            SwapEntry sw = tbl_swap(idx);
                            if (tb[a9 + sw.ja] && tb[a9 + 90 + sw.jb] &&
                                (sw.ja == 1 || sw.jb != 1 || nra > mp)) {
                                DEAL_MARK(A_SWAP + idx);
                            }
                        }
                    }
                }
                const uint8_t* lo = loose[p];
                if (!playmdeal_classic && (lo[0] || lo[1])) {
                    const uint8_t* hs = house[p];
                    const uint8_t* ht = hotel[p];
                    for (int c = 0; c < 8; ++c) {
                        if ((static_cast<int>(tots[c]) - static_cast<int>(tb[c * 9 + 1])) >= mp &&
                            tots[c] >= tbl_size(c)) {
                            if (lo[0] && !hs[c]) DEAL_MARK(A_PLHOUSE + c);
                            if (lo[1] && hs[c] && !ht[c]) DEAL_MARK(A_PLHOTEL + c);
                        }
                        if (has_b &&
                            (static_cast<int>(tots[c + 10]) - static_cast<int>(tb[(c + 10) * 9 + 1])) >= mp &&
                            tots[c + 10] >= tbl_size(c)) {
                            if (lo[0] && !hs[c + 10]) DEAL_MARK(A_PLHOUSEB + c);
                            if (lo[1] && hs[c + 10] && !ht[c + 10]) DEAL_MARK(A_PLHOTELB + c);
                        }
                    }
                }
                if (playmdeal_classic) {
                    if (lo[0]) {
                        for (int c = 0; c < N_COLORS; ++c) {
                            if ((static_cast<int>(tots[c]) - static_cast<int>(tb[c * 9 + 1])) > 0) {
                                DEAL_MARK(A_ATTACH_HOMELESS + c);
                            }
                        }
                    }
                    for (int c = 0; c < N_COLORS; ++c) {
                        if (tb[c * 9 + 1] || (has_b && tb[90 + c * 9 + 1])) {
                            DEAL_MARK(A_RELEASE_WANY + c);
                        }
                    }
                    const uint8_t* hs = house[p];
                    const uint8_t* ht = hotel[p];
                    bool any_bldg = false;
                    for (int c = 0; c < 8; ++c) {
                        if (hs[c] || ht[c]) {
                            any_bldg = true;
                            break;
                        }
                    }
                    if (any_bldg) {
                        bool comp8[8];
                        for (int c = 0; c < 8; ++c) {
                            comp8[c] = ((static_cast<int>(tots[c]) - static_cast<int>(tb[c * 9 + 1])) >= mp &&
                                        tots[c] >= tbl_size(c));
                        }
                        for (int idx = 0; idx < N_MOVE_BLDG; ++idx) {
                            int c1, c2;
                            decode_move_bldg(idx, c1, c2);
                            if (comp8[c2]) {
                                if (hs[c1] && !hs[c2]) DEAL_MARK(A_MOVE_HOUSE + idx);
                                if (ht[c1] && !ht[c2]) DEAL_MARK(A_MOVE_HOTEL + idx);
                            }
                        }
                    }
                }
            }

            if (plays <= 0) {
                if (single_action && cnt == 1) *single_action = last_a;
                return cnt;
            }

            for (int k = 0; k < 6; ++k) {
                if (h[k]) DEAL_MARK(A_BANK + k);
            }
            for (int k = 24; k < N_KINDS; ++k) {
                if (h[k]) DEAL_MARK(A_BANK + k);
            }
            for (int c = 0; c < N_COLORS; ++c) {
                if (h[PROP0 + c]) DEAL_MARK(A_PROP + c * 9);
            }
            for (int k = 16; k < 24; ++k) {
                if (!h[k]) continue;
                if (playmdeal_classic && k == W_ANY) {
                    DEAL_MARK(A_LAY_HOMELESS);
                    continue;
                }
                int j = k - 15;
                uint16_t cm = tbl_wcol_mask(j);
                for (int c = 0; c < N_COLORS; ++c) {
                    if ((cm >> c) & 1u) DEAL_MARK(A_PROP + c * 9 + j);
                }
            }
            if (h[PASS_GO]) DEAL_MARK(A_PASSGO);

            if (!tots_ready) {
                if (cache_sets[p] < 0) _refresh(p);
                tots = cache_tots[p];
                has_b = (cache_has_b[p] != 0);
                tots_ready = true;
            }

            if (h[HOUSE] || h[HOTEL]) {
                const uint8_t* hs = house[p];
                const uint8_t* ht = hotel[p];
                for (int c = 0; c < 8; ++c) {
                    if ((static_cast<int>(tots[c]) - static_cast<int>(tb[c * 9 + 1])) >= mp &&
                        tots[c] >= tbl_size(c)) {
                        if (h[HOUSE] && !hs[c]) DEAL_MARK(A_HOUSE + c);
                        if (h[HOTEL] && (hs[c] || playmdeal_classic) && !ht[c]) DEAL_MARK(A_HOTEL + c);
                    }
                    if (has_b &&
                        (static_cast<int>(tots[c + 10]) - static_cast<int>(tb[(c + 10) * 9 + 1])) >= mp &&
                        tots[c + 10] >= tbl_size(c)) {
                        if (h[HOUSE] && !hs[c + 10]) DEAL_MARK(A_HOUSEB + c);
                        if (h[HOTEL] && (hs[c + 10] || playmdeal_classic) && !ht[c + 10]) DEAL_MARK(A_HOTELB + c);
                    }
                }
            }

            int n_opp = n - 1;
            if (h[DEBT]) {
                for (int r = 0; r < n_opp; ++r) DEAL_MARK(A_DEBT + r);
            }
            if (h[BIRTHDAY]) DEAL_MARK(A_BDAY);

            bool sly = (h[SLY] != 0);
            bool forced = (h[FORCED] != 0);
            bool dealb = (h[DEAL_BREAKER] != 0);
            if (forced) {
                forced = (playmdeal_classic && loose[p][0] > 0);
                if (!forced) {
                    for (int c = 0; c < N_COLORS; ++c) {
                        if ((static_cast<int>(tots[c]) - static_cast<int>(tb[c * 9 + 1])) >= mp &&
                            tots[c] >= tbl_size(c)) {
                            int tb_ = tots[10 + c];
                            if (tb_ && !(tb_ >= tbl_size(c) && (tb_ - static_cast<int>(tb[90 + c * 9 + 1])) >= mp)) {
                                forced = true;
                                break;
                            }
                        } else if (tots[c]) {
                            forced = true;
                            break;
                        }
                    }
                }
            }

            if (sly || forced || dealb) {
                for (int r = 0; r < n_opp; ++r) {
                    int t = p + 1 + r;
                    if (t >= n) t -= n;
                    const uint8_t* tt = tab[t];
                    if (cache_sets[t] < 0) _refresh(t);
                    const uint8_t* ttot = cache_tots[t];
                    for (int c = 0; c < N_COLORS; ++c) {
                        int c9 = c * 9;
                        const uint8_t* row = nullptr;
                        if (ttot[c] >= tbl_size(c) && (static_cast<int>(ttot[c]) - static_cast<int>(tt[c9 + 1])) >= mp) {
                            if (dealb) DEAL_MARK(A_DEALB + r * 10 + c);
                            int tb_ = ttot[10 + c];
                            if (!tb_) continue;
                            if (tb_ >= tbl_size(c) && (tb_ - static_cast<int>(tt[90 + c9 + 1])) >= mp) {
                                if (dealb) DEAL_MARK(A_DEALBB + r * 10 + c);
                                continue;
                            }
                            if (playmdeal_classic) continue;  // PlayMDeal locks all cards in a complete color group against Steal/Swap
                            row = tt + 90 + c9;
                        } else if (ttot[c]) {
                            row = tt + c9;
                        } else {
                            continue;
                        }
                        int bs = A_SLY + r * 90 + c9;
                        int bf = A_FORCED + r * 90 + c9;
                        for (int j = 0; j < 9; ++j) {
                            if (row[j]) {
                                if (sly) DEAL_MARK(bs + j);
                                if (forced) DEAL_MARK(bf + j);
                            }
                        }
                    }
                    const uint8_t* lo = loose[t];
                    if (playmdeal_classic) {
                        if (lo[0]) {
                            if (sly) DEAL_MARK(A_SLY_HOMELESS + r);
                            if (forced) DEAL_MARK(A_FORCED_HOMELESS + r);
                        }
                    } else {
                        for (int b = 0; b < 2; ++b) {
                            if (lo[b]) {
                                if (sly) DEAL_MARK(A_SLYL + r * 2 + b);
                                if (forced) DEAL_MARK(A_FORCEDL + r * 2 + b);
                            }
                        }
                    }
                }
            }

            if (h[34] || h[35] || h[36] || h[37] || h[38] || h[R_ANY]) {
                int maxd = h[DOUBLE_RENT];
                if (plays - 1 < maxd) maxd = plays - 1;
                for (int k = 34; k < 39; ++k) {
                    if (!h[k]) continue;
                    for (int side = 0; side < 2; ++side) {
                        int c = tbl_rent2(k - 34, side);
                        if ((tots[c] - tb[c * 9 + 1] >= 1) ||
                            (has_b && (tots[10 + c] - tb[91 + c * 9] >= 1))) {
                            int base = A_RENT2 + (k - 34) * 6 + side * 3;
                            for (int d = 0; d <= maxd; ++d) DEAL_MARK(base + d);
                        }
                    }
                }
                if (h[R_ANY]) {
                    int md = double_any ? maxd : 0;
                    for (int c = 0; c < N_COLORS; ++c) {
                        if ((tots[c] - tb[c * 9 + 1] >= 1) ||
                            (has_b && (tots[10 + c] - tb[91 + c * 9] >= 1))) {
                            for (int r = 0; r < n_opp; ++r) {
                                int base = A_RENTANY + c * 12 + r * 3;
                                for (int d = 0; d <= md; ++d) DEAL_MARK(base + d);
                            }
                        }
                    }
                }
            }
            if (single_action && cnt == 1) *single_action = last_a;
            return cnt;
        }

        if (ph == RESPOND) {
            if (h[JSN]) DEAL_MARK(A_JSN);
            DEAL_MARK(A_ACCEPT);
            if (single_action && cnt == 1) *single_action = last_a;
            return cnt;
        }

        if (ph == PAY) {
            const uint8_t* bk = bank[p];
            for (int k = 0; k < 6; ++k) {
                if (bk[k]) DEAL_MARK(A_PAYBANK + k);
            }
            for (int k = 24; k < N_KINDS; ++k) {
                if (bk[k]) DEAL_MARK(A_PAYBANK + k);
            }
            const uint8_t* tb = tab[p];
            for (int s = 0; s < N_SLOTS; ++s) {
                if (rt_is_pay_slot(s) && tb[s]) DEAL_MARK(A_PAYSLOT + s);
            }
            bool hb = false;
            if (cache_sets[p] >= 0) {
                hb = (cache_has_b[p] != 0);
            } else {
                for (int s = 90; s < 180; ++s) {
                    if (tb[s]) {
                        hb = true;
                        break;
                    }
                }
            }
            if (hb) {
                for (int s = 0; s < N_SLOTS; ++s) {
                    if (rt_is_pay_slot(s) && tb[90 + s]) DEAL_MARK(A_PAYSLOTB + s);
                }
            }
            const uint8_t* hs = house[p];
            const uint8_t* ht = hotel[p];
            for (int c = 0; c < 8; ++c) {
                if (ht[c]) DEAL_MARK(A_PAYHOTEL + c);
                if (hs[c]) DEAL_MARK(A_PAYHOUSE + c);
                if (ht[c + 10]) DEAL_MARK(A_PAYHOTELB + c);
                if (hs[c + 10]) DEAL_MARK(A_PAYHOUSEB + c);
            }
            if (!playmdeal_classic) {
                if (loose[p][0]) DEAL_MARK(A_PAYLHOUSE);
                if (loose[p][1]) DEAL_MARK(A_PAYLHOTEL);
            }
            if (single_action && cnt == 1) *single_action = last_a;
            return cnt;
        }

        if (ph == DISCARD) {
            for (int k = 0; k < N_KINDS; ++k) {
                if (h[k]) DEAL_MARK(A_DISCARD + k);
            }
            if (single_action && cnt == 1) *single_action = last_a;
            return cnt;
        }

        // GIVE
        for (int s = 0; s < N_SLOTS; ++s) {
            if (can_take(p, s)) DEAL_MARK(A_GIVE + s);
        }
        if (playmdeal_classic && loose[p][0]) {
            DEAL_MARK(A_GIVE_HOMELESS);
        }
        if (single_action && cnt == 1) *single_action = last_a;
#undef DEAL_MARK
        return cnt;
    }

    // ---- Step ------------------------------------------------------------------------------
    DEAL_HD void step(int a) {
        int p = to_act;
        uint8_t* h = hand[p];
        if (a == A_END) {
            record_hist(static_cast<uint8_t>(p), 0, 255, 0);
            if (hand_sum(p) > 7) {
                phase = DISCARD;
            } else {
                _next_turn();
            }
            return;
        }
        if (a < A_PROP) {
            int k = a - A_BANK;
            record_hist(static_cast<uint8_t>(p), 1, 255, static_cast<uint8_t>(k));
            --h[k];
            ++bank[p][k];
            --plays;
            return;
        }
        if (a < A_MOVE) {
            int s = a - A_PROP;
            record_hist(static_cast<uint8_t>(p), 2, 255, static_cast<uint8_t>(s));
            --h[slot_kind(s)];
            _land(p, s / 9, s % 9);
            --plays;
        } else if (a < A_PASSGO) {
            int s = (a - A_MOVE) / 10;
            int c2 = (a - A_MOVE) % 10;
            record_hist(static_cast<uint8_t>(p), 3, 255, static_cast<uint8_t>(c2));
            --tab[p][s];
            --wild_left;
            _norm(p, s / 9);
            _land(p, c2, s % 9);
        } else if (a == A_PASSGO) {
            record_hist(static_cast<uint8_t>(p), 4, 255, 0);
            _use(p, PASS_GO);
            --plays;
            _draw(p, 2);
            return;
        } else if (a < A_HOTEL) {
            int c = a - A_HOUSE;
            record_hist(static_cast<uint8_t>(p), 5, 255, static_cast<uint8_t>(c));
            --h[HOUSE];
            house[p][c] = 1;
            --plays;
            return;
        } else if (a < A_DEBT) {
            int c = a - A_HOTEL;
            record_hist(static_cast<uint8_t>(p), 6, 255, static_cast<uint8_t>(c));
            --h[HOTEL];
            hotel[p][c] = 1;
            --plays;
            return;
        } else if (a < A_BDAY) {
            int tgt = opp(a - A_DEBT);
            record_hist(static_cast<uint8_t>(p), 7, static_cast<uint8_t>(tgt), 5);
            _use(p, DEBT);
            --plays;
            _begin_single(MONEY_T, p, static_cast<uint8_t>(tgt), 5);
        } else if (a == A_BDAY) {
            record_hist(static_cast<uint8_t>(p), 8, 255, 2);
            _use(p, BIRTHDAY);
            --plays;
            _begin_all_opps(MONEY_T, p, 2);
        } else if (a < A_FORCED) {
            int r = (a - A_SLY) / 90;
            int s = (a - A_SLY) % 90;
            int tgt = opp(r);
            record_hist(static_cast<uint8_t>(p), 9, static_cast<uint8_t>(tgt), static_cast<uint8_t>(s));
            _use(p, SLY);
            --plays;
            _begin_single(SLY_T, p, static_cast<uint8_t>(tgt), static_cast<int16_t>(s));
        } else if (a < A_GIVE) {
            int r = (a - A_FORCED) / 90;
            int s = (a - A_FORCED) % 90;
            int tgt = opp(r);
            record_hist(static_cast<uint8_t>(p), 10, static_cast<uint8_t>(tgt), static_cast<uint8_t>(s));
            _use(p, FORCED);
            --plays;
            f_target_p = static_cast<int8_t>(tgt);
            f_target_s = static_cast<int16_t>(s);
            phase = GIVE;
            return;
        } else if (a < A_DEALB) {
            int t = f_target_p;
            int s = f_target_s;
            int s2 = a - A_GIVE;
            record_hist(static_cast<uint8_t>(p), 11, static_cast<uint8_t>(t), static_cast<uint8_t>(s2));
            f_target_p = -1;
            f_target_s = -1;
            _begin_single(FORCED_T, p, static_cast<uint8_t>(t), static_cast<int16_t>(s), static_cast<int16_t>(s2));
        } else if (a < A_RENT2) {
            int r = (a - A_DEALB) / 10;
            int c = (a - A_DEALB) % 10;
            int tgt = opp(r);
            record_hist(static_cast<uint8_t>(p), 12, static_cast<uint8_t>(tgt), static_cast<uint8_t>(c));
            _use(p, DEAL_BREAKER);
            --plays;
            _begin_single(DEALB_T, p, static_cast<uint8_t>(tgt), static_cast<int16_t>(c));
        } else if (a < A_RENTANY) {
            int x = (a - A_RENT2) / 3;
            int d = (a - A_RENT2) % 3;
            int ki = x / 2;
            int side = x % 2;
            int k = 34 + ki;
            int amt = rent(p, tbl_rent2(ki, side)) << d;
            record_hist(static_cast<uint8_t>(p), 13, 255, static_cast<uint8_t>(amt > 255 ? 255 : amt));
            _use(p, k);
            for (int i = 0; i < d; ++i) _use(p, DOUBLE_RENT);
            plays = static_cast<uint8_t>(plays - (1 + d));
            _begin_all_opps(MONEY_T, p, static_cast<int16_t>(amt));
        } else if (a < A_JSN) {
            int x = (a - A_RENTANY) / 3;
            int d = (a - A_RENTANY) % 3;
            int c = x / 4;
            int r = x % 4;
            int tgt = opp(r);
            int amt = rent(p, c) << d;
            record_hist(static_cast<uint8_t>(p), 14, static_cast<uint8_t>(tgt),
                        static_cast<uint8_t>(amt > 255 ? 255 : amt));
            _use(p, R_ANY);
            for (int i = 0; i < d; ++i) _use(p, DOUBLE_RENT);
            plays = static_cast<uint8_t>(plays - (1 + d));
            _begin_single(MONEY_T, p, static_cast<uint8_t>(tgt), static_cast<int16_t>(amt));
        } else if (a == A_JSN) {
            uint8_t next_p = static_cast<uint8_t>((p == pt) ? actor : pt);
            record_hist(static_cast<uint8_t>(p), 15, next_p, static_cast<uint8_t>(jsn_n + 1));
            _use(p, JSN);
            ++jsn_n;
            to_act = next_p;
            return;
        } else if (a == A_ACCEPT) {
            record_hist(static_cast<uint8_t>(p), 16, static_cast<uint8_t>(actor >= 0 ? actor : 255), jsn_n);
            _chain_end();
        } else if (a < A_DISCARD) {
            record_hist(static_cast<uint8_t>(p), 17, static_cast<uint8_t>(actor >= 0 ? actor : 255),
                        static_cast<uint8_t>((a - A_PAYBANK) & 0xFF));
            _pay(p, a);
        } else if (a < A_PLHOUSE) {
            int k = a - A_DISCARD;
            record_hist(static_cast<uint8_t>(p), 18, 255, 255);  // never record discarded card kind
            --h[k];
            if (playmdeal_classic) {
                ++disc[k];
                ++n_disc;
            } else {
                for (int i = deck_len; i > 0; --i) deck[i] = deck[i - 1];
                deck[0] = static_cast<uint8_t>(k);
                ++deck_len;
            }
            if (hand_sum(p) <= 7) {
                _next_turn();
            }
            return;
        } else if (a < A_PLHOTEL) {
            int c = a - A_PLHOUSE;
            record_hist(static_cast<uint8_t>(p), 19, 255, static_cast<uint8_t>(c));
            --loose[p][0];
            house[p][c] = 1;
            --wild_left;
            return;
        } else if (a < A_PAYLHOUSE) {
            int c = a - A_PLHOTEL;
            record_hist(static_cast<uint8_t>(p), 20, 255, static_cast<uint8_t>(c));
            --loose[p][1];
            hotel[p][c] = 1;
            --wild_left;
            return;
        } else if (a < A_SLYL) {
            record_hist(static_cast<uint8_t>(p), 17, static_cast<uint8_t>(actor >= 0 ? actor : 255),
                        static_cast<uint8_t>(200 + (a - A_PAYLHOUSE)));
            _pay(p, a);
        } else if (a < A_FORCEDL) {
            int r = (a - A_SLYL) / 2;
            int b = (a - A_SLYL) % 2;
            int tgt = opp(r);
            record_hist(static_cast<uint8_t>(p), 9, static_cast<uint8_t>(tgt), static_cast<uint8_t>(LOOSE_ARG + b));
            _use(p, SLY);
            --plays;
            _begin_single(SLY_T, p, static_cast<uint8_t>(tgt), static_cast<int16_t>(LOOSE_ARG + b));
        } else if (a < V6_ACTIONS) {
            int r = (a - A_FORCEDL) / 2;
            int b = (a - A_FORCEDL) % 2;
            int tgt = opp(r);
            record_hist(static_cast<uint8_t>(p), 10, static_cast<uint8_t>(tgt), static_cast<uint8_t>(LOOSE_ARG + b));
            _use(p, FORCED);
            --plays;
            f_target_p = static_cast<int8_t>(tgt);
            f_target_s = static_cast<int16_t>(LOOSE_ARG + b);
            phase = GIVE;
            return;
        } else if (a < A_PAYSLOTB) {
            int s = (a - A_MOVEB) / 10;
            int c2 = (a - A_MOVEB) % 10;
            record_hist(static_cast<uint8_t>(p), 3, 255, static_cast<uint8_t>(10 + c2));
            --tab[p][90 + s];
            --wild_left;
            _norm(p, s / 9);
            _land(p, c2, s % 9);
        } else if (a < A_HOUSEB) {
            record_hist(static_cast<uint8_t>(p), 17, static_cast<uint8_t>(actor >= 0 ? actor : 255),
                        static_cast<uint8_t>(100 + ((a - A_PAYSLOTB) & 0x7F)));
            _pay(p, a);
        } else if (a < A_PLHOUSEB) {
            if (a < A_HOTELB) {
                int c = a - A_HOUSEB;
                record_hist(static_cast<uint8_t>(p), 5, 255, static_cast<uint8_t>(10 + c));
                --h[HOUSE];
                house[p][10 + c] = 1;
            } else {
                int c = a - A_HOTELB;
                record_hist(static_cast<uint8_t>(p), 6, 255, static_cast<uint8_t>(10 + c));
                --h[HOTEL];
                hotel[p][10 + c] = 1;
            }
            --plays;
            return;
        } else if (a < A_DEALBB) {
            if (a < A_PLHOTELB) {
                int c = a - A_PLHOUSEB;
                record_hist(static_cast<uint8_t>(p), 19, 255, static_cast<uint8_t>(10 + c));
                --loose[p][0];
                house[p][10 + c] = 1;
            } else {
                int c = a - A_PLHOTELB;
                record_hist(static_cast<uint8_t>(p), 20, 255, static_cast<uint8_t>(10 + c));
                --loose[p][1];
                hotel[p][10 + c] = 1;
            }
            --wild_left;
            return;
        } else if (a < A_SWAP) {
            int r = (a - A_DEALBB) / 10;
            int c = (a - A_DEALBB) % 10;
            int tgt = opp(r);
            record_hist(static_cast<uint8_t>(p), 12, static_cast<uint8_t>(tgt), static_cast<uint8_t>(10 + c));
            _use(p, DEAL_BREAKER);
            --plays;
            _begin_single(DEALB_T, p, static_cast<uint8_t>(tgt), static_cast<int16_t>(10 + c));
        } else if (a < A_MOVE_HOUSE) {
            SwapEntry sw = tbl_swap(a - A_SWAP);
            record_hist(static_cast<uint8_t>(p), 21, 255, sw.c);
            uint8_t* t = tab[p];
            int a9 = sw.c * 9;
            --t[a9 + sw.ja];
            ++t[a9 + 90 + sw.ja];
            --t[a9 + 90 + sw.jb];
            ++t[a9 + sw.jb];
            --wild_left;
            _norm(p, sw.c);
        } else if (a < A_MOVE_HOTEL) {
            int idx = a - A_MOVE_HOUSE;
            int c1, c2;
            decode_move_bldg(idx, c1, c2);
            record_hist(static_cast<uint8_t>(p), 19, 255, static_cast<uint8_t>(20 + idx));
            house[p][c1] = 0;
            house[p][c2] = 1;
            --wild_left;
            return;
        } else if (a < A_LAY_HOMELESS) {
            int idx = a - A_MOVE_HOTEL;
            int c1, c2;
            decode_move_bldg(idx, c1, c2);
            record_hist(static_cast<uint8_t>(p), 20, 255, static_cast<uint8_t>(20 + idx));
            hotel[p][c1] = 0;
            hotel[p][c2] = 1;
            --wild_left;
            return;
        } else if (a == A_LAY_HOMELESS) {
            record_hist(static_cast<uint8_t>(p), 2, 255, static_cast<uint8_t>(LOOSE_ARG));
            --h[W_ANY];
            ++loose[p][0];
            --plays;
            return;
        } else if (a < A_RELEASE_WANY) {
            int c = a - A_ATTACH_HOMELESS;
            record_hist(static_cast<uint8_t>(p), 3, 255, static_cast<uint8_t>(20 + c));
            --loose[p][0];
            --wild_left;
            _land(p, c, 1);
        } else if (a < A_SLY_HOMELESS) {
            int c = a - A_RELEASE_WANY;
            record_hist(static_cast<uint8_t>(p), 3, 255, static_cast<uint8_t>(30 + c));
            if (tab[p][90 + c * 9 + 1]) {
                --tab[p][90 + c * 9 + 1];
            } else {
                --tab[p][c * 9 + 1];
            }
            ++loose[p][0];
            --wild_left;
            _norm(p, c);
            return;
        } else if (a < A_FORCED_HOMELESS) {
            int r = a - A_SLY_HOMELESS;
            int tgt = opp(r);
            record_hist(static_cast<uint8_t>(p), 9, static_cast<uint8_t>(tgt), static_cast<uint8_t>(LOOSE_ARG));
            _use(p, SLY);
            --plays;
            _begin_single(SLY_T, p, static_cast<uint8_t>(tgt), static_cast<int16_t>(LOOSE_ARG));
        } else if (a < A_GIVE_HOMELESS) {
            int r = a - A_FORCED_HOMELESS;
            int tgt = opp(r);
            record_hist(static_cast<uint8_t>(p), 10, static_cast<uint8_t>(tgt), static_cast<uint8_t>(LOOSE_ARG));
            _use(p, FORCED);
            --plays;
            f_target_p = static_cast<int8_t>(tgt);
            f_target_s = static_cast<int16_t>(LOOSE_ARG);
            phase = GIVE;
            return;
        } else {
            int t = f_target_p;
            int s = f_target_s;
            record_hist(static_cast<uint8_t>(p), 11, static_cast<uint8_t>(t), static_cast<uint8_t>(LOOSE_ARG));
            f_target_p = -1;
            f_target_s = -1;
            _begin_single(FORCED_T, p, static_cast<uint8_t>(t), static_cast<int16_t>(s), static_cast<int16_t>(LOOSE_ARG));
        }

        // Win check for self.turn (exact match to engine_v62.py:858-860)
        int t = turn;
        if (sets(t) >= 3) {
            done = 1;
            winner = static_cast<int8_t>(t);
        }
    }

    // ---- Returns ---------------------------------------------------------------------------
    DEAL_HD void returns_f32(float out[MAX_PLAYERS]) const {
        if (winner < 0) {
            for (int p = 0; p < n; ++p) out[p] = 0.0f;
            return;
        }
        float lose = -1.0f / static_cast<float>(n - 1);
        for (int p = 0; p < n; ++p) {
            out[p] = (p == winner) ? 1.0f : lose;
        }
    }

    DEAL_HD void returns_f64(double out[MAX_PLAYERS]) const {
        if (winner < 0) {
            for (int p = 0; p < n; ++p) out[p] = 0.0;
            return;
        }
        double lose = -1.0 / static_cast<double>(n - 1);
        for (int p = 0; p < n; ++p) {
            out[p] = (p == winner) ? 1.0 : lose;
        }
    }

    // ---- Observation (exact 1,628-byte match to engine_v62.py:1012-1104) -------------------
    DEAL_HD void observation_bytes(int p, uint8_t out[OBS_SIZE]) const {
        for (int i = 0; i < OBS_SIZE; ++i) out[i] = 0;

        // [0..39] own hand
        for (int k = 0; k < N_KINDS; ++k) out[k] = hand[p][k];

        // [40..804] 5 seat blocks of 153 bytes (relative order starting at p)
        for (int i = 0; i < n; ++i) {
            int q = p + i;
            if (q >= n) q -= n;
            int base = 40 + i * SEAT_OBS;
            for (int k = 0; k < N_KINDS; ++k) out[base + k] = bank[q][k];
            for (int s = 0; s < N_SLOTS; ++s) out[base + 40 + s] = tab[q][s];
            for (int c = 0; c < N_COLORS; ++c) out[base + 130 + c] = house[q][c];
            for (int c = 0; c < N_COLORS; ++c) out[base + 140 + c] = hotel[q][c];
            out[base + 150] = static_cast<uint8_t>(hand_sum(q));
            out[base + 151] = 1;
            out[base + 152] = static_cast<uint8_t>(sets(q));  // also refreshes cache_has_b[q]
        }

        // [805..844] play pile (disc)
        for (int k = 0; k < N_KINDS; ++k) out[O_DISC + k] = disc[k];

        // [845..1058] tail (214 bytes)
        out[O_TAIL + 0] = deck_len;
        out[O_TAIL + 1] = plays;
        out[O_TAIL + 2] = wild_left;
        out[O_TAIL + 3] = static_cast<uint8_t>(turn_count > 255 ? 255 : turn_count);
        if (turn == p) out[O_TAIL + 4] = 1;
        if (to_act == p) out[O_TAIL + 5] = 1;
        out[O_TAIL + 6 + phase] = 1;

        uint8_t pend_loose_0 = 0;
        uint8_t pend_loose_1 = 0;
        int tgt = -1;
        if (ptype >= 0) {
            out[O_PEND + ptype] = 1;
            int rel_actor = (actor - p + n) % n;
            out[O_PEND + 5 + rel_actor] = 1;
            out[O_PEND + 11] = jsn_n;
            tgt = pt;
            if (tgt == p) out[O_PEND + 12] = 1;
            if (ptype == MONEY_T) {
                int amt = (phase == PAY) ? owed : parg0;
                if (amt < 0) amt = 0;
                out[O_PEND + 10] = static_cast<uint8_t>(amt > 255 ? 255 : amt);
            } else if (ptype == SLY_T) {
                if (parg0 >= LOOSE_ARG) {
                    if (parg0 == LOOSE_ARG) pend_loose_0 = 1;
                    else pend_loose_1 = 1;
                } else {
                    out[O_PEND + 13 + parg0] = 1;
                }
            } else if (ptype == FORCED_T) {
                if (parg0 >= LOOSE_ARG) {
                    if (parg0 == LOOSE_ARG) pend_loose_0 = 1;
                    else pend_loose_1 = 1;
                } else {
                    out[O_PEND + 13 + parg0] = 1;
                }
                if (parg1 >= LOOSE_ARG) {
                    pend_loose_1 = 1;
                } else {
                    out[O_PEND + 103 + parg1] = 1;
                }
            } else {
                out[O_PEND + 193 + (parg0 % 10)] = 1;
            }
        } else if (phase == GIVE) {
            out[O_PEND + FORCED_T] = 1;
            int rel_turn = (turn - p + n) % n;
            out[O_PEND + 5 + rel_turn] = 1;
            tgt = f_target_p;
            int s = f_target_s;
            if (s >= LOOSE_ARG) {
                if (s == LOOSE_ARG) pend_loose_0 = 1;
                else pend_loose_1 = 1;
            } else {
                out[O_PEND + 13 + s] = 1;
            }
        }

        // [1059..1068] loose buildings (Hasbro) / homeless W_ANY in [0] (PlayMDeal Classic) (5 x 2)
        for (int i = 0; i < n; ++i) {
            int q = p + i;
            if (q >= n) q -= n;
            out[O_LOOSE + i * 2] = loose[q][0];
            out[O_LOOSE + i * 2 + 1] = loose[q][1];
        }

        // [1069..1070] pending loose / homeless flags
        out[O_PEND_LOOSE] = pend_loose_0;
        out[O_PEND_LOOSE + 1] = pend_loose_1;

        // [1071..1620] pile B per seat (5 x 110)
        for (int i = 0; i < n; ++i) {
            int q = p + i;
            if (q >= n) q -= n;
            if (cache_has_b[q]) {
                int base = O_PILEB + i * SEAT_B;
                for (int s = 0; s < N_SLOTS; ++s) out[base + s] = tab[q][90 + s];
                for (int c = 0; c < N_COLORS; ++c) out[base + 90 + c] = house[q][10 + c];
                for (int c = 0; c < N_COLORS; ++c) out[base + 100 + c] = hotel[q][10 + c];
            }
        }

        // [1621] pending Deal Breaker on pile B
        if (ptype == DEALB_T && parg0 >= 10) out[O_PEND_DBB] = 1;

        // [1622..1627] v6.2 tail: relative pending target one-hot (5) + queue len (1)
        if (tgt >= 0) {
            out[O_PEND_TGT + ((tgt - p + n) % n)] = 1;
            out[O_PEND_Q] = q_len;
        }
    }

    // ---- Privileged Observation (exact 220-byte match to engine_v62.py:1106-1162) -----------
    DEAL_HD void privileged_obs_bytes(int p, uint8_t out[PRIV_OBS_SIZE]) const {
        for (int i = 0; i < PRIV_OBS_SIZE; ++i) out[i] = 0;

        int sets_all[MAX_PLAYERS];
        for (int q = 0; q < n; ++q) sets_all[q] = sets(q);  // also refreshes cache_tots[q]

        for (int i = 1; i < n; ++i) {
            int q = p + i;
            if (q >= n) q -= n;
            const uint8_t* hq = hand[q];
            int hbase = (i - 1) * N_KINDS;
            for (int k = 0; k < N_KINDS; ++k) out[hbase + k] = hq[k];

            int tbase = PRIV_THREAT_OFF + (i - 1) * 5;
            if (hq[JSN]) out[tbase + 0] = 1;
            if (hq[DEAL_BREAKER]) out[tbase + 1] = 1;
            if (hq[SLY] || hq[FORCED]) out[tbase + 2] = 1;
            if (hq[DEBT] || hq[BIRTHDAY] || hq[34] || hq[35] || hq[36] || hq[37] || hq[38] || hq[R_ANY]) {
                out[tbase + 3] = 1;
            }
            if (sets_all[q] >= 2) {
                bool any_other_set = false;
                for (int j = 0; j < n; ++j) {
                    if (j != q && sets_all[j] >= 1) {
                        any_other_set = true;
                        break;
                    }
                }
                bool win1 = (hq[DEAL_BREAKER] != 0) && any_other_set;
                if (!win1) {
                    const uint8_t* tq = cache_tots[q];
                    const uint8_t* tabq = tab[q];
                    for (int c = 0; c < N_COLORS; ++c) {
                        if (tq[c] == tbl_size(c) - 1) {
                            bool has_nr = (static_cast<int>(tq[c]) - static_cast<int>(tabq[c * 9 + 1])) >= min_plain;
                            if (hq[PROP0 + c] > 0) {
                                win1 = true;
                                break;
                            }
                            for (int j = 1; j <= 8; ++j) {
                                if (((tbl_wcol_mask(j) >> c) & 1u) && hq[15 + j] > 0 && (has_nr || j != 1)) {
                                    win1 = true;
                                    break;
                                }
                            }
                            if (win1) break;
                        }
                    }
                }
                if (win1) out[tbase + 4] = 1;
            }
        }

        // [160..199] remaining deck card-kind counts
        for (int i = 0; i < deck_len; ++i) {
            ++out[PRIV_DECK_OFF + deck[i]];
        }
    }

    // ---- Relative-Seat 16-Step Public Action History (64 bytes, newest-first) --------------
    // Slot 0 = most recent action, slot 15 = 16th-most-recent.
    // Each 4-byte entry [seat, kind, target, aux]:
    //   - seat:   (e.seat - p + n) % n (0=self, 1..n-1=relative opp), or 255 for empty padding.
    //   - kind:   public action kind 0..21 (0 for empty padding).
    //   - target: (e.target - p + n) % n if valid target 0..n-1, else 255 (no target / empty).
    //   - aux:    public action aux byte (255 for hidden DISCARD, 0 for empty padding).
    // Zero hidden-information leakage: never records hand cards, drawn cards, or discarded cards.
    DEAL_HD void history_bytes(int p, uint8_t out[HIST_BYTES]) const {
        const int len = static_cast<int>(hist_len);
        const int head = static_cast<int>(hist_head);
        const int np = static_cast<int>(n);
        for (int i = 0; i < HIST_CAP; ++i) {
            const int base = i * 4;
            if (i < len) {
                const int idx = (head - 1 - i) & (HIST_CAP - 1);
                const HistEntry& e = hist[idx];
                out[base + 0] = (e.seat < np)
                                    ? static_cast<uint8_t>((static_cast<int>(e.seat) - p + np) % np)
                                    : 255u;
                out[base + 1] = e.kind;
                out[base + 2] = (e.target < np)
                                    ? static_cast<uint8_t>((static_cast<int>(e.target) - p + np) % np)
                                    : 255u;
                out[base + 3] = e.aux;
            } else {
                out[base + 0] = 255u;
                out[base + 1] = 0u;
                out[base + 2] = 255u;
                out[base + 3] = 0u;
            }
        }
    }

    // ---- Invariant Checker (106-card conservation + structural invariants) -----------------
    DEAL_HD bool check_invariants(char* err_buf = nullptr, int err_cap = 0) const {
        if (err_buf && err_cap > 0) err_buf[0] = '\0';
        int pos = 0;

        if (n < 2 || n > MAX_PLAYERS) {
            detail::append_str(err_buf, err_cap, pos, "invalid n_players=");
            detail::append_int(err_buf, err_cap, pos, n);
            return false;
        }
        if (to_act >= n || turn >= n || phase > DISCARD) {
            detail::append_str(err_buf, err_cap, pos, "invalid to_act/turn/phase");
            return false;
        }
        if (deck_len > DECK_SIZE) {
            detail::append_str(err_buf, err_cap, pos, "deck_len overflow=");
            detail::append_int(err_buf, err_cap, pos, deck_len);
            return false;
        }
        if (plays > 3 || wild_left > wild_cap) {
            detail::append_str(err_buf, err_cap, pos, "plays or wild_left out of bounds");
            return false;
        }

        int tot[N_KINDS];
        int disc_sum = 0;
        for (int k = 0; k < N_KINDS; ++k) {
            tot[k] = disc[k];
            disc_sum += disc[k];
        }
        if (disc_sum != n_disc) {
            detail::append_str(err_buf, err_cap, pos, "n_disc mismatch: sum=");
            detail::append_int(err_buf, err_cap, pos, disc_sum);
            detail::append_str(err_buf, err_cap, pos, " n_disc=");
            detail::append_int(err_buf, err_cap, pos, n_disc);
            return false;
        }
        for (int i = 0; i < deck_len; ++i) {
            if (deck[i] >= N_KINDS) {
                detail::append_str(err_buf, err_cap, pos, "invalid card kind in deck");
                return false;
            }
            ++tot[deck[i]];
        }

        for (int p = 0; p < n; ++p) {
            for (int k = 0; k < N_KINDS; ++k) {
                tot[k] += hand[p][k] + bank[p][k];
            }
            for (int s = 0; s < N_SLOTS; ++s) {
                uint8_t ca = tab[p][s];
                uint8_t cb = tab[p][90 + s];
                if (!rt_slot_ok(s) && (ca || cb)) {
                    detail::append_str(err_buf, err_cap, pos, "card in illegal slot=");
                    detail::append_int(err_buf, err_cap, pos, s);
                    return false;
                }
                tot[slot_kind(s)] += ca + cb;
            }
            for (int c = 0; c < N_COLORS; ++c) {
                int ta = pile_total(p, c);
                int tb = pile_total(p, 10 + c);
                bool comp_a = complete(p, c);
                bool comp_b = pile_complete(p, 10 + c);
                if (comp_a && ta != tbl_size(c)) {
                    detail::append_str(err_buf, err_cap, pos, "complete pile A over-full p=");
                    detail::append_int(err_buf, err_cap, pos, p);
                    detail::append_str(err_buf, err_cap, pos, " c=");
                    detail::append_int(err_buf, err_cap, pos, c);
                    return false;
                }
                if (tb > 0 && !comp_a) {
                    detail::append_str(err_buf, err_cap, pos, "pile B non-empty while pile A incomplete p=");
                    detail::append_int(err_buf, err_cap, pos, p);
                    detail::append_str(err_buf, err_cap, pos, " c=");
                    detail::append_int(err_buf, err_cap, pos, c);
                    return false;
                }
                if (playmdeal_classic && (tab[p][c * 9 + 1] || tab[p][90 + c * 9 + 1]) &&
                    (ta - static_cast<int>(tab[p][c * 9 + 1])) <= 0) {
                    detail::append_str(err_buf, err_cap, pos, "orphaned W_ANY on empty color in playmdeal_classic");
                    return false;
                }
                for (int pass = 0; pass < 2; ++pass) {
                    int col = (pass == 0) ? c : (10 + c);
                    bool comp = (pass == 0) ? comp_a : comp_b;
                    uint8_t hs = house[p][col];
                    uint8_t ht = hotel[p][col];
                    if (hs > 1 || ht > 1) {
                        detail::append_str(err_buf, err_cap, pos, "building count > 1");
                        return false;
                    }
                    if ((hs || ht) && (!comp || c >= 8)) {
                        detail::append_str(err_buf, err_cap, pos, "building on incomplete or rail/util pile");
                        return false;
                    }
                    if (!playmdeal_classic && ht && !hs) {
                        detail::append_str(err_buf, err_cap, pos, "hotel without house");
                        return false;
                    }
                    tot[HOUSE] += hs;
                    tot[HOTEL] += ht;
                }
            }
            if (playmdeal_classic) {
                if (loose[p][1]) {
                    detail::append_str(err_buf, err_cap, pos, "loose hotel non-zero in playmdeal_classic");
                    return false;
                }
                tot[W_ANY] += loose[p][0];
            } else {
                tot[HOUSE] += loose[p][0];
                tot[HOTEL] += loose[p][1];
            }
        }

        int grand = 0;
        for (int k = 0; k < N_KINDS; ++k) {
            grand += tot[k];
            if (tot[k] != tbl_count(k)) {
                detail::append_str(err_buf, err_cap, pos, "card conservation failed kind=");
                detail::append_int(err_buf, err_cap, pos, k);
                detail::append_str(err_buf, err_cap, pos, " got=");
                detail::append_int(err_buf, err_cap, pos, tot[k]);
                detail::append_str(err_buf, err_cap, pos, " expect=");
                detail::append_int(err_buf, err_cap, pos, tbl_count(k));
                return false;
            }
        }
        if (grand != DECK_SIZE) {
            detail::append_str(err_buf, err_cap, pos, "total cards != 106");
            return false;
        }
        return true;
    }
};

// ---- Compact Action Map Builder (exact match to compact_actions.py) ------------------------
// Builds sorted list of valid raw action IDs for player count n_players (2..5).
inline int build_compact_map(int n_players, int32_t to_full[NUM_ACTIONS], int32_t to_compact[NUM_ACTIONS],
                             bool playmdeal_classic = false) {
    uint8_t valid[NUM_ACTIONS];
    for (int i = 0; i < NUM_ACTIONS; ++i) {
        valid[i] = 0;
        to_compact[i] = -1;
    }
    int n_opp = n_players - 1;
    valid[A_END] = 1;
    for (int k = 0; k < N_KINDS; ++k) {
        if (is_bankable(k)) {
            valid[A_BANK + k] = 1;
            valid[A_PAYBANK + k] = 1;
        }
        valid[A_DISCARD + k] = 1;
    }
    for (int s = 0; s < N_SLOTS; ++s) {
        if (!slot_ok(s)) continue;
        valid[A_PROP + s] = 1;
        valid[A_GIVE + s] = 1;
        for (int r = 0; r < n_opp; ++r) {
            valid[A_SLY + r * 90 + s] = 1;
            valid[A_FORCED + r * 90 + s] = 1;
        }
        if (is_wild_slot(s)) {
            int c_src = s / 9;
            uint16_t cm = WCOL_MASK[s % 9];
            for (int c2 = 0; c2 < N_COLORS; ++c2) {
                if (c2 != c_src && ((cm >> c2) & 1u)) {
                    valid[A_MOVE + s * 10 + c2] = 1;
                    valid[A_MOVEB + s * 10 + c2] = 1;
                }
            }
        }
        if (is_pay_slot(s)) {
            valid[A_PAYSLOT + s] = 1;
            valid[A_PAYSLOTB + s] = 1;
        }
    }
    valid[A_PASSGO] = 1;
    valid[A_BDAY] = 1;
    valid[A_JSN] = 1;
    valid[A_ACCEPT] = 1;
    valid[A_PAYLHOUSE] = 1;
    valid[A_PAYLHOTEL] = 1;
    for (int c = 0; c < 8; ++c) {
        valid[A_HOUSE + c] = 1;
        valid[A_HOTEL + c] = 1;
        valid[A_PAYHOUSE + c] = 1;
        valid[A_PAYHOTEL + c] = 1;
        valid[A_PLHOUSE + c] = 1;
        valid[A_PLHOTEL + c] = 1;
        valid[A_PAYHOUSEB + c] = 1;
        valid[A_PAYHOTELB + c] = 1;
        valid[A_HOUSEB + c] = 1;
        valid[A_HOTELB + c] = 1;
        valid[A_PLHOUSEB + c] = 1;
        valid[A_PLHOTELB + c] = 1;
    }
    for (int r = 0; r < n_opp; ++r) {
        valid[A_DEBT + r] = 1;
        for (int c = 0; c < N_COLORS; ++c) {
            valid[A_DEALB + r * 10 + c] = 1;
            valid[A_DEALBB + r * 10 + c] = 1;
            for (int d = 0; d < 3; ++d) {
                valid[A_RENTANY + c * 12 + r * 3 + d] = 1;
            }
        }
        for (int b = 0; b < 2; ++b) {
            valid[A_SLYL + r * 2 + b] = 1;
            valid[A_FORCEDL + r * 2 + b] = 1;
        }
    }
    for (int a = A_RENT2; a < A_RENT2 + 30; ++a) valid[a] = 1;
    for (int a = A_SWAP; a < A_SWAP + N_SWAPS; ++a) valid[a] = 1;
    if (playmdeal_classic) {
        for (int a = A_MOVE_HOUSE; a < A_SLY_HOMELESS; ++a) valid[a] = 1;
        for (int r = 0; r < n_opp; ++r) {
            valid[A_SLY_HOMELESS + r] = 1;
            valid[A_FORCED_HOMELESS + r] = 1;
        }
        valid[A_GIVE_HOMELESS] = 1;
    }

    int count = 0;
    for (int a = 0; a < NUM_ACTIONS; ++a) {
        if (valid[a]) {
            to_full[count] = a;
            to_compact[a] = count;
            ++count;
        }
    }
    return count;
}

}  // namespace deal
