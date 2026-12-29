#pragma once
// ============================================================================
// F2 Track B: Standalone Committed EPIMC (d=2 v2) C++17 Batch Engine
// Zero mutation to production mcts_core.hpp; shares only deal_core.hpp + helpers.
//
// v1 Core (grounded directly in F1 Tier 1A + 1B Exact CFR+ Ground Truth):
//  1. K=64 JSN-Stratified CRN World Sampling (32 JSN + 32 no-JSN weighted by p_JSN)
//  2. Zero-Starvation Depth-0 Commitment (B0=10 forced-diverse root candidates)
//  3. Batched Neural pi_opp Exact Bayes Filtering at Opponent RESPOND + 200-iter DCFR
//  4. Pass Go Private Draw Bucketing with |G| >= 6 Anti-Clairvoyance Merge Floor
//  5. Inline Depth-2 RESPOND Counter-JSN Chain Resolution
//  6. Zero-Sum Col-0 V_critic Leaf Evaluation + Exact can_win_det Terminals
//
// v2 Upgrades (spending the 2.8x latency headroom, all flag-gated for v1 compat!):
//  7. D1_OPP_TURN (opp_reply_b1=2, opp_pikl_tau=0.10): Full neural opponent reply
//     lookahead whenever a0 hands turn to opp (plays_left==1, A_END, RESPOND ACCEPT,
//     PAY, DISCARD!) with DEALB guard, root defensive JSN branch, and exact closed-form
//     piKL-adversarial Boltzmann weighting!
//  8. Neural pi_own Priors for D1_OPP_RESPOND Follow-Ups (replaces v1 nullptr heuristic!)
//  9. Wave-1b Rep-Only 3-Play Own-Turn Combo Completion (enable_d3_own_combo=true):
//     When plays_left==1 after (a0, a1) on our turn, evaluates tiny rep-only neural
//     policy + tactical 3-set winning-attack check to finish 3-card combos (fixes F5 B01..B05
//     and full-game plays_left==3 combo turns!).
// 10. Symmetric Rational PAY/DISCARD/GIVE micro-resolver for both seats.
// ============================================================================

#include "mcts_core.hpp" // reuses deal_core.hpp, determinize_weighted40, can_win_det, classify_passgo_draw_bucket

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

namespace committed {

using mcts::splitmix64;
using mcts::compute_unknown_pool;
using mcts::determinize_weighted40;
using mcts::can_win_det;
using mcts::find_det_win_action;
using mcts::score_world_action;
using mcts::classify_passgo_draw_bucket;

// Exact hypergeometric probability P(opp holds >= 1 copy of kind `k`)
inline double exact_hg_prob_hold(int U, int H, int c) {
    if (c <= 0 || H <= 0 || U <= 0) return 0.0;
    if (H > U - c) return 1.0;
    double log_denom = std::lgamma(double(U + 1)) - std::lgamma(double(U - H + 1));
    double log_p0 = (std::lgamma(double(U - c + 1)) - std::lgamma(double(U - c - H + 1))) - log_denom;
    return std::min(1.0, std::max(0.0, 1.0 - std::exp(log_p0)));
}

// ============================================================================
// Exact Conditional Determinizer: force_jsn in {-1 (uncond), 0 (no JSN), +1 (has JSN)}
// Guarantees 100% exact 106-card conservation and zero hidden-info leakage!
// ============================================================================
inline bool determinize_jsn_cond(
    const deal::DealState& src,
    int acting_seat,
    uint64_t seed,
    const float w_kind[deal::N_KINDS],
    int force_jsn,
    deal::DealState& dst
) {
    if (force_jsn < 0 || src.n != 2) {
        return determinize_weighted40(src, acting_seat, seed, w_kind, dst);
    }

    int rem[deal::N_KINDS];
    int opp_sizes[deal::MAX_PLAYERS];
    compute_unknown_pool(src, acting_seat, rem, opp_sizes);
    int opp = 1 - acting_seat;
    int H = opp_sizes[opp];
    int c_jsn = rem[deal::JSN];
    int U = 0;
    for (int k = 0; k < deal::N_KINDS; ++k) U += rem[k];

    if (force_jsn == 0) {
        if (H > U - c_jsn) return determinize_weighted40(src, acting_seat, seed, w_kind, dst);
        dst = src;
        dst.reshuffle_len = 0;
        dst.rng.seed(splitmix64(seed ^ 0x9e3779b97f4a7c15ULL));

        uint8_t non_jsn[deal::DECK_SIZE];
        int nj_len = 0;
        for (int k = 0; k < deal::N_KINDS; ++k) {
            if (k == deal::JSN) continue;
            for (int c = 0; c < rem[k]; ++c) non_jsn[nj_len++] = static_cast<uint8_t>(k);
        }
        deal::PCG32 prng;
        prng.seed(splitmix64(seed));
        uint8_t idx[deal::DECK_SIZE];
        for (int i = 0; i < nj_len; ++i) idx[i] = static_cast<uint8_t>(i);
        if (H > 0 && H < nj_len) {
            double keys[deal::DECK_SIZE];
            constexpr double INV_U32 = 1.0 / 4294967296.0;
            for (int i = 0; i < nj_len; ++i) {
                double u = (double(prng.next_u32()) + 0.5) * INV_U32;
                double w = double(w_kind[non_jsn[i]]);
                if (!(w > 1e-4)) w = 1e-4;
                keys[i] = -std::log(u) / w;
            }
            std::nth_element(idx, idx + H, idx + nj_len, [&](uint8_t a, uint8_t b) { return keys[a] < keys[b]; });
        }
        for (int k = 0; k < deal::N_KINDS; ++k) dst.hand[opp][k] = 0;
        for (int i = 0; i < H; ++i) ++dst.hand[opp][non_jsn[idx[i]]];
        int dlen = 0;
        for (int i = H; i < nj_len; ++i) dst.deck[dlen++] = non_jsn[idx[i]];
        for (int i = 0; i < c_jsn; ++i) dst.deck[dlen++] = static_cast<uint8_t>(deal::JSN);
        for (int i = dlen - 1; i > 0; --i) {
            uint32_t j = prng.bounded(static_cast<uint32_t>(i + 1));
            std::swap(dst.deck[i], dst.deck[j]);
        }
        dst.deck_len = static_cast<uint8_t>(dlen);
        return true;
    }

    if (c_jsn <= 0 || H <= 0) return determinize_weighted40(src, acting_seat, seed, w_kind, dst);
    for (int t = 0; t < 12; ++t) {
        uint64_t ts = splitmix64(seed ^ (uint64_t(t + 1) * 0x517cc1b727220a95ULL));
        if (determinize_weighted40(src, acting_seat, ts, w_kind, dst) && dst.hand[opp][deal::JSN] > 0) {
            return true;
        }
    }
    dst = src;
    dst.reshuffle_len = 0;
    dst.rng.seed(splitmix64(seed ^ 0x9e3779b97f4a7c15ULL));
    uint8_t pool[deal::DECK_SIZE];
    int plen = 0;
    for (int k = 0; k < deal::N_KINDS; ++k) {
        int cnt = rem[k] - (k == deal::JSN ? 1 : 0);
        for (int c = 0; c < cnt; ++c) pool[plen++] = static_cast<uint8_t>(k);
    }
    deal::PCG32 prng;
    prng.seed(splitmix64(seed ^ 0x94d049bb133111ebULL));
    uint8_t idx[deal::DECK_SIZE];
    for (int i = 0; i < plen; ++i) idx[i] = static_cast<uint8_t>(i);
    int H1 = H - 1;
    if (H1 > 0 && H1 < plen) {
        double keys[deal::DECK_SIZE];
        constexpr double INV_U32 = 1.0 / 4294967296.0;
        for (int i = 0; i < plen; ++i) {
            double u = (double(prng.next_u32()) + 0.5) * INV_U32;
            double w = double(w_kind[pool[i]]);
            if (!(w > 1e-4)) w = 1e-4;
            keys[i] = -std::log(u) / w;
        }
        std::nth_element(idx, idx + H1, idx + plen, [&](uint8_t a, uint8_t b) { return keys[a] < keys[b]; });
    }
    for (int k = 0; k < deal::N_KINDS; ++k) dst.hand[opp][k] = 0;
    dst.hand[opp][deal::JSN] = 1;
    for (int i = 0; i < H1; ++i) ++dst.hand[opp][pool[idx[i]]];
    int dlen = 0;
    for (int i = H1; i < plen; ++i) dst.deck[dlen++] = pool[idx[i]];
    for (int i = dlen - 1; i > 0; --i) {
        uint32_t j = prng.bounded(static_cast<uint32_t>(i + 1));
        std::swap(dst.deck[i], dst.deck[j]);
    }
    dst.deck_len = static_cast<uint8_t>(dlen);
    return true;
}

// Symmetric rational auto-resolver for PAY / DISCARD / GIVE micro-phases!
// If `only_non_seat >= 0`, stops whenever st.to_act == only_non_seat (preserves root's own PAY/DISCARD when desired).
inline void auto_resolve_micro(deal::DealState& st, int only_non_seat = -1) {
    uint8_t rmask[deal::NUM_ACTIONS];
    int guard = 0;
    while (!st.done &&
           (only_non_seat < 0 || static_cast<int>(st.to_act) != only_non_seat) &&
           (st.phase == deal::PAY || st.phase == deal::DISCARD || st.phase == deal::GIVE) &&
           guard < 8) {
        int actor = static_cast<int>(st.to_act);
        int recv = (st.n == 2) ? (1 - actor) : ((actor + 1) % st.n);
        int single = -1;
        int n_leg = st.legal_mask(rmask, &single);
        if (n_leg <= 0) break;
        int best_a = single;
        if (n_leg > 1) {
            float best_sc = -1e9f;
            for (int a = 0; a < deal::NUM_ACTIONS; ++a) {
                if (!rmask[a]) continue;
                float sc = score_world_action(st, a);
                if (st.phase == deal::PAY) {
                    if (a >= deal::A_PAYBANK && a < deal::A_PAYBANK + deal::N_KINDS) sc += 5.0f;
                    int pay_slot = -1;
                    if (a >= deal::A_PAYSLOT && a < deal::A_PAYSLOT + deal::N_SLOTS) pay_slot = a - deal::A_PAYSLOT;
                    else if (a >= deal::A_PAYSLOTB && a < deal::A_PAYSLOTB + deal::N_SLOTS) pay_slot = a - deal::A_PAYSLOTB;
                    if (pay_slot >= 0) {
                        int c = pay_slot / 9;
                        if (pay_slot % 9 != 0) sc -= 8.0f;
                        if (st.pile_total(recv, c) > 0 && !st.complete(recv, c)) sc -= 12.0f;
                        sc += 0.4f * static_cast<float>(deal::slot_val(pay_slot));
                    }
                    deal::DealState probe = st;
                    probe.step(a);
                    if (probe.done) {
                        float v[deal::MAX_PLAYERS];
                        probe.returns_f32(v);
                        if (v[recv] > 0.0f) sc -= 100.0f;
                    } else if (probe.sets(recv) > st.sets(recv)) {
                        sc -= 25.0f;
                        if (probe.sets(recv) >= 3) sc -= 80.0f;
                    }
                }
                if (sc > best_sc) { best_sc = sc; best_a = a; }
            }
        }
        if (best_a < 0) break;
        st.step(best_a);
        ++guard;
    }
}

// Helper: check if a root action can trigger opponent RESPOND
inline bool action_triggers_respond(int raw_a) {
    return (raw_a >= deal::A_DEBT && raw_a < deal::A_DEBT + 4) ||
           (raw_a == deal::A_BDAY) ||
           (raw_a >= deal::A_SLY && raw_a < deal::A_FORCED + 360) ||
           (raw_a >= deal::A_DEALB && raw_a < deal::A_RENTANY + 120) ||
           (raw_a >= deal::A_SLYL && raw_a < deal::A_FORCEDL + 8) ||
           (raw_a >= deal::A_DEALBB && raw_a < deal::A_DEALBB + 40) ||
           (raw_a >= deal::A_SLY_HOMELESS && raw_a < deal::A_FORCED_HOMELESS + 4);
}

// Fast tactical scan: does `seat` have a legal 1-card attack (DEALB / SLY / FORCED)
// that immediately completes their 3rd set (wins!) if opponent ACCEPTs?
inline int find_immediate_win_attack(const deal::DealState& st, int seat, const uint8_t* rmask) {
    if (st.done || st.phase != deal::PLAY || static_cast<int>(st.to_act) != seat) return -1;
    if (st.sets(seat) < 2) return -1;
    auto test_range = [&](int lo, int hi) -> int {
        for (int a = lo; a < hi; ++a) {
            if (!rmask[a]) continue;
            deal::DealState probe = st;
            probe.step(a);
            if (!probe.done && probe.phase == deal::RESPOND) {
                probe.step(deal::A_ACCEPT);
            }
            if (probe.done) {
                float v[deal::MAX_PLAYERS];
                probe.returns_f32(v);
                if (v[seat] > 0.0f) return a;
            } else if (probe.sets(seat) >= 3) {
                return a;
            }
        }
        return -1;
    };
    int a = test_range(deal::A_DEALB, deal::A_DEALB + 40);
    if (a >= 0) return a;
    a = test_range(deal::A_SLY, deal::A_SLY + 360);
    if (a >= 0) return a;
    a = test_range(deal::A_FORCED, deal::A_FORCED + 360);
    if (a >= 0) return a;
    return -1;
}

// ============================================================================
// Per-Root Committed EPIMC (d=2 v2) Subgame Data Structures
// ============================================================================
enum D1Mode : uint8_t {
    D1_SIMPLE_LEAF = 0, // immediate terminal (or v1 opp-turn compat) -> direct Wave-2 leaf
    D1_OWN_GROUPS  = 1, // root_seat continues (1 group or Pass Go draw buckets with |G|>=min_g!)
    D1_OPP_RESPOND = 2, // opp RESPOND -> exact Bayes-filtered ACCEPT / JSN branches + DCFR!
    D1_OPP_TURN    = 3  // v2: opp PLAY turn -> neural top-B_opp replies + root JSN + piKL-min!
};

struct LeafRef {
    int32_t leaf_idx = -1; // -1 => exact terminal value `term_v`
    float   term_v   = 0.5f;
};

struct D2Eval {
    LeafRef acc_ref;
    LeafRef jsn_acc_ref;  // if opp JSNs and we accept cancellation
    LeafRef jsn_cjsn_ref; // if opp JSNs and we counter-JSN!
    float   opp_p_jsn = 0.0f;
    bool    has_cjsn  = false;
};

struct OppTurnCand {
    float   prior        = 1.0f;
    LeafRef acc_ref;
    LeafRef jsn_ref;
    bool    root_can_jsn = false;
};

struct OppTurnBranch {
    std::vector<int>         d1_slot;   // size K (-1 if terminal)
    std::vector<int>         n_cands;   // size K (1..opp_reply_b1)
    int                      stride = 1;
    std::vector<OppTurnCand> cands;     // size K * stride
};

struct OwnGroup {
    int bucket_id = 0;
    std::vector<int> world_ks;        // indices into worlds[0..K-1]
    std::vector<int> rep_d1_slots;    // Wave-1 policy eval slots for representatives of this group
    std::vector<int> cand_a1_raw;     // top B1 committed follow-up raw actions
    std::vector<float> cand_a1_prior; // v3: Wave-1 neural priors for cand_a1_raw (piKL soft-backup!)

    // Wave-1b intermediate post-a1 states & rep slots for plays==1 3rd-play combo completion!
    std::vector<deal::DealState> s2_post_a1; // size = cand_a1_raw.size() * world_ks.size()
    std::vector<std::vector<int>> d1b_rep_slots; // per a1_idx: up to 2 Wave-1b policy slots
    std::vector<std::vector<int>> d3_cands;      // per a1_idx: 0 (no d3), 1, or 2 committed 3rd plays
    std::vector<std::vector<float>> d3_priors;   // v3: Wave-1b neural priors for d3_cands
    std::vector<std::vector<D2Eval>> d3_evals;   // per a1_idx: size = d3_cands[ai].size() * nwk

    // Used when d3_cands[ai] is empty (standard Depth-2 leaf)
    std::vector<D2Eval> evals; // size = cand_a1_raw.size() * world_ks.size()
};

struct RespBranch {
    std::vector<uint8_t> opp_jsn_legal;
    std::vector<int>     resp_d1_slot;
    std::vector<float>   opp_l_jsn;      // neural pi_opp(JSN | s1[k])

    // Public observation o = ACCEPT: post-ACCEPT states s1_acc[k]
    std::vector<deal::DealState> s1_acc;
    std::vector<int>             acc_rep_d1_slots; // v2: neural pi_own reps!
    std::vector<int>             acc_cand_a1_raw;
    std::vector<LeafRef>         acc_refs;

    // Public observation o = JSN: post-JSN states
    bool                         root_can_cjsn = false;
    std::vector<deal::DealState> s1_jsn_after_acc;
    std::vector<deal::DealState> s1_jsn_after_cjsn;
    std::vector<int>             ja_rep_d1_slots;  // v2: neural pi_own reps!
    std::vector<int>             jc_rep_d1_slots;  // v2: neural pi_own reps!
    std::vector<int>             jsn_acc_cand_a1_raw;
    std::vector<LeafRef>         jsn_acc_refs;
    std::vector<int>             jsn_cjsn_cand_a1_raw;
    std::vector<LeafRef>         jsn_cjsn_refs;
};

struct RootActionPlan {
    int compact_a = -1;
    int raw_a     = -1;
    float root_prior = 0.0f;
    D1Mode mode = D1_SIMPLE_LEAF;
    std::vector<deal::DealState> s1; // size K
    std::vector<LeafRef> simple_refs; // size K (used if D1_SIMPLE_LEAF)
    std::vector<OwnGroup> groups;     // used if D1_OWN_GROUPS
    RespBranch resp;                  // used if D1_OPP_RESPOND
    OppTurnBranch opp_turn;           // used if D1_OPP_TURN (v2!)
};

struct RootSubgame {
    deal::DealState root_base;
    int root_seat = 0;
    uint64_t root_seed = 0;
    uint16_t root_fmask[10] = {};
    int shortcut_action = -1;
    float shortcut_v = 0.5f;

    bool has_belief40 = false;
    float belief40_beta = 0.0f;
    float belief40_w[deal::N_KINDS];
    float p40_jsn = -1.0f;

    std::vector<deal::DealState> worlds;
    std::vector<double> world_w;
    struct RootCandQ {
        int compact_a;
        float q_reg;
        float q_raw;
        float root_prior;
    };
    std::vector<RootCandQ> last_cands;
    std::vector<RootActionPlan> plans;
};

// ============================================================================
// EPIMCBatchEngine: Concurrent Multi-Root Batched Committed EPIMC (d=2 v2)
// ============================================================================
struct EPIMCBatchEngine {
    int n_roots = 1;
    int n_players = 2;
    int K_worlds = 64;
    int B0_max = 10;
    int B1_max = 4;
    int min_pg_bucket = 6;
    int cfr_iters = 200;
    float pikl_tau = 0.08f;
    int n_threads = 4;
    bool playmdeal_classic = true;
    bool anti_pingpong = true;
    bool exact_det_win = true;
    bool use_es_log_map = false;

    // v2/v3 configuration knobs (v3 default: symmetric v1 + piKL_own!)
    int   opp_reply_b1        = 0;     // 0 = symmetric D1_SIMPLE_LEAF (v1/v3 default)
    float opp_pikl_tau        = 0.10f; // piKL-adversarial opponent Boltzmann temp
    bool  enable_d3_own_combo = false; // Wave-1b rep-only 3-play own-turn combo completion
    float d3_split_thresh     = 0.70f; // compare top-2 3rd plays when top-1 prior < 0.70
    float own_pikl_tau        = 0.030f; // v3: piKL prior anchoring on OUR own B0 & B1 moves!

    int n_actions = 0;
    int32_t to_full[deal::NUM_ACTIONS];
    int32_t to_compact[deal::NUM_ACTIONS];

    std::vector<RootSubgame> roots;

    // Wave 0 buffers (root obs/hist/mask)
    std::vector<uint8_t> root_obs_u8;
    std::vector<uint8_t> root_hist_u8;
    std::vector<uint8_t> root_mask;
    std::vector<uint8_t> root_raw_masks;

    // Wave 1 buffers (policy-only evals for D1_OPP_RESPOND, D1_OWN_GROUPS reps, D1_OPP_TURN)
    std::vector<deal::DealState> d1_states;
    std::vector<uint8_t> d1_obs_u8;
    std::vector<uint8_t> d1_hist_u8;
    std::vector<uint8_t> d1_mask;
    int n_d1 = 0;

    // Wave 1b buffers (tiny rep-only policy evals for plays_left==1 3rd-play combo completion!)
    std::vector<deal::DealState> d1b_states;
    std::vector<uint8_t> d1b_obs_u8;
    std::vector<uint8_t> d1b_hist_u8;
    std::vector<uint8_t> d1b_mask;
    int n_d1b = 0;
    bool wave1b_prepared = false;

    // Wave 2 buffers (critic-only zero-sum Col-0 leaf evals!)
    std::vector<deal::DealState> d2_states;
    std::vector<int8_t>  d2_root_seat;
    std::vector<uint8_t> d2_obs_u8;
    std::vector<uint8_t> d2_hist_u8;
    std::vector<uint8_t> d2_priv_u8;
    std::vector<uint8_t> d2_mask;
    int n_d2 = 0;

    // Output buffers
    std::vector<int32_t> out_actions;
    std::vector<float>   out_pi;
    std::vector<float>   out_v;
    std::vector<int32_t> out_evals;

    EPIMCBatchEngine(
        int n_roots_, int n_players_ = 2, int K_worlds_ = 64,
        int B0_max_ = 10, int B1_max_ = 4, int min_pg_bucket_ = 6,
        int cfr_iters_ = 200, float pikl_tau_ = 0.08f, int n_threads_ = 4,
        bool playmdeal_classic_ = true, bool anti_pingpong_ = true, bool exact_det_win_ = true,
        int opp_reply_b1_ = 0, float opp_pikl_tau_ = 0.10f,
        bool enable_d3_own_combo_ = false, float d3_split_thresh_ = 0.70f,
        float own_pikl_tau_ = 0.030f
    ) : n_roots(n_roots_), n_players(n_players_), K_worlds(std::max(4, K_worlds_)),
        B0_max(std::max(2, B0_max_)), B1_max(std::max(1, B1_max_)),
        min_pg_bucket(std::max(1, min_pg_bucket_)), cfr_iters(std::max(10, cfr_iters_)),
        pikl_tau(pikl_tau_), n_threads(std::max(1, n_threads_)),
        playmdeal_classic(playmdeal_classic_), anti_pingpong(anti_pingpong_),
        exact_det_win(exact_det_win_),
        opp_reply_b1(std::max(0, opp_reply_b1_)),
        opp_pikl_tau(std::max(0.01f, opp_pikl_tau_)),
        enable_d3_own_combo(enable_d3_own_combo_),
        d3_split_thresh(d3_split_thresh_),
        own_pikl_tau(std::max(0.0f, own_pikl_tau_)) {
        n_actions = deal::build_compact_map(n_players, to_full, to_compact, playmdeal_classic);
        roots.resize(static_cast<size_t>(n_roots));
        root_obs_u8.assign(static_cast<size_t>(n_roots) * deal::OBS_SIZE, 0);
        root_hist_u8.assign(static_cast<size_t>(n_roots) * deal::HIST_BYTES, 0);
        root_mask.assign(static_cast<size_t>(n_roots) * static_cast<size_t>(n_actions), 0);
        root_raw_masks.assign(static_cast<size_t>(n_roots) * deal::NUM_ACTIONS, 0);
        out_actions.assign(static_cast<size_t>(n_roots), 0);
        out_pi.assign(static_cast<size_t>(n_roots) * static_cast<size_t>(n_actions), 0.0f);
        out_v.assign(static_cast<size_t>(n_roots), 0.5f);
        out_evals.assign(static_cast<size_t>(n_roots), 0);
    }

    // Parallel buffer packer for policy-only state lists (Wave 1 & Wave 1b)
    void pack_policy_buffers(
        const std::vector<deal::DealState>& states,
        std::vector<uint8_t>& obs_u8,
        std::vector<uint8_t>& hist_u8,
        std::vector<uint8_t>& mask_u8
    ) const {
        int n = static_cast<int>(states.size());
        obs_u8.resize(static_cast<size_t>(n) * deal::OBS_SIZE);
        hist_u8.resize(static_cast<size_t>(n) * deal::HIST_BYTES);
        mask_u8.resize(static_cast<size_t>(n) * static_cast<size_t>(n_actions));
        if (n <= 0) return;
        auto fill_fn = [&](int s, int e) {
            uint8_t rmask[deal::NUM_ACTIONS];
            for (int i = s; i < e; ++i) {
                const auto& st = states[static_cast<size_t>(i)];
                st.legal_mask(rmask);
                st.observation_bytes(st.to_act, obs_u8.data() + static_cast<size_t>(i) * deal::OBS_SIZE);
                st.history_bytes(st.to_act, hist_u8.data() + static_cast<size_t>(i) * deal::HIST_BYTES);
                uint8_t* lm = mask_u8.data() + static_cast<size_t>(i) * static_cast<size_t>(n_actions);
                for (int c = 0; c < n_actions; ++c) lm[c] = rmask[to_full[c]];
            }
        };
        int nt = std::min(n_threads, n);
        if (nt <= 1 || n < 64) {
            fill_fn(0, n);
        } else {
            std::vector<std::thread> workers;
            int chunk = (n + nt - 1) / nt;
            for (int t = 0; t < nt; ++t) {
                int s = t * chunk, e = std::min(n, s + chunk);
                if (s >= e) break;
                workers.emplace_back(fill_fn, s, e);
            }
            for (auto& w : workers) w.join();
        }
    }

    void reset_roots(const deal::DealState* states, const uint64_t* seeds, int count,
                     const uint16_t* fmasks = nullptr) {
        int use_r = std::min(count, n_roots);
        wave1b_prepared = false;
        for (int r = 0; r < use_r; ++r) {
            RootSubgame& rg = roots[static_cast<size_t>(r)];
            rg.root_base = states[r];
            rg.root_seat = static_cast<int>(states[r].to_act);
            rg.root_seed = seeds[r];
            if (fmasks) std::memcpy(rg.root_fmask, fmasks + r * 10, sizeof(rg.root_fmask));
            else std::memset(rg.root_fmask, 0, sizeof(rg.root_fmask));
            rg.shortcut_action = -1;
            rg.shortcut_v = 0.5f;
            rg.has_belief40 = false;
            rg.belief40_beta = 0.0f;
            rg.p40_jsn = -1.0f;
            for (int k = 0; k < deal::N_KINDS; ++k) rg.belief40_w[k] = 1.0f;
            rg.worlds.clear();
            rg.world_w.clear();
            rg.plans.clear();

            uint8_t* rm = root_raw_masks.data() + static_cast<size_t>(r) * deal::NUM_ACTIONS;
            int single_raw = -1;
            int n_leg = rg.root_base.legal_mask(rm, &single_raw);
            if (anti_pingpong && n_leg > 1) {
                mcts::prune_pingpong_mask(rg.root_fmask, rm, to_full, n_actions);
                n_leg = 0; single_raw = -1;
                for (int c = 0; c < n_actions; ++c) {
                    if (rm[to_full[c]]) { ++n_leg; single_raw = to_full[c]; }
                }
            }
            if (n_leg == 1 && single_raw >= 0) {
                rg.shortcut_action = to_compact[single_raw];
                rg.shortcut_v = 0.5f;
            } else if (exact_det_win && rg.root_base.phase == deal::PLAY &&
                       can_win_det(rg.root_base, rg.root_seat)) {
                int win_raw = find_det_win_action(rg.root_base, rg.root_seat, rm);
                if (win_raw >= 0 && to_compact[win_raw] >= 0) {
                    rg.shortcut_action = to_compact[win_raw];
                    rg.shortcut_v = 1.0f;
                }
            }

            rg.root_base.observation_bytes(rg.root_seat, root_obs_u8.data() + static_cast<size_t>(r) * deal::OBS_SIZE);
            rg.root_base.history_bytes(rg.root_seat, root_hist_u8.data() + static_cast<size_t>(r) * deal::HIST_BYTES);
            uint8_t* cm = root_mask.data() + static_cast<size_t>(r) * static_cast<size_t>(n_actions);
            for (int c = 0; c < n_actions; ++c) cm[c] = rm[to_full[c]];
        }
    }

    void set_root_belief40(int active_roots, const float* root_p40, float beta40) {
        int use_r = std::min(active_roots, n_roots);
        if (root_p40 == nullptr || beta40 <= 0.0f) {
            for (int r = 0; r < use_r; ++r) {
                roots[static_cast<size_t>(r)].has_belief40 = false;
                roots[static_cast<size_t>(r)].p40_jsn = -1.0f;
                for (int k = 0; k < deal::N_KINDS; ++k) roots[static_cast<size_t>(r)].belief40_w[k] = 1.0f;
            }
            return;
        }
        for (int r = 0; r < use_r; ++r) {
            RootSubgame& rg = roots[static_cast<size_t>(r)];
            if (rg.shortcut_action >= 0) continue;
            const float* p40 = root_p40 + static_cast<size_t>(r) * deal::N_KINDS;
            rg.p40_jsn = p40[deal::JSN];
            rg.belief40_beta = beta40;
            for (int k = 0; k < deal::N_KINDS; ++k) rg.belief40_w[k] = 1.0f;

            int rem[deal::N_KINDS], opp_sizes[deal::MAX_PLAYERS];
            compute_unknown_pool(rg.root_base, rg.root_seat, rem, opp_sizes);
            int U = 0, H = 0;
            for (int k = 0; k < deal::N_KINDS; ++k) if (rem[k] > 0) U += rem[k];
            for (int q = 0; q < rg.root_base.n; ++q) if (q != rg.root_seat) H += opp_sizes[q];
            if (U > 0 && H > 0 && H < U) {
                for (int k = 0; k < deal::N_KINDS; ++k) {
                    int c = rem[k];
                    if (c <= 0 || H > U - c) continue;
                    double ph = exact_hg_prob_hold(U, H, c);
                    if (ph <= 1e-5 || ph >= 1.0 - 1e-5) continue;
                    double pb = std::min(1.0 - 1e-4, std::max(1e-4, double(p40[k])));
                    if (use_es_log_map) {
                        double w_es = std::log(1.0 - pb) / std::log(1.0 - ph);
                        rg.belief40_w[k] = static_cast<float>(std::min(20.0, std::max(0.05, std::pow(std::max(1e-6, w_es), double(beta40)))));
                    } else {
                        double dlogit = std::log(pb / (1.0 - pb)) - std::log(ph / (1.0 - ph));
                        rg.belief40_w[k] = static_cast<float>(std::exp(std::min(3.0, std::max(-3.0, double(beta40) * dlogit))));
                    }
                }
            }
            rg.has_belief40 = true;
        }
    }

    void get_root_belief_features(int active_roots, uint8_t* out_rem40, uint8_t* out_opp_n) const {
        int use_r = std::min(active_roots, n_roots);
        int rem[deal::N_KINDS], opp_sizes[deal::MAX_PLAYERS];
        for (int r = 0; r < use_r; ++r) {
            const RootSubgame& rg = roots[static_cast<size_t>(r)];
            compute_unknown_pool(rg.root_base, rg.root_seat, rem, opp_sizes);
            uint8_t* dst = out_rem40 + static_cast<size_t>(r) * deal::N_KINDS;
            for (int k = 0; k < deal::N_KINDS; ++k) dst[k] = static_cast<uint8_t>(std::max(0, std::min(255, rem[k])));
            int opp_sum = 0;
            for (int q = 0; q < rg.root_base.n; ++q) if (q != rg.root_seat) opp_sum += opp_sizes[q];
            out_opp_n[r] = static_cast<uint8_t>(std::max(0, std::min(255, opp_sum)));
        }
    }

    inline bool check_terminal(const deal::DealState& st, int root_seat, float& out_v) const {
        if (st.done) {
            float v[deal::MAX_PLAYERS];
            st.returns_f32(v);
            out_v = 0.5f * (v[root_seat] + 1.0f);
            return true;
        }
        if (exact_det_win && st.phase == deal::PLAY && can_win_det(st, st.to_act)) {
            out_v = (static_cast<int>(st.to_act) == root_seat) ? 1.0f : 0.0f;
            return true;
        }
        return false;
    }

    // ========================================================================
    // Wave 1: Select B0 root actions, sample K JSN-stratified CRN worlds,
    // step to Depth 1, bucket Pass Go draws, pre-step RESPOND branches,
    // queue D1_OPP_TURN states, and pack Wave-1 policy batch!
    // ========================================================================
    int prepare_wave1(int active_roots, const float* root_priors) {
        int use_r = std::min(active_roots, n_roots);
        d1_states.clear();
        d1b_states.clear();
        d2_states.clear();
        d2_root_seat.clear();
        n_d1 = 0;
        n_d1b = 0;
        n_d2 = 0;
        wave1b_prepared = false;

        for (int r = 0; r < use_r; ++r) {
            RootSubgame& rg = roots[static_cast<size_t>(r)];
            if (rg.shortcut_action >= 0) continue;

            const uint8_t* rm = root_raw_masks.data() + static_cast<size_t>(r) * deal::NUM_ACTIONS;
            const float* pr = root_priors ? (root_priors + static_cast<size_t>(r) * static_cast<size_t>(n_actions)) : nullptr;

            // 1. Select B0 zero-starvation root candidate actions
            std::vector<std::pair<float, int>> legal_c;
            legal_c.reserve(64);
            for (int c = 0; c < n_actions; ++c) {
                if (!rm[to_full[c]]) continue;
                float p = pr ? std::max(0.0f, pr[c]) : 1.0f;
                legal_c.emplace_back(p, c);
            }
            std::sort(legal_c.begin(), legal_c.end(), [](auto& a, auto& b) { return a.first > b.first; });

            std::vector<int> chosen_c;
            std::vector<uint8_t> picked(static_cast<size_t>(n_actions), 0);
            auto add_c = [&](int c) {
                if (c < 0 || c >= n_actions || picked[static_cast<size_t>(c)]) return;
                if (!rm[to_full[c]]) return;
                picked[static_cast<size_t>(c)] = 1;
                chosen_c.push_back(c);
            };

            if (rg.root_base.phase == deal::RESPOND) {
                add_c(to_compact[deal::A_ACCEPT]);
                add_c(to_compact[deal::A_JSN]);
            } else if (rg.root_base.phase == deal::PLAY) {
                add_c(to_compact[deal::A_PASSGO]);
                add_c(to_compact[deal::A_END]);
                auto force_top_range = [&](int lo, int hi) {
                    for (auto& [p, c] : legal_c) {
                        int ra = to_full[c];
                        if (ra >= lo && ra < hi) { add_c(c); break; }
                    }
                };
                force_top_range(deal::A_DEALB, deal::A_DEALB + 40);
                force_top_range(deal::A_SLY, deal::A_SLY + 360);
                force_top_range(deal::A_FORCED, deal::A_FORCED + 360);
                force_top_range(deal::A_DEBT, deal::A_BDAY + 1);
                force_top_range(deal::A_RENT2, deal::A_RENTANY + 120);
                force_top_range(deal::A_PROP, deal::A_PROP + 28);
                force_top_range(deal::A_BANK, deal::A_BANK + deal::N_KINDS);
            }
            for (auto& [p, c] : legal_c) {
                if (static_cast<int>(chosen_c.size()) >= B0_max) break;
                add_c(c);
            }

            // 2. Sample K JSN-Stratified CRN Worlds
            int rem[deal::N_KINDS], opp_sizes[deal::MAX_PLAYERS];
            compute_unknown_pool(rg.root_base, rg.root_seat, rem, opp_sizes);
            int U = 0, H = 0;
            for (int k = 0; k < deal::N_KINDS; ++k) if (rem[k] > 0) U += rem[k];
            for (int q = 0; q < rg.root_base.n; ++q) if (q != rg.root_seat) H += opp_sizes[q];
            int c_jsn = rem[deal::JSN];

            bool any_resp = false;
            for (int c : chosen_c) {
                int ra = to_full[c];
                if (ra == deal::A_PASSGO || action_triggers_respond(ra)) { any_resp = true; break; }
            }
            double p_jsn = (rg.has_belief40 && rg.p40_jsn >= 0.0f)
                               ? std::min(0.995, std::max(0.005, double(rg.p40_jsn)))
                               : exact_hg_prob_hold(U, H, c_jsn);
            bool stratify_jsn = (rg.root_base.n == 2) && any_resp && (c_jsn > 0) &&
                                (H > 0) && (H <= U - c_jsn) && (p_jsn > 0.005 && p_jsn < 0.995);

            rg.worlds.resize(static_cast<size_t>(K_worlds));
            rg.world_w.resize(static_cast<size_t>(K_worlds));
            if (stratify_jsn) {
                int K1 = K_worlds / 2;
                int K0 = K_worlds - K1;
                for (int k = 0; k < K1; ++k) {
                    uint64_t ws = splitmix64(rg.root_seed ^ (uint64_t(k + 1) * 0xbf58476d1ce4e5b9ULL));
                    determinize_jsn_cond(rg.root_base, rg.root_seat, ws, rg.belief40_w, +1, rg.worlds[static_cast<size_t>(k)]);
                    rg.world_w[static_cast<size_t>(k)] = p_jsn / double(K1);
                }
                for (int k = 0; k < K0; ++k) {
                    uint64_t ws = splitmix64(rg.root_seed ^ (uint64_t(K1 + k + 1) * 0xbf58476d1ce4e5b9ULL));
                    determinize_jsn_cond(rg.root_base, rg.root_seat, ws, rg.belief40_w, 0, rg.worlds[static_cast<size_t>(K1 + k)]);
                    rg.world_w[static_cast<size_t>(K1 + k)] = (1.0 - p_jsn) / double(K0);
                }
            } else {
                for (int k = 0; k < K_worlds; ++k) {
                    uint64_t ws = splitmix64(rg.root_seed ^ (uint64_t(k + 1) * 0xbf58476d1ce4e5b9ULL));
                    determinize_weighted40(rg.root_base, rg.root_seat, ws, rg.belief40_w, rg.worlds[static_cast<size_t>(k)]);
                    rg.world_w[static_cast<size_t>(k)] = 1.0 / double(K_worlds);
                }
            }

            // 3. Step each candidate root action across all K identical CRN worlds
            rg.plans.clear();
            rg.plans.reserve(chosen_c.size());
            for (int c : chosen_c) {
                RootActionPlan plan;
                plan.compact_a = c;
                plan.raw_a = to_full[c];
                plan.root_prior = pr ? pr[c] : (1.0f / float(chosen_c.size()));
                plan.s1.resize(static_cast<size_t>(K_worlds));

                int n_opp_resp = 0, n_own_cont = 0, n_opp_play = 0;
                for (int k = 0; k < K_worlds; ++k) {
                    deal::DealState st = rg.worlds[static_cast<size_t>(k)];
                    st.step(plan.raw_a);
                    auto_resolve_micro(st, rg.root_seat);
                    plan.s1[static_cast<size_t>(k)] = st;
                    float tv = 0.5f;
                    if (!check_terminal(st, rg.root_seat, tv)) {
                        if (st.phase == deal::RESPOND && static_cast<int>(st.to_act) != rg.root_seat) ++n_opp_resp;
                        else if (static_cast<int>(st.to_act) == rg.root_seat) ++n_own_cont;
                        else if (st.phase == deal::PLAY) ++n_opp_play;
                    }
                }

                if (n_opp_resp > 0) {
                    plan.mode = D1_OPP_RESPOND;
                    auto& rb = plan.resp;
                    rb.opp_jsn_legal.assign(static_cast<size_t>(K_worlds), 0);
                    rb.resp_d1_slot.assign(static_cast<size_t>(K_worlds), -1);
                    rb.opp_l_jsn.assign(static_cast<size_t>(K_worlds), 0.0f);
                    rb.s1_acc.resize(static_cast<size_t>(K_worlds));
                    rb.s1_jsn_after_acc.resize(static_cast<size_t>(K_worlds));
                    rb.s1_jsn_after_cjsn.resize(static_cast<size_t>(K_worlds));
                    bool can_try_cjsn = (static_cast<int>(rg.root_base.hand[rg.root_seat][deal::JSN]) - (plan.raw_a == deal::A_JSN ? 1 : 0)) > 0;
                    rb.root_can_cjsn = false;

                    for (int k = 0; k < K_worlds; ++k) {
                        const auto& st = plan.s1[static_cast<size_t>(k)];
                        float tv = 0.5f;
                        // Pre-step ACCEPT branch (and queue up to 2 neural pi_own reps!)
                        deal::DealState sa = st;
                        if (!sa.done && sa.phase == deal::RESPOND && static_cast<int>(sa.to_act) != rg.root_seat) {
                            sa.step(deal::A_ACCEPT);
                            auto_resolve_micro(sa, rg.root_seat);
                        }
                        rb.s1_acc[static_cast<size_t>(k)] = sa;
                        if (rb.acc_rep_d1_slots.size() < 2 && !check_terminal(sa, rg.root_seat, tv) &&
                            static_cast<int>(sa.to_act) == rg.root_seat) {
                            rb.acc_rep_d1_slots.push_back(static_cast<int>(d1_states.size()));
                            d1_states.push_back(sa);
                        }

                        if (check_terminal(st, rg.root_seat, tv)) continue;
                        if (st.phase == deal::RESPOND && static_cast<int>(st.to_act) != rg.root_seat &&
                            st.hand[st.to_act][deal::JSN] > 0) {
                            rb.opp_jsn_legal[static_cast<size_t>(k)] = 1;
                            rb.resp_d1_slot[static_cast<size_t>(k)] = static_cast<int>(d1_states.size());
                            d1_states.push_back(st);

                            // Pre-step JSN branches (and queue up to 2 neural pi_own reps each!)
                            deal::DealState sj = st;
                            sj.step(deal::A_JSN);

                            deal::DealState sja = sj;
                            if (!sja.done && sja.phase == deal::RESPOND) sja.step(deal::A_ACCEPT);
                            auto_resolve_micro(sja, rg.root_seat);
                            rb.s1_jsn_after_acc[static_cast<size_t>(k)] = sja;
                            rb.s1_jsn_after_cjsn[static_cast<size_t>(k)] = sja; // safe init: never n==0!
                            if (rb.ja_rep_d1_slots.size() < 2 && !check_terminal(sja, rg.root_seat, tv) &&
                                static_cast<int>(sja.to_act) == rg.root_seat) {
                                rb.ja_rep_d1_slots.push_back(static_cast<int>(d1_states.size()));
                                d1_states.push_back(sja);
                            }

                            if (can_try_cjsn && !sj.done && sj.phase == deal::RESPOND &&
                                static_cast<int>(sj.to_act) == rg.root_seat && sj.hand[rg.root_seat][deal::JSN] > 0) {
                                rb.root_can_cjsn = true;
                                deal::DealState sjc = sj;
                                sjc.step(deal::A_JSN);
                                if (!sjc.done && sjc.phase == deal::RESPOND) {
                                    if (sjc.hand[sjc.to_act][deal::JSN] > 0 && sjc.ptype == deal::DEALB_T) {
                                        sjc.step(deal::A_JSN);
                                        if (!sjc.done && sjc.phase == deal::RESPOND) sjc.step(deal::A_ACCEPT);
                                    } else {
                                        sjc.step(deal::A_ACCEPT);
                                    }
                                }
                                auto_resolve_micro(sjc, rg.root_seat);
                                rb.s1_jsn_after_cjsn[static_cast<size_t>(k)] = sjc;
                                if (rb.jc_rep_d1_slots.size() < 2 && !check_terminal(sjc, rg.root_seat, tv) &&
                                    static_cast<int>(sjc.to_act) == rg.root_seat) {
                                    rb.jc_rep_d1_slots.push_back(static_cast<int>(d1_states.size()));
                                    d1_states.push_back(sjc);
                                }
                            }
                        }
                    }
                } else if (n_own_cont > 0) {
                    plan.mode = D1_OWN_GROUPS;
                    bool is_pg = (plan.raw_a == deal::A_PASSGO && rg.root_base.phase == deal::PLAY);
                    if (is_pg) {
                        std::vector<int> raw_buckets[16];
                        for (int k = 0; k < K_worlds; ++k) {
                            int b = classify_passgo_draw_bucket(rg.root_base.hand[rg.root_seat], plan.s1[static_cast<size_t>(k)], rg.root_seat);
                            raw_buckets[b].push_back(k);
                        }
                        std::vector<int> alive;
                        for (int b = 0; b < 16; ++b) if (static_cast<int>(raw_buckets[b].size()) >= min_pg_bucket) alive.push_back(b);
                        if (alive.empty()) {
                            int best_b = 0;
                            for (int b = 1; b < 16; ++b) if (raw_buckets[b].size() > raw_buckets[best_b].size()) best_b = b;
                            alive.push_back(best_b);
                        }
                        for (int b = 0; b < 16; ++b) {
                            if (raw_buckets[b].empty() || static_cast<int>(raw_buckets[b].size()) >= min_pg_bucket) continue;
                            int best_tgt = alive[0];
                            int best_dist = 999;
                            for (int ab : alive) {
                                int x = b ^ ab;
                                int dist = ((x & 1) ? 4 : 0) + ((x & 2) ? 3 : 0) + ((x & 4) ? 2 : 0) + ((x & 8) ? 1 : 0);
                                if (dist < best_dist) { best_dist = dist; best_tgt = ab; }
                            }
                            for (int k : raw_buckets[b]) raw_buckets[best_tgt].push_back(k);
                            raw_buckets[b].clear();
                        }
                        for (int ab : alive) {
                            OwnGroup g;
                            g.bucket_id = ab;
                            g.world_ks = std::move(raw_buckets[ab]);
                            for (int k : g.world_ks) {
                                float tv = 0.5f;
                                if (!check_terminal(plan.s1[static_cast<size_t>(k)], rg.root_seat, tv) &&
                                    static_cast<int>(plan.s1[static_cast<size_t>(k)].to_act) == rg.root_seat) {
                                    g.rep_d1_slots.push_back(static_cast<int>(d1_states.size()));
                                    d1_states.push_back(plan.s1[static_cast<size_t>(k)]);
                                    if (g.rep_d1_slots.size() >= 3) break;
                                }
                            }
                            plan.groups.push_back(std::move(g));
                        }
                    } else {
                        OwnGroup g;
                        g.bucket_id = 0;
                        g.world_ks.resize(static_cast<size_t>(K_worlds));
                        std::iota(g.world_ks.begin(), g.world_ks.end(), 0);
                        for (int k : g.world_ks) {
                            float tv = 0.5f;
                            if (!check_terminal(plan.s1[static_cast<size_t>(k)], rg.root_seat, tv) &&
                                static_cast<int>(plan.s1[static_cast<size_t>(k)].to_act) == rg.root_seat) {
                                g.rep_d1_slots.push_back(static_cast<int>(d1_states.size()));
                                d1_states.push_back(plan.s1[static_cast<size_t>(k)]);
                                if (g.rep_d1_slots.size() >= 2) break;
                            }
                        }
                        plan.groups.push_back(std::move(g));
                    }
                } else if (n_opp_play > 0 && opp_reply_b1 > 0) {
                    // v2: Real Opponent Turn Lookahead (plays_left==1, A_END, RESPOND ACCEPT, PAY, DISCARD!)
                    plan.mode = D1_OPP_TURN;
                    plan.opp_turn.d1_slot.assign(static_cast<size_t>(K_worlds), -1);
                    for (int k = 0; k < K_worlds; ++k) {
                        const auto& st = plan.s1[static_cast<size_t>(k)];
                        float tv = 0.5f;
                        if (!check_terminal(st, rg.root_seat, tv) &&
                            static_cast<int>(st.to_act) != rg.root_seat && st.phase == deal::PLAY) {
                            plan.opp_turn.d1_slot[static_cast<size_t>(k)] = static_cast<int>(d1_states.size());
                            d1_states.push_back(st);
                        }
                    }
                } else {
                    plan.mode = D1_SIMPLE_LEAF;
                }

                rg.plans.push_back(std::move(plan));
            }
        }

        n_d1 = static_cast<int>(d1_states.size());
        pack_policy_buffers(d1_states, d1_obs_u8, d1_hist_u8, d1_mask);
        return n_d1;
    }

    inline LeafRef push_d2_leaf(const deal::DealState& st, int root_seat) {
        if (st.n <= 0) {
            throw std::runtime_error("EPIMC push_d2_leaf: uninitialized DealState (st.n <= 0)");
        }
        LeafRef ref;
        float tv = 0.5f;
        if (check_terminal(st, root_seat, tv)) {
            ref.leaf_idx = -1;
            ref.term_v = tv;
            return ref;
        }
        ref.leaf_idx = static_cast<int32_t>(d2_states.size());
        d2_states.push_back(st);
        d2_root_seat.push_back(static_cast<int8_t>(root_seat));
        return ref;
    }

    // Shared inline Depth-2/Depth-3 opponent RESPOND & counter-JSN resolver!
    inline void resolve_inline_opp_respond(deal::DealState st, int root_seat, D2Eval& ev) {
        ev.opp_p_jsn = 0.0f;
        ev.has_cjsn = false;
        if (!st.done && st.phase == deal::RESPOND && static_cast<int>(st.to_act) != root_seat) {
            if (st.hand[st.to_act][deal::JSN] == 0) {
                st.step(deal::A_ACCEPT);
                auto_resolve_micro(st);
                ev.acc_ref = push_d2_leaf(st, root_seat);
            } else {
                float lg_jsn = score_world_action(st, deal::A_JSN);
                ev.opp_p_jsn = 1.0f / (1.0f + std::exp(-lg_jsn));

                deal::DealState st_acc = st;
                st_acc.step(deal::A_ACCEPT);
                auto_resolve_micro(st_acc);
                ev.acc_ref = push_d2_leaf(st_acc, root_seat);

                deal::DealState st_jsn = st;
                st_jsn.step(deal::A_JSN);

                deal::DealState st_ja = st_jsn;
                if (!st_ja.done && st_ja.phase == deal::RESPOND) st_ja.step(deal::A_ACCEPT);
                auto_resolve_micro(st_ja);
                ev.jsn_acc_ref = push_d2_leaf(st_ja, root_seat);

                if (!st_jsn.done && st_jsn.phase == deal::RESPOND &&
                    static_cast<int>(st_jsn.to_act) == root_seat &&
                    st_jsn.hand[root_seat][deal::JSN] > 0) {
                    ev.has_cjsn = true;
                    deal::DealState st_cj = st_jsn;
                    st_cj.step(deal::A_JSN);
                    if (!st_cj.done && st_cj.phase == deal::RESPOND) {
                        if (st_cj.hand[st_cj.to_act][deal::JSN] > 0 && st_cj.ptype == deal::DEALB_T) {
                            st_cj.step(deal::A_JSN);
                            if (!st_cj.done && st_cj.phase == deal::RESPOND) st_cj.step(deal::A_ACCEPT);
                        } else {
                            st_cj.step(deal::A_ACCEPT);
                        }
                    }
                    auto_resolve_micro(st_cj);
                    ev.jsn_cjsn_ref = push_d2_leaf(st_cj, root_seat);
                }
            }
        } else {
            ev.acc_ref = push_d2_leaf(st, root_seat);
        }
    }

    inline std::vector<int> pick_top_b1_raw(
        const deal::DealState& rep_st,
        const float* avg_priors,
        int max_b1
    ) const {
        uint8_t rm[deal::NUM_ACTIONS];
        int single = -1;
        int n_leg = rep_st.legal_mask(rm, &single);
        if (n_leg <= 0) return {};
        if (n_leg == 1 && single >= 0) return {single};

        std::vector<std::pair<float, int>> sc;
        sc.reserve(32);
        for (int c = 0; c < n_actions; ++c) {
            int ra = to_full[c];
            if (!rm[ra]) continue;
            float s = avg_priors ? avg_priors[c] : std::exp(score_world_action(rep_st, ra));
            sc.emplace_back(s, ra);
        }
        std::sort(sc.begin(), sc.end(), [](auto& a, auto& b) { return a.first > b.first; });

        std::vector<int> out;
        auto add_ra = [&](int ra) {
            if (ra < 0 || !rm[ra]) return;
            for (int x : out) if (x == ra) return;
            out.push_back(ra);
        };
        if (rep_st.phase == deal::PLAY) {
            for (auto& [p, ra] : sc) if (ra >= deal::A_DEALB && ra < deal::A_DEALB + 40) { add_ra(ra); break; }
            add_ra(deal::A_END);
        }
        for (auto& [p, ra] : sc) {
            if (static_cast<int>(out.size()) >= max_b1) break;
            add_ra(ra);
        }
        return out;
    }

    // Smart Pass Go / world fallback action when committed action isn't legal in world k
    inline int pick_world_fallback_action(const deal::DealState& st, int seat, const uint8_t* rmask) const {
        if (exact_det_win && st.phase == deal::PLAY && can_win_det(st, seat)) {
            int wa = find_det_win_action(st, seat, rmask);
            if (wa >= 0 && rmask[wa]) return wa;
        }
        int atk_win = find_immediate_win_attack(st, seat, rmask);
        if (atk_win >= 0) return atk_win;
        float bsc = -1e9f;
        int best_a = deal::A_END;
        for (int a = 0; a < deal::NUM_ACTIONS; ++a) {
            if (!rmask[a]) continue;
            float s = score_world_action(st, a);
            if (s > bsc) { bsc = s; best_a = a; }
        }
        return best_a;
    }

    inline const float* avg_slots_into(
        const float* priors,
        const std::vector<int>& slots,
        std::vector<float>& buf
    ) const {
        if (!priors || slots.empty()) return nullptr;
        std::fill(buf.begin(), buf.end(), 0.0f);
        float inv = 1.0f / float(slots.size());
        for (int sl : slots) {
            const float* row = priors + static_cast<size_t>(sl) * static_cast<size_t>(n_actions);
            for (int c = 0; c < n_actions; ++c) buf[static_cast<size_t>(c)] += row[c] * inv;
        }
        return buf.data();
    }

    // ========================================================================
    // Wave 1b (v2): Consume Wave-1 priors, pick committed a1 for D1_OWN_GROUPS,
    // step to post-a1 states, and queue tiny rep-only batch for plays_left==1
    // 3rd-play combo completion!
    // ========================================================================
    int prepare_wave1b(int active_roots, const float* d1_priors) {
        int use_r = std::min(active_roots, n_roots);
        d1b_states.clear();
        n_d1b = 0;
        wave1b_prepared = true;

        std::vector<float> avg_p(static_cast<size_t>(n_actions), 0.0f);
        uint8_t rmask[deal::NUM_ACTIONS];

        for (int r = 0; r < use_r; ++r) {
            RootSubgame& rg = roots[static_cast<size_t>(r)];
            if (rg.shortcut_action >= 0) continue;

            for (auto& plan : rg.plans) {
                if (plan.mode != D1_OWN_GROUPS) continue;

                for (auto& g : plan.groups) {
                    int rep_k = -1;
                    for (int k : g.world_ks) {
                        float tv = 0.5f;
                        if (!check_terminal(plan.s1[static_cast<size_t>(k)], rg.root_seat, tv) &&
                            static_cast<int>(plan.s1[static_cast<size_t>(k)].to_act) == rg.root_seat) {
                            rep_k = k; break;
                        }
                    }
                    if (rep_k < 0) {
                        g.cand_a1_raw.clear();
                        g.cand_a1_prior.clear();
                        g.s2_post_a1.clear();
                        g.d1b_rep_slots.clear();
                        g.d3_cands.clear();
                        g.d3_priors.clear();
                        g.d3_evals.clear();
                        continue;
                    }

                    const float* p_ptr = avg_slots_into(d1_priors, g.rep_d1_slots, avg_p);
                    g.cand_a1_raw = pick_top_b1_raw(plan.s1[static_cast<size_t>(rep_k)], p_ptr, B1_max);
                    if (g.cand_a1_raw.empty()) g.cand_a1_raw.push_back(deal::A_END);

                    size_t na1 = g.cand_a1_raw.size();
                    g.cand_a1_prior.resize(na1);
                    for (size_t ai = 0; ai < na1; ++ai) {
                        int c1 = to_compact[g.cand_a1_raw[ai]];
                        float pr1 = (p_ptr && c1 >= 0 && c1 < n_actions) ? p_ptr[c1] : (1.0f / float(na1));
                        g.cand_a1_prior[ai] = std::max(1e-4f, pr1);
                    }
                    size_t nwk = g.world_ks.size();
                    g.s2_post_a1.resize(na1 * nwk);
                    g.d1b_rep_slots.assign(na1, {});
                    g.d3_cands.assign(na1, {});
                    g.d3_priors.assign(na1, {});
                    g.d3_evals.assign(na1, {});

                    for (size_t ai = 0; ai < na1; ++ai) {
                        int ra1 = g.cand_a1_raw[ai];
                        for (size_t li = 0; li < nwk; ++li) {
                            int k = g.world_ks[li];
                            deal::DealState st = plan.s1[static_cast<size_t>(k)];
                            float tv = 0.5f;
                            if (!check_terminal(st, rg.root_seat, tv) && static_cast<int>(st.to_act) == rg.root_seat) {
                                st.legal_mask(rmask);
                                int act_use = rmask[ra1] ? ra1 : pick_world_fallback_action(st, rg.root_seat, rmask);
                                st.step(act_use);
                                auto_resolve_micro(st, rg.root_seat);
                            }
                            g.s2_post_a1[ai * nwk + li] = st;

                            if (enable_d3_own_combo && g.d1b_rep_slots[ai].size() < 2 &&
                                !check_terminal(st, rg.root_seat, tv) &&
                                static_cast<int>(st.to_act) == rg.root_seat &&
                                st.phase == deal::PLAY && st.plays == 1) {
                                g.d1b_rep_slots[ai].push_back(static_cast<int>(d1b_states.size()));
                                d1b_states.push_back(st);
                            }
                        }
                    }
                }
            }
        }

        n_d1b = static_cast<int>(d1b_states.size());
        pack_policy_buffers(d1b_states, d1b_obs_u8, d1b_hist_u8, d1b_mask);
        return n_d1b;
    }

    // ========================================================================
    // Wave 2: Consume Wave-1 + Wave-1b neural priors, expand ALL leaves
    // (D1_OPP_TURN + D1_OWN_GROUPS [with optional 3rd-play combo!] + D1_OPP_RESPOND)
    // and pack Wave-2 critic batch!
    // ========================================================================
    int prepare_wave2(int active_roots, const float* d1_priors, const float* d1b_priors = nullptr) {
        if (!wave1b_prepared) {
            prepare_wave1b(active_roots, d1_priors);
        }
        int use_r = std::min(active_roots, n_roots);
        d2_states.clear();
        d2_root_seat.clear();

        int c_jsn = to_compact[deal::A_JSN];
        int c_acc = to_compact[deal::A_ACCEPT];
        std::vector<float> avg_p(static_cast<size_t>(n_actions), 0.0f);
        uint8_t rmask[deal::NUM_ACTIONS];

        for (int r = 0; r < use_r; ++r) {
            RootSubgame& rg = roots[static_cast<size_t>(r)];
            if (rg.shortcut_action >= 0) continue;

            for (auto& plan : rg.plans) {
                if (plan.mode == D1_SIMPLE_LEAF) {
                    plan.simple_refs.resize(static_cast<size_t>(K_worlds));
                    for (int k = 0; k < K_worlds; ++k) {
                        plan.simple_refs[static_cast<size_t>(k)] = push_d2_leaf(plan.s1[static_cast<size_t>(k)], rg.root_seat);
                    }
                    continue;
                }

                if (plan.mode == D1_OPP_TURN) {
                    auto& ot = plan.opp_turn;
                    int stride = std::max(1, opp_reply_b1);
                    ot.stride = stride;
                    ot.n_cands.assign(static_cast<size_t>(K_worlds), 1);
                    ot.cands.resize(static_cast<size_t>(K_worlds) * static_cast<size_t>(stride));

                    std::vector<std::pair<float, int>> opp_sc;
                    opp_sc.reserve(32);

                    for (int k = 0; k < K_worlds; ++k) {
                        int sl = ot.d1_slot[static_cast<size_t>(k)];
                        const auto& st0 = plan.s1[static_cast<size_t>(k)];
                        if (sl < 0) {
                            ot.n_cands[static_cast<size_t>(k)] = 1;
                            auto& cand = ot.cands[static_cast<size_t>(k) * static_cast<size_t>(stride)];
                            cand.prior = 1.0f;
                            cand.root_can_jsn = false;
                            cand.acc_ref = push_d2_leaf(st0, rg.root_seat);
                            continue;
                        }

                        st0.legal_mask(rmask);
                        const float* row = d1_priors ? (d1_priors + static_cast<size_t>(sl) * static_cast<size_t>(n_actions)) : nullptr;
                        opp_sc.clear();
                        int best_db_ra = -1;
                        float best_db_p = 0.0f;
                        for (int c = 0; c < n_actions; ++c) {
                            int ra = to_full[c];
                            if (!rmask[ra]) continue;
                            float p = row ? std::max(1e-6f, row[c]) : std::exp(score_world_action(st0, ra));
                            opp_sc.emplace_back(p, ra);
                            if (ra >= deal::A_DEALB && ra < deal::A_DEALB + 40 && p > best_db_p) {
                                best_db_p = p;
                                best_db_ra = ra;
                            }
                        }
                        if (opp_sc.empty()) {
                            ot.n_cands[static_cast<size_t>(k)] = 1;
                            auto& cand = ot.cands[static_cast<size_t>(k) * static_cast<size_t>(stride)];
                            cand.prior = 1.0f;
                            cand.root_can_jsn = false;
                            cand.acc_ref = push_d2_leaf(st0, rg.root_seat);
                            continue;
                        }
                        int take = std::min(stride, static_cast<int>(opp_sc.size()));
                        std::partial_sort(opp_sc.begin(), opp_sc.begin() + take, opp_sc.end(),
                                          [](auto& a, auto& b) { return a.first > b.first; });
                        // Ensure a plausible Deal Breaker punish isn't dropped from top-B_opp!
                        if (best_db_ra >= 0 && best_db_p >= 0.015f && take >= 2) {
                            bool found = false;
                            for (int j = 0; j < take; ++j) if (opp_sc[static_cast<size_t>(j)].second == best_db_ra) found = true;
                            if (!found) opp_sc[static_cast<size_t>(take - 1)] = {best_db_p, best_db_ra};
                        }

                        ot.n_cands[static_cast<size_t>(k)] = take;
                        for (int j = 0; j < take; ++j) {
                            auto& cand = ot.cands[static_cast<size_t>(k) * static_cast<size_t>(stride) + static_cast<size_t>(j)];
                            cand.prior = opp_sc[static_cast<size_t>(j)].first;
                            cand.root_can_jsn = false;

                            deal::DealState st = st0;
                            st.step(opp_sc[static_cast<size_t>(j)].second);
                            auto_resolve_micro(st);

                            if (!st.done && st.phase == deal::RESPOND && static_cast<int>(st.to_act) == rg.root_seat) {
                                if (st.hand[rg.root_seat][deal::JSN] > 0) {
                                    cand.root_can_jsn = true;
                                    deal::DealState sa = st;
                                    sa.step(deal::A_ACCEPT);
                                    auto_resolve_micro(sa);
                                    cand.acc_ref = push_d2_leaf(sa, rg.root_seat);

                                    deal::DealState sj = st;
                                    sj.step(deal::A_JSN);
                                    if (!sj.done && sj.phase == deal::RESPOND) {
                                        if (sj.hand[sj.to_act][deal::JSN] > 0 && sj.ptype == deal::DEALB_T) {
                                            sj.step(deal::A_JSN);
                                            if (!sj.done && sj.phase == deal::RESPOND) sj.step(deal::A_ACCEPT);
                                        } else {
                                            sj.step(deal::A_ACCEPT);
                                        }
                                    }
                                    auto_resolve_micro(sj);
                                    cand.jsn_ref = push_d2_leaf(sj, rg.root_seat);
                                } else {
                                    st.step(deal::A_ACCEPT);
                                    auto_resolve_micro(st);
                                    cand.acc_ref = push_d2_leaf(st, rg.root_seat);
                                }
                            } else {
                                cand.acc_ref = push_d2_leaf(st, rg.root_seat);
                            }
                        }
                    }
                    continue;
                }

                if (plan.mode == D1_OWN_GROUPS) {
                    for (auto& g : plan.groups) {
                        size_t nwk = g.world_ks.size();
                        if (g.cand_a1_raw.empty()) {
                            g.evals.resize(nwk);
                            for (size_t li = 0; li < nwk; ++li) {
                                g.evals[li].acc_ref = push_d2_leaf(plan.s1[static_cast<size_t>(g.world_ks[li])], rg.root_seat);
                            }
                            continue;
                        }

                        size_t na1 = g.cand_a1_raw.size();
                        g.evals.resize(na1 * nwk);

                        for (size_t ai = 0; ai < na1; ++ai) {
                            if (enable_d3_own_combo && !g.d1b_rep_slots[ai].empty()) {
                                // Pick 1 or 2 committed 3rd-play actions a2 from Wave-1b neural policy + tactical win scan!
                                const float* p1b = avg_slots_into(d1b_priors, g.d1b_rep_slots[ai], avg_p);
                                int rep_li = -1;
                                for (size_t li = 0; li < nwk; ++li) {
                                    const auto& s2 = g.s2_post_a1[ai * nwk + li];
                                    float tv = 0.5f;
                                    if (!check_terminal(s2, rg.root_seat, tv) &&
                                        static_cast<int>(s2.to_act) == rg.root_seat &&
                                        s2.phase == deal::PLAY && s2.plays == 1) {
                                        rep_li = static_cast<int>(li);
                                        break;
                                    }
                                }
                                std::vector<int> a2_cands;
                                if (rep_li >= 0) {
                                    const auto& rep_s2 = g.s2_post_a1[ai * nwk + static_cast<size_t>(rep_li)];
                                    rep_s2.legal_mask(rmask);
                                    int atk_win = find_immediate_win_attack(rep_s2, rg.root_seat, rmask);
                                    if (atk_win >= 0) a2_cands.push_back(atk_win);

                                    int top0 = -1, top1 = -1;
                                    float p0 = -1.0f, p1 = -1.0f;
                                    for (int c = 0; c < n_actions; ++c) {
                                        int ra = to_full[c];
                                        if (!rmask[ra]) continue;
                                        float s = p1b ? p1b[c] : std::exp(score_world_action(rep_s2, ra));
                                        if (s > p0) { p1 = p0; top1 = top0; p0 = s; top0 = ra; }
                                        else if (s > p1) { p1 = s; top1 = ra; }
                                    }
                                    auto add_a2 = [&](int ra) {
                                        if (ra < 0) return;
                                        for (int x : a2_cands) if (x == ra) return;
                                        if (a2_cands.size() < 2) a2_cands.push_back(ra);
                                    };
                                    add_a2(top0);
                                    if (a2_cands.size() < 2 && p0 < d3_split_thresh) {
                                        add_a2(top1);
                                    }
                                }

                                if (!a2_cands.empty()) {
                                    g.d3_cands[ai] = a2_cands;
                                    size_t nc2 = a2_cands.size();
                                    g.d3_priors[ai].resize(nc2);
                                    for (size_t ci = 0; ci < nc2; ++ci) {
                                        int c2 = to_compact[a2_cands[ci]];
                                        float pr2 = (p1b && c2 >= 0 && c2 < n_actions) ? p1b[c2] : (1.0f / float(nc2));
                                        g.d3_priors[ai][ci] = std::max(1e-4f, pr2);
                                    }
                                    g.d3_evals[ai].resize(nc2 * nwk);
                                    for (size_t ci = 0; ci < nc2; ++ci) {
                                        int ra2 = a2_cands[ci];
                                        for (size_t li = 0; li < nwk; ++li) {
                                            deal::DealState st = g.s2_post_a1[ai * nwk + li];
                                            float tv = 0.5f;
                                            if (!check_terminal(st, rg.root_seat, tv) &&
                                                static_cast<int>(st.to_act) == rg.root_seat &&
                                                st.phase == deal::PLAY && st.plays == 1) {
                                                st.legal_mask(rmask);
                                                int act2 = rmask[ra2] ? ra2 : pick_world_fallback_action(st, rg.root_seat, rmask);
                                                st.step(act2);
                                                auto_resolve_micro(st);
                                            }
                                            resolve_inline_opp_respond(st, rg.root_seat, g.d3_evals[ai][ci * nwk + li]);
                                        }
                                    }
                                    continue;
                                }
                            }

                            // Standard Depth-2 evaluation (plays_left==0 or opp RESPOND or d3 disabled)
                            for (size_t li = 0; li < nwk; ++li) {
                                resolve_inline_opp_respond(g.s2_post_a1[ai * nwk + li], rg.root_seat, g.evals[ai * nwk + li]);
                            }
                        }
                    }
                    continue;
                }

                // D1_OPP_RESPOND: Exact Bayes-Filtered ACCEPT & JSN branches with v2 NEURAL pi_own follow-ups!
                auto& rb = plan.resp;
                for (int k = 0; k < K_worlds; ++k) {
                    if (rb.opp_jsn_legal[static_cast<size_t>(k)] && rb.resp_d1_slot[static_cast<size_t>(k)] >= 0 && d1_priors) {
                        const float* row = d1_priors + static_cast<size_t>(rb.resp_d1_slot[static_cast<size_t>(k)]) * static_cast<size_t>(n_actions);
                        float pj = row[c_jsn];
                        float pa = row[c_acc];
                        float tot = pj + pa;
                        float p_jsn = (tot > 1e-8f) ? (pj / tot) : 0.5f;
                        rb.opp_l_jsn[static_cast<size_t>(k)] = std::min(0.995f, std::max(0.005f, p_jsn));
                    } else {
                        rb.opp_l_jsn[static_cast<size_t>(k)] = 0.0f;
                    }
                }

                // Branch 1: Public observation o = ACCEPT (using TRUE neural pi_own!)
                int acc_rep = -1;
                for (int k = 0; k < K_worlds; ++k) {
                    float tv = 0.5f;
                    if (!check_terminal(rb.s1_acc[static_cast<size_t>(k)], rg.root_seat, tv) &&
                        static_cast<int>(rb.s1_acc[static_cast<size_t>(k)].to_act) == rg.root_seat) {
                        acc_rep = k; break;
                    }
                }
                if (acc_rep >= 0) {
                    const float* p_acc = avg_slots_into(d1_priors, rb.acc_rep_d1_slots, avg_p);
                    rb.acc_cand_a1_raw = pick_top_b1_raw(rb.s1_acc[static_cast<size_t>(acc_rep)], p_acc, B1_max);
                } else {
                    rb.acc_cand_a1_raw.clear();
                }
                size_t n_acc_a = std::max<size_t>(1, rb.acc_cand_a1_raw.size());
                rb.acc_refs.resize(n_acc_a * static_cast<size_t>(K_worlds));
                for (size_t ai = 0; ai < n_acc_a; ++ai) {
                    for (int k = 0; k < K_worlds; ++k) {
                        deal::DealState st = rb.s1_acc[static_cast<size_t>(k)];
                        float tv = 0.5f;
                        if (!rb.acc_cand_a1_raw.empty() && !check_terminal(st, rg.root_seat, tv) &&
                            static_cast<int>(st.to_act) == rg.root_seat) {
                            st.legal_mask(rmask);
                            int ra = rb.acc_cand_a1_raw[ai];
                            if (rmask[ra]) {
                                st.step(ra);
                                auto_resolve_micro(st);
                                if (!st.done && st.phase == deal::RESPOND && static_cast<int>(st.to_act) != rg.root_seat) {
                                    if (st.hand[st.to_act][deal::JSN] > 0 && score_world_action(st, deal::A_JSN) > 0.0f) {
                                        st.step(deal::A_JSN);
                                        if (!st.done && st.phase == deal::RESPOND) st.step(deal::A_ACCEPT);
                                    } else {
                                        st.step(deal::A_ACCEPT);
                                    }
                                    auto_resolve_micro(st);
                                }
                            }
                        }
                        rb.acc_refs[ai * static_cast<size_t>(K_worlds) + static_cast<size_t>(k)] = push_d2_leaf(st, rg.root_seat);
                    }
                }

                // Branch 2a: Public observation o = JSN -> root accepts cancellation (using TRUE neural pi_own!)
                int ja_rep = -1, jc_rep = -1;
                for (int k = 0; k < K_worlds; ++k) {
                    if (!rb.opp_jsn_legal[static_cast<size_t>(k)]) continue;
                    float tv = 0.5f;
                    if (ja_rep < 0 && !check_terminal(rb.s1_jsn_after_acc[static_cast<size_t>(k)], rg.root_seat, tv) &&
                        static_cast<int>(rb.s1_jsn_after_acc[static_cast<size_t>(k)].to_act) == rg.root_seat) {
                        ja_rep = k;
                    }
                    if (rb.root_can_cjsn && jc_rep < 0 && !check_terminal(rb.s1_jsn_after_cjsn[static_cast<size_t>(k)], rg.root_seat, tv) &&
                        static_cast<int>(rb.s1_jsn_after_cjsn[static_cast<size_t>(k)].to_act) == rg.root_seat) {
                        jc_rep = k;
                    }
                }
                if (ja_rep >= 0) {
                    const float* p_ja = avg_slots_into(d1_priors, rb.ja_rep_d1_slots, avg_p);
                    rb.jsn_acc_cand_a1_raw = pick_top_b1_raw(rb.s1_jsn_after_acc[static_cast<size_t>(ja_rep)], p_ja, B1_max);
                } else {
                    rb.jsn_acc_cand_a1_raw.clear();
                }
                size_t n_ja = std::max<size_t>(1, rb.jsn_acc_cand_a1_raw.size());
                rb.jsn_acc_refs.resize(n_ja * static_cast<size_t>(K_worlds));
                for (size_t ai = 0; ai < n_ja; ++ai) {
                    for (int k = 0; k < K_worlds; ++k) {
                        if (!rb.opp_jsn_legal[static_cast<size_t>(k)]) continue;
                        deal::DealState st = rb.s1_jsn_after_acc[static_cast<size_t>(k)];
                        float tv = 0.5f;
                        if (!rb.jsn_acc_cand_a1_raw.empty() && !check_terminal(st, rg.root_seat, tv) &&
                            static_cast<int>(st.to_act) == rg.root_seat) {
                            st.legal_mask(rmask);
                            int ra = rb.jsn_acc_cand_a1_raw[ai];
                            if (rmask[ra]) {
                                st.step(ra);
                                auto_resolve_micro(st);
                                if (!st.done && st.phase == deal::RESPOND && static_cast<int>(st.to_act) != rg.root_seat) {
                                    if (st.hand[st.to_act][deal::JSN] > 0 && score_world_action(st, deal::A_JSN) > 0.0f) {
                                        st.step(deal::A_JSN);
                                        if (!st.done && st.phase == deal::RESPOND) st.step(deal::A_ACCEPT);
                                    } else {
                                        st.step(deal::A_ACCEPT);
                                    }
                                    auto_resolve_micro(st);
                                }
                            }
                        }
                        rb.jsn_acc_refs[ai * static_cast<size_t>(K_worlds) + static_cast<size_t>(k)] = push_d2_leaf(st, rg.root_seat);
                    }
                }

                // Branch 2b: Public observation o = JSN -> root counter-JSNs (using TRUE neural pi_own!)
                if (rb.root_can_cjsn) {
                    if (jc_rep >= 0) {
                        const float* p_jc = avg_slots_into(d1_priors, rb.jc_rep_d1_slots, avg_p);
                        rb.jsn_cjsn_cand_a1_raw = pick_top_b1_raw(rb.s1_jsn_after_cjsn[static_cast<size_t>(jc_rep)], p_jc, B1_max);
                    } else {
                        rb.jsn_cjsn_cand_a1_raw.clear();
                    }
                    size_t n_jc = std::max<size_t>(1, rb.jsn_cjsn_cand_a1_raw.size());
                    rb.jsn_cjsn_refs.resize(n_jc * static_cast<size_t>(K_worlds));
                    for (size_t ai = 0; ai < n_jc; ++ai) {
                        for (int k = 0; k < K_worlds; ++k) {
                            if (!rb.opp_jsn_legal[static_cast<size_t>(k)]) continue;
                            deal::DealState st = rb.s1_jsn_after_cjsn[static_cast<size_t>(k)];
                            float tv = 0.5f;
                            if (!rb.jsn_cjsn_cand_a1_raw.empty() && !check_terminal(st, rg.root_seat, tv) &&
                                static_cast<int>(st.to_act) == rg.root_seat) {
                                st.legal_mask(rmask);
                                int ra = rb.jsn_cjsn_cand_a1_raw[ai];
                                if (rmask[ra]) {
                                    st.step(ra);
                                    auto_resolve_micro(st);
                                }
                            }
                            rb.jsn_cjsn_refs[ai * static_cast<size_t>(K_worlds) + static_cast<size_t>(k)] = push_d2_leaf(st, rg.root_seat);
                        }
                    }
                }
            }
        }

        // Pack Wave-2 critic buffers in parallel!
        n_d2 = static_cast<int>(d2_states.size());
        d2_obs_u8.resize(static_cast<size_t>(n_d2) * deal::OBS_SIZE);
        d2_hist_u8.resize(static_cast<size_t>(n_d2) * deal::HIST_BYTES);
        d2_priv_u8.resize(static_cast<size_t>(n_d2) * deal::PRIV_OBS_SIZE);
        d2_mask.resize(static_cast<size_t>(n_d2) * static_cast<size_t>(n_actions));

        auto fill_d2 = [&](int s, int e) {
            uint8_t rm_loc[deal::NUM_ACTIONS];
            for (int i = s; i < e; ++i) {
                const auto& st = d2_states[static_cast<size_t>(i)];
                st.legal_mask(rm_loc);
                st.observation_bytes(st.to_act, d2_obs_u8.data() + static_cast<size_t>(i) * deal::OBS_SIZE);
                st.history_bytes(st.to_act, d2_hist_u8.data() + static_cast<size_t>(i) * deal::HIST_BYTES);
                st.privileged_obs_bytes(st.to_act, d2_priv_u8.data() + static_cast<size_t>(i) * deal::PRIV_OBS_SIZE);
                uint8_t* lm = d2_mask.data() + static_cast<size_t>(i) * static_cast<size_t>(n_actions);
                for (int c = 0; c < n_actions; ++c) lm[c] = rm_loc[to_full[c]];
            }
        };
        if (n_d2 > 0) {
            int nt = std::min(n_threads, n_d2);
            if (nt <= 1 || n_d2 < 64) {
                fill_d2(0, n_d2);
            } else {
                std::vector<std::thread> workers;
                int chunk = (n_d2 + nt - 1) / nt;
                for (int t = 0; t < nt; ++t) {
                    int s = t * chunk, e = std::min(n_d2, s + chunk);
                    if (s >= e) break;
                    workers.emplace_back(fill_d2, s, e);
                }
                for (auto& w : workers) w.join();
            }
        }
        return n_d2;
    }

    // ========================================================================
    // Wave 3: Zero-Sum Col-0 Value Readout + Exact Committed Subgame Solve
    // ========================================================================
    void solve_and_finish(int active_roots, const float* d2_values_col0, float temperature = 0.0f, uint64_t sample_seed = 0) {
        int use_r = std::min(active_roots, n_roots);

        std::vector<double> d2_v_root(static_cast<size_t>(n_d2), 0.5);
        for (int i = 0; i < n_d2; ++i) {
            float v_toact = d2_values_col0 ? d2_values_col0[i] : 0.5f;
            int rs = static_cast<int>(d2_root_seat[static_cast<size_t>(i)]);
            d2_v_root[static_cast<size_t>(i)] = (static_cast<int>(d2_states[static_cast<size_t>(i)].to_act) == rs)
                                                    ? double(v_toact)
                                                    : (1.0 - double(v_toact));
        }

        auto eval_ref = [&](const LeafRef& ref) -> double {
            return (ref.leaf_idx < 0) ? double(ref.term_v) : d2_v_root[static_cast<size_t>(ref.leaf_idx)];
        };

        auto eval_d2 = [&](const D2Eval& ev) -> double {
            double v_acc = eval_ref(ev.acc_ref);
            if (ev.opp_p_jsn > 0.0f) {
                double v_ja = eval_ref(ev.jsn_acc_ref);
                double v_j = ev.has_cjsn ? std::max(v_ja, eval_ref(ev.jsn_cjsn_ref)) : v_ja;
                return (1.0 - double(ev.opp_p_jsn)) * v_acc + double(ev.opp_p_jsn) * v_j;
            }
            return v_acc;
        };

        for (int r = 0; r < use_r; ++r) {
            RootSubgame& rg = roots[static_cast<size_t>(r)];
            float* pi_row = out_pi.data() + static_cast<size_t>(r) * static_cast<size_t>(n_actions);
            std::fill(pi_row, pi_row + n_actions, 0.0f);

            if (rg.shortcut_action >= 0) {
                rg.last_cands.clear();
                out_actions[static_cast<size_t>(r)] = rg.shortcut_action;
                pi_row[rg.shortcut_action] = 1.0f;
                out_v[static_cast<size_t>(r)] = rg.shortcut_v;
                out_evals[static_cast<size_t>(r)] = 0;
                continue;
            }

            std::vector<double> q_b0(rg.plans.size(), 0.0);
            for (size_t bi = 0; bi < rg.plans.size(); ++bi) {
                const auto& plan = rg.plans[bi];

                if (plan.mode == D1_SIMPLE_LEAF) {
                    double ev = 0.0;
                    for (int k = 0; k < K_worlds; ++k) ev += rg.world_w[static_cast<size_t>(k)] * eval_ref(plan.simple_refs[static_cast<size_t>(k)]);
                    q_b0[bi] = ev;
                    continue;
                }

                if (plan.mode == D1_OPP_TURN) {
                    // Exact closed-form piKL-adversarial opponent aggregation per world!
                    const auto& ot = plan.opp_turn;
                    double ev = 0.0;
                    double inv_tau = 1.0 / double(opp_pikl_tau);
                    for (int k = 0; k < K_worlds; ++k) {
                        int nc = ot.n_cands[static_cast<size_t>(k)];
                        const OppTurnCand* row = ot.cands.data() + static_cast<size_t>(k) * static_cast<size_t>(ot.stride);
                        double vals[8];
                        double vmin = 1e9;
                        for (int j = 0; j < nc && j < 8; ++j) {
                            double vj = eval_ref(row[j].acc_ref);
                            if (row[j].root_can_jsn) {
                                vj = std::max(vj, eval_ref(row[j].jsn_ref));
                            }
                            vals[j] = vj;
                            if (vj < vmin) vmin = vj;
                        }
                        double vk = vals[0];
                        if (nc > 1) {
                            double wsum = 0.0, vsum = 0.0;
                            for (int j = 0; j < nc && j < 8; ++j) {
                                double pj = std::max(1e-4, double(row[j].prior));
                                double wj = pj * std::exp(-(vals[j] - vmin) * inv_tau);
                                wsum += wj;
                                vsum += wj * vals[j];
                            }
                            vk = (wsum > 1e-18) ? (vsum / wsum) : vmin;
                        }
                        ev += rg.world_w[static_cast<size_t>(k)] * vk;
                    }
                    q_b0[bi] = ev;
                    continue;
                }

                if (plan.mode == D1_OWN_GROUPS) {
                    // v3: exact piKL soft-backup over B1 (and B2 if d3 enabled) -> ZERO Winner's Curse!
                    auto pikl_backup = [&](const std::vector<double>& evs, const std::vector<float>& prs) -> double {
                        if (evs.empty()) return 0.5;
                        double mx = evs[0];
                        for (size_t i = 1; i < evs.size(); ++i) if (evs[i] > mx) mx = evs[i];
                        if (own_pikl_tau <= 1e-5f || evs.size() == 1) return mx;
                        double inv_t = 1.0 / double(own_pikl_tau);
                        double wsum = 0.0, vsum = 0.0;
                        for (size_t i = 0; i < evs.size(); ++i) {
                            double pr = (i < prs.size()) ? std::max(1e-4, double(prs[i])) : (1.0 / double(evs.size()));
                            double w = pr * std::exp((evs[i] - mx) * inv_t);
                            wsum += w;
                            vsum += w * evs[i];
                        }
                        return (wsum > 1e-18) ? (vsum / wsum) : mx;
                    };

                    double tot_ev = 0.0;
                    for (const auto& g : plan.groups) {
                        size_t nwk = g.world_ks.size();
                        if (g.cand_a1_raw.empty()) {
                            for (size_t li = 0; li < nwk; ++li) {
                                tot_ev += rg.world_w[static_cast<size_t>(g.world_ks[li])] * eval_ref(g.evals[li].acc_ref);
                            }
                            continue;
                        }
                        double gw_sum = 0.0;
                        for (size_t li = 0; li < nwk; ++li) gw_sum += rg.world_w[static_cast<size_t>(g.world_ks[li])];
                        if (gw_sum <= 1e-18) continue;

                        size_t na1 = g.cand_a1_raw.size();
                        std::vector<double> a1_cond_ev(na1, 0.0);
                        for (size_t ai = 0; ai < na1; ++ai) {
                            if (!g.d3_cands[ai].empty()) {
                                size_t nc2 = g.d3_cands[ai].size();
                                std::vector<double> d3_cond_ev(nc2, 0.0);
                                for (size_t ci = 0; ci < nc2; ++ci) {
                                    double s = 0.0;
                                    for (size_t li = 0; li < nwk; ++li) {
                                        int k = g.world_ks[li];
                                        s += rg.world_w[static_cast<size_t>(k)] * eval_d2(g.d3_evals[ai][ci * nwk + li]);
                                    }
                                    d3_cond_ev[ci] = s / gw_sum;
                                }
                                a1_cond_ev[ai] = pikl_backup(d3_cond_ev, g.d3_priors[ai]);
                            } else {
                                double s = 0.0;
                                for (size_t li = 0; li < nwk; ++li) {
                                    int k = g.world_ks[li];
                                    s += rg.world_w[static_cast<size_t>(k)] * eval_d2(g.evals[ai * nwk + li]);
                                }
                                a1_cond_ev[ai] = s / gw_sum;
                            }
                        }
                        tot_ev += gw_sum * pikl_backup(a1_cond_ev, g.cand_a1_prior);
                    }
                    q_b0[bi] = tot_ev;
                    continue;
                }

                // D1_OPP_RESPOND: Exact Bayes-Filtered + piKL-DCFR (200 iters) Subgame Solve!
                const auto& rb = plan.resp;
                size_t n_acc_a = std::max<size_t>(1, rb.acc_cand_a1_raw.size());
                size_t n_ja    = std::max<size_t>(1, rb.jsn_acc_cand_a1_raw.size());
                size_t n_jc    = rb.root_can_cjsn ? std::max<size_t>(1, rb.jsn_cjsn_cand_a1_raw.size()) : 0;
                size_t n_jsn_actions = n_ja + n_jc;

                std::vector<double> reg_acc(n_acc_a, 0.0), str_acc(n_acc_a, 1.0 / double(n_acc_a)), ssum_acc(n_acc_a, 0.0);
                std::vector<double> reg_jsn(n_jsn_actions, 0.0), str_jsn(n_jsn_actions, 1.0 / double(n_jsn_actions)), ssum_jsn(n_jsn_actions, 0.0);
                std::vector<double> opp_p_jsn(static_cast<size_t>(K_worlds), 0.0);
                std::vector<double> opp_reg_a(static_cast<size_t>(K_worlds), 0.0), opp_reg_j(static_cast<size_t>(K_worlds), 0.0);
                std::vector<double> opp_ssum_j(static_cast<size_t>(K_worlds), 0.0), opp_ssum_tot(static_cast<size_t>(K_worlds), 0.0);

                for (int k = 0; k < K_worlds; ++k) {
                    opp_p_jsn[static_cast<size_t>(k)] = rb.opp_jsn_legal[static_cast<size_t>(k)] ? double(rb.opp_l_jsn[static_cast<size_t>(k)]) : 0.0;
                }

                for (int it = 1; it <= cfr_iters; ++it) {
                    double td = double(it), t15 = std::pow(td, 1.5);
                    double d_pos = t15 / (t15 + 1.0);
                    double wt = td * td;

                    auto rm_update = [](const std::vector<double>& reg, std::vector<double>& st) {
                        double sp = 0.0;
                        for (size_t a = 0; a < reg.size(); ++a) { st[a] = reg[a] > 0.0 ? reg[a] : 0.0; sp += st[a]; }
                        if (sp > 1e-18) for (double& v : st) v /= sp;
                        else std::fill(st.begin(), st.end(), 1.0 / double(st.size()));
                    };
                    rm_update(reg_acc, str_acc);
                    rm_update(reg_jsn, str_jsn);

                    std::vector<double> ev_acc_k(static_cast<size_t>(K_worlds), 0.0);
                    std::vector<double> ev_jsn_k(static_cast<size_t>(K_worlds), 0.0);
                    for (int k = 0; k < K_worlds; ++k) {
                        double va = 0.0;
                        for (size_t a = 0; a < n_acc_a; ++a) {
                            va += str_acc[a] * eval_ref(rb.acc_refs[a * static_cast<size_t>(K_worlds) + static_cast<size_t>(k)]);
                        }
                        ev_acc_k[static_cast<size_t>(k)] = va;

                        if (rb.opp_jsn_legal[static_cast<size_t>(k)]) {
                            double vj = 0.0;
                            for (size_t a = 0; a < n_ja; ++a) {
                                vj += str_jsn[a] * eval_ref(rb.jsn_acc_refs[a * static_cast<size_t>(K_worlds) + static_cast<size_t>(k)]);
                            }
                            for (size_t a = 0; a < n_jc; ++a) {
                                vj += str_jsn[n_ja + a] * eval_ref(rb.jsn_cjsn_refs[a * static_cast<size_t>(K_worlds) + static_cast<size_t>(k)]);
                            }
                            ev_jsn_k[static_cast<size_t>(k)] = vj;
                        }
                    }

                    for (size_t a = 0; a < n_acc_a; ++a) reg_acc[a] = (reg_acc[a] > 0.0) ? (reg_acc[a] * d_pos) : 0.0;
                    for (size_t a = 0; a < n_jsn_actions; ++a) reg_jsn[a] = (reg_jsn[a] > 0.0) ? (reg_jsn[a] * d_pos) : 0.0;

                    for (int k = 0; k < K_worlds; ++k) {
                        double wk = rg.world_w[static_cast<size_t>(k)];
                        double pj = opp_p_jsn[static_cast<size_t>(k)];
                        double pa = 1.0 - pj;
                        if (pa > 0.0) {
                            double cf = wk * pa;
                            for (size_t a = 0; a < n_acc_a; ++a) {
                                double v = eval_ref(rb.acc_refs[a * static_cast<size_t>(K_worlds) + static_cast<size_t>(k)]);
                                reg_acc[a] += cf * (v - ev_acc_k[static_cast<size_t>(k)]);
                            }
                        }
                        if (rb.opp_jsn_legal[static_cast<size_t>(k)] && pj > 0.0) {
                            double cf = wk * pj;
                            for (size_t a = 0; a < n_ja; ++a) {
                                double v = eval_ref(rb.jsn_acc_refs[a * static_cast<size_t>(K_worlds) + static_cast<size_t>(k)]);
                                reg_jsn[a] += cf * (v - ev_jsn_k[static_cast<size_t>(k)]);
                            }
                            for (size_t a = 0; a < n_jc; ++a) {
                                double v = eval_ref(rb.jsn_cjsn_refs[a * static_cast<size_t>(K_worlds) + static_cast<size_t>(k)]);
                                reg_jsn[n_ja + a] += cf * (v - ev_jsn_k[static_cast<size_t>(k)]);
                            }
                        }
                        if (rb.opp_jsn_legal[static_cast<size_t>(k)]) {
                            double u_opp_a = 1.0 - ev_acc_k[static_cast<size_t>(k)];
                            double u_opp_j = 1.0 - ev_jsn_k[static_cast<size_t>(k)];
                            double u_cur = (1.0 - pj) * u_opp_a + pj * u_opp_j;
                            opp_reg_a[static_cast<size_t>(k)] = std::max(0.0, opp_reg_a[static_cast<size_t>(k)] * d_pos + (u_opp_a - u_cur));
                            opp_reg_j[static_cast<size_t>(k)] = std::max(0.0, opp_reg_j[static_cast<size_t>(k)] * d_pos + (u_opp_j - u_cur));
                            double ra_v = opp_reg_a[static_cast<size_t>(k)], rj_v = opp_reg_j[static_cast<size_t>(k)];
                            double p_cfr = (ra_v + rj_v > 1e-18) ? (rj_v / (ra_v + rj_v)) : double(rb.opp_l_jsn[static_cast<size_t>(k)]);
                            double alpha_anchor = double(pikl_tau) / (double(pikl_tau) + 0.25);
                            opp_p_jsn[static_cast<size_t>(k)] = (1.0 - alpha_anchor) * p_cfr + alpha_anchor * double(rb.opp_l_jsn[static_cast<size_t>(k)]);
                            opp_ssum_j[static_cast<size_t>(k)] += wt * opp_p_jsn[static_cast<size_t>(k)];
                            opp_ssum_tot[static_cast<size_t>(k)] += wt;
                        }
                    }
                    for (double& v : reg_acc) if (v < 0.0) v = 0.0;
                    for (double& v : reg_jsn) if (v < 0.0) v = 0.0;
                    for (size_t a = 0; a < n_acc_a; ++a) ssum_acc[a] += wt * str_acc[a];
                    for (size_t a = 0; a < n_jsn_actions; ++a) ssum_jsn[a] += wt * str_jsn[a];
                }

                auto norm_vec = [](std::vector<double>& v) {
                    double s = 0.0; for (double x : v) s += x;
                    if (s > 1e-18) for (double& x : v) x /= s;
                    else std::fill(v.begin(), v.end(), 1.0 / double(v.size()));
                };
                norm_vec(ssum_acc);
                norm_vec(ssum_jsn);

                double ev_final = 0.0;
                for (int k = 0; k < K_worlds; ++k) {
                    double wk = rg.world_w[static_cast<size_t>(k)];
                    double pj = (rb.opp_jsn_legal[static_cast<size_t>(k)] && opp_ssum_tot[static_cast<size_t>(k)] > 1e-18)
                                    ? (opp_ssum_j[static_cast<size_t>(k)] / opp_ssum_tot[static_cast<size_t>(k)])
                                    : 0.0;
                    double va = 0.0;
                    for (size_t a = 0; a < n_acc_a; ++a) {
                        va += ssum_acc[a] * eval_ref(rb.acc_refs[a * static_cast<size_t>(K_worlds) + static_cast<size_t>(k)]);
                    }
                    double vj = 0.0;
                    if (rb.opp_jsn_legal[static_cast<size_t>(k)]) {
                        for (size_t a = 0; a < n_ja; ++a) vj += ssum_jsn[a] * eval_ref(rb.jsn_acc_refs[a * static_cast<size_t>(K_worlds) + static_cast<size_t>(k)]);
                        for (size_t a = 0; a < n_jc; ++a) vj += ssum_jsn[n_ja + a] * eval_ref(rb.jsn_cjsn_refs[a * static_cast<size_t>(K_worlds) + static_cast<size_t>(k)]);
                    }
                    ev_final += wk * ((1.0 - pj) * va + pj * vj);
                }
                q_b0[bi] = ev_final;
            }

            // v3: Root selection with piKL prior anchoring Q_reg(a0) = Q(a0) + own_pikl_tau * log pi_own(a0)!
            std::vector<double> q_reg(q_b0.size(), 0.0);
            rg.last_cands.clear();
            rg.last_cands.reserve(q_b0.size());
            for (size_t bi = 0; bi < q_b0.size(); ++bi) {
                double p0 = std::max(1e-4, double(rg.plans[bi].root_prior));
                q_reg[bi] = q_b0[bi] + (own_pikl_tau > 1e-6f ? (double(own_pikl_tau) * std::log(p0)) : 0.0);
                rg.last_cands.push_back({
                    rg.plans[bi].compact_a,
                    static_cast<float>(q_reg[bi]),
                    static_cast<float>(q_b0[bi]),
                    rg.plans[bi].root_prior,
                });
            }
            std::sort(rg.last_cands.begin(), rg.last_cands.end(), [](const auto& a, const auto& b) {
                if (std::fabs(a.q_reg - b.q_reg) > 1e-5f) return a.q_reg > b.q_reg;
                return a.root_prior > b.root_prior;
            });

            // Pick best root action (tiebreak by root_prior)
            size_t best_bi = 0;
            for (size_t bi = 1; bi < q_reg.size(); ++bi) {
                if (q_reg[bi] > q_reg[best_bi] + 1e-5 ||
                    (std::fabs(q_reg[bi] - q_reg[best_bi]) <= 1e-5 && rg.plans[bi].root_prior > rg.plans[best_bi].root_prior)) {
                    best_bi = bi;
                }
            }

            if (temperature <= 1e-4f || q_reg.size() <= 1) {
                int ca = rg.plans[best_bi].compact_a;
                out_actions[static_cast<size_t>(r)] = ca;
                pi_row[ca] = 1.0f;
                out_v[static_cast<size_t>(r)] = static_cast<float>(q_b0[best_bi]);
            } else {
                double mx = q_reg[best_bi];
                std::vector<double> probs(q_reg.size(), 0.0);
                double sp = 0.0;
                for (size_t bi = 0; bi < q_reg.size(); ++bi) {
                    probs[bi] = std::exp((q_reg[bi] - mx) / double(temperature));
                    sp += probs[bi];
                }
                deal::PCG32 prng;
                prng.seed(splitmix64(sample_seed ^ rg.root_seed ^ 0x123456789abcdefULL));
                double u = (double(prng.next_u32()) + 0.5) / 4294967296.0;
                double cdf = 0.0;
                size_t chosen = best_bi;
                for (size_t bi = 0; bi < q_reg.size(); ++bi) {
                    probs[bi] /= sp;
                    pi_row[rg.plans[bi].compact_a] = static_cast<float>(probs[bi]);
                    cdf += probs[bi];
                    if (u <= cdf && chosen == best_bi) chosen = bi;
                }
                out_actions[static_cast<size_t>(r)] = rg.plans[chosen].compact_a;
                out_v[static_cast<size_t>(r)] = static_cast<float>(q_b0[best_bi]);
            }
            out_evals[static_cast<size_t>(r)] = static_cast<int32_t>((n_d1 + n_d1b + n_d2) / std::max(1, use_r));
        }
    }
};

} // namespace committed
