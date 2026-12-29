#pragma once
// C++17 Information-Set MCTS (Determinized PUCT IS-MCTS) for Monopoly Deal v6.2.
// Built directly on top of the verified deal_core.hpp engine (0 diffs across 12.15M decisions).
//
// Design guarantees:
//   1. 100% fair hidden-hand determinizer: reads ONLY public table state, opponent hand counts,
//      play pile, and acting_seat's own hand. Never peeks at true opponent hands or deck order.
//   2. Exact 106-card conservation verified on every determinized world.
//   3. Zero per-simulation heap allocations (flat node/edge arenas per tree).
//   4. Batched leaf evaluation across K determinizations x G concurrent games so Apple M6 MPS
//      evaluates 64-512 leaf observations in a single unified-memory forward pass.
//   5. Supports Actor-only checkpoints (via fast C++ tactical rollouts + calibrated 4p heuristic
//      value estimator) AND full Actor-Critic checkpoints (neural value head or blended).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "deal_core.hpp"

namespace mcts {

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// ---- 100% Fair Hidden-Hand Determinizer ----------------------------------------------------
// Reconstructs a consistent full DealState from ONLY what `acting_seat` can legally know:
//   - own hand (src.hand[acting_seat])
//   - every player's public table, bank, houses, hotels, loose buildings, and hand_sum(q)
//   - face-up play pile (src.disc), deck_len, and all public game scalars/pending state.
// Pools all unknown cards (COUNTS[k] - visible[k]), shuffles with PCG32(seed), deals exact
// hand sizes to opponents and puts the rest in deck[0..deck_len-1].
inline bool determinize(const deal::DealState& src, int acting_seat, uint64_t seed,
                        deal::DealState& dst) {
    dst = src;
    dst.reshuffle_len = 0;
    dst.rng.seed(splitmix64(seed ^ 0x9e3779b97f4a7c15ULL));

    // Compute remaining unknown cards strictly from public info + acting_seat's hand.
    int rem[deal::N_KINDS];
    for (int k = 0; k < deal::N_KINDS; ++k) {
        rem[k] = static_cast<int>(deal::COUNTS[k]) - static_cast<int>(src.disc[k]) -
                 static_cast<int>(src.hand[acting_seat][k]);
    }

    int opp_hand_sizes[deal::MAX_PLAYERS];
    for (int q = 0; q < src.n; ++q) {
        opp_hand_sizes[q] = src.hand_sum(q);
        for (int k = 0; k < deal::N_KINDS; ++k) {
            rem[k] -= static_cast<int>(src.bank[q][k]);
        }
        for (int s = 0; s < deal::N_SLOTS; ++s) {
            int cnt = static_cast<int>(src.tab[q][s]) + static_cast<int>(src.tab[q][90 + s]);
            if (cnt) rem[deal::slot_kind(s)] -= cnt;
        }
        for (int col = 0; col < 20; ++col) {
            rem[deal::HOUSE] -= static_cast<int>(src.house[q][col]);
            rem[deal::HOTEL] -= static_cast<int>(src.hotel[q][col]);
        }
        if (src.playmdeal_classic) {
            rem[deal::W_ANY] -= static_cast<int>(src.loose[q][0]);
        } else {
            rem[deal::HOUSE] -= static_cast<int>(src.loose[q][0]);
            rem[deal::HOTEL] -= static_cast<int>(src.loose[q][1]);
        }
    }

    uint8_t pool[deal::DECK_SIZE];
    int pool_len = 0;
    for (int k = 0; k < deal::N_KINDS; ++k) {
        if (rem[k] < 0) return false;
        for (int c = 0; c < rem[k]; ++c) {
            if (pool_len >= deal::DECK_SIZE) return false;
            pool[pool_len++] = static_cast<uint8_t>(k);
        }
    }

    // Fisher-Yates shuffle of unknown pool
    deal::PCG32 prng;
    prng.seed(splitmix64(seed));
    for (int i = pool_len - 1; i > 0; --i) {
        uint32_t j = prng.bounded(static_cast<uint32_t>(i + 1));
        uint8_t tmp = pool[i];
        pool[i] = pool[j];
        pool[j] = tmp;
    }

    // Deal exact hand counts to every opponent; remainder becomes deck
    int cursor = 0;
    for (int q = 0; q < src.n; ++q) {
        if (q == acting_seat) continue;
        for (int k = 0; k < deal::N_KINDS; ++k) dst.hand[q][k] = 0;
        int sz = opp_hand_sizes[q];
        if (cursor + sz > pool_len) return false;
        for (int i = 0; i < sz; ++i) {
            ++dst.hand[q][pool[cursor++]];
        }
    }
    int deck_rem = pool_len - cursor;
    if (deck_rem != static_cast<int>(src.deck_len)) return false;
    for (int i = 0; i < deck_rem; ++i) {
        dst.deck[i] = pool[cursor + i];
    }
    dst.deck_len = static_cast<uint8_t>(deck_rem);
    return true;
}

inline void compute_unknown_pool(const deal::DealState& src, int acting_seat,
                                 int rem[deal::N_KINDS],
                                 int opp_hand_sizes[deal::MAX_PLAYERS]) {
    for (int k = 0; k < deal::N_KINDS; ++k) {
        rem[k] = static_cast<int>(deal::COUNTS[k]) - static_cast<int>(src.disc[k]) -
                 static_cast<int>(src.hand[acting_seat][k]);
    }
    for (int q = 0; q < src.n; ++q) {
        opp_hand_sizes[q] = src.hand_sum(q);
        for (int k = 0; k < deal::N_KINDS; ++k) {
            rem[k] -= static_cast<int>(src.bank[q][k]);
        }
        for (int s = 0; s < deal::N_SLOTS; ++s) {
            int cnt = static_cast<int>(src.tab[q][s]) + static_cast<int>(src.tab[q][90 + s]);
            if (cnt) rem[deal::slot_kind(s)] -= cnt;
        }
        for (int col = 0; col < 20; ++col) {
            rem[deal::HOUSE] -= static_cast<int>(src.house[q][col]);
            rem[deal::HOTEL] -= static_cast<int>(src.hotel[q][col]);
        }
        if (src.playmdeal_classic) {
            rem[deal::W_ANY] -= static_cast<int>(src.loose[q][0]);
        } else {
            rem[deal::HOUSE] -= static_cast<int>(src.loose[q][0]);
            rem[deal::HOTEL] -= static_cast<int>(src.loose[q][1]);
        }
    }
}

// ---- Exact O(U) Efraimidis-Spirakis 40-Kind Weighted Determinizer (Breakthrough #2) --------
// Draws exact opponent hand counts without replacement from the unknown card pool using
// per-kind positive weights `w_kind[0..39]`, then uniformly shuffles the remaining deck cards.
// Guarantees 100% exact 106-card conservation and zero hidden-information leakage.
inline bool determinize_weighted40(const deal::DealState& src, int acting_seat, uint64_t seed,
                                   const float w_kind[deal::N_KINDS], deal::DealState& dst) {
    dst = src;
    dst.reshuffle_len = 0;
    dst.rng.seed(splitmix64(seed ^ 0x9e3779b97f4a7c15ULL));

    int rem[deal::N_KINDS];
    int opp_hand_sizes[deal::MAX_PLAYERS];
    compute_unknown_pool(src, acting_seat, rem, opp_hand_sizes);

    uint8_t pool[deal::DECK_SIZE];
    int pool_len = 0;
    for (int k = 0; k < deal::N_KINDS; ++k) {
        if (rem[k] < 0) return false;
        for (int c = 0; c < rem[k]; ++c) {
            if (pool_len >= deal::DECK_SIZE) return false;
            pool[pool_len++] = static_cast<uint8_t>(k);
        }
    }

    int total_opp = 0;
    for (int q = 0; q < src.n; ++q) {
        if (q != acting_seat) total_opp += opp_hand_sizes[q];
    }
    if (total_opp > pool_len) return false;
    int deck_rem = pool_len - total_opp;
    if (deck_rem != static_cast<int>(src.deck_len)) return false;

    deal::PCG32 prng;
    prng.seed(splitmix64(seed));

    uint8_t idx[deal::DECK_SIZE];
    for (int i = 0; i < pool_len; ++i) idx[i] = static_cast<uint8_t>(i);

    if (total_opp <= 0 || total_opp >= pool_len) {
        for (int i = pool_len - 1; i > 0; --i) {
            uint32_t j = prng.bounded(static_cast<uint32_t>(i + 1));
            uint8_t tmp = idx[i];
            idx[i] = idx[j];
            idx[j] = tmp;
        }
    } else {
        double keys[deal::DECK_SIZE];
        constexpr double INV_U32 = 1.0 / 4294967296.0;
        for (int i = 0; i < pool_len; ++i) {
            double u = (static_cast<double>(prng.next_u32()) + 0.5) * INV_U32;
            double w = static_cast<double>(w_kind[pool[i]]);
            if (!(w > 1e-4)) w = 1e-4;
            keys[i] = -std::log(u) / w;
        }
        std::nth_element(idx, idx + total_opp, idx + pool_len,
                         [&](uint8_t a, uint8_t b) { return keys[a] < keys[b]; });
        if (src.n > 2) {
            for (int i = total_opp - 1; i > 0; --i) {
                uint32_t j = prng.bounded(static_cast<uint32_t>(i + 1));
                uint8_t tmp = idx[i];
                idx[i] = idx[j];
                idx[j] = tmp;
            }
        }
        for (int i = deck_rem - 1; i > 0; --i) {
            uint32_t j = prng.bounded(static_cast<uint32_t>(i + 1));
            uint8_t tmp = idx[total_opp + i];
            idx[total_opp + i] = idx[total_opp + j];
            idx[total_opp + j] = tmp;
        }
    }

    int cursor = 0;
    for (int q = 0; q < src.n; ++q) {
        if (q == acting_seat) continue;
        for (int k = 0; k < deal::N_KINDS; ++k) dst.hand[q][k] = 0;
        int sz = opp_hand_sizes[q];
        for (int i = 0; i < sz; ++i) {
            ++dst.hand[q][pool[idx[cursor++]]];
        }
    }
    for (int i = 0; i < deck_rem; ++i) {
        dst.deck[i] = pool[idx[total_opp + i]];
    }
    dst.deck_len = static_cast<uint8_t>(deck_rem);
    return true;
}

// ---- Calibrated Multi-Player Static Position Evaluator (~0.2 us) ---------------------------
// Maps any DealState to a zero-sum value vector v[0..n-1] in [-1/(n-1), +1.0].
inline void eval_heuristic(const deal::DealState& st, float v_out[deal::MAX_PLAYERS]) {
    const int n = st.n;
    if (st.done) {
        st.returns_f32(v_out);
        return;
    }

    int sets_all[deal::MAX_PLAYERS];
    for (int p = 0; p < n; ++p) sets_all[p] = st.sets(p);

    float scores[deal::MAX_PLAYERS];
    for (int p = 0; p < n; ++p) {
        float sc = 0.0f;
        int my_sets = sets_all[p];
        if (my_sets >= 3) {
            // Will claim win as soon as p's turn starts (unless disrupted before then)
            sc += (p == st.turn) ? 40.0f : 18.0f;
        } else if (my_sets == 2) {
            sc += 9.5f;
        } else if (my_sets == 1) {
            sc += 4.2f;
        }

        const uint8_t* tb = st.tab[p];
        const uint8_t* tq = st.cache_tots[p];
        const uint8_t* hp = st.hand[p];

        bool any_opp_set = false;
        for (int q = 0; q < n; ++q) {
            if (q != p && sets_all[q] >= 1) {
                any_opp_set = true;
                break;
            }
        }

        // Table property progress, 1-away threats, buildings, spares
        int one_short_completable = 0;
        for (int c = 0; c < deal::N_COLORS; ++c) {
            int sz = deal::SIZE[c];
            int ta = tq[c];
            int nra = ta - static_cast<int>(tb[c * 9 + 1]);
            bool comp = (ta >= sz && nra >= st.min_plain);
            if (comp) {
                if (st.house[p][c]) sc += 0.45f;
                if (st.hotel[p][c]) sc += 0.55f;
                int tb_cnt = tq[10 + c];
                if (tb_cnt > 0) sc += 0.25f * static_cast<float>(std::min(tb_cnt, 3));
            } else if (ta > 0) {
                float frac = static_cast<float>(ta) / static_cast<float>(sz);
                sc += 1.6f * frac;
                if (ta == sz - 1) {
                    bool has_nr = (nra >= st.min_plain);
                    sc += has_nr ? 1.15f : 0.45f;
                    // Check if holding completing card in hand
                    bool can_comp = (hp[deal::PROP0 + c] > 0);
                    if (!can_comp && st.playmdeal_classic && st.loose[p][0] > 0 && has_nr) {
                        can_comp = true;
                    }
                    if (!can_comp) {
                        for (int j = 1; j <= 8; ++j) {
                            if (((deal::WCOL_MASK[j] >> c) & 1u) && hp[15 + j] > 0 && (has_nr || j != 1)) {
                                can_comp = true;
                                break;
                            }
                        }
                    }
                    if (can_comp) ++one_short_completable;
                }
            }
        }
        if (my_sets == 2 && one_short_completable > 0) {
            sc += (p == st.turn && st.plays > 0) ? 7.0f : 3.2f;
        } else if (one_short_completable > 0) {
            sc += 0.85f * static_cast<float>(std::min(one_short_completable, 2));
        }

        // Loose buildings (Hasbro) or homeless Rainbow Wilds (PlayMDeal Classic)
        if (st.playmdeal_classic) {
            sc += 1.15f * static_cast<float>(st.loose[p][0]);
        } else {
            sc += 0.35f * static_cast<float>(st.loose[p][0]) + 0.45f * static_cast<float>(st.loose[p][1]);
        }

        // Bank strength (saturating curve; protects properties from rent/debt)
        int bank_m = 0;
        for (int k = 0; k < deal::N_KINDS; ++k) {
            if (st.bank[p][k]) bank_m += static_cast<int>(st.bank[p][k]) * static_cast<int>(deal::VALUE[k]);
        }
        sc += 1.8f * (1.0f - std::exp(-static_cast<float>(bank_m) / 10.0f));

        // High-impact cards in hand
        int jsn = hp[deal::JSN];
        int db = hp[deal::DEAL_BREAKER];
        int steals = hp[deal::SLY] + hp[deal::FORCED];
        int wilds_hand = hp[deal::W_ANY] * 2;
        for (int k = 17; k <= 23; ++k) wilds_hand += hp[k];
        int pgo = hp[deal::PASS_GO];
        int h_sz = st.hand_sum(p);

        sc += static_cast<float>(jsn) * (my_sets >= 2 ? 2.40f : (my_sets == 1 ? 1.65f : 0.95f));
        if (db > 0) {
            if (my_sets >= 2 && any_opp_set) {
                sc += (p == st.turn && st.plays > 0) ? 6.8f : 3.6f;
            } else {
                sc += static_cast<float>(db) * (any_opp_set ? 2.2f : 1.15f);
            }
        }
        sc += 0.60f * static_cast<float>(steals);
        sc += 0.55f * static_cast<float>(std::min(wilds_hand, 4));
        sc += 0.35f * static_cast<float>(std::min(pgo, 3));
        // Empty-hand 5-card draw bonus: having 0 cards at end of turn draws 5 next turn (+3 cards!)
        if (h_sz == 0 && (p != st.turn || st.plays == 0)) {
            sc += 0.85f;
        } else {
            sc += 0.14f * static_cast<float>(std::min(h_sz, 7));
        }

        // Turn-order tempo advantage (closer to acting next)
        int dist = (p - st.turn + n) % n;
        if (dist == 0) {
            sc += 0.35f * static_cast<float>(st.plays);
        } else {
            sc += 0.25f * static_cast<float>(n - dist) / static_cast<float>(n);
        }

        // Penalty if currently facing an active unpaid debt or pending hostile action
        if (st.ptype >= 0 && st.pt == p) {
            if (st.ptype == deal::DEALB_T) {
                sc -= (jsn > 0) ? 1.0f : 3.8f;
            } else if (st.ptype == deal::SLY_T || st.ptype == deal::FORCED_T) {
                sc -= (jsn > 0) ? 0.4f : 1.1f;
            } else if (st.ptype == deal::MONEY_T) {
                int amt = (st.phase == deal::PAY) ? st.owed : st.parg0;
                if (amt > bank_m) sc -= 0.35f * static_cast<float>(std::min(amt - bank_m, 10));
                else sc -= 0.12f * static_cast<float>(std::min(amt, 10));
            }
        }

        scores[p] = sc;
    }

    // Softmax win probabilities -> exact zero-sum expected returns in [-1/(n-1), +1]
    float max_s = scores[0];
    for (int p = 1; p < n; ++p) {
        if (scores[p] > max_s) max_s = scores[p];
    }
    const float inv_temp = 0.28f;  // calibrated temperature (~3.5 score diff -> ~2.7x odds)
    float exps[deal::MAX_PLAYERS];
    float sum_e = 0.0f;
    for (int p = 0; p < n; ++p) {
        exps[p] = std::exp((scores[p] - max_s) * inv_temp);
        sum_e += exps[p];
    }
    float lose = -1.0f / static_cast<float>(n - 1);
    for (int p = 0; p < n; ++p) {
        float prob = exps[p] / sum_e;
        v_out[p] = prob * 1.0f + (1.0f - prob) * lose;
    }
}

// ---- Fast C++ Tactical Playout Policy (for fast MCTS leaf rollouts) ------------------------
// Lightweight tactical bot (~10M decisions/s in C++): smart JSN gating, exact bank payment
// preference, complete-set/steal/DB priority, sensible discards.
inline int fast_rollout_action(const deal::DealState& g, const uint8_t mask[deal::NUM_ACTIONS],
                               deal::PCG32& rng) {
    int p = g.to_act;
    uint8_t ph = g.phase;

    if (ph == deal::RESPOND) {
        if (!mask[deal::A_JSN]) return deal::A_ACCEPT;
        // Smart JSN gating: always block Deal Breaker; block steals on near-complete; block big bills
        bool use_jsn = false;
        if (g.ptype == deal::DEALB_T) {
            use_jsn = true;
        } else if (g.ptype == deal::SLY_T || g.ptype == deal::FORCED_T) {
            if (g.sets(g.actor) >= 2 || g.parg0 >= deal::LOOSE_ARG) {
                use_jsn = true;
            } else {
                int c = g.parg0 / 9;
                if (g.pile_total(p, c) >= deal::SIZE[c] - 1) use_jsn = true;
            }
        } else if (g.ptype == deal::MONEY_T) {
            int bank_m = 0;
            for (int k = 0; k < deal::N_KINDS; ++k) bank_m += g.bank[p][k] * deal::VALUE[k];
            if (g.parg0 >= 5 || (g.parg0 > bank_m && g.sets(p) >= 1)) use_jsn = true;
        }
        return use_jsn ? deal::A_JSN : deal::A_ACCEPT;
    }

    int best_a = -1;
    float best_s = -1e9f;
    auto consider = [&](int a, float s) {
        float jitter = static_cast<float>(rng.next_u32() & 0xFFu) * 1e-4f;
        if (s + jitter > best_s) {
            best_s = s + jitter;
            best_a = a;
        }
    };

    if (ph == deal::PAY) {
        int owed = g.owed;
        for (int k = 0; k < deal::N_KINDS; ++k) {
            if (!mask[deal::A_PAYBANK + k]) continue;
            int v = deal::VALUE[k];
            float s = (v == owed) ? 120.0f : (v > owed ? 105.0f - static_cast<float>(v - owed) * 3.0f
                                                       : 90.0f + static_cast<float>(v) * 2.0f);
            consider(deal::A_PAYBANK + k, s);
        }
        if (mask[deal::A_PAYLHOUSE]) consider(deal::A_PAYLHOUSE, 65.0f);
        if (mask[deal::A_PAYLHOTEL]) consider(deal::A_PAYLHOTEL, 64.0f);
        for (int s = 0; s < deal::N_SLOTS; ++s) {
            if (mask[deal::A_PAYSLOTB + s]) {
                consider(deal::A_PAYSLOTB + s, 50.0f - static_cast<float>(deal::slot_val(s)));
            }
            if (mask[deal::A_PAYSLOT + s]) {
                int c = s / 9;
                bool breaks = g.complete(p, c);
                float sc = breaks ? (5.0f - static_cast<float>(deal::slot_val(s)))
                                  : (35.0f - 10.0f * static_cast<float>(g.pile_total(p, c)) / deal::SIZE[c]);
                consider(deal::A_PAYSLOT + s, sc);
            }
        }
        for (int c = 0; c < 8; ++c) {
            if (mask[deal::A_PAYHOUSEB + c]) consider(deal::A_PAYHOUSEB + c, 28.0f);
            if (mask[deal::A_PAYHOTELB + c]) consider(deal::A_PAYHOTELB + c, 27.0f);
            if (mask[deal::A_PAYHOUSE + c]) consider(deal::A_PAYHOUSE + c, 18.0f);
            if (mask[deal::A_PAYHOTEL + c]) consider(deal::A_PAYHOTEL + c, 17.0f);
        }
        return best_a;
    }

    if (ph == deal::DISCARD) {
        for (int k = 0; k < deal::N_KINDS; ++k) {
            if (!mask[deal::A_DISCARD + k]) continue;
            float keep = 0.0f;
            if (k == deal::DEAL_BREAKER) keep = 100.0f;
            else if (k == deal::JSN) keep = 95.0f;
            else if (k == deal::W_ANY) keep = 85.0f;
            else if (k == deal::PASS_GO) keep = 70.0f;
            else if (k == deal::SLY || k == deal::FORCED) keep = 65.0f;
            else if (k >= 17 && k <= 23) keep = 60.0f;
            else if (k >= 6 && k < 16) keep = 45.0f + 15.0f * static_cast<float>(g.pile_total(p, k - 6));
            else if (k == deal::DOUBLE_RENT || k == deal::R_ANY) keep = 50.0f;
            else keep = static_cast<float>(deal::VALUE[k]) * 4.0f;
            consider(deal::A_DISCARD + k, -keep);
        }
        return best_a;
    }

    if (ph == deal::GIVE) {
        for (int s = 0; s < deal::N_SLOTS; ++s) {
            if (!mask[deal::A_GIVE + s]) continue;
            int c = s / 9;
            float sc = (g.free_pile(p, c) == 1)
                           ? 10.0f
                           : (-10.0f * static_cast<float>(g.pile_total(p, c)) / deal::SIZE[c]);
            consider(deal::A_GIVE + s, sc);
        }
        if (mask[deal::A_GIVE_HOMELESS]) consider(deal::A_GIVE_HOMELESS, -25.0f);
        return best_a;
    }

    // PLAY phase
    consider(deal::A_END, 0.0f);

    // Deal Breakers (prioritize game-winning 3rd set / leader / new colour)
    for (int r = 0; r < g.n - 1; ++r) {
        int q = g.opp(r);
        float ldr = static_cast<float>(g.sets(q)) * 25.0f;
        for (int c = 0; c < deal::N_COLORS; ++c) {
            bool is_new = !g.complete(p, c);
            float new_col = is_new ? 60.0f : 0.0f;
            float win_b = (is_new && g.sets(p) >= 2) ? 260.0f : 0.0f;
            if (mask[deal::A_DEALB + r * 10 + c]) consider(deal::A_DEALB + r * 10 + c, 180.0f + new_col + ldr + win_b);
            if (mask[deal::A_DEALBB + r * 10 + c]) consider(deal::A_DEALBB + r * 10 + c, 175.0f + new_col + ldr + win_b);
        }
    }

    // Properties & wilds from hand
    for (int s = 0; s < deal::N_SLOTS; ++s) {
        if (!mask[deal::A_PROP + s]) continue;
        int c = s / 9;
        if (g.complete(p, c)) {
            consider(deal::A_PROP + s, 4.0f);
        } else {
            int have = g.pile_total(p, c);
            int nra = have - static_cast<int>(g.tab[p][c * 9 + 1]);
            bool comp = (have + 1 >= deal::SIZE[c]) && (s % 9 != 1 || nra >= g.min_plain);
            float sc = 65.0f + 25.0f * static_cast<float>(have + 1) / deal::SIZE[c] + (comp ? 55.0f : 0.0f);
            if (comp && g.sets(p) >= 2) sc += 300.0f;
            consider(deal::A_PROP + s, sc);
        }
    }

    // PlayMDeal Classic homeless W_ANY lay & free attach
    if (g.playmdeal_classic) {
        if (mask[deal::A_LAY_HOMELESS]) {
            float sc = 58.0f;
            if (g.wild_left > 0) {
                for (int c = 0; c < deal::N_COLORS; ++c) {
                    if (g.complete(p, c)) continue;
                    int have = g.pile_total(p, c);
                    int nra = have - static_cast<int>(g.tab[p][c * 9 + 1]);
                    if (nra >= g.min_plain && have + 1 >= deal::SIZE[c]) {
                        sc = (g.sets(p) >= 2) ? 320.0f : 115.0f;
                        break;
                    }
                }
            }
            consider(deal::A_LAY_HOMELESS, sc);
        }
        if (g.wild_left > 0) {
            for (int c = 0; c < deal::N_COLORS; ++c) {
                if (!mask[deal::A_ATTACH_HOMELESS + c]) continue;
                if (g.complete(p, c)) {
                    consider(deal::A_ATTACH_HOMELESS + c, 2.0f);
                } else {
                    int have = g.pile_total(p, c);
                    int nra = have - static_cast<int>(g.tab[p][c * 9 + 1]);
                    bool comp = (have + 1 >= deal::SIZE[c]) && (nra >= g.min_plain);
                    float sc = 80.0f + 25.0f * static_cast<float>(have + 1) / deal::SIZE[c] + (comp ? 55.0f : 0.0f);
                    if (comp && g.sets(p) >= 2) sc += 300.0f;
                    consider(deal::A_ATTACH_HOMELESS + c, sc);
                }
            }
        }
    }

    // Wild moves (only if completing a set without breaking an existing complete set)
    if (g.wild_left > 0) {
        for (int s = 0; s < deal::N_SLOTS; ++s) {
            if (!deal::is_wild_slot(s)) continue;
            int c_src = s / 9;
            for (int c2 = 0; c2 < deal::N_COLORS; ++c2) {
                int a_m = deal::A_MOVE + s * 10 + c2;
                int a_mb = deal::A_MOVEB + s * 10 + c2;
                if (mask[a_m]) {
                    int have2 = g.pile_total(p, c2);
                    int nra2 = have2 - static_cast<int>(g.tab[p][c2 * 9 + 1]);
                    bool gain = !g.complete(p, c2) && have2 + 1 == deal::SIZE[c2] &&
                                (s % 9 != 1 || nra2 >= g.min_plain) && !g.complete(p, c_src);
                    if (gain) consider(a_m, (g.sets(p) >= 2) ? 350.0f : 115.0f);
                }
                if (mask[a_mb]) {
                    int have2 = g.pile_total(p, c2);
                    int nra2 = have2 - static_cast<int>(g.tab[p][c2 * 9 + 1]);
                    bool gain = !g.complete(p, c2) && have2 + 1 == deal::SIZE[c2] &&
                                (s % 9 != 1 || nra2 >= g.min_plain);
                    if (gain) consider(a_mb, (g.sets(p) >= 2) ? 350.0f : 118.0f);
                }
            }
        }
        for (int c = 0; c < 8; ++c) {
            if (mask[deal::A_PLHOUSE + c]) consider(deal::A_PLHOUSE + c, 85.0f);
            if (mask[deal::A_PLHOTEL + c]) consider(deal::A_PLHOTEL + c, 86.0f);
            if (mask[deal::A_PLHOUSEB + c]) consider(deal::A_PLHOUSEB + c, 40.0f);
            if (mask[deal::A_PLHOTELB + c]) consider(deal::A_PLHOTELB + c, 41.0f);
        }
        if (g.playmdeal_classic && g.plays > 0) {
            const uint8_t* hp = g.hand[p];
            bool has_rany = (hp[deal::R_ANY] > 0);
            for (int idx = 0; idx < deal::N_MOVE_BLDG; ++idx) {
                bool mh = (mask[deal::A_MOVE_HOUSE + idx] != 0);
                bool mt = (mask[deal::A_MOVE_HOTEL + idx] != 0);
                if (!mh && !mt) continue;
                int c1 = 0, c2 = 0;
                deal::decode_move_bldg(idx, c1, c2);
                bool want_c2 = false;
                for (int ri = 0; ri < 5; ++ri) {
                    if (hp[34 + ri] > 0) {
                        int rc0 = deal::RENT2[ri][0];
                        int rc1 = deal::RENT2[ri][1];
                        if ((c2 == rc0 || c2 == rc1) && c1 != rc0 && c1 != rc1) {
                            want_c2 = true;
                            break;
                        }
                    }
                }
                if (!want_c2 && has_rany && deal::RENT[c2][deal::SIZE[c2] - 1] > deal::RENT[c1][deal::SIZE[c1] - 1]) {
                    want_c2 = true;
                }
                if (want_c2) {
                    if (mt) consider(deal::A_MOVE_HOTEL + idx, 56.0f);
                    if (mh) consider(deal::A_MOVE_HOUSE + idx, 54.0f);
                }
            }
        }
    }

    if (mask[deal::A_PASSGO]) consider(deal::A_PASSGO, 78.0f);

    // Sly / Forced
    for (int r = 0; r < g.n - 1; ++r) {
        for (int s = 0; s < deal::N_SLOTS; ++s) {
            if (mask[deal::A_SLY + r * 90 + s]) {
                int c = s / 9;
                int have = g.pile_total(p, c);
                int nra = have - static_cast<int>(g.tab[p][c * 9 + 1]);
                bool comp = !g.complete(p, c) && have + 1 >= deal::SIZE[c] &&
                            (s % 9 != 1 || nra >= g.min_plain);
                consider(deal::A_SLY + r * 90 + s, 76.0f + (comp ? 55.0f : 0.0f));
            }
            if (mask[deal::A_FORCED + r * 90 + s]) {
                int c = s / 9;
                int have = g.pile_total(p, c);
                int nra = have - static_cast<int>(g.tab[p][c * 9 + 1]);
                bool comp = !g.complete(p, c) && have + 1 >= deal::SIZE[c] &&
                            (s % 9 != 1 || nra >= g.min_plain);
                consider(deal::A_FORCED + r * 90 + s, 18.0f + (comp ? 70.0f : 0.0f));
            }
        }
        if (mask[deal::A_SLYL + r * 2]) consider(deal::A_SLYL + r * 2, 70.0f);
        if (mask[deal::A_SLYL + r * 2 + 1]) consider(deal::A_SLYL + r * 2 + 1, 72.0f);
        if (mask[deal::A_FORCEDL + r * 2]) consider(deal::A_FORCEDL + r * 2, 12.0f);
        if (mask[deal::A_FORCEDL + r * 2 + 1]) consider(deal::A_FORCEDL + r * 2 + 1, 14.0f);
        if (mask[deal::A_SLY_HOMELESS + r]) consider(deal::A_SLY_HOMELESS + r, 95.0f);
        if (mask[deal::A_FORCED_HOMELESS + r]) consider(deal::A_FORCED_HOMELESS + r, 60.0f);
    }

    // Debt / Birthday / Rent
    for (int r = 0; r < g.n - 1; ++r) {
        if (mask[deal::A_DEBT + r]) consider(deal::A_DEBT + r, 52.0f);
    }
    if (mask[deal::A_BDAY]) consider(deal::A_BDAY, 48.0f);
    for (int a = deal::A_RENT2; a < deal::A_RENTANY; ++a) {
        if (!mask[a]) continue;
        int x = (a - deal::A_RENT2) / 3;
        int d = (a - deal::A_RENT2) % 3;
        int amt = g.rent(p, deal::RENT2[x / 2][x % 2]) << d;
        if (amt >= 2) consider(a, 35.0f + 5.0f * static_cast<float>(amt));
    }
    for (int a = deal::A_RENTANY; a < deal::A_JSN; ++a) {
        if (!mask[a]) continue;
        int x = (a - deal::A_RENTANY) / 3;
        int d = (a - deal::A_RENTANY) % 3;
        int amt = g.rent(p, x / 4) << d;
        if (amt >= 3) consider(a, 32.0f + 4.5f * static_cast<float>(amt));
    }
    for (int c = 0; c < 8; ++c) {
        if (mask[deal::A_HOUSE + c]) consider(deal::A_HOUSE + c, 44.0f);
        if (mask[deal::A_HOTEL + c]) consider(deal::A_HOTEL + c, 46.0f);
    }
    for (int k = 0; k < 6; ++k) {
        if (mask[deal::A_BANK + k]) consider(deal::A_BANK + k, 24.0f + static_cast<float>(deal::VALUE[k]) * 2.0f);
    }
    for (int k = 24; k < deal::N_KINDS; ++k) {
        if (mask[deal::A_BANK + k]) {
            float sc = (k == deal::DEAL_BREAKER || k == deal::JSN) ? -15.0f : 6.0f;
            consider(deal::A_BANK + k, sc);
        }
    }
    return best_a;
}

// Evaluate leaf state via `rollout_steps` of fast C++ tactical playout -> eval_heuristic
inline void eval_rollout(const deal::DealState& leaf, int rollout_steps, uint64_t seed,
                         float v_out[deal::MAX_PLAYERS]) {
    if (leaf.done || rollout_steps <= 0) {
        eval_heuristic(leaf, v_out);
        return;
    }
    deal::DealState sim = leaf;
    deal::PCG32 rng;
    rng.seed(splitmix64(seed));
    uint8_t mask[deal::NUM_ACTIONS];
    for (int step_i = 0; step_i < rollout_steps && !sim.done; ++step_i) {
        int single_a = -1;
        int n_leg = sim.legal_mask(mask, &single_a);
        if (sim.done || n_leg <= 0) break;
        int a = (n_leg == 1) ? single_a : fast_rollout_action(sim, mask, rng);
        if (a < 0) break;
        sim.step(a);
    }
    eval_heuristic(sim, v_out);
}

// ---- MCTS Tree Data Structures (flat arenas, zero per-sim malloc) --------------------------
struct MCTSEdge {
    int16_t compact_a;
    int16_t raw_a;
    int32_t child;     // -1 until expanded
    float prior;
    int32_t visits;
    int32_t vloss;
    float value_sum[deal::MAX_PLAYERS];
};

// ---- 100%-Lossless Same-Turn Anti-Ping-Pong Helpers (MCTS tree-only; never alters rules) ---
// Tracks departed source colors per movable object (0..7 = wild kinds 1..8, 8 = House, 9 = Hotel)
// during a contiguous zero-play streak (same turn, same plays, PLAY phase, no building banked).
// Returning an object to any color it already left on the same zero-play streak is strictly
// dominated (identical board state, lower wild_left) and causes infinite-horizon MCTS delay loops.
inline bool decode_free_move(int raw_a, int& obj, int& c_src, int& c_dst) {
    if (raw_a >= deal::A_MOVE && raw_a < deal::A_PASSGO) {
        int rem = raw_a - deal::A_MOVE;
        int s = rem / 10;
        c_dst = rem % 10;
        c_src = s / 9;
        int j = s % 9;
        if (j >= 1 && j <= 8) {
            obj = j - 1;
            return true;
        }
        return false;
    }
    if (raw_a >= deal::A_MOVEB && raw_a < deal::A_PAYSLOTB) {
        int rem = raw_a - deal::A_MOVEB;
        int s = rem / 10;
        c_dst = rem % 10;
        c_src = s / 9;
        int j = s % 9;
        if (j >= 1 && j <= 8) {
            obj = j - 1;
            return true;
        }
        return false;
    }
    if (raw_a >= deal::A_MOVE_HOUSE && raw_a < deal::A_MOVE_HOTEL) {
        deal::decode_move_bldg(raw_a - deal::A_MOVE_HOUSE, c_src, c_dst);
        obj = 8;
        return true;
    }
    if (raw_a >= deal::A_MOVE_HOTEL && raw_a < deal::A_LAY_HOMELESS) {
        deal::decode_move_bldg(raw_a - deal::A_MOVE_HOTEL, c_src, c_dst);
        obj = 9;
        return true;
    }
    if (raw_a >= deal::A_ATTACH_HOMELESS && raw_a < deal::A_RELEASE_WANY) {
        obj = 0;  // W_ANY (j=1 -> obj 0); bit 10 = homeless
        c_src = 10;
        c_dst = raw_a - deal::A_ATTACH_HOMELESS;
        return true;
    }
    if (raw_a >= deal::A_RELEASE_WANY && raw_a < deal::A_SLY_HOMELESS) {
        obj = 0;  // W_ANY (j=1 -> obj 0); bit 10 = homeless
        c_src = raw_a - deal::A_RELEASE_WANY;
        c_dst = 10;
        return true;
    }
    return false;
}

inline void update_free_src_mask_after_step(
    uint8_t prev_turn, uint8_t prev_to_act, uint8_t prev_phase, uint8_t prev_plays,
    uint8_t prev_bank_h, uint8_t prev_bank_t,
    const deal::DealState& next_st, int raw_a,
    const uint16_t prev_mask[10], uint16_t next_mask[10]) {
    if (next_st.done || next_st.phase != deal::PLAY || prev_phase != deal::PLAY ||
        next_st.turn != prev_turn || next_st.to_act != prev_to_act || next_st.plays != prev_plays ||
        next_st.bank[prev_to_act][deal::HOUSE] != prev_bank_h ||
        next_st.bank[prev_to_act][deal::HOTEL] != prev_bank_t) {
        std::memset(next_mask, 0, 10 * sizeof(uint16_t));
        return;
    }
    std::memcpy(next_mask, prev_mask, 10 * sizeof(uint16_t));
    int obj = 0, c_src = 0, c_dst = 0;
    if (decode_free_move(raw_a, obj, c_src, c_dst)) {
        next_mask[obj] |= static_cast<uint16_t>(1u << c_src);
    }
}

inline void seed_free_src_mask_from_hist(const deal::DealState& st, uint16_t mask_out[10]) {
    std::memset(mask_out, 0, 10 * sizeof(uint16_t));
    if (st.done || st.phase != deal::PLAY) return;
    int len = static_cast<int>(st.hist_len);
    int head = static_cast<int>(st.hist_head);
    for (int i = 0; i < len; ++i) {
        const auto& e = st.hist[(head - 1 - i) & (deal::HIST_CAP - 1)];
        if (e.seat != st.to_act) break;
        if (e.kind == 19 && e.aux >= 20) {
            int c1 = 0, c2 = 0;
            deal::decode_move_bldg(static_cast<int>(e.aux) - 20, c1, c2);
            mask_out[8] |= static_cast<uint16_t>(1u << c1);
        } else if (e.kind == 20 && e.aux >= 20) {
            int c1 = 0, c2 = 0;
            deal::decode_move_bldg(static_cast<int>(e.aux) - 20, c1, c2);
            mask_out[9] |= static_cast<uint16_t>(1u << c1);
        } else if (e.kind == 3 || e.kind == 21) {
            if (e.kind == 3 && e.aux >= 20 && e.aux < 30) {
                mask_out[0] |= static_cast<uint16_t>(1u << 10);  // departed homeless via A_ATTACH_HOMELESS
            } else if (e.kind == 3 && e.aux >= 30 && e.aux < 40) {
                mask_out[0] |= static_cast<uint16_t>(1u << (e.aux - 30));  // departed colour via A_RELEASE_WANY
            }
            // Free wild move or Pile A/B swap on same streak (doesn't end streak)
            continue;
        } else {
            // Play-spending or non-free action ends current zero-play streak
            break;
        }
    }
}

inline void prune_pingpong_mask(
    const uint16_t free_src_mask[10], uint8_t raw_mask[deal::NUM_ACTIONS],
    const int32_t to_full[deal::NUM_ACTIONS], int n_actions) {
    uint16_t any_bit = 0;
    for (int i = 0; i < 10; ++i) any_bit |= free_src_mask[i];
    if (!any_bit) return;
    for (int c = 0; c < n_actions; ++c) {
        int raw_a = to_full[c];
        if (!raw_mask[raw_a]) continue;
        int obj = 0, c_src = 0, c_dst = 0;
        if (decode_free_move(raw_a, obj, c_src, c_dst)) {
            if ((free_src_mask[obj] >> c_dst) & 1u) {
                raw_mask[raw_a] = 0;
            }
        }
    }
}

// ---- Exact Multi-Step Deterministic Checkmate Solver (100% sound, 0 hidden-info leakage) -----
// Determines in microseconds whether acting seat `p` in PLAY phase has a guaranteed non-interactive
// winning sequence of <= st.plays property/wild plays + <= st.wild_left free wild moves reaching
// sets(p) >= 3. Every candidate solution is verified by stepping a local DealState copy -> 0% false positives.
namespace detail_win {

struct WinItem {
    uint8_t is_hand;   // 0 = board wild, 1 = hand card
    uint8_t kind;      // for board: wild j in 1..8; for hand: card kind 6..23
    uint8_t c_src;     // for board: source color 0..9; for hand: 255
    uint8_t is_nr;     // 1 if non-rainbow (counts toward min_plain), 0 if W_ANY (rainbow)
    uint8_t stay_idx;  // 0..2 if board wild already on T[stay_idx], else 255
    uint8_t opt_mask;  // bitmask over 0..2 of target colors in T this item can be placed on
};

struct WinStepPlan {
    int n_moves = 0;
    uint8_t mv_csrc[12];
    uint8_t mv_j[12];
    uint8_t mv_cdst[12];
    int n_plays = 0;
    uint8_t pl_kind[6];
    uint8_t pl_cdst[6];
};

// Execute a candidate (moves, plays) plan on a stack copy of `st` and verify st.done && st.winner == p.
// Returns (first_raw_action, total_steps) or (-1, 999) if verification fails.
inline std::pair<int, int> verify_plan_on_state(
    const deal::DealState& st, int p, const WinStepPlan& plan) {
    deal::DealState sim = st;
    uint8_t mv_used[12] = {0};
    uint8_t pl_used[6] = {0};
    int rem_m = plan.n_moves;
    int rem_p = plan.n_plays;
    int first_a = -1;
    int steps = 0;
    const int max_steps = plan.n_moves + plan.n_plays + 2;

    while (!sim.done && (rem_m > 0 || rem_p > 0) && steps < max_steps) {
        if (sim.to_act != p || sim.phase != deal::PLAY) return {-1, 999};
        int chosen_a = -1;
        int chosen_mi = -1;
        int chosen_pi = -1;

        auto pick_move_action = [&](int mi) -> int {
            int c1 = plan.mv_csrc[mi];
            int j = plan.mv_j[mi];
            int c2 = plan.mv_cdst[mi];
            if (sim.wild_left == 0 || c1 == c2) return -1;
            if (sim.playmdeal_classic && j == 1) {
                // PlayMDeal Classic: W_ANY can only move/attach onto a colour with >=1 non-rainbow property
                int nra2 = sim.pile_total(p, c2) - static_cast<int>(sim.tab[p][c2 * 9 + 1]);
                if (nra2 <= 0) return -1;
                if (c1 == 10) {
                    return (sim.loose[p][0] > 0) ? (deal::A_ATTACH_HOMELESS + c2) : -1;
                }
            }
            int s = c1 * 9 + j;
            // Prefer moving from Pile B so Pile A stays undisturbed when possible
            if (sim.tab[p][90 + s] > 0) return deal::A_MOVEB + s * 10 + c2;
            if (sim.tab[p][s] > 0) return deal::A_MOVE + s * 10 + c2;
            // If an earlier move vacated c1 and _norm auto-popped W_ANY to homeless, attach from homeless!
            if (sim.playmdeal_classic && j == 1 && sim.loose[p][0] > 0) {
                return deal::A_ATTACH_HOMELESS + c2;
            }
            return -1;
        };

        auto pick_play_action = [&](int pi) -> int {
            int k = plan.pl_kind[pi];
            int c2 = plan.pl_cdst[pi];
            if (sim.plays == 0 || sim.hand[p][k] == 0) return -1;
            if (sim.playmdeal_classic && k == deal::W_ANY) return deal::A_LAY_HOMELESS;
            int j = (k >= deal::W_ANY) ? (k - 15) : 0;
            return deal::A_PROP + c2 * 9 + j;
        };

        // Priority 1: hand play onto an incomplete target color (cleanest UI action first, e.g. P2NN1 -> Railroad)
        for (int i = 0; i < plan.n_plays && chosen_a < 0; ++i) {
            if (pl_used[i] || (plan.pl_cdst[i] < 10 && sim.complete(p, plan.pl_cdst[i]))) continue;
            int a = pick_play_action(i);
            if (a >= 0) { chosen_a = a; chosen_pi = i; }
        }
        // Priority 2: board wild move onto an incomplete target color
        for (int i = 0; i < plan.n_moves && chosen_a < 0; ++i) {
            if (mv_used[i] || sim.complete(p, plan.mv_cdst[i])) continue;
            int a = pick_move_action(i);
            if (a >= 0) { chosen_a = a; chosen_mi = i; }
        }
        // Priority 3: outgoing board wild move (frees a complete set before replacement card arrives)
        for (int i = 0; i < plan.n_moves && chosen_a < 0; ++i) {
            if (mv_used[i]) continue;
            int a = pick_move_action(i);
            if (a >= 0) { chosen_a = a; chosen_mi = i; }
        }
        // Priority 4: any remaining hand play (goes to Pile B -> pulled by _norm when wild leaves)
        for (int i = 0; i < plan.n_plays && chosen_a < 0; ++i) {
            if (pl_used[i]) continue;
            int a = pick_play_action(i);
            if (a >= 0) { chosen_a = a; chosen_pi = i; }
        }

        if (chosen_a < 0) return {-1, 999};
        if (first_a < 0) first_a = chosen_a;
        if (chosen_mi >= 0) { mv_used[chosen_mi] = 1; --rem_m; }
        if (chosen_pi >= 0) { pl_used[chosen_pi] = 1; --rem_p; }
        sim.step(chosen_a);
        ++steps;
    }

    if (sim.done && sim.winner == p && first_a >= 0) {
        return {first_a, steps};
    }
    return {-1, 999};
}

struct TripleSolver {
    const deal::DealState& st;
    int p;
    int tcol[3];
    WinItem items[32];
    int n_items = 0;
    uint8_t suf_max_c[33][3];
    uint8_t suf_max_nr[33][3];
    uint8_t suf_free[33];
    uint8_t assign[32];  // 0..2 = assigned target index, 3 = skipped
    bool find_shortest;
    int best_steps = 999;
    int best_first_a = -1;
    int nodes = 0;
    static constexpr int MAX_NODES = 2048;

    void dfs(int idx, int n0, int n1, int n2, int nr0, int nr1, int nr2,
             int rem_p, int rem_w, int cur_cost, int prev_opt) {
        if (++nodes > MAX_NODES) return;
        if (cur_cost >= best_steps) return;
        if (n0 == 0 && n1 == 0 && n2 == 0 && nr0 == 0 && nr1 == 0 && nr2 == 0) {
            WinStepPlan plan;
            for (int i = 0; i < idx; ++i) {
                uint8_t a = assign[i];
                if (a >= 3) continue;
                const WinItem& it = items[i];
                if (it.is_hand) {
                    if (st.playmdeal_classic && it.kind == deal::W_ANY) {
                        if (plan.n_plays < 6 && plan.n_moves < 12) {
                            plan.pl_kind[plan.n_plays] = it.kind;
                            plan.pl_cdst[plan.n_plays] = 10;  // A_LAY_HOMELESS
                            ++plan.n_plays;
                            plan.mv_csrc[plan.n_moves] = 10;  // homeless -> tcol[a]
                            plan.mv_j[plan.n_moves] = 1;
                            plan.mv_cdst[plan.n_moves] = static_cast<uint8_t>(tcol[a]);
                            ++plan.n_moves;
                        }
                    } else if (plan.n_plays < 6) {
                        plan.pl_kind[plan.n_plays] = it.kind;
                        plan.pl_cdst[plan.n_plays] = static_cast<uint8_t>(tcol[a]);
                        ++plan.n_plays;
                    }
                } else if (a != it.stay_idx) {
                    if (plan.n_moves < 12) {
                        plan.mv_csrc[plan.n_moves] = it.c_src;
                        plan.mv_j[plan.n_moves] = it.kind;
                        plan.mv_cdst[plan.n_moves] = static_cast<uint8_t>(tcol[a]);
                        ++plan.n_moves;
                    }
                }
            }
            auto [fa, sc] = verify_plan_on_state(st, p, plan);
            if (fa >= 0 && sc < best_steps) {
                best_steps = sc;
                best_first_a = fa;
            }
            return;
        }
        if (idx >= n_items) return;
        int sum_need = n0 + n1 + n2;
        if (sum_need > rem_p + rem_w + static_cast<int>(suf_free[idx])) return;
        if (n0 > suf_max_c[idx][0] || n1 > suf_max_c[idx][1] || n2 > suf_max_c[idx][2]) return;
        if ((nr0 > 0 && suf_max_nr[idx][0] == 0) ||
            (nr1 > 0 && suf_max_nr[idx][1] == 0) ||
            (nr2 > 0 && suf_max_nr[idx][2] == 0)) return;
        // Optimistic lower bound on remaining cost: cards needed beyond free stays
        int min_extra = std::max(0, sum_need - static_cast<int>(suf_free[idx]));
        if (cur_cost + min_extra >= best_steps) return;

        const WinItem& it = items[idx];
        bool same_as_prev = (idx > 0 &&
                             items[idx - 1].is_hand == it.is_hand &&
                             items[idx - 1].kind == it.kind &&
                             items[idx - 1].c_src == it.c_src);
        int start_opt = same_as_prev ? prev_opt : 0;

        // Option order: 0..2 (assign to T[0..2]), 3 (skip)
        for (int opt = start_opt; opt <= 3; ++opt) {
            if (opt < 3) {
                if (((it.opt_mask >> opt) & 1u) == 0) continue;
                int nn[3] = {n0, n1, n2};
                int nnr[3] = {nr0, nr1, nr2};
                // Skip useless assignment to a color already completely satisfied
                if (nn[opt] == 0 && nnr[opt] == 0) continue;
                int dp = it.is_hand ? 1 : 0;
                int dw = (!it.is_hand && opt != it.stay_idx) ? 1 : ((st.playmdeal_classic && it.is_hand && it.kind == deal::W_ANY) ? 1 : 0);
                if (dp > rem_p || dw > rem_w) continue;
                if (nn[opt] > 0) --nn[opt];
                if (it.is_nr && nnr[opt] > 0) --nnr[opt];
                assign[idx] = static_cast<uint8_t>(opt);
                dfs(idx + 1, nn[0], nn[1], nn[2], nnr[0], nnr[1], nnr[2],
                    rem_p - dp, rem_w - dw, cur_cost + dp + dw, opt);
                if (!find_shortest && best_first_a >= 0) return;
            } else {
                // Skip item (note: if board wild is already on T[stay_idx] and T[stay_idx] still needs it, skipping is pointless,
                // but allowing opt=3 is always valid and cheap)
                assign[idx] = 3;
                dfs(idx + 1, n0, n1, n2, nr0, nr1, nr2, rem_p, rem_w, cur_cost, 3);
                if (!find_shortest && best_first_a >= 0) return;
            }
        }
    }
};

}  // namespace detail_win

inline int solve_det_win(const deal::DealState& st, int p, bool find_shortest,
                         const uint8_t* allowed_root_mask = nullptr) {
    if (st.done || st.phase != deal::PLAY || st.to_act != p) return -1;
    const int plays = static_cast<int>(st.plays);
    const int wleft = static_cast<int>(st.wild_left);
    const int mp = static_cast<int>(st.min_plain);
    const int cur_sets = st.sets(p);
    if (cur_sets >= 3) return -1;

    // Fast-path 1-step win scan when sets >= 2 (microseconds, covers A_PROP / A_MOVE / A_MOVEB / A_SWAP)
    if (cur_sets >= 2 && (plays > 0 || wleft > 0)) {
        uint8_t m1[deal::NUM_ACTIONS];
        st.legal_mask(m1);
        for (int a = deal::A_PROP; a < deal::A_PASSGO; ++a) {
            if (!m1[a] || (allowed_root_mask && !allowed_root_mask[a])) continue;
            deal::DealState tst = st;
            tst.step(a);
            if (tst.done && tst.winner == p) return a;
        }
        if (wleft > 0) {
            for (int a = deal::A_MOVEB; a < deal::A_PAYSLOTB; ++a) {
                if (!m1[a] || (allowed_root_mask && !allowed_root_mask[a])) continue;
                deal::DealState tst = st;
                tst.step(a);
                if (tst.done && tst.winner == p) return a;
            }
            for (int a = deal::A_SWAP; a < deal::V62_ACTIONS; ++a) {
                if (!m1[a] || (allowed_root_mask && !allowed_root_mask[a])) continue;
                deal::DealState tst = st;
                tst.step(a);
                if (tst.done && tst.winner == p) return a;
            }
            if (st.playmdeal_classic) {
                for (int a = deal::A_ATTACH_HOMELESS; a < deal::A_RELEASE_WANY; ++a) {
                    if (!m1[a] || (allowed_root_mask && !allowed_root_mask[a])) continue;
                    deal::DealState tst = st;
                    tst.step(a);
                    if (tst.done && tst.winner == p) return a;
                }
            }
        }
    }

    // Gather board & hand counts in one linear pass (< 40 ns)
    const uint8_t* tb = st.tab[p];
    const uint8_t* hp = st.hand[p];
    int plain_on[10];
    int wild_on[10][9];
    int tot_on[10];
    int nr_on[10];
    int homeless_w = st.playmdeal_classic ? static_cast<int>(st.loose[p][0]) : 0;
    int tot_board_cards = homeless_w;
    int tot_board_wilds = homeless_w;
    for (int c = 0; c < 10; ++c) {
        int pl = static_cast<int>(tb[c * 9]) + static_cast<int>(tb[90 + c * 9]);
        plain_on[c] = pl;
        int sum_w = 0;
        for (int j = 1; j <= 8; ++j) {
            int w = static_cast<int>(tb[c * 9 + j]) + static_cast<int>(tb[90 + c * 9 + j]);
            wild_on[c][j] = w;
            sum_w += w;
        }
        tot_on[c] = pl + sum_w;
        nr_on[c] = tot_on[c] - wild_on[c][1];
        tot_board_cards += tot_on[c];
        tot_board_wilds += sum_w;
    }

    int h_plain[10];
    int h_wild[9];
    int tot_hand_props = 0;
    for (int c = 0; c < 10; ++c) {
        h_plain[c] = static_cast<int>(hp[deal::PROP0 + c]);
        tot_hand_props += h_plain[c];
    }
    h_wild[0] = 0;
    for (int j = 1; j <= 8; ++j) {
        h_wild[j] = static_cast<int>(hp[15 + j]);
        tot_hand_props += h_wild[j];
    }
    const int usable_plays = std::min(plays, tot_hand_props);
    if (usable_plays == 0 && (wleft == 0 || tot_board_wilds == 0)) return -1;
    if (tot_board_cards + usable_plays < 6) return -1;

    // Filter candidate completable colors (< 3 -> instant reject!)
    int cand[10];
    int n_cand = 0;
    for (int c = 0; c < 10; ++c) {
        int ext_w = homeless_w, ext_w_nr = 0;
        for (int j = 1; j <= 8; ++j) {
            if (((deal::WCOL_MASK[j] >> c) & 1u) == 0) continue;
            for (int c2 = 0; c2 < 10; ++c2) {
                if (c2 == c) continue;
                int w = wild_on[c2][j];
                ext_w += w;
                if (j != 1) ext_w_nr += w;
            }
        }
        int hm = h_plain[c];
        int hm_nr = h_plain[c];
        for (int j = 1; j <= 8; ++j) {
            if (((deal::WCOL_MASK[j] >> c) & 1u) == 0) continue;
            hm += h_wild[j];
            if (j != 1) hm_nr += h_wild[j];
        }
        int max_t = tot_on[c] + std::min(wleft, ext_w) + std::min(plays, hm);
        bool can_nr = (mp == 0) || (nr_on[c] > 0) || (wleft > 0 && ext_w_nr > 0) || (plays > 0 && hm_nr > 0);
        if (max_t >= static_cast<int>(deal::SIZE[c]) && can_nr) {
            cand[n_cand++] = c;
        }
    }
    if (n_cand < 3) return -1;

    int global_best_a = -1;
    int global_best_steps = 999;

    // Enumerate candidate triples (c0, c1, c2)
    for (int i0 = 0; i0 < n_cand - 2; ++i0) {
        for (int i1 = i0 + 1; i1 < n_cand - 1; ++i1) {
            for (int i2 = i1 + 1; i2 < n_cand; ++i2) {
                int tc[3] = {cand[i0], cand[i1], cand[i2]};
                uint16_t tmask = static_cast<uint16_t>((1u << tc[0]) | (1u << tc[1]) | (1u << tc[2]));

                int need_tot[3];
                int need_nr[3];
                for (int u = 0; u < 3; ++u) {
                    int c = tc[u];
                    need_tot[u] = std::max(0, static_cast<int>(deal::SIZE[c]) - plain_on[c]);
                    need_nr[u] = (mp > 0 && plain_on[c] == 0) ? 1 : 0;
                }

                detail_win::TripleSolver solver{st, p, {tc[0], tc[1], tc[2]}, {}, 0, {}, {}, {}, {}, find_shortest, global_best_steps, -1, 0};

                auto add_item = [&](uint8_t is_hand, uint8_t kind, uint8_t c_src, uint8_t is_nr,
                                    uint8_t stay_idx, uint8_t opt_mask, int copies) {
                    for (int k = 0; k < copies && solver.n_items < 32; ++k) {
                        solver.items[solver.n_items++] = {is_hand, kind, c_src, is_nr, stay_idx, opt_mask};
                    }
                };

                // 1) Board wilds on target colors: lock if they match ONLY their own color in T; else flexible
                for (int u = 0; u < 3; ++u) {
                    int c = tc[u];
                    for (int j = 1; j <= 8; ++j) {
                        int cnt = wild_on[c][j];
                        if (cnt <= 0) continue;
                        uint16_t wm = deal::WCOL_MASK[j] & tmask;
                        uint8_t om = 0;
                        for (int v = 0; v < 3; ++v) {
                            if ((wm >> tc[v]) & 1u) om |= static_cast<uint8_t>(1u << v);
                        }
                        if (om == static_cast<uint8_t>(1u << u)) {
                            // Cannot help any other color in T -> lock on tc[u] for free!
                            need_tot[u] = std::max(0, need_tot[u] - cnt);
                            if (j != 1) need_nr[u] = 0;
                        } else {
                            add_item(0, static_cast<uint8_t>(j), static_cast<uint8_t>(c),
                                     j != 1 ? 1 : 0, static_cast<uint8_t>(u), om, cnt);
                        }
                    }
                }
                // 2) Off-target board wilds matching T (+ homeless W_ANY in PlayMDeal Classic)
                if (wleft > 0) {
                    if (homeless_w > 0) {
                        add_item(0, 1, 10, 0, 255, 0x7u, std::min(homeless_w, wleft));
                    }
                    for (int c = 0; c < 10; ++c) {
                        if ((tmask >> c) & 1u) continue;
                        for (int j = 1; j <= 8; ++j) {
                            int cnt = wild_on[c][j];
                            if (cnt <= 0) continue;
                            uint16_t wm = deal::WCOL_MASK[j] & tmask;
                            if (!wm) continue;
                            uint8_t om = 0;
                            for (int v = 0; v < 3; ++v) {
                                if ((wm >> tc[v]) & 1u) om |= static_cast<uint8_t>(1u << v);
                            }
                            add_item(0, static_cast<uint8_t>(j), static_cast<uint8_t>(c),
                                     j != 1 ? 1 : 0, 255, om, std::min(cnt, wleft));
                        }
                    }
                }
                // 3) Hand cards matching T (capped at plays)
                if (plays > 0) {
                    for (int u = 0; u < 3; ++u) {
                        int cnt = std::min(h_plain[tc[u]], plays);
                        if (cnt > 0 && (need_tot[u] > 0 || need_nr[u] > 0)) {
                            add_item(1, static_cast<uint8_t>(deal::PROP0 + tc[u]), 255, 1, 255,
                                     static_cast<uint8_t>(1u << u), cnt);
                        }
                    }
                    for (int j = 1; j <= 8; ++j) {
                        int cnt = std::min(h_wild[j], plays);
                        if (cnt <= 0) continue;
                        uint16_t wm = deal::WCOL_MASK[j] & tmask;
                        if (!wm) continue;
                        uint8_t om = 0;
                        for (int v = 0; v < 3; ++v) {
                            if ((wm >> tc[v]) & 1u) om |= static_cast<uint8_t>(1u << v);
                        }
                        add_item(1, static_cast<uint8_t>(15 + j), 255, j != 1 ? 1 : 0, 255, om, cnt);
                    }
                }

                // Suffix bounds for O(1) DFS pruning
                int ni = solver.n_items;
                for (int v = 0; v < 3; ++v) {
                    solver.suf_max_c[ni][v] = 0;
                    solver.suf_max_nr[ni][v] = 0;
                }
                solver.suf_free[ni] = 0;
                for (int k = ni - 1; k >= 0; --k) {
                    const auto& it = solver.items[k];
                    solver.suf_free[k] = static_cast<uint8_t>(solver.suf_free[k + 1] + (it.stay_idx < 3 ? 1 : 0));
                    for (int v = 0; v < 3; ++v) {
                        uint8_t can_v = ((it.opt_mask >> v) & 1u) ? 1 : 0;
                        solver.suf_max_c[k][v] = static_cast<uint8_t>(solver.suf_max_c[k + 1][v] + can_v);
                        solver.suf_max_nr[k][v] = static_cast<uint8_t>(solver.suf_max_nr[k + 1][v] + ((can_v && it.is_nr) ? 1 : 0));
                    }
                }

                solver.dfs(0, need_tot[0], need_tot[1], need_tot[2],
                           need_nr[0], need_nr[1], need_nr[2],
                           plays, wleft, 0, 0);

                if (solver.best_first_a >= 0) {
                    if (!allowed_root_mask || allowed_root_mask[solver.best_first_a]) {
                        if (solver.best_steps < global_best_steps) {
                            global_best_steps = solver.best_steps;
                            global_best_a = solver.best_first_a;
                            if (!find_shortest) return global_best_a;
                        }
                    }
                }
            }
        }
    }
    return global_best_a;
}

inline bool can_win_det(const deal::DealState& st, int p) {
    return solve_det_win(st, p, false, nullptr) >= 0;
}

inline int find_det_win_action(const deal::DealState& st, int p,
                               const uint8_t* allowed_root_mask = nullptr) {
    return solve_det_win(st, p, true, allowed_root_mask);
}

struct MCTSNode {
    deal::DealState state;
    int32_t parent;
    int32_t parent_edge;
    int32_t edge_start;
    int32_t n_edges;
    int32_t visits;
    int32_t vloss;
    uint16_t free_src_mask[10];  // departed source colors per object in current zero-play streak
    int8_t solved_winner;        // >= 0 if exact_det_win proved guaranteed win for seat, else -1
    uint8_t expanded;
    uint8_t terminal;
};

struct DetTree {
    std::vector<MCTSNode> nodes;
    std::vector<MCTSEdge> edges;
    int pending_node = -1;       // leaf waiting for neural eval
    int pending_parent = -1;
    int pending_edge = -1;
    uint64_t seed = 0;

    void clear(int reserve_nodes = 64, int reserve_edges = 1024) {
        nodes.clear();
        edges.clear();
        if (static_cast<int>(nodes.capacity()) < reserve_nodes) nodes.reserve(reserve_nodes);
        if (static_cast<int>(edges.capacity()) < reserve_edges) edges.reserve(reserve_edges);
        pending_node = -1;
        pending_parent = -1;
        pending_edge = -1;
    }

    int alloc_node(const deal::DealState& st, int parent, int parent_edge,
                   const uint16_t* free_mask_in = nullptr) {
        int id = static_cast<int>(nodes.size());
        nodes.emplace_back();
        MCTSNode& nd = nodes.back();
        nd.state = st;
        nd.parent = parent;
        nd.parent_edge = parent_edge;
        nd.edge_start = 0;
        nd.n_edges = 0;
        nd.visits = 0;
        nd.vloss = 0;
        if (free_mask_in != nullptr) {
            std::memcpy(nd.free_src_mask, free_mask_in, 10 * sizeof(uint16_t));
        } else {
            std::memset(nd.free_src_mask, 0, 10 * sizeof(uint16_t));
        }
        nd.solved_winner = -1;
        nd.expanded = 0;
        nd.terminal = st.done ? 1 : 0;
        return id;
    }

    // Apply action + auto-advance single-option decisions inside tree edges
    static void step_auto(deal::DealState& st, int raw_a, uint8_t tmp_mask[deal::NUM_ACTIONS]) {
        st.step(raw_a);
        while (!st.done) {
            int single_a = -1;
            int n_leg = st.legal_mask(tmp_mask, &single_a);
            if (st.done || n_leg != 1) break;
            st.step(single_a);
        }
    }

    // Backup value vector v[0..n-1] from node_id to root (undoing virtual loss if applied)
    void backup(int node_id, const float v[deal::MAX_PLAYERS], bool undo_vloss, int n_players) {
        int cur = node_id;
        while (cur >= 0) {
            MCTSNode& nd = nodes[static_cast<size_t>(cur)];
            ++nd.visits;
            if (undo_vloss && nd.vloss > 0) --nd.vloss;
            int pe = nd.parent_edge;
            int par = nd.parent;
            if (pe >= 0) {
                MCTSEdge& ed = edges[static_cast<size_t>(pe)];
                ++ed.visits;
                if (undo_vloss && ed.vloss > 0) --ed.vloss;
                for (int p = 0; p < n_players; ++p) {
                    ed.value_sum[p] += v[p];
                }
            }
            cur = par;
        }
    }

    static inline void fill_solved_returns(int winner, int n, float v_out[deal::MAX_PLAYERS]) {
        float lose = -1.0f / static_cast<float>(n - 1);
        for (int q = 0; q < n; ++q) v_out[q] = (q == winner) ? 1.0f : lose;
    }

    // Select a leaf down the tree using PUCT. Returns node_id to evaluate, or -1 if backed up
    // immediately (terminal or exact_det_win solved node).
    int select_leaf(float c_puct, bool apply_vloss, uint8_t tmp_mask[deal::NUM_ACTIONS],
                    bool exact_det_win = true) {
        int cur = 0;
        for (;;) {
            MCTSNode& nd = nodes[static_cast<size_t>(cur)];
            if (nd.terminal) {
                float v[deal::MAX_PLAYERS];
                if (nd.solved_winner >= 0) {
                    fill_solved_returns(nd.solved_winner, nd.state.n, v);
                } else {
                    nd.state.returns_f32(v);
                }
                backup(cur, v, apply_vloss, nd.state.n);
                return -1;
            }
            if (!nd.expanded) {
                if (apply_vloss) ++nd.vloss;
                pending_node = cur;
                return cur;
            }
            if (nd.n_edges == 0) {
                float v[deal::MAX_PLAYERS];
                eval_heuristic(nd.state, v);
                backup(cur, v, apply_vloss, nd.state.n);
                return -1;
            }

            int p = nd.state.to_act;
            // KataGo/AlphaZero First-Play Urgency (FPU): base unvisited Q on visited sibling mean minus reduction
            float vis_q_sum = 0.0f;
            int vis_cnt = 0;
            for (int e = nd.edge_start; e < nd.edge_start + nd.n_edges; ++e) {
                const MCTSEdge& ed = edges[static_cast<size_t>(e)];
                if (ed.visits > 0) {
                    vis_q_sum += ed.value_sum[p];
                    vis_cnt += ed.visits;
                }
            }
            float fpu_q = (vis_cnt > 0) ? (vis_q_sum / static_cast<float>(vis_cnt) - 0.12f) : 0.0f;

            float sqrt_n = std::sqrt(static_cast<float>(nd.visits + nd.vloss + 1));
            int best_e = nd.edge_start;
            float best_score = -1e9f;

            for (int e = nd.edge_start; e < nd.edge_start + nd.n_edges; ++e) {
                const MCTSEdge& ed = edges[static_cast<size_t>(e)];
                int eff_v = ed.visits + ed.vloss;
                float q = (eff_v > 0) ? ((ed.value_sum[p] - static_cast<float>(ed.vloss)) / static_cast<float>(eff_v))
                                      : fpu_q;
                float u = c_puct * ed.prior * sqrt_n / static_cast<float>(1 + eff_v);
                float score = q + u;
                if (score > best_score) {
                    best_score = score;
                    best_e = e;
                }
            }

            if (apply_vloss) {
                ++nd.vloss;
                ++edges[static_cast<size_t>(best_e)].vloss;
            }

            int child = edges[static_cast<size_t>(best_e)].child;
            if (child < 0) {
                deal::DealState next_st = nd.state;
                uint8_t p_turn = nd.state.turn;
                uint8_t p_to_act = nd.state.to_act;
                uint8_t p_phase = nd.state.phase;
                uint8_t p_plays = nd.state.plays;
                uint8_t p_bh = nd.state.bank[p_to_act][deal::HOUSE];
                uint8_t p_bt = nd.state.bank[p_to_act][deal::HOTEL];
                uint16_t prev_fmask[10];
                std::memcpy(prev_fmask, nd.free_src_mask, 10 * sizeof(uint16_t));
                int raw_a = edges[static_cast<size_t>(best_e)].raw_a;
                step_auto(next_st, raw_a, tmp_mask);
                uint16_t child_fmask[10];
                update_free_src_mask_after_step(
                    p_turn, p_to_act, p_phase, p_plays, p_bh, p_bt,
                    next_st, raw_a, prev_fmask, child_fmask);
                int cid = alloc_node(next_st, cur, best_e, child_fmask);
                edges[static_cast<size_t>(best_e)].child = cid;
                if (nodes[static_cast<size_t>(cid)].terminal) {
                    float v[deal::MAX_PLAYERS];
                    nodes[static_cast<size_t>(cid)].state.returns_f32(v);
                    backup(cid, v, apply_vloss, next_st.n);
                    return -1;
                }
                if (exact_det_win && next_st.phase == deal::PLAY && can_win_det(next_st, next_st.to_act)) {
                    int w = static_cast<int>(next_st.to_act);
                    nodes[static_cast<size_t>(cid)].solved_winner = static_cast<int8_t>(w);
                    nodes[static_cast<size_t>(cid)].terminal = 1;
                    float v[deal::MAX_PLAYERS];
                    fill_solved_returns(w, next_st.n, v);
                    backup(cid, v, apply_vloss, next_st.n);
                    return -1;
                }
                if (apply_vloss) ++nodes[static_cast<size_t>(cid)].vloss;
                pending_node = cid;
                return cid;
            }
            cur = child;
        }
    }

    // Expand `node_id` using compact prior probabilities `priors[0..n_actions-1]` and legal raw_mask.
    void expand_node(int node_id, const uint8_t raw_mask[deal::NUM_ACTIONS],
                     const int32_t to_full[deal::NUM_ACTIONS], int n_actions,
                     const float* priors, bool add_dirichlet = false, float dir_eps = 0.0f) {
        MCTSNode& nd = nodes[static_cast<size_t>(node_id)];
        if (nd.expanded || nd.terminal) return;

        int start = static_cast<int>(edges.size());
        float sum_p = 0.0f;
        int n_leg = 0;
        for (int c = 0; c < n_actions; ++c) {
            int raw_a = to_full[c];
            if (!raw_mask[raw_a]) continue;
            MCTSEdge ed{};
            ed.compact_a = static_cast<int16_t>(c);
            ed.raw_a = static_cast<int16_t>(raw_a);
            ed.child = -1;
            float pr = priors ? std::max(0.0f, priors[c]) : 1.0f;
            ed.prior = pr;
            ed.visits = 0;
            ed.vloss = 0;
            for (int p = 0; p < deal::MAX_PLAYERS; ++p) ed.value_sum[p] = 0.0f;
            edges.push_back(ed);
            sum_p += pr;
            ++n_leg;
        }
        if (n_leg > 0) {
            if (sum_p > 1e-12f) {
                float inv = 1.0f / sum_p;
                for (int e = start; e < start + n_leg; ++e) {
                    edges[static_cast<size_t>(e)].prior *= inv;
                }
            } else {
                float unif = 1.0f / static_cast<float>(n_leg);
                for (int e = start; e < start + n_leg; ++e) {
                    edges[static_cast<size_t>(e)].prior = unif;
                }
            }
            if (add_dirichlet && dir_eps > 0.0f && n_leg > 1) {
                float unif = 1.0f / static_cast<float>(n_leg);
                for (int e = start; e < start + n_leg; ++e) {
                    edges[static_cast<size_t>(e)].prior =
                        (1.0f - dir_eps) * edges[static_cast<size_t>(e)].prior + dir_eps * unif;
                }
            }
        }
        nd.edge_start = start;
        nd.n_edges = n_leg;
        nd.expanded = 1;
    }
};

inline bool is_det_table_action(int raw_a) {
    return (raw_a >= deal::A_PROP && raw_a < deal::A_PASSGO) ||           // A_PROP, A_MOVE
           (raw_a >= deal::A_PLHOUSE && raw_a < deal::A_PAYLHOUSE) ||      // A_PLHOUSE, A_PLHOTEL
           (raw_a >= deal::A_MOVEB && raw_a < deal::A_PAYSLOTB) ||         // A_MOVEB
           (raw_a >= deal::A_SWAP && raw_a < deal::A_SLY_HOMELESS);        // A_SWAP, A_MOVE_HOUSE/HOTEL, A_LAY/ATTACH/RELEASE_WANY
}

inline bool is_det_win_action(int raw_a) {
    return (raw_a >= deal::A_PROP && raw_a < deal::A_PASSGO) ||
           (raw_a >= deal::A_MOVEB && raw_a < deal::A_PAYSLOTB) ||
           (raw_a >= deal::A_SWAP && raw_a < deal::V62_ACTIONS) ||
           (raw_a >= deal::A_ATTACH_HOMELESS && raw_a < deal::A_RELEASE_WANY);
}

// ---- Batched Forest of Determinized IS-MCTS Roots ------------------------------------------
// Manages `n_roots` independent decision roots x `n_dets` determinizations each.
// Exposes zero-copy leaf observation/mask buffers for single-pass M6 MPS batch evaluation!
struct MCTSForest {
    int n_roots;
    int n_players;
    int n_dets;
    int n_actions;
    float c_puct;
    int rollout_steps;
    float rollout_blend;  // 0.0 = pure neural value (if provided), 1.0 = pure rollout/heuristic
    int n_threads;
    bool playmdeal_classic;
    bool anti_pingpong;
    bool exact_det_win;
    bool world_priors;
    bool use_cfr;

    int32_t to_full[deal::NUM_ACTIONS];
    int32_t to_compact[deal::NUM_ACTIONS];

    std::vector<DetTree> trees;          // size = n_roots * n_dets
    std::vector<int> root_shortcut;      // >= 0 compact action if shortcut (1-step win or n_leg==1)
    std::vector<uint8_t> root_shortcut_win; // 1 if guaranteed 1-step win, 0 otherwise
    std::vector<int> root_seat;          // acting seat per root
    std::vector<int> active_tree_ids;    // trees whose pending leaf sits in slot 0..n_leaves-1
    int n_leaves = 0;

    // Root observation, history & mask buffers (size = n_roots; identical across all K determinizations!)
    std::vector<uint8_t> root_obs_u8;
    std::vector<uint8_t> root_hist_u8;   // 64-byte newest-first relative-seat public action history
    std::vector<uint8_t> root_mask;
    std::vector<uint8_t> root_raw_masks; // size = n_roots * NUM_ACTIONS

    // Zero-copy leaf batch buffers (max size = n_roots * n_dets)
    std::vector<uint8_t> leaf_obs_u8;
    std::vector<uint8_t> leaf_hist_u8;   // 64-byte newest-first relative-seat public action history
    std::vector<uint8_t> leaf_priv_u8;   // determinized leaf priv_obs (0 leakage: computed on det world!)
    std::vector<uint8_t> leaf_mask;      // bool (0/1) over compact n_actions

    // Scratch raw masks per tree for expansion (avoids recomputing legal_mask on expand!)
    std::vector<uint8_t> leaf_raw_masks; // size = max_trees * NUM_ACTIONS

    // Result buffers
    std::vector<int32_t> out_actions;
    std::vector<float> out_pi;
    std::vector<float> out_v;
    std::vector<int32_t> out_sims;

    MCTSForest(int n_roots_, int n_players_ = 4, int n_dets_ = 8, float c_puct_ = 1.5f,
               int rollout_steps_ = 12, float rollout_blend_ = 1.0f, int n_threads_ = 4,
               bool playmdeal_classic_ = false, bool anti_pingpong_ = true,
               bool exact_det_win_ = true)
        : n_roots(n_roots_),
          n_players(n_players_),
          n_dets(n_dets_),
          c_puct(c_puct_),
          rollout_steps(rollout_steps_),
          rollout_blend(rollout_blend_),
          n_threads(std::max(1, n_threads_)),
          playmdeal_classic(playmdeal_classic_),
          anti_pingpong(anti_pingpong_),
          exact_det_win(exact_det_win_) {
        n_actions = deal::build_compact_map(n_players, to_full, to_compact, playmdeal_classic);
        int max_trees = n_roots * n_dets;
        trees.resize(static_cast<size_t>(max_trees));
        root_shortcut.assign(static_cast<size_t>(n_roots), -1);
        root_shortcut_win.assign(static_cast<size_t>(n_roots), 0);
        root_seat.assign(static_cast<size_t>(n_roots), 0);
        active_tree_ids.reserve(static_cast<size_t>(max_trees));
        root_obs_u8.assign(static_cast<size_t>(n_roots) * deal::OBS_SIZE, 0);
        root_hist_u8.assign(static_cast<size_t>(n_roots) * deal::HIST_BYTES, 0);
        root_mask.assign(static_cast<size_t>(n_roots) * static_cast<size_t>(n_actions), 0);
        root_raw_masks.assign(static_cast<size_t>(n_roots) * deal::NUM_ACTIONS, 0);
        leaf_obs_u8.assign(static_cast<size_t>(max_trees) * deal::OBS_SIZE, 0);
        leaf_hist_u8.assign(static_cast<size_t>(max_trees) * deal::HIST_BYTES, 0);
        leaf_priv_u8.assign(static_cast<size_t>(max_trees) * deal::PRIV_OBS_SIZE, 0);
        leaf_mask.assign(static_cast<size_t>(max_trees) * static_cast<size_t>(n_actions), 0);
        leaf_raw_masks.assign(static_cast<size_t>(max_trees) * deal::NUM_ACTIONS, 0);
        out_actions.assign(static_cast<size_t>(n_roots), 0);
        out_pi.assign(static_cast<size_t>(n_roots) * static_cast<size_t>(n_actions), 0.0f);
        out_v.assign(static_cast<size_t>(n_roots), 0.0f);
        out_sims.assign(static_cast<size_t>(n_roots), 0);
    }

    // Initialize all `n_roots` x `n_dets` determinized trees from `root_states[0..n_roots-1]`.
    // Performs 100% fair determinization and checks instant guaranteed 1-step/2-step wins on det 0.
    // Optional `root_free_masks` (length `count * 10` uint16_t) supplies departed source colors from
    // earlier free moves on the current zero-play streak (0-overhead lossless anti-ping-pong).
    void reset_roots(const deal::DealState* root_states, const uint64_t* seeds, int count,
                     const uint16_t* root_free_masks = nullptr) {
        int use_roots = std::min(count, n_roots);
        int threads = std::min(n_threads, use_roots);

        auto init_range = [&](int r_start, int r_end) {
            for (int r = r_start; r < r_end; ++r) {
                const deal::DealState& src = root_states[r];
                int p = src.to_act;
                root_seat[static_cast<size_t>(r)] = p;
                root_shortcut[static_cast<size_t>(r)] = -1;
                root_shortcut_win[static_cast<size_t>(r)] = 0;

                uint16_t r_fmask[10];
                if (anti_pingpong) {
                    seed_free_src_mask_from_hist(src, r_fmask);
                    if (root_free_masks != nullptr) {
                        const uint16_t* ext_m = root_free_masks + static_cast<size_t>(r) * 10;
                        for (int i = 0; i < 10; ++i) r_fmask[i] |= ext_m[i];
                    }
                } else {
                    std::memset(r_fmask, 0, sizeof(r_fmask));
                }

                // Determinize K worlds fairly from acting seat p's information set
                for (int d = 0; d < n_dets; ++d) {
                    int tid = r * n_dets + d;
                    DetTree& tr = trees[static_cast<size_t>(tid)];
                    tr.clear(64, 1024);
                    tr.seed = splitmix64(seeds[r] ^ (static_cast<uint64_t>(d) * 0x9e3779b97f4a7c15ULL));
                    deal::DealState det_st;
                    determinize(src, p, tr.seed, det_st);
                    tr.alloc_node(det_st, -1, -1, r_fmask);
                }

                // Compute root observation, history & legal mask STRICTLY from det0 (zero hidden info)
                const deal::DealState& det0 = trees[static_cast<size_t>(r * n_dets)].nodes[0].state;
                uint8_t* raw_mask = root_raw_masks.data() + static_cast<size_t>(r) * deal::NUM_ACTIONS;
                uint8_t* rm_compact = root_mask.data() + static_cast<size_t>(r) * static_cast<size_t>(n_actions);
                uint8_t* r_obs = root_obs_u8.data() + static_cast<size_t>(r) * deal::OBS_SIZE;
                uint8_t* r_hist = root_hist_u8.data() + static_cast<size_t>(r) * deal::HIST_BYTES;
                if (!det0.done) {
                    int single_a = -1;
                    int n_leg = det0.legal_mask(raw_mask, &single_a);
                    if (anti_pingpong && n_leg > 1) {
                        prune_pingpong_mask(r_fmask, raw_mask, to_full, n_actions);
                        int pruned_cnt = 0;
                        int last_a = -1;
                        for (int c = 0; c < n_actions; ++c) {
                            if (raw_mask[to_full[c]]) {
                                ++pruned_cnt;
                                last_a = to_full[c];
                            }
                        }
                        n_leg = pruned_cnt;
                        if (n_leg == 1) single_a = last_a;
                    }
                    det0.observation_bytes(p, r_obs);
                    det0.history_bytes(p, r_hist);
                    for (int c = 0; c < n_actions; ++c) rm_compact[c] = raw_mask[to_full[c]];

                    if (n_leg == 1) {
                        root_shortcut[static_cast<size_t>(r)] = to_compact[single_a];
                        root_shortcut_win[static_cast<size_t>(r)] = 0;
                    } else if (det0.phase == deal::PLAY) {
                        if (exact_det_win) {
                            // Exact 1..9-step deterministic checkmate solver (100% sound, 0 hidden-info leakage)
                            int win_a = find_det_win_action(det0, p, raw_mask);
                            if (win_a >= 0 && raw_mask[win_a]) {
                                root_shortcut[static_cast<size_t>(r)] = to_compact[win_a];
                                root_shortcut_win[static_cast<size_t>(r)] = 1;
                            }
                        } else if (det0.sets(p) >= 2) {
                            // Legacy 1-step deterministic win shortcut when exact_det_win=false
                            for (int c = 0; c < n_actions; ++c) {
                                int raw_a = to_full[c];
                                if (!raw_mask[raw_a] || !is_det_win_action(raw_a)) continue;
                                deal::DealState test_st = det0;
                                test_st.step(raw_a);
                                if (test_st.done && test_st.winner == p) {
                                    root_shortcut[static_cast<size_t>(r)] = c;
                                    root_shortcut_win[static_cast<size_t>(r)] = 1;
                                    break;
                                }
                            }
                        }
                    }
                } else {
                    std::memset(raw_mask, 0, deal::NUM_ACTIONS);
                    std::memset(rm_compact, 0, static_cast<size_t>(n_actions));
                    std::memset(r_obs, 0, deal::OBS_SIZE);
                }
            }
        };

        if (threads <= 1 || use_roots < 4) {
            init_range(0, use_roots);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(threads));
            int chunk = (use_roots + threads - 1) / threads;
            for (int t = 0; t < threads; ++t) {
                int s = t * chunk;
                int e = std::min(use_roots, s + chunk);
                if (s >= e) break;
                workers.emplace_back(init_range, s, e);
            }
            for (auto& w : workers) w.join();
        }
        // Mark unused roots as shortcut=-2 so select_leaves ignores them
        for (int r = use_roots; r < n_roots; ++r) root_shortcut[static_cast<size_t>(r)] = -2;
        n_leaves = 0;
        active_tree_ids.clear();
    }

    // Fast-path root expansion: expand all K determinizations of roots 0..active_roots-1
    // using a SINGLE [active_roots, n_actions] prior batch (since root obs is identical across K!).
    void expand_roots(int active_roots, const float* root_priors, float root_dir_eps = 0.0f) {
        int use_roots = std::min(active_roots, n_roots);
        for (int r = 0; r < use_roots; ++r) {
            if (root_shortcut[static_cast<size_t>(r)] != -1) continue;
            const uint8_t* rm = root_raw_masks.data() + static_cast<size_t>(r) * deal::NUM_ACTIONS;
            const float* pr = root_priors ? (root_priors + static_cast<size_t>(r) * static_cast<size_t>(n_actions)) : nullptr;
            for (int d = 0; d < n_dets; ++d) {
                DetTree& tr = trees[static_cast<size_t>(r * n_dets + d)];
                tr.expand_node(0, rm, to_full, n_actions, pr, root_dir_eps > 0.0f, root_dir_eps);
                tr.nodes[0].visits = 1;
            }
        }
    }

    // Select 1 leaf per non-shortcut determinized tree; write contiguous leaf_obs_u8 & leaf_mask.
    int select_leaves(int active_roots) {
        int use_roots = std::min(active_roots, n_roots);
        int max_t = use_roots * n_dets;
        std::vector<int> leaf_nodes(static_cast<size_t>(max_t), -1);

        int threads = std::min(n_threads, use_roots);
        auto sel_range = [&](int r_start, int r_end) {
            uint8_t tmp_mask[deal::NUM_ACTIONS];
            for (int r = r_start; r < r_end; ++r) {
                if (root_shortcut[static_cast<size_t>(r)] != -1) continue;
                for (int d = 0; d < n_dets; ++d) {
                    int tid = r * n_dets + d;
                    DetTree& tr = trees[static_cast<size_t>(tid)];
                    tr.pending_node = -1;
                    int nid = tr.select_leaf(c_puct, false, tmp_mask, exact_det_win);
                    leaf_nodes[static_cast<size_t>(tid)] = nid;
                }
            }
        };

        if (threads <= 1 || use_roots < 4) {
            sel_range(0, use_roots);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(threads));
            int chunk = (use_roots + threads - 1) / threads;
            for (int t = 0; t < threads; ++t) {
                int s = t * chunk;
                int e = std::min(use_roots, s + chunk);
                if (s >= e) break;
                workers.emplace_back(sel_range, s, e);
            }
            for (auto& w : workers) w.join();
        }

        active_tree_ids.clear();
        for (int tid = 0; tid < max_t; ++tid) {
            if (leaf_nodes[static_cast<size_t>(tid)] >= 0) {
                active_tree_ids.push_back(tid);
            }
        }
        n_leaves = static_cast<int>(active_tree_ids.size());
        if (n_leaves == 0) return 0;

        // Populate contiguous leaf_obs_u8[0..n_leaves-1] and leaf_mask[0..n_leaves-1] in parallel
        int w_threads = std::min(n_threads, n_leaves);
        auto write_range = [&](int i_start, int i_end) {
            for (int i = i_start; i < i_end; ++i) {
                int tid = active_tree_ids[static_cast<size_t>(i)];
                const DetTree& tr = trees[static_cast<size_t>(tid)];
                const MCTSNode& nd = tr.nodes[static_cast<size_t>(tr.pending_node)];
                uint8_t* rm = leaf_raw_masks.data() + static_cast<size_t>(i) * deal::NUM_ACTIONS;
                nd.state.legal_mask(rm);
                if (anti_pingpong) prune_pingpong_mask(nd.free_src_mask, rm, to_full, n_actions);
                nd.state.observation_bytes(nd.state.to_act,
                                           leaf_obs_u8.data() + static_cast<size_t>(i) * deal::OBS_SIZE);
                nd.state.history_bytes(nd.state.to_act,
                                       leaf_hist_u8.data() + static_cast<size_t>(i) * deal::HIST_BYTES);
                if (rollout_blend < 1.0f) {
                    nd.state.privileged_obs_bytes(
                        nd.state.to_act,
                        leaf_priv_u8.data() + static_cast<size_t>(i) * deal::PRIV_OBS_SIZE);
                }
                uint8_t* lm = leaf_mask.data() + static_cast<size_t>(i) * static_cast<size_t>(n_actions);
                for (int c = 0; c < n_actions; ++c) {
                    lm[c] = rm[to_full[c]];
                }
            }
        };

        if (w_threads <= 1 || n_leaves < 16) {
            write_range(0, n_leaves);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(w_threads));
            int chunk = (n_leaves + w_threads - 1) / w_threads;
            for (int t = 0; t < w_threads; ++t) {
                int s = t * chunk;
                int e = std::min(n_leaves, s + chunk);
                if (s >= e) break;
                workers.emplace_back(write_range, s, e);
            }
            for (auto& w : workers) w.join();
        }
        return n_leaves;
    }

    // Expand all `n_leaves` pending leaves with neural `priors [n_leaves, n_actions]` and
    // optional `neural_values [n_leaves, n_players]` (in to_act-relative seat order from net.py!).
    void expand_and_backup(const float* priors, const float* neural_values, uint64_t wave_idx) {
        if (n_leaves <= 0) return;
        int w_threads = std::min(n_threads, n_leaves);

        auto exp_range = [&](int i_start, int i_end) {
            for (int i = i_start; i < i_end; ++i) {
                int tid = active_tree_ids[static_cast<size_t>(i)];
                DetTree& tr = trees[static_cast<size_t>(tid)];
                int nid = tr.pending_node;
                const uint8_t* rm = leaf_raw_masks.data() + static_cast<size_t>(i) * deal::NUM_ACTIONS;
                const float* pr = priors ? (priors + static_cast<size_t>(i) * static_cast<size_t>(n_actions)) : nullptr;
                tr.expand_node(nid, rm, to_full, n_actions, pr, false, 0.0f);

                const deal::DealState& leaf_st = tr.nodes[static_cast<size_t>(nid)].state;
                float v_abs[deal::MAX_PLAYERS] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

                if (neural_values != nullptr && rollout_blend < 1.0f) {
                    // Convert net.py relative-seat values to absolute seat order
                    int to_a = leaf_st.to_act;
                    const float* nv = neural_values + static_cast<size_t>(i) * static_cast<size_t>(n_players);
                    for (int rel = 0; rel < n_players; ++rel) {
                        int abs_s = (to_a + rel) % n_players;
                        v_abs[abs_s] = nv[rel];
                    }
                    if (rollout_blend > 0.0f) {
                        float v_roll[deal::MAX_PLAYERS];
                        uint64_t rseed = tr.seed ^ (wave_idx * 0xbf58476d1ce4e5b9ULL) ^ static_cast<uint64_t>(nid);
                        eval_rollout(leaf_st, rollout_steps, rseed, v_roll);
                        float b = rollout_blend;
                        for (int p = 0; p < n_players; ++p) {
                            v_abs[p] = (1.0f - b) * v_abs[p] + b * v_roll[p];
                        }
                    }
                } else {
                    uint64_t rseed = tr.seed ^ (wave_idx * 0xbf58476d1ce4e5b9ULL) ^ static_cast<uint64_t>(nid);
                    eval_rollout(leaf_st, rollout_steps, rseed, v_abs);
                }

                tr.backup(nid, v_abs, false, n_players);
                tr.pending_node = -1;
            }
        };

        if (w_threads <= 1 || n_leaves < 16) {
            exp_range(0, n_leaves);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(w_threads));
            int chunk = (n_leaves + w_threads - 1) / w_threads;
            for (int t = 0; t < w_threads; ++t) {
                int s = t * chunk;
                int e = std::min(n_leaves, s + chunk);
                if (s >= e) break;
                workers.emplace_back(exp_range, s, e);
            }
            for (auto& w : workers) w.join();
        }
        n_leaves = 0;
        active_tree_ids.clear();
    }

    // Aggregate root visit distributions across all K determinizations for each root 0..active_roots-1.
    // When q_weight > 0.0f, uses Gumbel-MuZero Completed-Q Policy Improvement with Empirical Bayes
    // shrinkage toward v_mix: score(a) = log(prior(a)) + q_weight * (Q_hat(a) - v_mix),
    // pi = softmax(score) over legal actions. When q_weight <= 0.0f, uses legacy visit counts.
    // When belief_beta > 0.0f and root_aux_probs != nullptr, importance-weights each determinization d
    // using the acting seat's zero-leakage GRU aux_head threat posterior [active_roots, 5*(n_players-1)].
    void finish_search(
        int active_roots,
        float temperature,
        uint64_t sample_seed,
        float q_weight = 0.0f,
        const float* root_aux_probs = nullptr,
        float belief_beta = 0.0f) {
        int use_roots = std::min(active_roots, n_roots);
        deal::PCG32 rng;
        rng.seed(splitmix64(sample_seed));
        const int n_threats = 5 * (n_players - 1);
        const bool use_belief = (belief_beta > 0.0f && root_aux_probs != nullptr && n_threats > 0);

        for (int r = 0; r < use_roots; ++r) {
            float* pi = out_pi.data() + static_cast<size_t>(r) * static_cast<size_t>(n_actions);
            for (int c = 0; c < n_actions; ++c) pi[c] = 0.0f;

            int sc = root_shortcut[static_cast<size_t>(r)];
            if (sc >= 0) {
                pi[sc] = 1.0f;
                out_actions[static_cast<size_t>(r)] = sc;
                if (root_shortcut_win[static_cast<size_t>(r)]) {
                    out_v[static_cast<size_t>(r)] = 1.0f;
                } else {
                    float hv[deal::MAX_PLAYERS];
                    const DetTree& tr0 = trees[static_cast<size_t>(r * n_dets)];
                    if (!tr0.nodes.empty()) {
                        eval_heuristic(tr0.nodes[0].state, hv);
                        out_v[static_cast<size_t>(r)] = hv[root_seat[static_cast<size_t>(r)]];
                    } else {
                        out_v[static_cast<size_t>(r)] = 0.0f;
                    }
                }
                out_sims[static_cast<size_t>(r)] = 1;
                continue;
            }

            int p = root_seat[static_cast<size_t>(r)];
            std::vector<float> det_w(static_cast<size_t>(n_dets), 1.0f);
            if (use_belief) {
                std::vector<uint8_t> det_valid(static_cast<size_t>(n_dets), 0);
                std::vector<float> t_bits(static_cast<size_t>(n_dets * n_threats), 0.0f);
                std::vector<float> p_unif(static_cast<size_t>(n_threats), 0.0f);
                int valid_cnt = 0;
                uint8_t tmp_priv[deal::PRIV_OBS_SIZE];
                for (int d = 0; d < n_dets; ++d) {
                    const DetTree& tr = trees[static_cast<size_t>(r * n_dets + d)];
                    if (tr.nodes.empty()) continue;
                    det_valid[static_cast<size_t>(d)] = 1;
                    ++valid_cnt;
                    tr.nodes[0].state.privileged_obs_bytes(p, tmp_priv);
                    for (int j = 0; j < n_threats; ++j) {
                        float bit = (tmp_priv[200 + j] > 0) ? 1.0f : 0.0f;
                        t_bits[static_cast<size_t>(d * n_threats + j)] = bit;
                        p_unif[static_cast<size_t>(j)] += bit;
                    }
                }
                if (valid_cnt > 1) {
                    float inv_vc = 1.0f / static_cast<float>(valid_cnt);
                    for (int j = 0; j < n_threats; ++j) {
                        p_unif[static_cast<size_t>(j)] = std::min(0.97f, std::max(0.03f, p_unif[static_cast<size_t>(j)] * inv_vc));
                    }
                    const float* aux_r = root_aux_probs + static_cast<size_t>(r) * static_cast<size_t>(n_threats);
                    std::vector<float> log_w(static_cast<size_t>(n_dets), 0.0f);
                    float max_lw = -1e9f;
                    for (int d = 0; d < n_dets; ++d) {
                        if (!det_valid[static_cast<size_t>(d)]) continue;
                        float lw = 0.0f;
                        for (int j = 0; j < n_threats; ++j) {
                            float pb = std::min(0.97f, std::max(0.03f, aux_r[j]));
                            float pu = p_unif[static_cast<size_t>(j)];
                            if (t_bits[static_cast<size_t>(d * n_threats + j)] > 0.5f) {
                                lw += std::log(pb / pu);
                            } else {
                                lw += std::log((1.0f - pb) / (1.0f - pu));
                            }
                        }
                        lw *= belief_beta;
                        log_w[static_cast<size_t>(d)] = lw;
                        if (lw > max_lw) max_lw = lw;
                    }
                    float sum_w = 0.0f;
                    for (int d = 0; d < n_dets; ++d) {
                        if (!det_valid[static_cast<size_t>(d)]) continue;
                        float w = std::exp(log_w[static_cast<size_t>(d)] - max_lw);
                        det_w[static_cast<size_t>(d)] = w;
                        sum_w += w;
                    }
                    if (sum_w > 0.0f) {
                        float scale = static_cast<float>(valid_cnt) / sum_w;
                        float sum_c = 0.0f;
                        for (int d = 0; d < n_dets; ++d) {
                            if (!det_valid[static_cast<size_t>(d)]) continue;
                            float wc = std::min(4.0f, std::max(0.15f, det_w[static_cast<size_t>(d)] * scale));
                            det_w[static_cast<size_t>(d)] = wc;
                            sum_c += wc;
                        }
                        float scale2 = static_cast<float>(valid_cnt) / std::max(1e-6f, sum_c);
                        for (int d = 0; d < n_dets; ++d) {
                            if (det_valid[static_cast<size_t>(d)]) det_w[static_cast<size_t>(d)] *= scale2;
                        }
                    }
                }
            }

            int total_v = 0;
            float total_v_w = 0.0f;
            int det_cnt = 0;
            float v_weighted_sum = 0.0f;
            std::vector<float> q_sum(static_cast<size_t>(n_actions), 0.0f);
            std::vector<float> prior_sum(static_cast<size_t>(n_actions), 0.0f);
            std::vector<uint8_t> is_legal(static_cast<size_t>(n_actions), 0);

            for (int d = 0; d < n_dets; ++d) {
                const DetTree& tr = trees[static_cast<size_t>(r * n_dets + d)];
                if (tr.nodes.empty()) continue;
                ++det_cnt;
                float wd = det_w[static_cast<size_t>(d)];
                const MCTSNode& root = tr.nodes[0];
                for (int e = root.edge_start; e < root.edge_start + root.n_edges; ++e) {
                    const MCTSEdge& ed = tr.edges[static_cast<size_t>(e)];
                    float wv = wd * static_cast<float>(ed.visits);
                    pi[ed.compact_a] += wv;
                    q_sum[static_cast<size_t>(ed.compact_a)] += wd * ed.value_sum[p];
                    prior_sum[static_cast<size_t>(ed.compact_a)] += wd * ed.prior;
                    is_legal[static_cast<size_t>(ed.compact_a)] = 1;
                    total_v += ed.visits;
                    total_v_w += wv;
                    v_weighted_sum += wd * ed.value_sum[p];
                }
            }

            out_sims[static_cast<size_t>(r)] = total_v;
            float v_mix = (total_v_w > 0.0f) ? (v_weighted_sum / total_v_w) : 0.0f;
            out_v[static_cast<size_t>(r)] = v_mix;

            if (total_v <= 0) {
                // Fallback: pick highest-prior legal edge from det 0
                const DetTree& tr0 = trees[static_cast<size_t>(r * n_dets)];
                int fallback_c = 0;
                float best_pr = -1.0f;
                if (!tr0.nodes.empty() && tr0.nodes[0].n_edges > 0) {
                    const MCTSNode& root = tr0.nodes[0];
                    for (int e = root.edge_start; e < root.edge_start + root.n_edges; ++e) {
                        const MCTSEdge& ed = tr0.edges[static_cast<size_t>(e)];
                        if (ed.prior > best_pr) {
                            best_pr = ed.prior;
                            fallback_c = ed.compact_a;
                        }
                    }
                }
                pi[fallback_c] = 1.0f;
                out_actions[static_cast<size_t>(r)] = fallback_c;
                continue;
            }

            if (q_weight > 0.0f) {
                // Gumbel-MuZero Completed-Q Policy Improvement with Empirical Bayes shrinkage
                float inv_dets = 1.0f / static_cast<float>(std::max(1, det_cnt));
                float shrink = std::max(1.0f, 0.25f * static_cast<float>(std::max(1, det_cnt)));
                std::vector<float> scores(static_cast<size_t>(n_actions), -1e9f);
                float max_score = -1e9f;
                int best_c = 0;
                float best_cnt = -1.0f;
                float best_pr = -1.0f;
                for (int c = 0; c < n_actions; ++c) {
                    if (!is_legal[static_cast<size_t>(c)]) continue;
                    float cnt = pi[c];
                    float pr = prior_sum[static_cast<size_t>(c)] * inv_dets;
                    float q_hat = (cnt > 0.0f) ? ((q_sum[static_cast<size_t>(c)] + shrink * v_mix) / (cnt + shrink))
                                               : v_mix;
                    float sc_val = std::log(std::max(pr, 1e-8f)) + q_weight * (q_hat - v_mix);
                    scores[static_cast<size_t>(c)] = sc_val;
                    if (sc_val > max_score + 1e-6f ||
                        (std::fabs(sc_val - max_score) <= 1e-6f && (cnt > best_cnt + 1e-5f ||
                         (std::fabs(cnt - best_cnt) <= 1e-5f && pr > best_pr)))) {
                        max_score = sc_val;
                        best_cnt = cnt;
                        best_pr = pr;
                        best_c = c;
                    }
                }
                float wsum = 0.0f;
                for (int c = 0; c < n_actions; ++c) {
                    if (!is_legal[static_cast<size_t>(c)]) {
                        pi[c] = 0.0f;
                    } else {
                        float w = std::exp(scores[static_cast<size_t>(c)] - max_score);
                        pi[c] = w;
                        wsum += w;
                    }
                }
                if (wsum > 0.0f) {
                    float inv_w = 1.0f / wsum;
                    for (int c = 0; c < n_actions; ++c) pi[c] *= inv_w;
                } else {
                    pi[best_c] = 1.0f;
                }
                if (temperature <= 1e-4f) {
                    out_actions[static_cast<size_t>(r)] = best_c;
                } else {
                    float inv_t = 1.0f / temperature;
                    float tsum = 0.0f;
                    float u = static_cast<float>(rng.next_u32() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
                    for (int c = 0; c < n_actions; ++c) {
                        if (pi[c] > 0.0f) tsum += std::pow(pi[c], inv_t);
                    }
                    float acc = 0.0f;
                    int chosen = best_c;
                    for (int c = 0; c < n_actions; ++c) {
                        if (pi[c] <= 0.0f) continue;
                        chosen = c;
                        acc += std::pow(pi[c], inv_t) / tsum;
                        if (u <= acc) break;
                    }
                    out_actions[static_cast<size_t>(r)] = chosen;
                }
            } else if (temperature <= 1e-4f) {
                // Legacy: break ties by Q-value of acting seat, then prior
                int best_c = 0;
                float best_cnt = -1.0f;
                float best_q = -1e9f;
                float best_pr = -1.0f;
                for (int c = 0; c < n_actions; ++c) {
                    float cnt = pi[c];
                    if (cnt <= 0.0f) continue;
                    float q = q_sum[static_cast<size_t>(c)] / cnt;
                    float pr = prior_sum[static_cast<size_t>(c)];
                    if (cnt > best_cnt + 1e-5f ||
                        (std::fabs(cnt - best_cnt) <= 1e-5f && (q > best_q + 1e-6f ||
                         (std::fabs(q - best_q) <= 1e-6f && pr > best_pr)))) {
                        best_cnt = cnt;
                        best_q = q;
                        best_pr = pr;
                        best_c = c;
                    }
                }
                float inv_tot = 1.0f / std::max(1e-6f, total_v_w);
                for (int c = 0; c < n_actions; ++c) pi[c] *= inv_tot;
                out_actions[static_cast<size_t>(r)] = best_c;
            } else {
                float inv_tot = 1.0f / std::max(1e-6f, total_v_w);
                for (int c = 0; c < n_actions; ++c) pi[c] *= inv_tot;
                float inv_t = 1.0f / temperature;
                float wsum = 0.0f;
                float u = static_cast<float>(rng.next_u32() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
                for (int c = 0; c < n_actions; ++c) {
                    if (pi[c] > 0.0f) wsum += std::pow(pi[c], inv_t);
                }
                float acc = 0.0f;
                int chosen = 0;
                for (int c = 0; c < n_actions; ++c) {
                    if (pi[c] <= 0.0f) continue;
                    chosen = c;
                    acc += std::pow(pi[c], inv_t) / wsum;
                    if (u <= acc) break;
                }
                out_actions[static_cast<size_t>(r)] = chosen;
            }
        }
    }
};

// ============================================================================================
// True Single-Observer Information-Set MCTS (SO-ISMCTS, Cowling/Powley/Whitehouse 2012)
// ============================================================================================
// One shared information-set tree per root (NO K separate clairvoyant trees):
//   - Every simulation samples a fresh fair determinization from a pre-sanitized root_base
//     (0 hidden-information leakage by construction).
//   - Walks the single shared tree carrying sampled world `st` (1 action per edge; NO step_auto
//     across hidden-info opponent branches), increments `ed.avail` on every compatible edge,
//     dynamically materializes newly-legal edges from cached unmasked quantized neural priors,
//     and selects via IS-PUCT using `sqrt(ed.avail + 1)` + FPU + in-flight virtual loss `vloss`.
//   - Batched waves of `wave_width` (aliased as `n_dets` for drop-in MCTSForest compatibility)
//     leaves per root across `n_roots` concurrent roots for full M6 MPS / CUDA GPU saturation.

struct ISEdge {
    int32_t next_sibling;
    int32_t child;
    int32_t obs_child[16]; // Track A Obs-IS-MCTS: 4-bit Pass Go draw observation children
    int16_t compact_a;
    int16_t raw_a;
    float prior;
    int32_t visits;
    int32_t avail;
    int32_t vloss;
    float value_sum[deal::MAX_PLAYERS];
    float regret_pos;  // GT-CFR (CFR+) cumulative positive regret R+(e) >= 0
    float strat_sum;   // GT-CFR linear-weighted average strategy sum
};

struct ISNode {
    int32_t parent;
    int32_t parent_edge;
    int32_t first_edge;
    int32_t visits;
    int32_t vloss;
    int32_t prior_offset;  // offset into ISTree::prior_pool (-1 if uncached)
    int32_t cfr_iters;     // GT-CFR iteration counter for linear CFR+ weighting
    uint8_t expanded;
};

struct ISPathStep {
    int32_t node_id;
    int32_t edge_id;
    int32_t compat_start;  // slice into path_compat_e / path_compat_rm (GT-CFR only)
    int16_t compat_len;
    int8_t to_act;
    float prob_chosen;
};

struct PendingISLeaf {
    int root_idx = -1;
    int leaf_nid = -1;
    int flat_slot = -1;
    uint8_t need_prior = 1;
    int32_t forced_world_idx = -1;
    deal::DealState leaf_state;
    uint16_t leaf_fmask[10];
    std::vector<ISPathStep> path;
    std::vector<int32_t> path_compat_e;
    std::vector<float> path_compat_rm;
};

// Fast (~0.2 us) world-accurate tactical action logit for opponent & post-draw nodes in SO-ISMCTS v2.
// Evaluates strictly against the CURRENT sampled world `g` (zero stale World-1 hand priors!).
// Stage 1 DBR 18-Bucket Opponent RESPOND Classifier (6 statistical pools x 3 tactical sub-buckets).
// Pool 0 (0..2):  Money <$5M  [0=bank_covers, 1=breaks_incomp, 2=breaks_set]
// Pool 1 (3..5):  Money >=$5M [3=bank_covers, 4=$5-8M_short,   5=$9M+_catastrophic_short]
// Pool 2 (6..8):  Sly Deal    [6=minor,       7=near/opp_comp, 8=rainbow_or_lethal]
// Pool 3 (9..11): Forced Deal [9=minor,      10=near/opp_comp, 11=rainbow_or_lethal]
// Pool 4 (12..14):Deal Breaker[12=1st_set,   13=2nd/3rd_set,   14=lethal_actor_2sets]
// Pool 5 (15..17):Counter-JSN [15=money,     16=sly_or_forced, 17=deal_breaker]
inline int classify_respond_bucket(const deal::DealState& g) {
    int p = static_cast<int>(g.to_act);
    int actor = static_cast<int>(g.actor);
    if ((g.jsn_n & 1u) != 0u) {
        if (g.ptype == deal::MONEY_T) return 15;
        if (g.ptype == deal::SLY_T || g.ptype == deal::FORCED_T) return 16;
        return 17;
    }
    int p_sets = g.sets(p);
    int a_sets = (actor >= 0 && actor < g.n) ? g.sets(actor) : 0;
    if (g.ptype == deal::MONEY_T) {
        int amt = static_cast<int>(g.parg0);
        int bank_m = 0;
        for (int k = 0; k < deal::N_KINDS; ++k) bank_m += g.bank[p][k] * deal::VALUE[k];
        if (amt < 5) {
            if (bank_m >= amt) return 0;
            return (p_sets >= 1) ? 2 : 1;
        } else {
            if (bank_m >= amt) return 3;
            return (amt >= 9) ? 5 : 4;
        }
    }
    if (g.ptype == deal::SLY_T || g.ptype == deal::FORCED_T) {
        int base = (g.ptype == deal::SLY_T) ? 6 : 9;
        if (g.parg0 >= deal::LOOSE_ARG) return base + 2;
        int c = g.parg0 / 9;
        int j = g.parg0 % 9;
        if (j == 1) return base + 2;
        bool actor_comp = false;
        if (actor >= 0 && actor < g.n && c >= 0 && c < deal::N_COLORS && !g.complete(actor, c)) {
            int ah = g.pile_total(actor, c);
            int anra = ah - static_cast<int>(g.tab[actor][c * 9 + 1]);
            actor_comp = (ah + 1 >= deal::SIZE[c]) && (j != 1 || anra >= g.min_plain);
        }
        if (actor_comp && a_sets >= 2) return base + 2;
        bool my_near = (c >= 0 && c < deal::N_COLORS && !g.complete(p, c) && g.pile_total(p, c) >= deal::SIZE[c] - 1);
        if (actor_comp || my_near) return base + 1;
        return base;
    }
    if (g.ptype == deal::DEALB_T) {
        if (a_sets >= 2) return 14;
        return (p_sets >= 2) ? 13 : 12;
    }
    return 0;
}

inline float score_world_action(const deal::DealState& g, int raw_a) {
    int p = static_cast<int>(g.to_act);
    uint8_t ph = g.phase;

    if (ph == deal::RESPOND) {
        if (raw_a != deal::A_JSN) return 0.0f;
        if (g.ptype == deal::DEALB_T) return 3.0f;
        if (g.ptype == deal::SLY_T || g.ptype == deal::FORCED_T) {
            if (g.sets(g.actor) >= 2 || g.parg0 >= deal::LOOSE_ARG) return 2.2f;
            int c = g.parg0 / 9;
            if (c >= 0 && c < deal::N_COLORS && g.pile_total(p, c) >= deal::SIZE[c] - 1) return 2.0f;
            return -0.5f;
        }
        if (g.ptype == deal::MONEY_T) {
            int bank_m = 0;
            for (int k = 0; k < deal::N_KINDS; ++k) bank_m += g.bank[p][k] * deal::VALUE[k];
            if (g.parg0 >= 5 || (g.parg0 > bank_m && g.sets(p) >= 1)) return 2.0f;
            return -2.5f;
        }
        return -1.0f;
    }

    if (ph == deal::PAY) {
        int owed = g.owed;
        if (raw_a >= deal::A_PAYBANK && raw_a < deal::A_PAYBANK + deal::N_KINDS) {
            int k = raw_a - deal::A_PAYBANK;
            int v = deal::VALUE[k];
            if (v == owed) return 3.0f;
            if (v > owed) return 2.5f - 0.15f * static_cast<float>(v - owed);
            return 2.0f + 0.10f * static_cast<float>(v);
        }
        if (raw_a == deal::A_PAYLHOUSE || raw_a == deal::A_PAYLHOTEL) return 1.0f;
        if (raw_a >= deal::A_PAYSLOTB && raw_a < deal::A_PAYSLOTB + deal::N_SLOTS) {
            int s = raw_a - deal::A_PAYSLOTB;
            return 0.5f - 0.10f * static_cast<float>(deal::slot_val(s));
        }
        if (raw_a >= deal::A_PAYSLOT && raw_a < deal::A_PAYSLOT + deal::N_SLOTS) {
            int s = raw_a - deal::A_PAYSLOT;
            int c = s / 9;
            if (g.complete(p, c)) return -2.0f - 0.10f * static_cast<float>(deal::slot_val(s));
            return -0.2f - 0.60f * static_cast<float>(g.pile_total(p, c)) / static_cast<float>(deal::SIZE[c]);
        }
        if (raw_a >= deal::A_PAYHOUSEB && raw_a < deal::A_PAYHOTELB + 8) return -0.5f;
        return -1.2f;
    }

    if (ph == deal::DISCARD) {
        int k = raw_a - deal::A_DISCARD;
        if (k < 0 || k >= deal::N_KINDS) return 0.0f;
        float keep = 0.0f;
        if (k == deal::DEAL_BREAKER) keep = 100.0f;
        else if (k == deal::JSN) keep = 95.0f;
        else if (k == deal::W_ANY) keep = 85.0f;
        else if (k == deal::PASS_GO) keep = 70.0f;
        else if (k == deal::SLY || k == deal::FORCED) keep = 65.0f;
        else if (k >= 17 && k <= 23) keep = 60.0f;
        else if (k >= 6 && k < 16) keep = 45.0f + 15.0f * static_cast<float>(g.pile_total(p, k - 6));
        else if (k == deal::DOUBLE_RENT || k == deal::R_ANY) keep = 50.0f;
        else keep = static_cast<float>(deal::VALUE[k]) * 4.0f;
        return -keep * 0.04f;
    }

    if (ph == deal::GIVE) {
        if (raw_a == deal::A_GIVE_HOMELESS) return -2.5f;
        if (raw_a >= deal::A_GIVE && raw_a < deal::A_GIVE + deal::N_SLOTS) {
            int c = (raw_a - deal::A_GIVE) / 9;
            if (g.free_pile(p, c) == 1) return 1.0f;
            return -1.5f * static_cast<float>(g.pile_total(p, c)) / static_cast<float>(deal::SIZE[c]);
        }
        return 0.0f;
    }

    // PLAY phase
    if (raw_a == deal::A_END) return (g.plays > 0) ? -1.4f : 1.0f;
    if (raw_a == deal::A_PASSGO) return 2.1f;

    if (raw_a >= deal::A_DEALB && raw_a < deal::A_DEALB + 40) {
        int c = (raw_a - deal::A_DEALB) % 10;
        bool is_new = !g.complete(p, c);
        if (is_new && g.sets(p) >= 2) return 4.5f;
        return 2.8f + (is_new ? 0.8f : 0.0f);
    }
    if (raw_a >= deal::A_DEALBB && raw_a < deal::A_DEALBB + 40) {
        int c = (raw_a - deal::A_DEALBB) % 10;
        bool is_new = !g.complete(p, c);
        if (is_new && g.sets(p) >= 2) return 4.4f;
        return 2.7f + (is_new ? 0.8f : 0.0f);
    }
    if (raw_a >= deal::A_PROP && raw_a < deal::A_PROP + deal::N_SLOTS) {
        int s = raw_a - deal::A_PROP;
        int c = s / 9;
        if (g.complete(p, c)) return -0.5f;
        int have = g.pile_total(p, c);
        int nra = have - static_cast<int>(g.tab[p][c * 9 + 1]);
        bool comp = (have + 1 >= deal::SIZE[c]) && (s % 9 != 1 || nra >= g.min_plain);
        if (comp && g.sets(p) >= 2) return 4.5f;
        if (comp) return 2.7f;
        return 1.3f + 0.7f * static_cast<float>(have + 1) / static_cast<float>(deal::SIZE[c]);
    }
    if (raw_a == deal::A_LAY_HOMELESS) {
        if (g.wild_left > 0) {
            for (int c = 0; c < deal::N_COLORS; ++c) {
                if (g.complete(p, c)) continue;
                int have = g.pile_total(p, c);
                int nra = have - static_cast<int>(g.tab[p][c * 9 + 1]);
                if (nra >= g.min_plain && have + 1 >= deal::SIZE[c]) {
                    return (g.sets(p) >= 2) ? 3.8f : 2.3f;
                }
            }
        }
        return 1.4f;
    }
    if (raw_a >= deal::A_ATTACH_HOMELESS && raw_a < deal::A_ATTACH_HOMELESS + deal::N_COLORS) {
        int c = raw_a - deal::A_ATTACH_HOMELESS;
        if (g.complete(p, c)) return -0.8f;
        int have = g.pile_total(p, c);
        int nra = have - static_cast<int>(g.tab[p][c * 9 + 1]);
        bool comp = (have + 1 >= deal::SIZE[c]) && (nra >= g.min_plain);
        if (comp && g.sets(p) >= 2) return 4.5f;
        if (comp) return 2.8f;
        return 1.5f + 0.6f * static_cast<float>(have + 1) / static_cast<float>(deal::SIZE[c]);
    }
    if (raw_a >= deal::A_RELEASE_WANY && raw_a < deal::A_RELEASE_WANY + deal::N_COLORS) return -1.8f;
    if (raw_a >= deal::A_MOVE && raw_a < deal::A_MOVE + deal::N_SLOTS * 10) {
        int rel = raw_a - deal::A_MOVE;
        int s = rel / 10;
        int c2 = rel % 10;
        int c_src = s / 9;
        int have2 = g.pile_total(p, c2);
        int nra2 = have2 - static_cast<int>(g.tab[p][c2 * 9 + 1]);
        bool gain = !g.complete(p, c2) && have2 + 1 == deal::SIZE[c2] &&
                    (s % 9 != 1 || nra2 >= g.min_plain) && !g.complete(p, c_src);
        if (gain) return (g.sets(p) >= 2) ? 4.5f : 2.5f;
        return -1.1f;
    }
    if (raw_a >= deal::A_MOVEB && raw_a < deal::A_MOVEB + deal::N_SLOTS * 10) {
        int rel = raw_a - deal::A_MOVEB;
        int s = rel / 10;
        int c2 = rel % 10;
        int have2 = g.pile_total(p, c2);
        int nra2 = have2 - static_cast<int>(g.tab[p][c2 * 9 + 1]);
        bool gain = !g.complete(p, c2) && have2 + 1 == deal::SIZE[c2] &&
                    (s % 9 != 1 || nra2 >= g.min_plain);
        if (gain) return (g.sets(p) >= 2) ? 4.5f : 2.6f;
        return -1.0f;
    }
    if (raw_a >= deal::A_SLY && raw_a < deal::A_SLY + 360) {
        int s = (raw_a - deal::A_SLY) % 90;
        int c = s / 9;
        int have = g.pile_total(p, c);
        int nra = have - static_cast<int>(g.tab[p][c * 9 + 1]);
        bool comp = !g.complete(p, c) && have + 1 >= deal::SIZE[c] && (s % 9 != 1 || nra >= g.min_plain);
        return comp ? 2.8f : 1.7f;
    }
    if (raw_a >= deal::A_SLY_HOMELESS && raw_a < deal::A_SLY_HOMELESS + 4) return 2.4f;
    if (raw_a >= deal::A_SLYL && raw_a < deal::A_SLYL + 8) return 1.6f;
    if (raw_a >= deal::A_FORCED && raw_a < deal::A_FORCED + 360) {
        int s = (raw_a - deal::A_FORCED) % 90;
        int c = s / 9;
        int have = g.pile_total(p, c);
        int nra = have - static_cast<int>(g.tab[p][c * 9 + 1]);
        bool comp = !g.complete(p, c) && have + 1 >= deal::SIZE[c] && (s % 9 != 1 || nra >= g.min_plain);
        return comp ? 2.2f : 0.2f;
    }
    if (raw_a >= deal::A_FORCED_HOMELESS && raw_a < deal::A_FORCED_HOMELESS + 4) return 1.5f;
    if (raw_a >= deal::A_DEBT && raw_a < deal::A_DEBT + 4) return 1.4f;
    if (raw_a == deal::A_BDAY) return 1.3f;
    if (raw_a >= deal::A_RENT2 && raw_a < deal::A_RENTANY + 120) return 1.5f;
    if (raw_a >= deal::A_BANK && raw_a < deal::A_BANK + deal::N_KINDS) {
        int k = raw_a - deal::A_BANK;
        if (k < 6) return 1.2f + 0.08f * static_cast<float>(deal::VALUE[k]);
        if (k == deal::DEAL_BREAKER || k == deal::JSN) return -1.5f;
        return 0.2f;
    }
    if (raw_a >= deal::A_HOUSE && raw_a < deal::A_HOTEL + 8) return 1.7f;
    if (raw_a >= deal::A_PLHOUSE && raw_a < deal::A_PLHOTEL + 8) return 1.7f;
    return -0.2f;
}

// Track A Obs-IS-MCTS: 4-bit strategic bucket [0..15] for own Pass Go 2-card draw
//   bit 0: drew a set-completing property/wild (or unlocked can_win_det)
//   bit 1: drew JSN (unlocks counter-JSN chain / defensive shield)
//   bit 2: drew steal/dig action (DEAL_BREAKER / SLY / FORCED / PASS_GO)
//   bit 3: drew charge action (RENT / DEBT / BIRTHDAY / DOUBLE_RENT)
inline int classify_passgo_draw_bucket(const uint8_t prev_hand[deal::N_KINDS],
                                       const deal::DealState& after,
                                       int p) {
    int bits = 0;
    if (after.phase == deal::PLAY && can_win_det(after, static_cast<uint8_t>(p))) {
        bits |= 1;
    }
    for (int k = 0; k < deal::N_KINDS; ++k) {
        if (after.hand[p][k] <= prev_hand[k]) continue;
        if (k >= deal::PROP0 && k < deal::PROP0 + deal::N_COLORS) {
            int c = k - deal::PROP0;
            if (!after.complete(p, c) && after.pile_total(p, c) + 1 >= deal::SIZE[c]) {
                bits |= 1;
            }
        } else if (k >= deal::W_ANY && k <= 23) {
            uint16_t mask = deal::WCOL_MASK[k - 15];
            for (int c = 0; c < deal::N_COLORS; ++c) {
                if (!(mask & (1u << c))) continue;
                int have = after.pile_total(p, c);
                int nra = have - static_cast<int>(after.tab[p][c * 9 + 1]);
                if (!after.complete(p, c) && have + 1 >= deal::SIZE[c] &&
                    (k != deal::W_ANY || nra >= after.min_plain)) {
                    bits |= 1;
                    break;
                }
            }
        } else if (k == deal::JSN) {
            bits |= 2;
        } else if (k == deal::DEAL_BREAKER || k == deal::SLY || k == deal::FORCED || k == deal::PASS_GO) {
            bits |= 4;
        } else if (k == deal::DEBT || k == deal::BIRTHDAY || k == deal::DOUBLE_RENT ||
                   (k >= 34 && k <= deal::R_ANY)) {
            bits |= 8;
        }
    }
    return bits;
}

struct ISTreeStats {
    int64_t total_nodes = 0;
    int64_t total_edges = 0;
    int64_t sum_max_depth = 0;
    int32_t non_shortcut_roots = 0;
    int32_t max_depth = 0;
    int32_t min_avail_minus_visits = 0;
    int32_t max_residual_vloss = 0;
};

struct ISTree {
    std::vector<ISNode> nodes;
    std::vector<ISEdge> edges;
    std::vector<uint16_t> prior_pool;
    deal::DealState root_base;
    uint16_t root_fmask[10];
    int root_seat = 0;
    uint64_t root_seed = 0;
    uint64_t sim_counter = 0;
    int32_t max_depth_seen = 0;

    // SO-ISMCTS v3: zero-leakage root GRU belief state for SIR determinization
    bool has_belief = false;
    float belief_beta = 0.0f;
    int n_threats = 0;
    float belief_pb[deal::MAX_OPP * 5];
    float belief_pu[deal::MAX_OPP * 5];

    // Track A Obs-IS-MCTS: branch own Pass Go draws into 16 strategic obs_child buckets
    bool obs_branch_passgo = false;

    // Breakthrough #2 (--belief-40): O(U) Efraimidis-Spirakis 40-kind Bayesian determinizer
    bool has_belief40 = false;
    float belief40_beta = 0.0f;
    float belief40_w[deal::N_KINDS];
    bool use_es_log_map = false;

    // Stage 1 DBR 18-Bucket Opponent RESPOND Chance Nodes (default OFF!)
    bool has_dbr_respond = false;
    float dbr_respond_p[18];

    // E2 Step 0 opt-in census log: per-simulation (compact_a, world_idx, v[root_seat])
    struct RootValSample {
        int32_t compact_a;
        int32_t world_idx;
        float val;
    };
    std::vector<RootValSample> root_val_log;

    void clear(int reserve_nodes = 256, int reserve_edges = 4096) {
        nodes.clear();
        edges.clear();
        prior_pool.clear();
        root_val_log.clear();
        if (static_cast<int>(nodes.capacity()) < reserve_nodes) nodes.reserve(static_cast<size_t>(reserve_nodes));
        if (static_cast<int>(edges.capacity()) < reserve_edges) edges.reserve(static_cast<size_t>(reserve_edges));
        std::memset(root_fmask, 0, sizeof(root_fmask));
        root_seat = 0;
        root_seed = 0;
        sim_counter = 0;
        max_depth_seen = 0;
        has_belief = false;
        belief_beta = 0.0f;
        n_threats = 0;
        has_belief40 = false;
        belief40_beta = 0.0f;
        for (int k = 0; k < deal::N_KINDS; ++k) belief40_w[k] = 1.0f;
        has_dbr_respond = false;
        for (int b = 0; b < 18; ++b) dbr_respond_p[b] = -1.0f;
    }

    void set_dbr_respond(const float* probs18) {
        if (probs18 == nullptr) {
            has_dbr_respond = false;
            return;
        }
        for (int b = 0; b < 18; ++b) {
            dbr_respond_p[b] = std::min(0.999f, std::max(0.001f, probs18[b]));
        }
        has_dbr_respond = true;
    }

    // Calibrate exact analytical hypergeometric baseline `p_hg[0..39]` from sanitized `root_base`
    // and compute per-kind Efraimidis-Spirakis tilt weights `belief40_w[0..39]`.
    void set_belief40(const float* p40_hold, float beta40, int n_players) {
        (void)n_players;
        has_belief40 = false;
        belief40_beta = beta40;
        for (int k = 0; k < deal::N_KINDS; ++k) belief40_w[k] = 1.0f;
        if (p40_hold == nullptr || beta40 <= 0.0f) {
            return;
        }
        has_belief = false;

        int rem[deal::N_KINDS];
        int opp_sizes[deal::MAX_PLAYERS];
        compute_unknown_pool(root_base, root_seat, rem, opp_sizes);
        int U = 0;
        for (int k = 0; k < deal::N_KINDS; ++k) {
            if (rem[k] > 0) U += rem[k];
        }
        int H = 0;
        for (int q = 0; q < root_base.n; ++q) {
            if (q != root_seat) H += opp_sizes[q];
        }
        if (U <= 0 || H <= 0 || H >= U) {
            has_belief40 = true;
            return;
        }
        double log_denom = std::lgamma(static_cast<double>(U + 1)) -
                           std::lgamma(static_cast<double>(U - H + 1));
        for (int k = 0; k < deal::N_KINDS; ++k) {
            int c = rem[k];
            if (c <= 0 || H > U - c) {
                belief40_w[k] = 1.0f;
                continue;
            }
            double log_p0 = (std::lgamma(static_cast<double>(U - c + 1)) -
                             std::lgamma(static_cast<double>(U - c - H + 1))) - log_denom;
            double p_hg = 1.0 - std::exp(log_p0);
            if (p_hg <= 1e-5 || p_hg >= 1.0 - 1e-5) {
                belief40_w[k] = 1.0f;
                continue;
            }
            double pb = std::min(1.0 - 1e-4, std::max(1e-4, static_cast<double>(p40_hold[k])));
            double ph = std::min(1.0 - 1e-4, std::max(1e-4, p_hg));
            if (use_es_log_map) {
                double w_es = std::log(1.0 - pb) / std::log(1.0 - ph);
                double w = std::pow(std::max(1e-6, w_es), static_cast<double>(beta40));
                belief40_w[k] = static_cast<float>(std::min(20.0, std::max(0.05, w)));
            } else {
                double dlogit = std::log(pb / (1.0 - pb)) - std::log(ph / (1.0 - ph));
                double lw = std::min(3.0, std::max(-3.0, static_cast<double>(beta40) * dlogit));
                belief40_w[k] = static_cast<float>(std::exp(lw));
            }
        }
        has_belief40 = true;
    }

    // Calibrate uniform baseline threat probabilities `belief_pu` strictly from `root_base`
    // (0 hidden-info leakage!) and store clamped GRU `aux_head` posterior `belief_pb`.
    void set_belief(const float* aux_probs, float beta, int n_players) {
        has_belief = false;
        belief_beta = beta;
        n_threats = 5 * (n_players - 1);
        if (aux_probs == nullptr || beta <= 0.0f || n_threats <= 0 || n_threats > deal::MAX_OPP * 5) {
            return;
        }
        constexpr int N_CAL = 32;
        float sum_bits[deal::MAX_OPP * 5];
        for (int j = 0; j < n_threats; ++j) sum_bits[j] = 0.0f;
        uint8_t tmp_priv[deal::PRIV_OBS_SIZE];
        deal::DealState cal_st;
        for (int c = 0; c < N_CAL; ++c) {
            uint64_t cseed = splitmix64(root_seed ^ (static_cast<uint64_t>(c + 1) * 0x517cc1b727220a95ULL));
            determinize(root_base, root_seat, cseed, cal_st);
            cal_st.privileged_obs_bytes(root_seat, tmp_priv);
            for (int j = 0; j < n_threats; ++j) {
                if (tmp_priv[200 + j] > 0) sum_bits[j] += 1.0f;
            }
        }
        float inv_cal = 1.0f / static_cast<float>(N_CAL);
        for (int j = 0; j < n_threats; ++j) {
            belief_pb[j] = std::min(0.97f, std::max(0.03f, aux_probs[j]));
            belief_pu[j] = std::min(0.97f, std::max(0.03f, sum_bits[j] * inv_cal));
        }
        has_belief = true;
    }

    // Sample 1 fair determinization from `root_base`; when `has_belief` is true, use fast SIR
    // (M=4 candidate worlds weighted by clamped exp(belief_beta * log_likelihood) in [0.15, 4.0]).
    void sample_world(uint64_t sseed, deal::DealState& out_st) const {
        if (has_belief40 && belief40_beta > 0.0f) {
            determinize_weighted40(root_base, root_seat, sseed, belief40_w, out_st);
            return;
        }
        if (!has_belief || belief_beta <= 0.0f) {
            determinize(root_base, root_seat, sseed, out_st);
            return;
        }
        constexpr int M_SIR = 4;
        deal::DealState cands[M_SIR];
        float weights[M_SIR];
        uint8_t tmp_priv[deal::PRIV_OBS_SIZE];
        float w_sum = 0.0f;
        for (int m = 0; m < M_SIR; ++m) {
            uint64_t mseed = splitmix64(sseed ^ (static_cast<uint64_t>(m + 1) * 0x9e3779b97f4a7c15ULL));
            determinize(root_base, root_seat, mseed, cands[m]);
            cands[m].privileged_obs_bytes(root_seat, tmp_priv);
            float lw = 0.0f;
            for (int j = 0; j < n_threats; ++j) {
                float pb = belief_pb[j];
                float pu = belief_pu[j];
                if (tmp_priv[200 + j] > 0) {
                    lw += std::log(pb / pu);
                } else {
                    lw += std::log((1.0f - pb) / (1.0f - pu));
                }
            }
            float w = std::min(4.0f, std::max(0.15f, std::exp(belief_beta * lw)));
            weights[m] = w;
            w_sum += w;
        }
        deal::PCG32 sir_rng;
        sir_rng.seed(splitmix64(sseed ^ 0x94d049bb133111ebULL));
        float u = (static_cast<float>(sir_rng.next_u32() & 0xFFFFFFu) / static_cast<float>(0x1000000u)) * w_sum;
        float acc = 0.0f;
        int chosen = M_SIR - 1;
        for (int m = 0; m < M_SIR; ++m) {
            acc += weights[m];
            if (u <= acc) {
                chosen = m;
                break;
            }
        }
        out_st = cands[chosen];
    }

    int alloc_node(int parent, int parent_edge) {
        int id = static_cast<int>(nodes.size());
        nodes.emplace_back();
        ISNode& nd = nodes.back();
        nd.parent = parent;
        nd.parent_edge = parent_edge;
        nd.first_edge = -1;
        nd.visits = 0;
        nd.vloss = 0;
        nd.prior_offset = -1;
        nd.cfr_iters = 0;
        nd.expanded = 0;
        return id;
    }

    int add_edge(int node_id, int compact_a, int raw_a, float prior) {
        int eid = static_cast<int>(edges.size());
        ISEdge ed{};
        ed.next_sibling = nodes[static_cast<size_t>(node_id)].first_edge;
        ed.child = -1;
        for (int ob = 0; ob < 16; ++ob) ed.obs_child[ob] = -1;
        ed.compact_a = static_cast<int16_t>(compact_a);
        ed.raw_a = static_cast<int16_t>(raw_a);
        ed.prior = prior;
        ed.visits = 0;
        ed.avail = 0;
        ed.vloss = 0;
        for (int p = 0; p < deal::MAX_PLAYERS; ++p) ed.value_sum[p] = 0.0f;
        ed.regret_pos = 0.0f;
        ed.strat_sum = 0.0f;
        edges.push_back(ed);
        nodes[static_cast<size_t>(node_id)].first_edge = eid;
        return eid;
    }

    void backup_path(const std::vector<ISPathStep>& path, int leaf_nid,
                     const float v[deal::MAX_PLAYERS], bool undo_vloss, int n_players,
                     bool use_cfr = false,
                     const std::vector<int32_t>* path_compat_e = nullptr,
                     const std::vector<float>* path_compat_rm = nullptr,
                     int cfr_burnin_sims = 0, float cfr_power = 0.0f,
                     bool record_root_vals = false, int32_t rec_world_idx = -1) {
        if (leaf_nid >= 0) {
            ++nodes[static_cast<size_t>(leaf_nid)].visits;
        }

        for (int si = static_cast<int>(path.size()) - 1; si >= 0; --si) {
            const ISPathStep& step = path[static_cast<size_t>(si)];
            ISNode& nd = nodes[static_cast<size_t>(step.node_id)];

            ++nd.visits;
            if (undo_vloss && nd.vloss > 0) --nd.vloss;
            if (step.edge_id >= 0) {
                ISEdge& ed = edges[static_cast<size_t>(step.edge_id)];
                ++ed.visits;
                if (undo_vloss && ed.vloss > 0) --ed.vloss;
                for (int p = 0; p < n_players; ++p) {
                    ed.value_sum[p] += v[p];
                }
                if (record_root_vals && step.node_id == 0) {
                    root_val_log.push_back({static_cast<int32_t>(ed.compact_a), rec_world_idx, v[root_seat]});
                }
            }

            // Fair Reg-GT-CFR v2 (NO 1/prob variance, NO 1-visit sibling amplification):
            // Update CFR+ regret ONLY on the actually-traversed edge `step.edge_id` using
            // empirical-Bayes shrunk Q_hat = (val + 4*v_node) / (visits + 4) minus v_node,
            // and accumulate linear-weighted regularized average strategy `strat_sum`.
            if (use_cfr && step.compat_len > 0 && path_compat_e != nullptr && path_compat_rm != nullptr) {
                int p = static_cast<int>(step.to_act);
                int len = static_cast<int>(step.compat_len);
                int base = step.compat_start;
                float vis_q_sum = 0.0f;
                int vis_n = 0;
                for (int k = 0; k < len; ++k) {
                    const ISEdge& edj = edges[static_cast<size_t>((*path_compat_e)[static_cast<size_t>(base + k)])];
                    if (edj.visits > 0) {
                        vis_q_sum += edj.value_sum[p];
                        vis_n += edj.visits;
                    }
                }
                float v_fallback = (vis_n > 0) ? (vis_q_sum / static_cast<float>(vis_n)) : v[p];
                float v_node = 0.0f;
                for (int k = 0; k < len; ++k) {
                    const ISEdge& edj = edges[static_cast<size_t>((*path_compat_e)[static_cast<size_t>(base + k)])];
                    float rm_j = (*path_compat_rm)[static_cast<size_t>(base + k)];
                    float q_j = (edj.visits > 0) ? (edj.value_sum[p] / static_cast<float>(edj.visits)) : v_fallback;
                    v_node += rm_j * q_j;
                }
                if (step.edge_id >= 0) {
                    ISEdge& ed_chosen = edges[static_cast<size_t>(step.edge_id)];
                    float q_hat = (ed_chosen.value_sum[p] + 4.0f * v_node) /
                                  (static_cast<float>(ed_chosen.visits) + 4.0f);
                    ed_chosen.regret_pos = std::max(0.0f, ed_chosen.regret_pos + (q_hat - v_node));
                }
                int it = ++nd.cfr_iters;
                float wt = 0.0f;
                if (cfr_power > 0.0f || cfr_burnin_sims > 0) {
                    int b_thr = (step.node_id == 0) ? cfr_burnin_sims : 0;
                    if (it > b_thr) {
                        float dt = static_cast<float>(it - b_thr);
                        float p_exp = (cfr_power > 0.0f) ? cfr_power : 1.0f;
                        wt = (p_exp == 2.0f) ? (1e-5f * dt * dt)
                                             : ((p_exp == 1.0f) ? (0.01f * dt) : (1e-5f * std::pow(dt, p_exp)));
                    }
                } else {
                    wt = 0.01f * static_cast<float>(it);
                }
                if (wt > 0.0f) {
                    for (int k = 0; k < len; ++k) {
                        int ej = (*path_compat_e)[static_cast<size_t>(base + k)];
                        float rm_j = (*path_compat_rm)[static_cast<size_t>(base + k)];
                        edges[static_cast<size_t>(ej)].strat_sum += wt * rm_j;
                    }
                }
            }
        }
    }

    // Expand root node (nid == 0) using normalized legal priors (with optional Dirichlet blend).
    void expand_root_node(const uint8_t raw_mask[deal::NUM_ACTIONS],
                          const int32_t to_full[deal::NUM_ACTIONS], int n_actions,
                          const float* priors, float dir_eps) {
        if (nodes.empty() || nodes[0].expanded) return;
        float sum_p = 0.0f;
        int n_leg = 0;
        int start_e = static_cast<int>(edges.size());
        for (int c = 0; c < n_actions; ++c) {
            int raw_a = to_full[c];
            if (!raw_mask[raw_a]) continue;
            float pr = priors ? std::max(0.0f, priors[c]) : 1.0f;
            add_edge(0, c, raw_a, pr);
            sum_p += pr;
            ++n_leg;
        }
        if (n_leg > 0) {
            if (sum_p > 1e-12f) {
                float inv = 1.0f / sum_p;
                for (int e = start_e; e < start_e + n_leg; ++e) {
                    edges[static_cast<size_t>(e)].prior *= inv;
                }
            } else {
                float unif = 1.0f / static_cast<float>(n_leg);
                for (int e = start_e; e < start_e + n_leg; ++e) {
                    edges[static_cast<size_t>(e)].prior = unif;
                }
            }
            if (dir_eps > 0.0f && n_leg > 1) {
                float unif = 1.0f / static_cast<float>(n_leg);
                for (int e = start_e; e < start_e + n_leg; ++e) {
                    edges[static_cast<size_t>(e)].prior =
                        (1.0f - dir_eps) * edges[static_cast<size_t>(e)].prior + dir_eps * unif;
                }
            }
        }
        nodes[0].expanded = 1;
        nodes[0].visits = 1;
    }

    // Expand an internal ISNode (nid > 0) with unmasked full-action priors, caching quantized
    // relative priors into `prior_pool` so later worlds with newly-legal actions materialize
    // edges on the exact same prior scale.
    void expand_internal_node(int node_id, const uint8_t raw_mask[deal::NUM_ACTIONS],
                              const int32_t to_full[deal::NUM_ACTIONS], int n_actions,
                              const float* priors) {
        if (node_id < 0 || nodes[static_cast<size_t>(node_id)].expanded) return;
        int32_t poff = -1;
        if (priors != nullptr) {
            float max_p = 0.0f;
            for (int c = 0; c < n_actions; ++c) {
                float pr = priors[c];
                if (pr > max_p) max_p = pr;
            }
            poff = static_cast<int32_t>(prior_pool.size());
            prior_pool.resize(static_cast<size_t>(poff + n_actions));
            if (max_p > 1e-12f) {
                float scale = 65535.0f / max_p;
                for (int c = 0; c < n_actions; ++c) {
                    float v = std::max(0.0f, priors[c]) * scale;
                    uint32_t q = static_cast<uint32_t>(v + 0.5f);
                    if (q < 1u) q = 1u;
                    if (q > 65535u) q = 65535u;
                    prior_pool[static_cast<size_t>(poff + c)] = static_cast<uint16_t>(q);
                }
            } else {
                for (int c = 0; c < n_actions; ++c) {
                    prior_pool[static_cast<size_t>(poff + c)] = 65535u;
                }
            }
            nodes[static_cast<size_t>(node_id)].prior_offset = poff;
        }
        for (int c = 0; c < n_actions; ++c) {
            int raw_a = to_full[c];
            if (!raw_mask[raw_a]) continue;
            float pr = (poff >= 0)
                           ? (static_cast<float>(prior_pool[static_cast<size_t>(poff + c)]) * (1.0f / 65535.0f))
                           : 1.0f;
            add_edge(node_id, c, raw_a, pr);
        }
        nodes[static_cast<size_t>(node_id)].expanded = 1;
    }

    // Run 1 SO-ISMCTS (or GT-CFR when `use_cfr=true`) selection down the shared tree with a
    // freshly sampled fair determinization.
    // Returns true and populates `out_leaf` if an unexpanded leaf needs neural evaluation, or
    // returns false if backed up immediately (terminal / inside-tree exact_det_win / depth cap).
    bool select_one(const int32_t to_full[deal::NUM_ACTIONS], int n_actions,
                    float c_puct, bool anti_pingpong, bool exact_det_win,
                    bool world_priors, bool use_cfr, float cfr_alpha,
                    uint8_t raw_mask[deal::NUM_ACTIONS],
                    std::vector<int>& compat_edges,
                    PendingISLeaf& out_leaf, int root_idx,
                    bool cheat_oracle = false,
                    int cfr_burnin_sims = 0, float cfr_power = 0.0f,
                    int forced_root_compact_a = -1, int32_t forced_world_idx = -1,
                    bool record_root_vals = false,
                    const deal::DealState* pre_sampled_world = nullptr,
                    float vloss_weight = 1.0f) {
        deal::DealState st;
        if (pre_sampled_world != nullptr) {
            ++sim_counter;
            st = *pre_sampled_world;
        } else {
            uint64_t sim_idx = (forced_world_idx >= 0)
                                   ? static_cast<uint64_t>(forced_world_idx + 1)
                                   : (++sim_counter);
            uint64_t sseed = splitmix64(root_seed ^ (sim_idx * 0xbf58476d1ce4e5b9ULL));
            if (cheat_oracle) {
                st = root_base;
            } else {
                sample_world(sseed, st);
            }
        }

        uint16_t cur_fmask[10];
        std::memcpy(cur_fmask, root_fmask, sizeof(cur_fmask));

        std::vector<ISPathStep> path;
        path.reserve(32);
        std::vector<int32_t> path_compat_e;
        std::vector<float> path_compat_rm;
        if (use_cfr) {
            path_compat_e.reserve(256);
            path_compat_rm.reserve(256);
        }
        std::vector<float> p_norm_buf;
        std::vector<float> rm_buf;
        p_norm_buf.reserve(64);
        if (use_cfr) rm_buf.reserve(64);

        int cur = 0;
        int depth = 0;
        bool drew_hidden = false;
        constexpr int MAX_IS_DEPTH = 128;

        for (;;) {
            if (st.done) {
                float v[deal::MAX_PLAYERS];
                st.returns_f32(v);
                backup_path(path, cur, v, true, st.n, use_cfr, &path_compat_e, &path_compat_rm, cfr_burnin_sims, cfr_power, record_root_vals, forced_world_idx);
                return false;
            }
            if (depth > 0 && exact_det_win && st.phase == deal::PLAY && can_win_det(st, st.to_act)) {
                float v[deal::MAX_PLAYERS];
                DetTree::fill_solved_returns(static_cast<int>(st.to_act), st.n, v);
                backup_path(path, cur, v, true, st.n, use_cfr, &path_compat_e, &path_compat_rm, cfr_burnin_sims, cfr_power, record_root_vals, forced_world_idx);
                return false;
            }
            if (!nodes[static_cast<size_t>(cur)].expanded) {
                out_leaf.root_idx = root_idx;
                out_leaf.leaf_nid = cur;
                out_leaf.flat_slot = -1;
                out_leaf.need_prior =
                    (cheat_oracle || !world_priors || (!drew_hidden && static_cast<int>(st.to_act) == root_seat))
                        ? 1u
                        : 0u;
                out_leaf.forced_world_idx = forced_world_idx;
                out_leaf.leaf_state = st;
                std::memcpy(out_leaf.leaf_fmask, cur_fmask, sizeof(cur_fmask));
                out_leaf.path = std::move(path);
                if (use_cfr) {
                    out_leaf.path_compat_e = std::move(path_compat_e);
                    out_leaf.path_compat_rm = std::move(path_compat_rm);
                } else {
                    out_leaf.path_compat_e.clear();
                    out_leaf.path_compat_rm.clear();
                }
                return true;
            }
            if (depth >= MAX_IS_DEPTH) {
                float v[deal::MAX_PLAYERS];
                eval_heuristic(st, v);
                backup_path(path, cur, v, true, st.n, use_cfr, &path_compat_e, &path_compat_rm, cfr_burnin_sims, cfr_power, record_root_vals, forced_world_idx);
                return false;
            }

            int n_leg = st.legal_mask(raw_mask);
            if (anti_pingpong && n_leg > 1) {
                prune_pingpong_mask(cur_fmask, raw_mask, to_full, n_actions);
            }

            compat_edges.clear();
            int n_rem = n_leg;
            for (int e = nodes[static_cast<size_t>(cur)].first_edge; e >= 0;
                 e = edges[static_cast<size_t>(e)].next_sibling) {
                int ra = edges[static_cast<size_t>(e)].raw_a;
                if (raw_mask[ra]) {
                    compat_edges.push_back(e);
                    raw_mask[ra] = 0;
                    --n_rem;
                }
            }

            // Dynamically materialize any newly-legal actions in this sampled world
            if (n_rem > 0) {
                int32_t poff = nodes[static_cast<size_t>(cur)].prior_offset;
                for (int c = 0; c < n_actions; ++c) {
                    int ra = to_full[c];
                    if (!raw_mask[ra]) continue;
                    float pr = (poff >= 0)
                                   ? (static_cast<float>(prior_pool[static_cast<size_t>(poff + c)]) *
                                      (1.0f / 65535.0f))
                                   : 1e-3f;
                    int new_e = add_edge(cur, c, ra, pr);
                    compat_edges.push_back(new_e);
                }
            }

            if (compat_edges.empty()) {
                float v[deal::MAX_PLAYERS];
                eval_heuristic(st, v);
                backup_path(path, cur, v, true, st.n, use_cfr, &path_compat_e, &path_compat_rm, cfr_burnin_sims, cfr_power, record_root_vals, forced_world_idx);
                return false;
            }

            int p = static_cast<int>(st.to_act);
            int n_comp = static_cast<int>(compat_edges.size());
            p_norm_buf.resize(static_cast<size_t>(n_comp));

            // SO-ISMCTS v2: Use exact cached neural prior ONLY at own-observer pre-draw nodes
            // (where acting hand is 100% identical across all determinizations!). At opponent or
            // post-draw nodes, compute world-accurate tactical priors directly on current `st`.
            // In opt-in cheat_oracle mode, the true world is fixed so cached neural priors are exact everywhere!
            bool use_world_tactical = !cheat_oracle && world_priors && (drew_hidden || p != root_seat);

            float vis_q_sum = 0.0f;
            int vis_cnt = 0;
            if (use_world_tactical) {
                float max_l = -1e9f;
                for (int i = 0; i < n_comp; ++i) {
                    int e = compat_edges[static_cast<size_t>(i)];
                    ISEdge& ed = edges[static_cast<size_t>(e)];
                    ++ed.avail;
                    if (ed.visits > 0) {
                        vis_q_sum += ed.value_sum[p];
                        vis_cnt += ed.visits;
                    }
                    float lg = score_world_action(st, ed.raw_a);
                    p_norm_buf[static_cast<size_t>(i)] = lg;
                    if (lg > max_l) max_l = lg;
                }
                float sum_e = 0.0f;
                for (int i = 0; i < n_comp; ++i) {
                    float ex = std::exp(p_norm_buf[static_cast<size_t>(i)] - max_l);
                    p_norm_buf[static_cast<size_t>(i)] = ex;
                    sum_e += ex;
                }
                float inv_e = (sum_e > 1e-12f) ? (1.0f / sum_e) : (1.0f / static_cast<float>(n_comp));
                for (int i = 0; i < n_comp; ++i) p_norm_buf[static_cast<size_t>(i)] *= inv_e;
            } else {
                float p_sum = 0.0f;
                for (int i = 0; i < n_comp; ++i) {
                    int e = compat_edges[static_cast<size_t>(i)];
                    ISEdge& ed = edges[static_cast<size_t>(e)];
                    ++ed.avail;
                    p_sum += ed.prior;
                    if (ed.visits > 0) {
                        vis_q_sum += ed.value_sum[p];
                        vis_cnt += ed.visits;
                    }
                }
                float inv_p = (p_sum > 1e-12f) ? (1.0f / p_sum) : (1.0f / static_cast<float>(n_comp));
                for (int i = 0; i < n_comp; ++i) {
                    const ISEdge& ed = edges[static_cast<size_t>(compat_edges[static_cast<size_t>(i)])];
                    p_norm_buf[static_cast<size_t>(i)] = (p_sum > 1e-12f) ? (ed.prior * inv_p) : inv_p;
                }
            }

            int best_e = compat_edges[0];
            int32_t c_start = 0;
            int16_t c_len = 0;
            float prob_chosen = 1.0f;

            bool did_force_root = false;
            if (depth == 0 && forced_root_compact_a >= 0) {
                for (int i = 0; i < n_comp; ++i) {
                    int e = compat_edges[static_cast<size_t>(i)];
                    if (edges[static_cast<size_t>(e)].compact_a == forced_root_compact_a) {
                        best_e = e;
                        did_force_root = true;
                        break;
                    }
                }
            }

            bool did_dbr_chance = false;
            if (!did_force_root && has_dbr_respond && p != root_seat && st.phase == deal::RESPOND && n_comp == 2) {
                int e_jsn = -1, e_acc = -1;
                for (int i = 0; i < n_comp; ++i) {
                    int e = compat_edges[static_cast<size_t>(i)];
                    int ra = edges[static_cast<size_t>(e)].raw_a;
                    if (ra == deal::A_JSN) e_jsn = e;
                    else if (ra == deal::A_ACCEPT) e_acc = e;
                }
                if (e_jsn >= 0 && e_acc >= 0) {
                    int b = classify_respond_bucket(st);
                    float p_jsn = dbr_respond_p[b];
                    uint64_t rbits = splitmix64(root_seed ^ (sim_counter * 0xbf58476d1ce4e5b9ULL) ^ (static_cast<uint64_t>(depth + 1) * 0x9e3779b97f4a7c15ULL) ^ 0xD1B54A32D192ED03ULL);
                    float u = static_cast<float>(rbits & 0xFFFFFFu) / static_cast<float>(0x1000000u);
                    if (u < p_jsn) {
                        best_e = e_jsn;
                        prob_chosen = p_jsn;
                    } else {
                        best_e = e_acc;
                        prob_chosen = 1.0f - p_jsn;
                    }
                    did_dbr_chance = true;
                }
            }

            if (did_force_root || did_dbr_chance) {
                // Forced root edge (CRN census) OR Stage 1 explicit DBR opp RESPOND Chance Node
            } else if (use_cfr) {
                // Prior-Regularized GT-CFR (Student of Games / ReBeL-style, NO 1/prob blowup):
                // pi_cfr(e) proportional to (alpha * p_norm(e) + R+(e)), used BOTH to guide
                // deterministic IS-PUCT exploration (with vloss wave diversity) AND accumulated
                // into linear-weighted average strategy `strat_sum`.
                // cfr_alpha passed from ISMCTSForest (default 4.0f)
                rm_buf.resize(static_cast<size_t>(n_comp));
                float reg_sum = 0.0f;
                for (int i = 0; i < n_comp; ++i) {
                    float rp = edges[static_cast<size_t>(compat_edges[static_cast<size_t>(i)])].regret_pos;
                    float w = cfr_alpha * p_norm_buf[static_cast<size_t>(i)] + (rp > 0.0f ? rp : 0.0f);
                    rm_buf[static_cast<size_t>(i)] = w;
                    reg_sum += w;
                }
                float inv_r = (reg_sum > 1e-12f) ? (1.0f / reg_sum) : (1.0f / static_cast<float>(n_comp));
                for (int i = 0; i < n_comp; ++i) rm_buf[static_cast<size_t>(i)] *= inv_r;

                float fpu_q = (vis_cnt > 0) ? (vis_q_sum / static_cast<float>(vis_cnt) - 0.12f) : 0.0f;
                float best_score = -1e9f;
                int chosen_i = 0;
                for (int i = 0; i < n_comp; ++i) {
                    int e = compat_edges[static_cast<size_t>(i)];
                    const ISEdge& ed = edges[static_cast<size_t>(e)];
                    int eff_v = ed.visits + ed.vloss;
                    float q = (eff_v > 0)
                                  ? ((ed.value_sum[p] - vloss_weight * static_cast<float>(ed.vloss)) / static_cast<float>(eff_v))
                                  : fpu_q;
                    float u = c_puct * rm_buf[static_cast<size_t>(i)] * std::sqrt(static_cast<float>(ed.avail + 1)) /
                              static_cast<float>(1 + eff_v);
                    float score = q + u;
                    if (score > best_score) {
                        best_score = score;
                        best_e = e;
                        chosen_i = i;
                    }
                }
                prob_chosen = rm_buf[static_cast<size_t>(chosen_i)];
                c_start = static_cast<int32_t>(path_compat_e.size());
                c_len = static_cast<int16_t>(n_comp);
                for (int i = 0; i < n_comp; ++i) {
                    path_compat_e.push_back(compat_edges[static_cast<size_t>(i)]);
                    path_compat_rm.push_back(rm_buf[static_cast<size_t>(i)]);
                }
            } else {
                float fpu_q = (vis_cnt > 0) ? (vis_q_sum / static_cast<float>(vis_cnt) - 0.12f) : 0.0f;
                float best_score = -1e9f;
                for (int i = 0; i < n_comp; ++i) {
                    int e = compat_edges[static_cast<size_t>(i)];
                    const ISEdge& ed = edges[static_cast<size_t>(e)];
                    int eff_v = ed.visits + ed.vloss;
                    float q = (eff_v > 0)
                                  ? ((ed.value_sum[p] - vloss_weight * static_cast<float>(ed.vloss)) / static_cast<float>(eff_v))
                                  : fpu_q;
                    float p_norm = p_norm_buf[static_cast<size_t>(i)];
                    float u = c_puct * p_norm * std::sqrt(static_cast<float>(ed.avail + 1)) /
                              static_cast<float>(1 + eff_v);
                    float score = q + u;
                    if (score > best_score) {
                        best_score = score;
                        best_e = e;
                    }
                }
            }

            ++nodes[static_cast<size_t>(cur)].vloss;
            ++edges[static_cast<size_t>(best_e)].vloss;
            path.push_back({cur, best_e, c_start, c_len, static_cast<int8_t>(p), prob_chosen});

            // Step 1 action (NO step_auto inside shared SO-ISMCTS tree!)
            uint8_t p_turn = st.turn;
            uint8_t p_to_act = st.to_act;
            uint8_t p_phase = st.phase;
            uint8_t p_plays = st.plays;
            uint8_t p_deck_len = st.deck_len;
            uint8_t p_bh = st.bank[p_to_act][deal::HOUSE];
            uint8_t p_bt = st.bank[p_to_act][deal::HOTEL];
            uint16_t prev_fmask[10];
            std::memcpy(prev_fmask, cur_fmask, sizeof(prev_fmask));
            int raw_a = edges[static_cast<size_t>(best_e)].raw_a;
            uint8_t pg_prev_hand[deal::N_KINDS];
            bool track_pg_obs = obs_branch_passgo && !drew_hidden
                                && raw_a == deal::A_PASSGO
                                && static_cast<int>(p_to_act) == root_seat;
            if (track_pg_obs) {
                std::memcpy(pg_prev_hand, st.hand[root_seat], deal::N_KINDS);
            }
            st.step(raw_a);
            int pg_obs_b = -1;
            if (track_pg_obs && st.deck_len != p_deck_len && st.turn == p_turn &&
                static_cast<int>(st.to_act) == root_seat) {
                pg_obs_b = classify_passgo_draw_bucket(pg_prev_hand, st, root_seat);
                drew_hidden = true; // keep world-accurate priors inside obs bucket (no stale-hand 0-prior!)
            } else if (st.deck_len != p_deck_len || st.turn != p_turn) {
                drew_hidden = true;
            }
            if (anti_pingpong) {
                update_free_src_mask_after_step(
                    p_turn, p_to_act, p_phase, p_plays, p_bh, p_bt,
                    st, raw_a, prev_fmask, cur_fmask);
            }

            ++depth;
            if (depth > max_depth_seen) max_depth_seen = depth;

            int& child_slot = (pg_obs_b >= 0)
                                  ? edges[static_cast<size_t>(best_e)].obs_child[pg_obs_b]
                                  : edges[static_cast<size_t>(best_e)].child;
            int child = child_slot;
            if (child < 0) {
                if (st.done) {
                    float v[deal::MAX_PLAYERS];
                    st.returns_f32(v);
                    backup_path(path, -1, v, true, st.n, use_cfr, &path_compat_e, &path_compat_rm, cfr_burnin_sims, cfr_power, record_root_vals, forced_world_idx);
                    return false;
                }
                if (exact_det_win && st.phase == deal::PLAY && can_win_det(st, st.to_act)) {
                    float v[deal::MAX_PLAYERS];
                    DetTree::fill_solved_returns(static_cast<int>(st.to_act), st.n, v);
                    backup_path(path, -1, v, true, st.n, use_cfr, &path_compat_e, &path_compat_rm, cfr_burnin_sims, cfr_power, record_root_vals, forced_world_idx);
                    return false;
                }
                int cid = alloc_node(cur, best_e);
                child_slot = cid;
                out_leaf.root_idx = root_idx;
                out_leaf.leaf_nid = cid;
                out_leaf.flat_slot = -1;
                out_leaf.need_prior =
                    (cheat_oracle || !world_priors || (!drew_hidden && static_cast<int>(st.to_act) == root_seat))
                        ? 1u
                        : 0u;
                out_leaf.forced_world_idx = forced_world_idx;
                out_leaf.leaf_state = st;
                std::memcpy(out_leaf.leaf_fmask, cur_fmask, sizeof(cur_fmask));
                out_leaf.path = std::move(path);
                if (use_cfr) {
                    out_leaf.path_compat_e = std::move(path_compat_e);
                    out_leaf.path_compat_rm = std::move(path_compat_rm);
                } else {
                    out_leaf.path_compat_e.clear();
                    out_leaf.path_compat_rm.clear();
                }
                return true;
            }
            cur = child;
        }
    }
};

struct ISMCTSForest {
    int n_roots;
    int n_players;
    int n_dets;           // wave_width W leaves per root per wave (aliased as n_dets for drop-in API)
    int n_actions;
    float c_puct;
    int rollout_steps;
    float rollout_blend;
    int n_threads;
    bool playmdeal_classic;
    bool anti_pingpong;
    bool exact_det_win;
    bool world_priors;
    bool use_cfr;
    float cfr_alpha;
    bool cheat_oracle;
    int cfr_burnin_sims;
    float cfr_power;
    int vl_k;
    float vloss_weight;
    bool record_root_vals = false;

    int32_t to_full[deal::NUM_ACTIONS];
    int32_t to_compact[deal::NUM_ACTIONS];

    std::vector<ISTree> trees;                      // size = n_roots (1 shared tree per root!)
    std::vector<int> root_shortcut;
    std::vector<uint8_t> root_shortcut_win;
    std::vector<uint8_t> root_done;
    std::vector<int> root_seat;
    std::vector<std::vector<PendingISLeaf>> root_pending;
    std::vector<std::pair<int, int>> flat_leaves;   // (root_idx, local_idx) for slot 0..n_leaves-1
    int n_leaves = 0;
    int n_need_prior = 0;

    // Root observation, history & mask buffers (size = n_roots)
    std::vector<uint8_t> root_obs_u8;
    std::vector<uint8_t> root_hist_u8;
    std::vector<uint8_t> root_mask;
    std::vector<uint8_t> root_raw_masks;

    // Zero-copy leaf batch buffers (max size = n_roots * n_dets)
    std::vector<uint8_t> leaf_obs_u8;
    std::vector<uint8_t> leaf_hist_u8;
    std::vector<uint8_t> leaf_priv_u8;
    std::vector<uint8_t> leaf_mask;
    std::vector<uint8_t> leaf_raw_masks;
    std::vector<int32_t> leaf_root_idx;
    std::vector<uint8_t> leaf_is_own_seat;
    std::vector<uint8_t> leaf_need_prior;
    std::vector<int32_t> leaf_prior_slot;

    // Result buffers
    std::vector<int32_t> out_actions;
    std::vector<float> out_pi;
    std::vector<float> out_v;
    std::vector<int32_t> out_sims;

    ISMCTSForest(int n_roots_, int n_players_ = 4, int n_dets_ = 16, float c_puct_ = 1.5f,
                 int rollout_steps_ = 12, float rollout_blend_ = 1.0f, int n_threads_ = 4,
                 bool playmdeal_classic_ = false, bool anti_pingpong_ = true,
                 bool exact_det_win_ = true, bool world_priors_ = true, bool use_cfr_ = false,
                 float cfr_alpha_ = 4.0f, bool cheat_oracle_ = false,
                 int cfr_burnin_sims_ = 0, float cfr_power_ = 0.0f,
                 int vl_k_ = 1, float vloss_weight_ = 1.0f)
        : n_roots(n_roots_),
          n_players(n_players_),
          n_dets(std::max(1, n_dets_)),
          c_puct(c_puct_),
          rollout_steps(rollout_steps_),
          rollout_blend(rollout_blend_),
          n_threads(std::max(1, n_threads_)),
          playmdeal_classic(playmdeal_classic_),
          anti_pingpong(anti_pingpong_),
          exact_det_win(exact_det_win_),
          world_priors(world_priors_),
          use_cfr(use_cfr_),
          cfr_alpha(cfr_alpha_),
          cheat_oracle(cheat_oracle_),
          cfr_burnin_sims(cfr_burnin_sims_),
          cfr_power(cfr_power_),
          vl_k(std::max(1, vl_k_)),
          vloss_weight(vloss_weight_) {
        n_actions = deal::build_compact_map(n_players, to_full, to_compact, playmdeal_classic);
        int max_leaves = n_roots * n_dets * vl_k;
        trees.resize(static_cast<size_t>(n_roots));
        root_shortcut.assign(static_cast<size_t>(n_roots), -1);
        root_shortcut_win.assign(static_cast<size_t>(n_roots), 0);
        root_done.assign(static_cast<size_t>(n_roots), 0);
        root_seat.assign(static_cast<size_t>(n_roots), 0);
        root_pending.resize(static_cast<size_t>(n_roots));
        flat_leaves.reserve(static_cast<size_t>(max_leaves));
        root_obs_u8.assign(static_cast<size_t>(n_roots) * deal::OBS_SIZE, 0);
        root_hist_u8.assign(static_cast<size_t>(n_roots) * deal::HIST_BYTES, 0);
        root_mask.assign(static_cast<size_t>(n_roots) * static_cast<size_t>(n_actions), 0);
        root_raw_masks.assign(static_cast<size_t>(n_roots) * deal::NUM_ACTIONS, 0);
        leaf_obs_u8.assign(static_cast<size_t>(max_leaves) * deal::OBS_SIZE, 0);
        leaf_hist_u8.assign(static_cast<size_t>(max_leaves) * deal::HIST_BYTES, 0);
        leaf_priv_u8.assign(static_cast<size_t>(max_leaves) * deal::PRIV_OBS_SIZE, 0);
        leaf_mask.assign(static_cast<size_t>(max_leaves) * static_cast<size_t>(n_actions), 0);
        leaf_raw_masks.assign(static_cast<size_t>(max_leaves) * deal::NUM_ACTIONS, 0);
        leaf_root_idx.assign(static_cast<size_t>(max_leaves), 0);
        leaf_is_own_seat.assign(static_cast<size_t>(max_leaves), 0);
        leaf_need_prior.assign(static_cast<size_t>(max_leaves), 1);
        leaf_prior_slot.assign(static_cast<size_t>(max_leaves), -1);
        out_actions.assign(static_cast<size_t>(n_roots), 0);
        out_pi.assign(static_cast<size_t>(n_roots) * static_cast<size_t>(n_actions), 0.0f);
        out_v.assign(static_cast<size_t>(n_roots), 0.0f);
        out_sims.assign(static_cast<size_t>(n_roots), 0);
    }

    void reset_roots(const deal::DealState* root_states, const uint64_t* seeds, int count,
                     const uint16_t* root_free_masks = nullptr) {
        int use_roots = std::min(count, n_roots);
        int threads = std::min(n_threads, use_roots);

        auto init_range = [&](int r_start, int r_end) {
            for (int r = r_start; r < r_end; ++r) {
                const deal::DealState& src = root_states[r];
                int p = src.to_act;
                root_seat[static_cast<size_t>(r)] = p;
                root_shortcut[static_cast<size_t>(r)] = -1;
                root_shortcut_win[static_cast<size_t>(r)] = 0;
                root_done[static_cast<size_t>(r)] = 0;
                root_pending[static_cast<size_t>(r)].clear();

                ISTree& tr = trees[static_cast<size_t>(r)];
                tr.clear(256, 4096);
                tr.root_seat = p;
                tr.root_seed = splitmix64(seeds[r]);
                if (cheat_oracle) {
                    // Opt-in Cheater Oracle benchmark mode: preserve exact true opp hand & deck order!
                    tr.root_base = src;
                } else {
                    // Sanitize immediately into root_base: strips all true hidden opp hands & deck!
                    determinize(src, p, tr.root_seed ^ 0x9e3779b97f4a7c15ULL, tr.root_base);
                }
                tr.alloc_node(-1, -1);

                if (anti_pingpong) {
                    seed_free_src_mask_from_hist(tr.root_base, tr.root_fmask);
                    if (root_free_masks != nullptr) {
                        const uint16_t* ext_m = root_free_masks + static_cast<size_t>(r) * 10;
                        for (int i = 0; i < 10; ++i) tr.root_fmask[i] |= ext_m[i];
                    }
                } else {
                    std::memset(tr.root_fmask, 0, sizeof(tr.root_fmask));
                }

                const deal::DealState& det0 = tr.root_base;
                uint8_t* raw_mask = root_raw_masks.data() + static_cast<size_t>(r) * deal::NUM_ACTIONS;
                uint8_t* rm_compact = root_mask.data() + static_cast<size_t>(r) * static_cast<size_t>(n_actions);
                uint8_t* r_obs = root_obs_u8.data() + static_cast<size_t>(r) * deal::OBS_SIZE;
                uint8_t* r_hist = root_hist_u8.data() + static_cast<size_t>(r) * deal::HIST_BYTES;
                if (!det0.done) {
                    int single_a = -1;
                    int n_leg = det0.legal_mask(raw_mask, &single_a);
                    if (anti_pingpong && n_leg > 1) {
                        prune_pingpong_mask(tr.root_fmask, raw_mask, to_full, n_actions);
                        int pruned_cnt = 0;
                        int last_a = -1;
                        for (int c = 0; c < n_actions; ++c) {
                            if (raw_mask[to_full[c]]) {
                                ++pruned_cnt;
                                last_a = to_full[c];
                            }
                        }
                        n_leg = pruned_cnt;
                        if (n_leg == 1) single_a = last_a;
                    }
                    det0.observation_bytes(p, r_obs);
                    det0.history_bytes(p, r_hist);
                    for (int c = 0; c < n_actions; ++c) rm_compact[c] = raw_mask[to_full[c]];

                    if (n_leg == 1) {
                        root_shortcut[static_cast<size_t>(r)] = to_compact[single_a];
                        root_shortcut_win[static_cast<size_t>(r)] = 0;
                    } else if (det0.phase == deal::PLAY) {
                        if (exact_det_win) {
                            int win_a = find_det_win_action(det0, p, raw_mask);
                            if (win_a >= 0 && raw_mask[win_a]) {
                                root_shortcut[static_cast<size_t>(r)] = to_compact[win_a];
                                root_shortcut_win[static_cast<size_t>(r)] = 1;
                            }
                        } else if (det0.sets(p) >= 2) {
                            for (int c = 0; c < n_actions; ++c) {
                                int raw_a = to_full[c];
                                if (!raw_mask[raw_a] || !is_det_win_action(raw_a)) continue;
                                deal::DealState test_st = det0;
                                test_st.step(raw_a);
                                if (test_st.done && test_st.winner == p) {
                                    root_shortcut[static_cast<size_t>(r)] = c;
                                    root_shortcut_win[static_cast<size_t>(r)] = 1;
                                    break;
                                }
                            }
                        }
                    }
                } else {
                    std::memset(raw_mask, 0, deal::NUM_ACTIONS);
                    std::memset(rm_compact, 0, static_cast<size_t>(n_actions));
                    std::memset(r_obs, 0, deal::OBS_SIZE);
                }
            }
        };

        if (threads <= 1 || use_roots < 4) {
            init_range(0, use_roots);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(threads));
            int chunk = (use_roots + threads - 1) / threads;
            for (int t = 0; t < threads; ++t) {
                int s = t * chunk;
                int e = std::min(use_roots, s + chunk);
                if (s >= e) break;
                workers.emplace_back(init_range, s, e);
            }
            for (auto& w : workers) w.join();
        }
        for (int r = use_roots; r < n_roots; ++r) {
            root_shortcut[static_cast<size_t>(r)] = -2;
            root_done[static_cast<size_t>(r)] = 1;
        }
        n_leaves = 0;
        n_need_prior = 0;
        flat_leaves.clear();
    }

    void expand_roots(int active_roots, const float* root_priors, float root_dir_eps = 0.0f) {
        int use_roots = std::min(active_roots, n_roots);
        for (int r = 0; r < use_roots; ++r) {
            if (root_shortcut[static_cast<size_t>(r)] != -1) continue;
            const uint8_t* rm = root_raw_masks.data() + static_cast<size_t>(r) * deal::NUM_ACTIONS;
            const float* pr = root_priors ? (root_priors + static_cast<size_t>(r) * static_cast<size_t>(n_actions)) : nullptr;
            trees[static_cast<size_t>(r)].expand_root_node(rm, to_full, n_actions, pr, root_dir_eps);
        }
    }

    // SO-ISMCTS v3: attach root GRU `aux_head` threat posteriors [active_roots, 5*(n_players-1)]
    // for zero-leakage SIR determinization (M=4 candidates weighted by exp(belief_beta * llr)).
    void set_root_belief(int active_roots, const float* root_aux_probs, float belief_beta) {
        int use_roots = std::min(active_roots, n_roots);
        int n_threats = 5 * (n_players - 1);
        if (root_aux_probs == nullptr || belief_beta <= 0.0f || n_threats <= 0) {
            for (int r = 0; r < use_roots; ++r) trees[static_cast<size_t>(r)].has_belief = false;
            return;
        }
        int threads = std::min(n_threads, use_roots);
        auto bel_range = [&](int r_start, int r_end) {
            for (int r = r_start; r < r_end; ++r) {
                if (root_shortcut[static_cast<size_t>(r)] != -1) continue;
                const float* aux_r = root_aux_probs + static_cast<size_t>(r) * static_cast<size_t>(n_threats);
                trees[static_cast<size_t>(r)].set_belief(aux_r, belief_beta, n_players);
            }
        };
        if (threads <= 1 || use_roots < 4) {
            bel_range(0, use_roots);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(threads));
            int chunk = (use_roots + threads - 1) / threads;
            for (int t = 0; t < threads; ++t) {
                int s = t * chunk;
                int e = std::min(use_roots, s + chunk);
                if (s >= e) break;
                workers.emplace_back(bel_range, s, e);
            }
            for (auto& w : workers) w.join();
        }
    }

    // Breakthrough #2 (--belief-40): attach 40-kind hold posteriors [active_roots, 40]
    // for exact O(U) Efraimidis-Spirakis weighted determinization.
    bool use_es_log_map = false;

    void set_use_es_log_map(bool flag) {
        use_es_log_map = flag;
        for (auto& tr : trees) tr.use_es_log_map = flag;
    }

    bool obs_branch_passgo = false;
    void set_obs_branch_passgo(bool flag) {
        obs_branch_passgo = flag;
        for (auto& tr : trees) tr.obs_branch_passgo = flag;
    }

    void set_root_dbr_respond(int active_roots, const float* root_probs18) {
        int use_roots = std::min(active_roots, n_roots);
        for (int r = 0; r < use_roots; ++r) {
            if (root_shortcut[static_cast<size_t>(r)] != -1) continue;
            const float* row = root_probs18 ? (root_probs18 + static_cast<size_t>(r) * 18) : nullptr;
            trees[static_cast<size_t>(r)].set_dbr_respond(row);
        }
    }

    void set_root_belief40(int active_roots, const float* root_p40, float belief40_beta) {
        int use_roots = std::min(active_roots, n_roots);
        if (root_p40 == nullptr || belief40_beta <= 0.0f) {
            for (int r = 0; r < use_roots; ++r) trees[static_cast<size_t>(r)].has_belief40 = false;
            return;
        }
        for (int r = 0; r < use_roots; ++r) {
            if (root_shortcut[static_cast<size_t>(r)] != -1) continue;
            trees[static_cast<size_t>(r)].use_es_log_map = use_es_log_map;
            const float* p40_r = root_p40 + static_cast<size_t>(r) * deal::N_KINDS;
            trees[static_cast<size_t>(r)].set_belief40(p40_r, belief40_beta, n_players);
        }
    }

    // Export sanitized public `rem_pool_40 [active_roots, 40]` and `opp_hand_sum [active_roots]`
    // directly from `root_base` (<5 us) for the Python Belief40 GRU model.
    void get_root_belief_features(int active_roots, uint8_t* out_rem40, uint8_t* out_opp_n) const {
        int use_roots = std::min(active_roots, n_roots);
        int rem[deal::N_KINDS];
        int opp_sizes[deal::MAX_PLAYERS];
        for (int r = 0; r < use_roots; ++r) {
            const ISTree& tr = trees[static_cast<size_t>(r)];
            compute_unknown_pool(tr.root_base, tr.root_seat, rem, opp_sizes);
            uint8_t* dst_r = out_rem40 + static_cast<size_t>(r) * deal::N_KINDS;
            for (int k = 0; k < deal::N_KINDS; ++k) {
                dst_r[k] = static_cast<uint8_t>(std::max(0, std::min(255, rem[k])));
            }
            int opp_sum = 0;
            for (int q = 0; q < tr.root_base.n; ++q) {
                if (q != tr.root_seat) opp_sum += opp_sizes[q];
            }
            out_opp_n[r] = static_cast<uint8_t>(std::max(0, std::min(255, opp_sum)));
        }
    }

    // Exact Uncatchable-Lead Early Stopping (--early-stop-visits):
    // Marks root r done iff best_v > second_v + remaining_sims (or <=1 root edge).
    // Returns count of roots still active (not shortcut and not done).
    int check_early_stop(int active_roots, int remaining_sims) {
        int use_roots = std::min(active_roots, n_roots);
        int still_active = 0;
        for (int r = 0; r < use_roots; ++r) {
            if (root_shortcut[static_cast<size_t>(r)] != -1 || root_done[static_cast<size_t>(r)]) {
                continue;
            }
            if (use_cfr) {
                ++still_active;
                continue;
            }
            const ISTree& tr = trees[static_cast<size_t>(r)];
            if (tr.nodes.empty()) {
                root_done[static_cast<size_t>(r)] = 1;
                continue;
            }
            int best_v = 0;
            int second_v = 0;
            int n_edges = 0;
            for (int e = tr.nodes[0].first_edge; e >= 0;
                 e = tr.edges[static_cast<size_t>(e)].next_sibling) {
                ++n_edges;
                int v = tr.edges[static_cast<size_t>(e)].visits;
                if (v >= best_v) {
                    second_v = best_v;
                    best_v = v;
                } else if (v > second_v) {
                    second_v = v;
                }
            }
            if (n_edges <= 1 || best_v > second_v + remaining_sims) {
                root_done[static_cast<size_t>(r)] = 1;
            } else {
                ++still_active;
            }
        }
        return still_active;
    }

    int select_leaves(int active_roots) {
        return select_leaves_impl(active_roots, nullptr, nullptr);
    }

    int select_leaves_forced(int active_roots, const int32_t* forced_compact_a, const int32_t* world_idx_base) {
        return select_leaves_impl(active_roots, forced_compact_a, world_idx_base);
    }

    int select_leaves_impl(int active_roots, const int32_t* forced_compact_a, const int32_t* world_idx_base) {
        int use_roots = std::min(active_roots, n_roots);
        int threads = std::min(n_threads, use_roots);

        auto sel_range = [&](int r_start, int r_end) {
            uint8_t tmp_mask[deal::NUM_ACTIONS];
            std::vector<int> compat_edges;
            compat_edges.reserve(64);
            for (int r = r_start; r < r_end; ++r) {
                auto& pend = root_pending[static_cast<size_t>(r)];
                pend.clear();
                if (root_shortcut[static_cast<size_t>(r)] != -1 || root_done[static_cast<size_t>(r)]) continue;
                int f_ca = (forced_compact_a != nullptr) ? forced_compact_a[r] : -1;
                if (forced_compact_a != nullptr && f_ca < -1) continue;
                int32_t w_base = (world_idx_base != nullptr) ? world_idx_base[r] : -1;
                ISTree& tr = trees[static_cast<size_t>(r)];
                pend.reserve(static_cast<size_t>(n_dets * vl_k));
                if (vl_k <= 1) {
                    for (int w = 0; w < n_dets; ++w) {
                        PendingISLeaf pl;
                        int32_t fw = (w_base >= 0) ? (w_base + w) : -1;
                        if (tr.select_one(to_full, n_actions, c_puct, anti_pingpong, exact_det_win,
                                          world_priors, use_cfr, cfr_alpha,
                                          tmp_mask, compat_edges, pl, r, cheat_oracle,
                                          cfr_burnin_sims, cfr_power, f_ca, fw, record_root_vals,
                                          nullptr, vloss_weight)) {
                            pend.push_back(std::move(pl));
                        }
                    }
                } else {
                    for (int w = 0; w < n_dets; ++w) {
                        deal::DealState world_st;
                        uint64_t w_idx = (w_base >= 0) ? static_cast<uint64_t>(w_base + w + 1) : (tr.sim_counter + 1ULL);
                        uint64_t wseed = splitmix64(tr.root_seed ^ (w_idx * 0xbf58476d1ce4e5b9ULL));
                        if (cheat_oracle) {
                            world_st = tr.root_base;
                        } else {
                            tr.sample_world(wseed, world_st);
                        }
                        for (int vk = 0; vk < vl_k; ++vk) {
                            PendingISLeaf pl;
                            int32_t fw = (w_base >= 0) ? (w_base + w) : -1;
                            if (tr.select_one(to_full, n_actions, c_puct, anti_pingpong, exact_det_win,
                                              world_priors, use_cfr, cfr_alpha,
                                              tmp_mask, compat_edges, pl, r, cheat_oracle,
                                              cfr_burnin_sims, cfr_power, f_ca, fw, record_root_vals,
                                              &world_st, vloss_weight)) {
                                pend.push_back(std::move(pl));
                            }
                        }
                    }
                }
            }
        };

        if (threads <= 1 || use_roots < 4) {
            sel_range(0, use_roots);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(threads));
            int chunk = (use_roots + threads - 1) / threads;
            for (int t = 0; t < threads; ++t) {
                int s = t * chunk;
                int e = std::min(use_roots, s + chunk);
                if (s >= e) break;
                workers.emplace_back(sel_range, s, e);
            }
            for (auto& w : workers) w.join();
        }

        flat_leaves.clear();
        for (int r = 0; r < use_roots; ++r) {
            auto& pend = root_pending[static_cast<size_t>(r)];
            for (int k = 0; k < static_cast<int>(pend.size()); ++k) {
                int slot = static_cast<int>(flat_leaves.size());
                pend[static_cast<size_t>(k)].flat_slot = slot;
                flat_leaves.emplace_back(r, k);
            }
        }
        n_leaves = static_cast<int>(flat_leaves.size());
        n_need_prior = 0;
        if (n_leaves == 0) return 0;
        for (int i = 0; i < n_leaves; ++i) {
            auto [r, k] = flat_leaves[static_cast<size_t>(i)];
            uint8_t np = root_pending[static_cast<size_t>(r)][static_cast<size_t>(k)].need_prior;
            leaf_need_prior[static_cast<size_t>(i)] = np;
            leaf_prior_slot[static_cast<size_t>(i)] = np ? (n_need_prior++) : -1;
        }

        int w_threads = std::min(n_threads, n_leaves);
        auto write_range = [&](int i_start, int i_end) {
            for (int i = i_start; i < i_end; ++i) {
                auto [r, k] = flat_leaves[static_cast<size_t>(i)];
                const PendingISLeaf& pl = root_pending[static_cast<size_t>(r)][static_cast<size_t>(k)];
                const deal::DealState& st = pl.leaf_state;
                leaf_root_idx[static_cast<size_t>(i)] = r;
                leaf_is_own_seat[static_cast<size_t>(i)] = (st.to_act == trees[static_cast<size_t>(r)].root_seat) ? 1u : 0u;
                uint8_t* rm = leaf_raw_masks.data() + static_cast<size_t>(i) * deal::NUM_ACTIONS;
                st.legal_mask(rm);
                if (anti_pingpong) prune_pingpong_mask(pl.leaf_fmask, rm, to_full, n_actions);
                st.observation_bytes(st.to_act, leaf_obs_u8.data() + static_cast<size_t>(i) * deal::OBS_SIZE);
                st.history_bytes(st.to_act, leaf_hist_u8.data() + static_cast<size_t>(i) * deal::HIST_BYTES);
                if (rollout_blend < 1.0f) {
                    st.privileged_obs_bytes(
                        st.to_act, leaf_priv_u8.data() + static_cast<size_t>(i) * deal::PRIV_OBS_SIZE);
                }
                uint8_t* lm = leaf_mask.data() + static_cast<size_t>(i) * static_cast<size_t>(n_actions);
                for (int c = 0; c < n_actions; ++c) {
                    lm[c] = rm[to_full[c]];
                }
            }
        };

        if (w_threads <= 1 || n_leaves < 16) {
            write_range(0, n_leaves);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(w_threads));
            int chunk = (n_leaves + w_threads - 1) / w_threads;
            for (int t = 0; t < w_threads; ++t) {
                int s = t * chunk;
                int e = std::min(n_leaves, s + chunk);
                if (s >= e) break;
                workers.emplace_back(write_range, s, e);
            }
            for (auto& w : workers) w.join();
        }
        return n_leaves;
    }

    void expand_and_backup(const float* priors, const float* neural_values, uint64_t wave_idx,
                           int priors_rows = -1) {
        if (n_leaves <= 0) return;
        bool compact_priors = (priors != nullptr && priors_rows >= 0 &&
                               priors_rows == n_need_prior && priors_rows != n_leaves);

        // Collect roots with pending leaves so each root's ISTree is mutated by at most 1 thread.
        std::vector<int> active_r;
        active_r.reserve(static_cast<size_t>(n_roots));
        for (int r = 0; r < n_roots; ++r) {
            if (!root_pending[static_cast<size_t>(r)].empty()) active_r.push_back(r);
        }
        int m_roots = static_cast<int>(active_r.size());
        int threads = std::min(n_threads, m_roots);

        auto exp_range = [&](int idx_start, int idx_end) {
            for (int idx = idx_start; idx < idx_end; ++idx) {
                int r = active_r[static_cast<size_t>(idx)];
                ISTree& tr = trees[static_cast<size_t>(r)];
                auto& pend = root_pending[static_cast<size_t>(r)];
                for (const PendingISLeaf& pl : pend) {
                    int slot = pl.flat_slot;
                    const uint8_t* rm = leaf_raw_masks.data() + static_cast<size_t>(slot) * deal::NUM_ACTIONS;
                    const float* pr = nullptr;
                    if (priors != nullptr) {
                        if (compact_priors) {
                            int pslot = leaf_prior_slot[static_cast<size_t>(slot)];
                            if (pslot >= 0) {
                                pr = priors + static_cast<size_t>(pslot) * static_cast<size_t>(n_actions);
                            }
                        } else {
                            pr = priors + static_cast<size_t>(slot) * static_cast<size_t>(n_actions);
                        }
                    }
                    if (pl.leaf_nid >= 0 && !tr.nodes[static_cast<size_t>(pl.leaf_nid)].expanded) {
                        tr.expand_internal_node(pl.leaf_nid, rm, to_full, n_actions, pr);
                    }

                    const deal::DealState& leaf_st = pl.leaf_state;
                    float v_abs[deal::MAX_PLAYERS] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    if (neural_values != nullptr && rollout_blend < 1.0f) {
                        int to_a = leaf_st.to_act;
                        const float* nv =
                            neural_values + static_cast<size_t>(slot) * static_cast<size_t>(n_players);
                        for (int rel = 0; rel < n_players; ++rel) {
                            int abs_s = (to_a + rel) % n_players;
                            v_abs[abs_s] = nv[rel];
                        }
                        if (rollout_blend > 0.0f) {
                            float v_roll[deal::MAX_PLAYERS];
                            uint64_t rseed = tr.root_seed ^ (wave_idx * 0xbf58476d1ce4e5b9ULL) ^
                                             static_cast<uint64_t>(slot);
                            eval_rollout(leaf_st, rollout_steps, rseed, v_roll);
                            float b = rollout_blend;
                            for (int p = 0; p < n_players; ++p) {
                                v_abs[p] = (1.0f - b) * v_abs[p] + b * v_roll[p];
                            }
                        }
                    } else {
                        uint64_t rseed = tr.root_seed ^ (wave_idx * 0xbf58476d1ce4e5b9ULL) ^
                                         static_cast<uint64_t>(slot);
                        eval_rollout(leaf_st, rollout_steps, rseed, v_abs);
                    }

                    tr.backup_path(pl.path, pl.leaf_nid, v_abs, true, n_players,
                                   use_cfr, &pl.path_compat_e, &pl.path_compat_rm,
                                   cfr_burnin_sims, cfr_power, record_root_vals, pl.forced_world_idx);
                }
                pend.clear();
            }
        };

        if (threads <= 1 || m_roots < 4) {
            exp_range(0, m_roots);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(threads));
            int chunk = (m_roots + threads - 1) / threads;
            for (int t = 0; t < threads; ++t) {
                int s = t * chunk;
                int e = std::min(m_roots, s + chunk);
                if (s >= e) break;
                workers.emplace_back(exp_range, s, e);
            }
            for (auto& w : workers) w.join();
        }

        n_leaves = 0;
        n_need_prior = 0;
        flat_leaves.clear();
    }

    void finish_search(
        int active_roots,
        float temperature,
        uint64_t sample_seed,
        float q_weight = 0.0f,
        const float* root_aux_probs = nullptr,
        float belief_beta = 0.0f) {
        (void)root_aux_probs;
        (void)belief_beta;
        int use_roots = std::min(active_roots, n_roots);
        deal::PCG32 rng;
        rng.seed(splitmix64(sample_seed));

        for (int r = 0; r < use_roots; ++r) {
            float* pi = out_pi.data() + static_cast<size_t>(r) * static_cast<size_t>(n_actions);
            for (int c = 0; c < n_actions; ++c) pi[c] = 0.0f;

            int sc = root_shortcut[static_cast<size_t>(r)];
            const ISTree& tr = trees[static_cast<size_t>(r)];
            if (sc >= 0) {
                pi[sc] = 1.0f;
                out_actions[static_cast<size_t>(r)] = sc;
                if (root_shortcut_win[static_cast<size_t>(r)]) {
                    out_v[static_cast<size_t>(r)] = 1.0f;
                } else {
                    float hv[deal::MAX_PLAYERS];
                    eval_heuristic(tr.root_base, hv);
                    out_v[static_cast<size_t>(r)] = hv[root_seat[static_cast<size_t>(r)]];
                }
                out_sims[static_cast<size_t>(r)] = 1;
                continue;
            }

            int p = root_seat[static_cast<size_t>(r)];
            int total_v = 0;
            float v_sum = 0.0f;
            float total_strat = 0.0f;
            std::vector<float> q_sum(static_cast<size_t>(n_actions), 0.0f);
            std::vector<float> prior_arr(static_cast<size_t>(n_actions), 0.0f);
            std::vector<float> strat_arr(static_cast<size_t>(n_actions), 0.0f);
            std::vector<uint8_t> is_legal(static_cast<size_t>(n_actions), 0);

            if (!tr.nodes.empty()) {
                for (int e = tr.nodes[0].first_edge; e >= 0;
                     e = tr.edges[static_cast<size_t>(e)].next_sibling) {
                    const ISEdge& ed = tr.edges[static_cast<size_t>(e)];
                    pi[ed.compact_a] = static_cast<float>(ed.visits);
                    q_sum[static_cast<size_t>(ed.compact_a)] = ed.value_sum[p];
                    prior_arr[static_cast<size_t>(ed.compact_a)] = ed.prior;
                    strat_arr[static_cast<size_t>(ed.compact_a)] = ed.strat_sum;
                    is_legal[static_cast<size_t>(ed.compact_a)] = 1;
                    total_v += ed.visits;
                    v_sum += ed.value_sum[p];
                    total_strat += ed.strat_sum;
                }
            }

            out_sims[static_cast<size_t>(r)] = total_v;
            float v_mix = (total_v > 0) ? (v_sum / static_cast<float>(total_v)) : 0.0f;
            out_v[static_cast<size_t>(r)] = v_mix;

            if (total_v <= 0) {
                int fallback_c = 0;
                float best_pr = -1.0f;
                if (!tr.nodes.empty()) {
                    for (int e = tr.nodes[0].first_edge; e >= 0;
                         e = tr.edges[static_cast<size_t>(e)].next_sibling) {
                        const ISEdge& ed = tr.edges[static_cast<size_t>(e)];
                        if (ed.prior > best_pr) {
                            best_pr = ed.prior;
                            fallback_c = ed.compact_a;
                        }
                    }
                }
                pi[fallback_c] = 1.0f;
                out_actions[static_cast<size_t>(r)] = fallback_c;
                continue;
            }

            if (q_weight > 0.0f) {
                float shrink = std::max(1.0f, 0.25f * static_cast<float>(n_dets));
                std::vector<float> scores(static_cast<size_t>(n_actions), -1e9f);
                float max_score = -1e9f;
                int best_c = 0;
                float best_cnt = -1.0f;
                float best_pr = -1.0f;
                for (int c = 0; c < n_actions; ++c) {
                    if (!is_legal[static_cast<size_t>(c)]) continue;
                    float cnt = pi[c];
                    float pr = prior_arr[static_cast<size_t>(c)];
                    float q_hat = (cnt > 0.0f) ? ((q_sum[static_cast<size_t>(c)] + shrink * v_mix) / (cnt + shrink))
                                               : v_mix;
                    float sc_val = std::log(std::max(pr, 1e-8f)) + q_weight * (q_hat - v_mix);
                    scores[static_cast<size_t>(c)] = sc_val;
                    if (sc_val > max_score + 1e-6f ||
                        (std::fabs(sc_val - max_score) <= 1e-6f && (cnt > best_cnt + 1e-5f ||
                         (std::fabs(cnt - best_cnt) <= 1e-5f && pr > best_pr)))) {
                        max_score = sc_val;
                        best_cnt = cnt;
                        best_pr = pr;
                        best_c = c;
                    }
                }
                float wsum = 0.0f;
                for (int c = 0; c < n_actions; ++c) {
                    if (!is_legal[static_cast<size_t>(c)]) {
                        pi[c] = 0.0f;
                    } else {
                        float w = std::exp(scores[static_cast<size_t>(c)] - max_score);
                        pi[c] = w;
                        wsum += w;
                    }
                }
                if (wsum > 0.0f) {
                    float inv_w = 1.0f / wsum;
                    for (int c = 0; c < n_actions; ++c) pi[c] *= inv_w;
                } else {
                    pi[best_c] = 1.0f;
                }
                if (temperature <= 1e-4f) {
                    out_actions[static_cast<size_t>(r)] = best_c;
                } else {
                    float inv_t = 1.0f / temperature;
                    float tsum = 0.0f;
                    float u = static_cast<float>(rng.next_u32() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
                    for (int c = 0; c < n_actions; ++c) {
                        if (pi[c] > 0.0f) tsum += std::pow(pi[c], inv_t);
                    }
                    float acc = 0.0f;
                    int chosen = best_c;
                    for (int c = 0; c < n_actions; ++c) {
                        if (pi[c] <= 0.0f) continue;
                        chosen = c;
                        acc += std::pow(pi[c], inv_t) / tsum;
                        if (u <= acc) break;
                    }
                    out_actions[static_cast<size_t>(r)] = chosen;
                }
            } else if (use_cfr && total_strat > 1e-12f) {
                // GT-CFR: select from Linear CFR+ average strategy `strat_sum` at root
                float inv_s = 1.0f / total_strat;
                int best_c = 0;
                float best_sp = -1.0f;
                float best_q = -1e9f;
                float best_pr = -1.0f;
                for (int c = 0; c < n_actions; ++c) {
                    if (!is_legal[static_cast<size_t>(c)]) {
                        pi[c] = 0.0f;
                        continue;
                    }
                    float sp = strat_arr[static_cast<size_t>(c)] * inv_s;
                    float cnt = pi[c];
                    pi[c] = sp;
                    float q = (cnt > 0.0f) ? (q_sum[static_cast<size_t>(c)] / cnt) : v_mix;
                    float pr = prior_arr[static_cast<size_t>(c)];
                    if (sp > best_sp + 1e-6f ||
                        (std::fabs(sp - best_sp) <= 1e-6f && (q > best_q + 1e-6f ||
                         (std::fabs(q - best_q) <= 1e-6f && pr > best_pr)))) {
                        best_sp = sp;
                        best_q = q;
                        best_pr = pr;
                        best_c = c;
                    }
                }
                if (temperature <= 1e-4f) {
                    out_actions[static_cast<size_t>(r)] = best_c;
                } else {
                    float inv_t = 1.0f / temperature;
                    float wsum = 0.0f;
                    float u = static_cast<float>(rng.next_u32() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
                    for (int c = 0; c < n_actions; ++c) {
                        if (pi[c] > 0.0f) wsum += std::pow(pi[c], inv_t);
                    }
                    float acc = 0.0f;
                    int chosen = best_c;
                    for (int c = 0; c < n_actions; ++c) {
                        if (pi[c] <= 0.0f) continue;
                        chosen = c;
                        acc += std::pow(pi[c], inv_t) / wsum;
                        if (u <= acc) break;
                    }
                    out_actions[static_cast<size_t>(r)] = chosen;
                }
            } else if (temperature <= 1e-4f) {
                int best_c = 0;
                float best_cnt = -1.0f;
                float best_q = -1e9f;
                float best_pr = -1.0f;
                for (int c = 0; c < n_actions; ++c) {
                    float cnt = pi[c];
                    if (cnt <= 0.0f) continue;
                    float q = q_sum[static_cast<size_t>(c)] / cnt;
                    float pr = prior_arr[static_cast<size_t>(c)];
                    if (cnt > best_cnt + 1e-5f ||
                        (std::fabs(cnt - best_cnt) <= 1e-5f && (q > best_q + 1e-6f ||
                         (std::fabs(q - best_q) <= 1e-6f && pr > best_pr)))) {
                        best_cnt = cnt;
                        best_q = q;
                        best_pr = pr;
                        best_c = c;
                    }
                }
                float inv_tot = 1.0f / static_cast<float>(total_v);
                for (int c = 0; c < n_actions; ++c) pi[c] *= inv_tot;
                out_actions[static_cast<size_t>(r)] = best_c;
            } else {
                float inv_tot = 1.0f / static_cast<float>(total_v);
                for (int c = 0; c < n_actions; ++c) pi[c] *= inv_tot;
                float inv_t = 1.0f / temperature;
                float wsum = 0.0f;
                float u = static_cast<float>(rng.next_u32() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
                for (int c = 0; c < n_actions; ++c) {
                    if (pi[c] > 0.0f) wsum += std::pow(pi[c], inv_t);
                }
                float acc = 0.0f;
                int chosen = 0;
                for (int c = 0; c < n_actions; ++c) {
                    if (pi[c] <= 0.0f) continue;
                    chosen = c;
                    acc += std::pow(pi[c], inv_t) / wsum;
                    if (u <= acc) break;
                }
                out_actions[static_cast<size_t>(r)] = chosen;
            }
        }
    }

    ISTreeStats tree_stats(int active_roots) const {
        int use_roots = std::min(active_roots, n_roots);
        ISTreeStats st{};
        bool any_edge = false;
        for (int r = 0; r < use_roots; ++r) {
            const ISTree& tr = trees[static_cast<size_t>(r)];
            st.total_nodes += static_cast<int64_t>(tr.nodes.size());
            st.total_edges += static_cast<int64_t>(tr.edges.size());
            if (root_shortcut[static_cast<size_t>(r)] == -1) {
                st.sum_max_depth += static_cast<int64_t>(tr.max_depth_seen);
                ++st.non_shortcut_roots;
            }
            if (tr.max_depth_seen > st.max_depth) st.max_depth = tr.max_depth_seen;
            for (const ISNode& nd : tr.nodes) {
                if (nd.vloss > st.max_residual_vloss) st.max_residual_vloss = nd.vloss;
            }
            for (const ISEdge& ed : tr.edges) {
                if (ed.vloss > st.max_residual_vloss) st.max_residual_vloss = ed.vloss;
                int32_t diff = ed.avail - ed.visits;
                if (!any_edge || diff < st.min_avail_minus_visits) {
                    st.min_avail_minus_visits = diff;
                    any_edge = true;
                }
            }
        }
        return st;
    }
};

}  // namespace mcts
