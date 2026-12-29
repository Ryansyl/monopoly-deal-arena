// Pybind11 C++17 extension for Monopoly Deal v6.2 Information-Set MCTS (IS-MCTS).
// Exposes:
//   - DealCPP: single DealState with determinize_copy, conservation checks, and load_from_py_deal
//   - DealBatchCPP: vectorized multi-threaded C++ game runner (zero Python game overhead)
//   - MCTSForest: batched determinized PUCT IS-MCTS with zero-copy root/leaf obs & mask buffers
//   - Constants: OBS_SIZE, NUM_ACTIONS, N_KINDS, DECK_SIZE, PHASE_*, PTYPE_*

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

#include "mcts_core.hpp"
#include "committed_core.hpp"

namespace py = pybind11;

namespace {

inline void rebuild_state_caches(deal::DealState& st) {
    int nd = 0;
    for (int k = 0; k < deal::N_KINDS; ++k) nd += st.disc[k];
    st.n_disc = static_cast<uint8_t>(nd);
    for (int p = 0; p < st.n; ++p) {
        uint8_t has_b = 0;
        for (int col = 0; col < 20; ++col) {
            int tot = 0;
            for (int j = 0; j < 9; ++j) tot += st.tab[p][col * 9 + j];
            st.cache_tots[p][col] = static_cast<uint8_t>(tot);
            if (col >= 10 && tot > 0) has_b = 1;
        }
        st.cache_has_b[p] = has_b;
        st.cache_sets[p] = static_cast<int8_t>(st.count_sets(p));
    }
}

inline void copy_py_deal_to_state(const py::object& py_g, deal::DealState& st) {
    int n = py_g.attr("n").cast<int>();
    int max_turns = py_g.attr("max_turns").cast<int>();
    int wild_cap = py_g.attr("wild_cap").cast<int>();
    int min_plain = py_g.attr("min_plain").cast<int>();
    bool double_any = py_g.attr("double_any").cast<bool>();
    bool playmdeal_classic = py::hasattr(py_g, "playmdeal_classic")
                                 ? py_g.attr("playmdeal_classic").cast<bool>()
                                 : false;
    st.init_empty(n, 0, max_turns, wild_cap, min_plain == 0, double_any, playmdeal_classic);

    auto py_hand = py_g.attr("hand").cast<py::sequence>();
    auto py_bank = py_g.attr("bank").cast<py::sequence>();
    auto py_tab = py_g.attr("tab").cast<py::sequence>();
    auto py_house = py_g.attr("house").cast<py::sequence>();
    auto py_hotel = py_g.attr("hotel").cast<py::sequence>();
    auto py_loose = py_g.attr("loose").cast<py::sequence>();

    auto copy_u8 = [](const py::handle& obj, uint8_t* dst, int len) {
        if (py::isinstance<py::bytearray>(obj) || py::isinstance<py::bytes>(obj)) {
            py::buffer_info bi = py::cast<py::buffer>(obj).request();
            std::memcpy(dst, bi.ptr, static_cast<size_t>(std::min<py::ssize_t>(bi.size, len)));
        } else {
            auto seq = py::cast<py::sequence>(obj);
            for (int i = 0; i < len; ++i) dst[i] = static_cast<uint8_t>(seq[i].cast<int>());
        }
    };

    for (int p = 0; p < n; ++p) {
        copy_u8(py_hand[p], st.hand[p], deal::N_KINDS);
        copy_u8(py_bank[p], st.bank[p], deal::N_KINDS);
        copy_u8(py_tab[p], st.tab[p], 2 * deal::N_SLOTS);
        copy_u8(py_house[p], st.house[p], 20);
        copy_u8(py_hotel[p], st.hotel[p], 20);
        copy_u8(py_loose[p], st.loose[p], 2);
    }

    auto py_deck = py_g.attr("deck").cast<py::sequence>();
    int dlen = static_cast<int>(py::len(py_deck));
    st.deck_len = static_cast<uint8_t>(dlen);
    for (int i = 0; i < dlen; ++i) {
        st.deck[i] = static_cast<uint8_t>(py_deck[i].cast<int>());
    }
    copy_u8(py_g.attr("disc"), st.disc, deal::N_KINDS);

    st.turn = static_cast<uint8_t>(py_g.attr("turn").cast<int>());
    st.turn_count = static_cast<uint16_t>(py_g.attr("turn_count").cast<int>());
    st.plays = static_cast<uint8_t>(py_g.attr("plays").cast<int>());
    st.wild_left = static_cast<uint8_t>(py_g.attr("wild_left").cast<int>());
    st.phase = static_cast<uint8_t>(py_g.attr("phase").cast<int>());
    st.to_act = static_cast<uint8_t>(py_g.attr("to_act").cast<int>());
    st.done = py_g.attr("done").cast<bool>() ? 1 : 0;

    py::object win_obj = py_g.attr("winner");
    st.winner = win_obj.is_none() ? -1 : static_cast<int8_t>(win_obj.cast<int>());

    py::object ptype_obj = py_g.attr("ptype");
    st.ptype = ptype_obj.is_none() ? -1 : static_cast<int8_t>(ptype_obj.cast<int>());
    py::object actor_obj = py_g.attr("actor");
    st.actor = actor_obj.is_none() ? -1 : static_cast<int8_t>(actor_obj.cast<int>());
    py::object pt_obj = py_g.attr("pt");
    st.pt = pt_obj.is_none() ? -1 : static_cast<int8_t>(pt_obj.cast<int>());

    py::object parg_obj = py_g.attr("parg");
    if (parg_obj.is_none()) {
        st.parg0 = -1;
        st.parg1 = -1;
    } else if (py::isinstance<py::tuple>(parg_obj) || py::isinstance<py::list>(parg_obj)) {
        auto seq = parg_obj.cast<py::sequence>();
        st.parg0 = static_cast<int16_t>(seq[0].cast<int>());
        st.parg1 = (py::len(seq) > 1 && !seq[1].is_none()) ? static_cast<int16_t>(seq[1].cast<int>()) : -1;
    } else {
        st.parg0 = static_cast<int16_t>(parg_obj.cast<int>());
        st.parg1 = -1;
    }

    st.owed = static_cast<int16_t>(py_g.attr("owed").cast<int>());
    st.jsn_n = static_cast<uint8_t>(py_g.attr("jsn_n").cast<int>());

    py::object ft_obj = py_g.attr("f_target");
    if (ft_obj.is_none()) {
        st.f_target_p = -1;
        st.f_target_s = -1;
    } else {
        auto seq = ft_obj.cast<py::sequence>();
        st.f_target_p = static_cast<int8_t>(seq[0].cast<int>());
        st.f_target_s = static_cast<int16_t>(seq[1].cast<int>());
    }

    auto py_q = py_g.attr("queue").cast<py::sequence>();
    int qlen = static_cast<int>(py::len(py_q));
    st.q_len = static_cast<uint8_t>(qlen);
    for (int i = 0; i < qlen && i < deal::MAX_OPP; ++i) {
        auto item = py_q[i].cast<py::sequence>();
        st.q_tgt[i] = static_cast<uint8_t>(item[0].cast<int>());
        py::object qa = item[1];
        if (qa.is_none()) {
            st.q_arg0[i] = -1;
            st.q_arg1[i] = -1;
        } else if (py::isinstance<py::tuple>(qa) || py::isinstance<py::list>(qa)) {
            auto qseq = qa.cast<py::sequence>();
            st.q_arg0[i] = static_cast<int16_t>(qseq[0].cast<int>());
            st.q_arg1[i] = (py::len(qseq) > 1) ? static_cast<int16_t>(qseq[1].cast<int>()) : -1;
        } else {
            st.q_arg0[i] = static_cast<int16_t>(qa.cast<int>());
            st.q_arg1[i] = -1;
        }
    }

    rebuild_state_caches(st);
}

inline void count_all_kinds(const deal::DealState& st, int32_t out[deal::N_KINDS]) {
    for (int k = 0; k < deal::N_KINDS; ++k) out[k] = st.disc[k];
    for (int i = 0; i < st.deck_len; ++i) ++out[st.deck[i]];
    for (int p = 0; p < st.n; ++p) {
        for (int k = 0; k < deal::N_KINDS; ++k) {
            out[k] += st.hand[p][k] + st.bank[p][k];
        }
        for (int s = 0; s < deal::N_SLOTS; ++s) {
            int cnt = st.tab[p][s] + st.tab[p][90 + s];
            if (cnt) out[deal::slot_kind(s)] += cnt;
        }
        for (int col = 0; col < 20; ++col) {
            out[deal::HOUSE] += st.house[p][col];
            out[deal::HOTEL] += st.hotel[p][col];
        }
        if (st.playmdeal_classic) {
            out[deal::W_ANY] += st.loose[p][0];
        } else {
            out[deal::HOUSE] += st.loose[p][0];
            out[deal::HOTEL] += st.loose[p][1];
        }
    }
}

inline bool state_has_one_step_win(const deal::DealState& st, int seat) {
    if (st.done || st.to_act != seat || st.phase != deal::PLAY || st.sets(seat) < 2) return false;
    uint8_t mask[deal::NUM_ACTIONS];
    st.legal_mask(mask);
    for (int a = deal::A_PROP; a < deal::A_PASSGO; ++a) {
        if (!mask[a]) continue;
        deal::DealState test = st;
        test.step(a);
        if (test.done && test.winner == seat) return true;
    }
    for (int a = deal::A_MOVEB; a < deal::A_PAYSLOTB; ++a) {
        if (!mask[a]) continue;
        deal::DealState test = st;
        test.step(a);
        if (test.done && test.winner == seat) return true;
    }
    if (st.playmdeal_classic) {
        for (int a = deal::A_ATTACH_HOMELESS; a < deal::A_RELEASE_WANY; ++a) {
            if (!mask[a]) continue;
            deal::DealState test = st;
            test.step(a);
            if (test.done && test.winner == seat) return true;
        }
    }
    return false;
}

}  // namespace

struct DealCPP {
    deal::DealState st;

    DealCPP(int n = 4, uint64_t seed = 0, int max_turns = 200, int wild_cap = -1,
            bool all_wild_sets = false, bool double_any_rent = true,
            bool playmdeal_classic = false) {
        st.reset(n, seed, max_turns, wild_cap, all_wild_sets, double_any_rent, playmdeal_classic);
    }

    void reset(uint64_t seed) {
        st.reset(st.n, seed, st.max_turns, st.wild_cap, st.min_plain == 0, st.double_any != 0,
                 st.playmdeal_classic != 0);
    }

    void step(int raw_a) { st.step(raw_a); }

    void load_from_py_deal(const py::object& py_g) { copy_py_deal_to_state(py_g, st); }

    DealCPP clone() const {
        DealCPP c;
        c.st = st;
        return c;
    }

    py::tuple determinize_copy(int acting_seat, uint64_t seed) const {
        DealCPP out;
        bool ok = mcts::determinize(st, acting_seat, seed, out.st);
        return py::make_tuple(ok, out);
    }

    py::tuple determinize_weighted40_copy(
        int acting_seat,
        uint64_t seed,
        py::array_t<float, py::array::c_style | py::array::forcecast> w_kind) const {
        if (w_kind.size() != deal::N_KINDS) {
            throw std::invalid_argument("w_kind must have length 40");
        }
        DealCPP out;
        bool ok = mcts::determinize_weighted40(st, acting_seat, seed, w_kind.data(), out.st);
        return py::make_tuple(ok, out);
    }

    py::array_t<uint8_t> legal_mask() const {
        py::array_t<uint8_t> arr(deal::NUM_ACTIONS);
        st.legal_mask(arr.mutable_data());
        return arr;
    }

    py::array_t<uint8_t> observation_bytes(int seat) const {
        py::array_t<uint8_t> arr(deal::OBS_SIZE);
        st.observation_bytes(seat, arr.mutable_data());
        return arr;
    }

    py::array_t<uint8_t> history_bytes(int seat) const {
        py::array_t<uint8_t> arr(deal::HIST_BYTES);
        st.history_bytes(seat, arr.mutable_data());
        return arr;
    }

    py::array_t<float> returns() const {
        py::array_t<float> arr(st.n);
        float tmp[deal::MAX_PLAYERS];
        st.returns_f32(tmp);
        std::memcpy(arr.mutable_data(), tmp, static_cast<size_t>(st.n) * sizeof(float));
        return arr;
    }

    py::array_t<float> eval_heuristic() const {
        py::array_t<float> arr(st.n);
        float tmp[deal::MAX_PLAYERS];
        mcts::eval_heuristic(st, tmp);
        std::memcpy(arr.mutable_data(), tmp, static_cast<size_t>(st.n) * sizeof(float));
        return arr;
    }

    py::array_t<int32_t> kind_counts() const {
        py::array_t<int32_t> arr(deal::N_KINDS);
        count_all_kinds(st, arr.mutable_data());
        return arr;
    }

    int total_cards() const {
        int32_t cnts[deal::N_KINDS];
        count_all_kinds(st, cnts);
        int tot = 0;
        for (int k = 0; k < deal::N_KINDS; ++k) tot += cnts[k];
        return tot;
    }

    py::array_t<uint8_t> hand_counts(int seat) const {
        py::array_t<uint8_t> arr(deal::N_KINDS);
        std::memcpy(arr.mutable_data(), st.hand[seat], deal::N_KINDS);
        return arr;
    }

    int hand_sum(int seat) const { return st.hand_sum(seat); }
    int sets(int seat) const { return st.sets(seat); }
    int bank_total(int seat) const {
        int tot = 0;
        for (int k = 0; k < deal::N_KINDS; ++k) tot += st.bank[seat][k] * deal::VALUE[k];
        return tot;
    }
    bool has_one_step_win(int seat) const { return state_has_one_step_win(st, seat); }
    bool can_win_det(int seat) const { return mcts::can_win_det(st, seat); }
    int find_det_win_action(int seat) const { return mcts::find_det_win_action(st, seat); }
    bool action_is_immediate_win(int raw_a) const {
        if (st.done) return false;
        deal::DealState tmp = st;
        int p = st.to_act;
        tmp.step(raw_a);
        return tmp.done && tmp.winner == p;
    }
    int fast_rollout_action(uint64_t seed) const {
        uint8_t mask[deal::NUM_ACTIONS];
        int single_a = -1;
        int n_leg = st.legal_mask(mask, &single_a);
        if (n_leg == 1) return single_a;
        deal::PCG32 rng;
        rng.seed(mcts::splitmix64(seed));
        return mcts::fast_rollout_action(st, mask, rng);
    }
    std::string check_invariants() const {
        char buf[512];
        buf[0] = '\0';
        st.check_invariants(buf, static_cast<int>(sizeof(buf)));
        return std::string(buf);
    }
};

struct DealBatchCPP {
    int n_envs;
    int n_players;
    int n_actions;
    bool playmdeal_classic;
    int32_t to_full[deal::NUM_ACTIONS];
    int32_t to_compact[deal::NUM_ACTIONS];
    std::vector<deal::DealState> envs;
    std::vector<std::array<uint16_t, 10>> env_free_masks;

    DealBatchCPP(int n_envs_, int n_players_ = 4, uint64_t base_seed = 0,
                 int max_turns = 200, int wild_cap = -1, bool playmdeal_classic_ = false)
        : n_envs(n_envs_), n_players(n_players_), playmdeal_classic(playmdeal_classic_) {
        n_actions = deal::build_compact_map(n_players, to_full, to_compact, playmdeal_classic);
        envs.resize(static_cast<size_t>(n_envs));
        env_free_masks.assign(static_cast<size_t>(n_envs), std::array<uint16_t, 10>{});
        for (int i = 0; i < n_envs; ++i) {
            envs[static_cast<size_t>(i)].reset(
                n_players, mcts::splitmix64(base_seed + static_cast<uint64_t>(i)),
                max_turns, wild_cap, false, true, playmdeal_classic);
        }
    }

    void reset_env(int idx, uint64_t seed) {
        deal::DealState& st = envs[static_cast<size_t>(idx)];
        st.reset(n_players, seed, st.max_turns, st.wild_cap, st.min_plain == 0, st.double_any != 0,
                 playmdeal_classic);
        env_free_masks[static_cast<size_t>(idx)].fill(0);
    }

    void step_env_raw(int idx, int raw_a) {
        deal::DealState& st = envs[static_cast<size_t>(idx)];
        uint8_t pt = st.turn, pta = st.to_act, pph = st.phase, ppl = st.plays;
        uint8_t pbh = st.bank[pta][deal::HOUSE], pbt = st.bank[pta][deal::HOTEL];
        uint16_t prev_m[10];
        std::memcpy(prev_m, env_free_masks[static_cast<size_t>(idx)].data(), 10 * sizeof(uint16_t));
        st.step(raw_a);
        mcts::update_free_src_mask_after_step(
            pt, pta, pph, ppl, pbh, pbt, st, raw_a, prev_m,
            env_free_masks[static_cast<size_t>(idx)].data());
    }

    void step_env_compact(int idx, int compact_a) {
        step_env_raw(idx, to_full[compact_a]);
    }

    // Advance single-option decisions for all non-done envs (returns number of auto-steps)
    int auto_advance_all() {
        int steps = 0;
        uint8_t mask[deal::NUM_ACTIONS];
        for (int i = 0; i < n_envs; ++i) {
            deal::DealState& st = envs[static_cast<size_t>(i)];
            while (!st.done) {
                int single_a = -1;
                int n_leg = st.legal_mask(mask, &single_a);
                if (st.done || n_leg != 1) break;
                step_env_raw(i, single_a);
                ++steps;
            }
        }
        return steps;
    }

    // Gather observations & compact masks for a subset of env indices
    py::tuple gather_obs_mask(const std::vector<int>& indices) const {
        py::ssize_t m = static_cast<py::ssize_t>(indices.size());
        py::array_t<uint8_t> obs({m, static_cast<py::ssize_t>(deal::OBS_SIZE)});
        py::array_t<uint8_t> msk({m, static_cast<py::ssize_t>(n_actions)});
        uint8_t* op = obs.mutable_data();
        uint8_t* mp = msk.mutable_data();
        uint8_t raw_mask[deal::NUM_ACTIONS];
        for (py::ssize_t i = 0; i < m; ++i) {
            const deal::DealState& st = envs[static_cast<size_t>(indices[static_cast<size_t>(i)])];
            st.observation_bytes(st.to_act, op + i * deal::OBS_SIZE);
            st.legal_mask(raw_mask);
            uint8_t* dst_m = mp + i * n_actions;
            for (int c = 0; c < n_actions; ++c) dst_m[c] = raw_mask[to_full[c]];
        }
        return py::make_tuple(obs, msk);
    }

    // Gather observations, compact masks, & 64-byte public histories for a subset of env indices
    py::tuple gather_obs_mask_hist(const std::vector<int>& indices) const {
        py::ssize_t m = static_cast<py::ssize_t>(indices.size());
        py::array_t<uint8_t> obs({m, static_cast<py::ssize_t>(deal::OBS_SIZE)});
        py::array_t<uint8_t> msk({m, static_cast<py::ssize_t>(n_actions)});
        py::array_t<uint8_t> hist({m, static_cast<py::ssize_t>(deal::HIST_BYTES)});
        uint8_t* op = obs.mutable_data();
        uint8_t* mp = msk.mutable_data();
        uint8_t* hp = hist.mutable_data();
        uint8_t raw_mask[deal::NUM_ACTIONS];
        for (py::ssize_t i = 0; i < m; ++i) {
            const deal::DealState& st = envs[static_cast<size_t>(indices[static_cast<size_t>(i)])];
            st.observation_bytes(st.to_act, op + i * deal::OBS_SIZE);
            st.history_bytes(st.to_act, hp + i * deal::HIST_BYTES);
            st.legal_mask(raw_mask);
            uint8_t* dst_m = mp + i * n_actions;
            for (int c = 0; c < n_actions; ++c) dst_m[c] = raw_mask[to_full[c]];
        }
        return py::make_tuple(obs, msk, hist);
    }

    // Gather true acting-seat privileged observations [m, PRIV_OBS_SIZE] strictly for post-hoc
    // offline Privileged Critic (v_win) supervision in shard export (never passed to MCTS root!).
    py::array_t<uint8_t> gather_priv_obs(const std::vector<int>& indices) const {
        py::ssize_t m = static_cast<py::ssize_t>(indices.size());
        py::array_t<uint8_t> priv({m, static_cast<py::ssize_t>(deal::PRIV_OBS_SIZE)});
        uint8_t* pp = priv.mutable_data();
        for (py::ssize_t i = 0; i < m; ++i) {
            const deal::DealState& st = envs[static_cast<size_t>(indices[static_cast<size_t>(i)])];
            st.privileged_obs_bytes(st.to_act, pp + i * deal::PRIV_OBS_SIZE);
        }
        return priv;
    }

    py::array_t<uint8_t> done_flags() const {
        py::array_t<uint8_t> arr(n_envs);
        uint8_t* p = arr.mutable_data();
        for (int i = 0; i < n_envs; ++i) p[i] = envs[static_cast<size_t>(i)].done;
        return arr;
    }

    py::array_t<int8_t> winners() const {
        py::array_t<int8_t> arr(n_envs);
        int8_t* p = arr.mutable_data();
        for (int i = 0; i < n_envs; ++i) p[i] = envs[static_cast<size_t>(i)].winner;
        return arr;
    }

    py::array_t<int8_t> to_acts() const {
        py::array_t<int8_t> arr(n_envs);
        int8_t* p = arr.mutable_data();
        for (int i = 0; i < n_envs; ++i) p[i] = static_cast<int8_t>(envs[static_cast<size_t>(i)].to_act);
        return arr;
    }

    py::array_t<uint8_t> phases() const {
        py::array_t<uint8_t> arr(n_envs);
        uint8_t* p = arr.mutable_data();
        for (int i = 0; i < n_envs; ++i) p[i] = envs[static_cast<size_t>(i)].phase;
        return arr;
    }

    py::array_t<uint8_t> plays() const {
        py::array_t<uint8_t> arr(n_envs);
        uint8_t* p = arr.mutable_data();
        for (int i = 0; i < n_envs; ++i) p[i] = envs[static_cast<size_t>(i)].plays;
        return arr;
    }

    DealCPP clone_env(int env_i) const {
        if (env_i < 0 || env_i >= n_envs) throw std::out_of_range("env_i out of range");
        DealCPP out;
        out.st = envs[static_cast<size_t>(env_i)];
        return out;
    }

    py::array_t<int8_t> ptypes() const {
        py::array_t<int8_t> arr(n_envs);
        int8_t* p = arr.mutable_data();
        for (int i = 0; i < n_envs; ++i) p[i] = envs[static_cast<size_t>(i)].ptype;
        return arr;
    }

    py::array_t<int16_t> parg0s() const {
        py::array_t<int16_t> arr(n_envs);
        int16_t* p = arr.mutable_data();
        for (int i = 0; i < n_envs; ++i) p[i] = envs[static_cast<size_t>(i)].parg0;
        return arr;
    }

    bool env_has_one_step_win(int idx, int seat) const {
        return state_has_one_step_win(envs[static_cast<size_t>(idx)], seat);
    }

    bool env_action_is_win(int idx, int compact_a) const {
        const deal::DealState& st = envs[static_cast<size_t>(idx)];
        if (st.done) return false;
        deal::DealState tmp = st;
        int p = st.to_act;
        tmp.step(to_full[compact_a]);
        return tmp.done && tmp.winner == p;
    }

    int env_bank_total(int idx, int seat) const {
        const deal::DealState& st = envs[static_cast<size_t>(idx)];
        int tot = 0;
        for (int k = 0; k < deal::N_KINDS; ++k) tot += st.bank[seat][k] * deal::VALUE[k];
        return tot;
    }

    int env_jsn_legal(int idx) const {
        const deal::DealState& st = envs[static_cast<size_t>(idx)];
        if (st.phase != deal::RESPOND) return 0;
        uint8_t mask[deal::NUM_ACTIONS];
        st.legal_mask(mask);
        return mask[deal::A_JSN] ? 1 : 0;
    }

    // ---- Exp 2.1: Symmetric CRN Rollout Operator Bindings (zero mutation to MCTS/EPIMC!) ----
    py::array_t<uint16_t> turn_counts() const {
        py::array_t<uint16_t> arr(n_envs);
        uint16_t* p = arr.mutable_data();
        for (int i = 0; i < n_envs; ++i) p[i] = envs[static_cast<size_t>(i)].turn_count;
        return arr;
    }

    void load_crn_worlds_from_py_deal(
        const py::object& py_deal,
        const py::object& py_hist,
        int acting_seat,
        const std::vector<int>& root_actions,
        const std::vector<uint64_t>& seeds,
        const py::array_t<float, py::array::c_style | py::array::forcecast>& w40_arr,
        const py::array_t<int8_t, py::array::c_style | py::array::forcecast>& force_jsn_arr
    ) {
        const int M = static_cast<int>(root_actions.size());
        const int K = static_cast<int>(seeds.size());
        if (M <= 0 || K <= 0 || K * M > n_envs) {
            throw std::invalid_argument("load_crn_worlds_from_py_deal: K*M exceeds n_envs");
        }
        if (w40_arr.size() < deal::N_KINDS || force_jsn_arr.size() < K) {
            throw std::invalid_argument("load_crn_worlds_from_py_deal: w40/force_jsn size mismatch");
        }
        deal::DealState root_st;
        copy_py_deal_to_state(py_deal, root_st);
        if (!py_hist.is_none()) {
            auto buf = py_hist.attr("buf").cast<py::sequence>();
            for (int j = 0; j < deal::HIST_CAP; ++j) {
                auto e = buf[j].cast<py::sequence>();
                root_st.hist[j] = {
                    static_cast<uint8_t>(e[0].cast<int>()),
                    static_cast<uint8_t>(e[1].cast<int>()),
                    static_cast<uint8_t>(e[2].cast<int>()),
                    static_cast<uint8_t>(e[3].cast<int>()),
                };
            }
            root_st.hist_head = static_cast<uint8_t>(py_hist.attr("head").cast<int>());
            root_st.hist_len = static_cast<uint8_t>(py_hist.attr("length").cast<int>());
        }
        uint16_t root_fmask[10];
        mcts::seed_free_src_mask_from_hist(root_st, root_fmask);
        const float* w40_p = w40_arr.data();
        const int8_t* fj_p = force_jsn_arr.data();

        for (int k = 0; k < K; ++k) {
            deal::DealState w_st;
            committed::determinize_jsn_cond(root_st, acting_seat, seeds[static_cast<size_t>(k)], w40_p, int(fj_p[k]), w_st);
            for (int m = 0; m < M; ++m) {
                int idx = k * M + m;
                envs[static_cast<size_t>(idx)] = w_st;
                std::memcpy(env_free_masks[static_cast<size_t>(idx)].data(), root_fmask, 10 * sizeof(uint16_t));
                int ca = root_actions[static_cast<size_t>(m)];
                if (ca >= 0 && ca < n_actions) {
                    step_env_raw(idx, to_full[ca]);
                }
            }
        }
    }

    void step_batch_compact(const std::vector<int>& indices, const std::vector<int>& compact_actions) {
        if (indices.size() != compact_actions.size()) {
            throw std::invalid_argument("step_batch_compact: size mismatch");
        }
        for (size_t i = 0; i < indices.size(); ++i) {
            step_env_compact(indices[i], compact_actions[i]);
        }
    }

    // Advance single-legal and exact deterministic wins until symmetric horizon:
    // stop at done OR (to_act == root_seat && phase == PLAY && turn_count >= target_tc).
    std::vector<int> auto_advance_horizon(
        const std::vector<int>& indices,
        int root_seat,
        int target_tc,
        bool use_det_win = true
    ) {
        std::vector<int> still_active;
        still_active.reserve(indices.size());
        uint8_t mask[deal::NUM_ACTIONS];
        for (int idx : indices) {
            deal::DealState& st = envs[static_cast<size_t>(idx)];
            int guard = 0;
            while (!st.done && guard < 32) {
                if (int(st.to_act) == root_seat && st.phase == deal::PLAY && int(st.turn_count) >= target_tc) {
                    break;
                }
                if (use_det_win && st.phase == deal::PLAY && st.sets(st.to_act) >= 2) {
                    int win_a = mcts::find_det_win_action(st, st.to_act);
                    if (win_a >= 0) {
                        step_env_raw(idx, win_a);
                        ++guard;
                        continue;
                    }
                }
                int single_a = -1;
                int n_leg = st.legal_mask(mask, &single_a);
                if (st.done) break;
                if (n_leg == 1 && single_a >= 0) {
                    step_env_raw(idx, single_a);
                    ++guard;
                    continue;
                }
                break;
            }
            if (!st.done && !(int(st.to_act) == root_seat && st.phase == deal::PLAY && int(st.turn_count) >= target_tc)) {
                still_active.push_back(idx);
            }
        }
        return still_active;
    }

    py::tuple gather_obs_mask_hist_anti_pp(const std::vector<int>& indices) const {
        py::ssize_t m = static_cast<py::ssize_t>(indices.size());
        py::array_t<uint8_t> obs({m, static_cast<py::ssize_t>(deal::OBS_SIZE)});
        py::array_t<uint8_t> msk({m, static_cast<py::ssize_t>(n_actions)});
        py::array_t<uint8_t> hist({m, static_cast<py::ssize_t>(deal::HIST_BYTES)});
        uint8_t* op = obs.mutable_data();
        uint8_t* mp = msk.mutable_data();
        uint8_t* hp = hist.mutable_data();
        uint8_t raw_mask[deal::NUM_ACTIONS];
        for (py::ssize_t i = 0; i < m; ++i) {
            int idx = indices[static_cast<size_t>(i)];
            const deal::DealState& st = envs[static_cast<size_t>(idx)];
            st.observation_bytes(st.to_act, op + i * deal::OBS_SIZE);
            st.history_bytes(st.to_act, hp + i * deal::HIST_BYTES);
            st.legal_mask(raw_mask);
            mcts::prune_pingpong_mask(env_free_masks[static_cast<size_t>(idx)].data(), raw_mask, to_full, n_actions);
            uint8_t* dst_m = mp + i * n_actions;
            int kept = 0;
            for (int c = 0; c < n_actions; ++c) {
                uint8_t v = raw_mask[to_full[c]];
                dst_m[c] = v;
                kept += v;
            }
            if (kept == 0) {
                st.legal_mask(raw_mask);
                for (int c = 0; c < n_actions; ++c) dst_m[c] = raw_mask[to_full[c]];
            }
        }
        return py::make_tuple(obs, msk, hist);
    }

    py::tuple gather_critic_from_seat(const std::vector<int>& indices, int eval_seat) const {
        py::ssize_t m = static_cast<py::ssize_t>(indices.size());
        py::array_t<uint8_t> obs({m, static_cast<py::ssize_t>(deal::OBS_SIZE)});
        py::array_t<uint8_t> priv({m, static_cast<py::ssize_t>(deal::PRIV_OBS_SIZE)});
        py::array_t<uint8_t> hist({m, static_cast<py::ssize_t>(deal::HIST_BYTES)});
        uint8_t* op = obs.mutable_data();
        uint8_t* pp = priv.mutable_data();
        uint8_t* hp = hist.mutable_data();
        for (py::ssize_t i = 0; i < m; ++i) {
            const deal::DealState& st = envs[static_cast<size_t>(indices[static_cast<size_t>(i)])];
            st.observation_bytes(eval_seat, op + i * deal::OBS_SIZE);
            st.privileged_obs_bytes(eval_seat, pp + i * deal::PRIV_OBS_SIZE);
            st.history_bytes(eval_seat, hp + i * deal::HIST_BYTES);
        }
        return py::make_tuple(obs, priv, hist);
    }
};

struct MCTSForestPy {
    mcts::MCTSForest forest;
    std::vector<deal::DealState> scratch_roots;
    std::vector<uint16_t> scratch_free_masks;

    MCTSForestPy(int n_roots, int n_players = 4, int n_dets = 8, float c_puct = 1.5f,
                 int rollout_steps = 12, float rollout_blend = 1.0f, int n_threads = 4,
                 bool playmdeal_classic = false, bool anti_pingpong = true,
                 bool exact_det_win = true)
        : forest(n_roots, n_players, n_dets, c_puct, rollout_steps, rollout_blend, n_threads,
                 playmdeal_classic, anti_pingpong, exact_det_win) {
        scratch_roots.resize(static_cast<size_t>(n_roots));
        scratch_free_masks.assign(static_cast<size_t>(n_roots) * 10, 0);
    }

    void reset_roots_from_deals(const std::vector<DealCPP*>& deals, const std::vector<uint64_t>& seeds) {
        int m = static_cast<int>(deals.size());
        if (m > forest.n_roots || static_cast<int>(seeds.size()) < m) {
            throw std::invalid_argument("reset_roots_from_deals: size mismatch");
        }
        for (int i = 0; i < m; ++i) {
            const deal::DealState& src = deals[static_cast<size_t>(i)]->st;
            if ((src.playmdeal_classic != 0) != forest.playmdeal_classic) {
                throw std::invalid_argument("reset_roots_from_deals: playmdeal_classic mismatch");
            }
            scratch_roots[static_cast<size_t>(i)] = src;
        }
        {
            py::gil_scoped_release release;
            forest.reset_roots(scratch_roots.data(), seeds.data(), m);
        }
    }

    void reset_roots_from_batch(const DealBatchCPP& batch, const std::vector<int>& env_indices,
                                const std::vector<uint64_t>& seeds) {
        int m = static_cast<int>(env_indices.size());
        if (m > forest.n_roots || static_cast<int>(seeds.size()) < m) {
            throw std::invalid_argument("reset_roots_from_batch: size mismatch");
        }
        if (batch.playmdeal_classic != forest.playmdeal_classic) {
            throw std::invalid_argument("reset_roots_from_batch: playmdeal_classic mismatch");
        }
        for (int i = 0; i < m; ++i) {
            size_t eidx = static_cast<size_t>(env_indices[static_cast<size_t>(i)]);
            scratch_roots[static_cast<size_t>(i)] = batch.envs[eidx];
            std::memcpy(scratch_free_masks.data() + static_cast<size_t>(i) * 10,
                        batch.env_free_masks[eidx].data(), 10 * sizeof(uint16_t));
        }
        {
            py::gil_scoped_release release;
            forest.reset_roots(scratch_roots.data(), seeds.data(), m, scratch_free_masks.data());
        }
    }

    void reset_roots_from_py_deals(const py::sequence& py_deals, const std::vector<uint64_t>& seeds,
                                   py::object py_hists_obj = py::none(),
                                   py::object root_free_masks_obj = py::none()) {
        int m = static_cast<int>(py::len(py_deals));
        if (m > forest.n_roots || static_cast<int>(seeds.size()) < m) {
            throw std::invalid_argument("reset_roots_from_py_deals: size mismatch");
        }
        bool has_hists = !py_hists_obj.is_none();
        py::sequence py_hists;
        if (has_hists) py_hists = py_hists_obj.cast<py::sequence>();
        const uint16_t* ext_fm_ptr = nullptr;
        if (!root_free_masks_obj.is_none()) {
            auto fm_arr = root_free_masks_obj.cast<py::array_t<uint16_t, py::array::c_style | py::array::forcecast>>();
            if (fm_arr.size() >= static_cast<py::ssize_t>(m * 10)) {
                std::memcpy(scratch_free_masks.data(), fm_arr.data(), static_cast<size_t>(m) * 10 * sizeof(uint16_t));
                ext_fm_ptr = scratch_free_masks.data();
            }
        }
        for (int i = 0; i < m; ++i) {
            deal::DealState& st = scratch_roots[static_cast<size_t>(i)];
            copy_py_deal_to_state(py_deals[i], st);
            if ((st.playmdeal_classic != 0) != forest.playmdeal_classic) {
                throw std::invalid_argument("reset_roots_from_py_deals: playmdeal_classic mismatch");
            }
            if (has_hists && !py_hists[i].is_none()) {
                auto ht = py_hists[i];
                auto buf = ht.attr("buf").cast<py::sequence>();
                for (int j = 0; j < deal::HIST_CAP; ++j) {
                    auto e = buf[j].cast<py::sequence>();
                    st.hist[j] = {
                        static_cast<uint8_t>(e[0].cast<int>()),
                        static_cast<uint8_t>(e[1].cast<int>()),
                        static_cast<uint8_t>(e[2].cast<int>()),
                        static_cast<uint8_t>(e[3].cast<int>()),
                    };
                }
                st.hist_head = static_cast<uint8_t>(ht.attr("head").cast<int>());
                st.hist_len = static_cast<uint8_t>(ht.attr("length").cast<int>());
            }
        }
        {
            py::gil_scoped_release release;
            forest.reset_roots(scratch_roots.data(), seeds.data(), m, ext_fm_ptr);
        }
    }

    // Zero-copy views of root observations & masks [active_roots, OBS_SIZE / n_actions]
    py::array_t<uint8_t> root_obs_view(int active_roots) {
        py::ssize_t m = std::min(active_roots, forest.n_roots);
        return py::array_t<uint8_t>(
            {m, static_cast<py::ssize_t>(deal::OBS_SIZE)},
            {static_cast<py::ssize_t>(deal::OBS_SIZE), static_cast<py::ssize_t>(1)},
            forest.root_obs_u8.data(),
            py::capsule([]() {}));
    }

    py::array_t<uint8_t> root_hist_view(int active_roots) {
        py::ssize_t m = std::min(active_roots, forest.n_roots);
        return py::array_t<uint8_t>(
            {m, static_cast<py::ssize_t>(deal::HIST_BYTES)},
            {static_cast<py::ssize_t>(deal::HIST_BYTES), static_cast<py::ssize_t>(1)},
            forest.root_hist_u8.data(),
            py::capsule([]() {}));
    }

    py::array_t<uint8_t> root_mask_view(int active_roots) {
        py::ssize_t m = std::min(active_roots, forest.n_roots);
        return py::array_t<uint8_t>(
            {m, static_cast<py::ssize_t>(forest.n_actions)},
            {static_cast<py::ssize_t>(forest.n_actions), static_cast<py::ssize_t>(1)},
            forest.root_mask.data(),
            py::capsule([]() {}));
    }

    void expand_roots(int active_roots, py::object root_priors_obj, float root_dir_eps = 0.0f) {
        const float* pr_ptr = nullptr;
        py::array_t<float, py::array::c_style | py::array::forcecast> pr_arr;
        if (!root_priors_obj.is_none()) {
            pr_arr = root_priors_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            pr_ptr = pr_arr.data();
        }
        py::gil_scoped_release release;
        forest.expand_roots(active_roots, pr_ptr, root_dir_eps);
    }

    int select_leaves(int active_roots) {
        py::gil_scoped_release release;
        return forest.select_leaves(active_roots);
    }

    // Zero-copy views of pending leaf observations & masks [n_leaves, OBS_SIZE / n_actions]
    py::array_t<uint8_t> leaf_obs_view() {
        py::ssize_t m = forest.n_leaves;
        return py::array_t<uint8_t>(
            {m, static_cast<py::ssize_t>(deal::OBS_SIZE)},
            {static_cast<py::ssize_t>(deal::OBS_SIZE), static_cast<py::ssize_t>(1)},
            forest.leaf_obs_u8.data(),
            py::capsule([]() {}));
    }

    py::array_t<uint8_t> leaf_hist_view() {
        py::ssize_t m = forest.n_leaves;
        return py::array_t<uint8_t>(
            {m, static_cast<py::ssize_t>(deal::HIST_BYTES)},
            {static_cast<py::ssize_t>(deal::HIST_BYTES), static_cast<py::ssize_t>(1)},
            forest.leaf_hist_u8.data(),
            py::capsule([]() {}));
    }

    py::array_t<uint8_t> leaf_priv_view() {
        py::ssize_t m = forest.n_leaves;
        return py::array_t<uint8_t>(
            {m, static_cast<py::ssize_t>(deal::PRIV_OBS_SIZE)},
            {static_cast<py::ssize_t>(deal::PRIV_OBS_SIZE), static_cast<py::ssize_t>(1)},
            forest.leaf_priv_u8.data(),
            py::capsule([]() {}));
    }

    py::array_t<uint8_t> leaf_mask_view() {
        py::ssize_t m = forest.n_leaves;
        return py::array_t<uint8_t>(
            {m, static_cast<py::ssize_t>(forest.n_actions)},
            {static_cast<py::ssize_t>(forest.n_actions), static_cast<py::ssize_t>(1)},
            forest.leaf_mask.data(),
            py::capsule([]() {}));
    }

    void expand_and_backup(py::object priors_obj, py::object values_obj, uint64_t wave_idx) {
        const float* pr_ptr = nullptr;
        const float* val_ptr = nullptr;
        py::array_t<float, py::array::c_style | py::array::forcecast> pr_arr;
        py::array_t<float, py::array::c_style | py::array::forcecast> val_arr;
        if (!priors_obj.is_none()) {
            pr_arr = priors_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            pr_ptr = pr_arr.data();
        }
        if (!values_obj.is_none()) {
            val_arr = values_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            val_ptr = val_arr.data();
        }
        py::gil_scoped_release release;
        forest.expand_and_backup(pr_ptr, val_ptr, wave_idx);
    }

    py::tuple finish_search(
        int active_roots,
        float temperature = 0.0f,
        uint64_t sample_seed = 0,
        float q_weight = 0.0f,
        py::object root_aux_probs_obj = py::none(),
        float belief_beta = 0.0f) {
        int m = std::min(active_roots, forest.n_roots);
        const float* aux_ptr = nullptr;
        py::array_t<float, py::array::c_style | py::array::forcecast> aux_arr;
        if (!root_aux_probs_obj.is_none() && belief_beta > 0.0f) {
            aux_arr = root_aux_probs_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            aux_ptr = aux_arr.data();
        }
        {
            py::gil_scoped_release release;
            forest.finish_search(m, temperature, sample_seed, q_weight, aux_ptr, belief_beta);
        }
        py::array_t<int32_t> actions(m);
        py::array_t<float> pi({static_cast<py::ssize_t>(m), static_cast<py::ssize_t>(forest.n_actions)});
        py::array_t<float> v(m);
        py::array_t<int32_t> sims(m);
        std::memcpy(actions.mutable_data(), forest.out_actions.data(), static_cast<size_t>(m) * sizeof(int32_t));
        std::memcpy(pi.mutable_data(), forest.out_pi.data(),
                    static_cast<size_t>(m) * static_cast<size_t>(forest.n_actions) * sizeof(float));
        std::memcpy(v.mutable_data(), forest.out_v.data(), static_cast<size_t>(m) * sizeof(float));
        std::memcpy(sims.mutable_data(), forest.out_sims.data(), static_cast<size_t>(m) * sizeof(int32_t));
        return py::make_tuple(actions, pi, v, sims);
    }

    py::array_t<int32_t> to_full_arr() const {
        py::array_t<int32_t> arr(forest.n_actions);
        std::memcpy(arr.mutable_data(), forest.to_full, static_cast<size_t>(forest.n_actions) * sizeof(int32_t));
        return arr;
    }

    py::array_t<int32_t> to_compact_arr() const {
        py::array_t<int32_t> arr(deal::NUM_ACTIONS);
        std::memcpy(arr.mutable_data(), forest.to_compact, deal::NUM_ACTIONS * sizeof(int32_t));
        return arr;
    }

    py::array_t<int32_t> root_shortcuts(int active_roots) const {
        int m = std::min(active_roots, forest.n_roots);
        py::array_t<int32_t> arr(m);
        std::memcpy(arr.mutable_data(), forest.root_shortcut.data(), static_cast<size_t>(m) * sizeof(int32_t));
        return arr;
    }
};

struct ISMCTSForestPy {
    mcts::ISMCTSForest forest;
    std::vector<deal::DealState> scratch_roots;
    std::vector<uint16_t> scratch_free_masks;

    ISMCTSForestPy(int n_roots, int n_players = 4, int n_dets = 16, float c_puct = 1.5f,
                   int rollout_steps = 12, float rollout_blend = 1.0f, int n_threads = 4,
                   bool playmdeal_classic = false, bool anti_pingpong = true,
                   bool exact_det_win = true, bool world_priors = true, bool use_cfr = false,
                   float cfr_alpha = 4.0f, bool cheat_oracle = false,
                   int cfr_burnin_sims = 0, float cfr_power = 0.0f,
                   int vl_k = 1, float vloss_weight = 1.0f)
        : forest(n_roots, n_players, n_dets, c_puct, rollout_steps, rollout_blend, n_threads,
                 playmdeal_classic, anti_pingpong, exact_det_win, world_priors, use_cfr, cfr_alpha,
                 cheat_oracle, cfr_burnin_sims, cfr_power, vl_k, vloss_weight) {
        scratch_roots.resize(static_cast<size_t>(n_roots));
        scratch_free_masks.assign(static_cast<size_t>(n_roots) * 10, 0);
    }

    void reset_roots_from_deals(const std::vector<DealCPP*>& deals, const std::vector<uint64_t>& seeds) {
        int m = static_cast<int>(deals.size());
        if (m > forest.n_roots || static_cast<int>(seeds.size()) < m) {
            throw std::invalid_argument("reset_roots_from_deals: size mismatch");
        }
        for (int i = 0; i < m; ++i) {
            const deal::DealState& src = deals[static_cast<size_t>(i)]->st;
            if ((src.playmdeal_classic != 0) != forest.playmdeal_classic) {
                throw std::invalid_argument("reset_roots_from_deals: playmdeal_classic mismatch");
            }
            scratch_roots[static_cast<size_t>(i)] = src;
        }
        {
            py::gil_scoped_release release;
            forest.reset_roots(scratch_roots.data(), seeds.data(), m);
        }
    }

    void reset_roots_from_batch(const DealBatchCPP& batch, const std::vector<int>& env_indices,
                                const std::vector<uint64_t>& seeds) {
        int m = static_cast<int>(env_indices.size());
        if (m > forest.n_roots || static_cast<int>(seeds.size()) < m) {
            throw std::invalid_argument("reset_roots_from_batch: size mismatch");
        }
        if (batch.playmdeal_classic != forest.playmdeal_classic) {
            throw std::invalid_argument("reset_roots_from_batch: playmdeal_classic mismatch");
        }
        for (int i = 0; i < m; ++i) {
            size_t eidx = static_cast<size_t>(env_indices[static_cast<size_t>(i)]);
            scratch_roots[static_cast<size_t>(i)] = batch.envs[eidx];
            std::memcpy(scratch_free_masks.data() + static_cast<size_t>(i) * 10,
                        batch.env_free_masks[eidx].data(), 10 * sizeof(uint16_t));
        }
        {
            py::gil_scoped_release release;
            forest.reset_roots(scratch_roots.data(), seeds.data(), m, scratch_free_masks.data());
        }
    }

    void reset_roots_from_py_deals(const py::sequence& py_deals, const std::vector<uint64_t>& seeds,
                                   py::object py_hists_obj = py::none(),
                                   py::object root_free_masks_obj = py::none()) {
        int m = static_cast<int>(py::len(py_deals));
        if (m > forest.n_roots || static_cast<int>(seeds.size()) < m) {
            throw std::invalid_argument("reset_roots_from_py_deals: size mismatch");
        }
        bool has_hists = !py_hists_obj.is_none();
        py::sequence py_hists;
        if (has_hists) py_hists = py_hists_obj.cast<py::sequence>();
        const uint16_t* ext_fm_ptr = nullptr;
        if (!root_free_masks_obj.is_none()) {
            auto fm_arr = root_free_masks_obj.cast<py::array_t<uint16_t, py::array::c_style | py::array::forcecast>>();
            if (fm_arr.size() >= static_cast<py::ssize_t>(m * 10)) {
                std::memcpy(scratch_free_masks.data(), fm_arr.data(), static_cast<size_t>(m) * 10 * sizeof(uint16_t));
                ext_fm_ptr = scratch_free_masks.data();
            }
        }
        for (int i = 0; i < m; ++i) {
            deal::DealState& st = scratch_roots[static_cast<size_t>(i)];
            copy_py_deal_to_state(py_deals[i], st);
            if ((st.playmdeal_classic != 0) != forest.playmdeal_classic) {
                throw std::invalid_argument("reset_roots_from_py_deals: playmdeal_classic mismatch");
            }
            if (has_hists && !py_hists[i].is_none()) {
                auto ht = py_hists[i];
                auto buf = ht.attr("buf").cast<py::sequence>();
                for (int j = 0; j < deal::HIST_CAP; ++j) {
                    auto e = buf[j].cast<py::sequence>();
                    st.hist[j] = {
                        static_cast<uint8_t>(e[0].cast<int>()),
                        static_cast<uint8_t>(e[1].cast<int>()),
                        static_cast<uint8_t>(e[2].cast<int>()),
                        static_cast<uint8_t>(e[3].cast<int>()),
                    };
                }
                st.hist_head = static_cast<uint8_t>(ht.attr("head").cast<int>());
                st.hist_len = static_cast<uint8_t>(ht.attr("length").cast<int>());
            }
        }
        {
            py::gil_scoped_release release;
            forest.reset_roots(scratch_roots.data(), seeds.data(), m, ext_fm_ptr);
        }
    }

    py::array_t<uint8_t> root_obs_view(int active_roots) {
        py::ssize_t m = std::min(active_roots, forest.n_roots);
        return py::array_t<uint8_t>(
            {m, static_cast<py::ssize_t>(deal::OBS_SIZE)},
            {static_cast<py::ssize_t>(deal::OBS_SIZE), static_cast<py::ssize_t>(1)},
            forest.root_obs_u8.data(),
            py::capsule([]() {}));
    }

    py::array_t<uint8_t> root_hist_view(int active_roots) {
        py::ssize_t m = std::min(active_roots, forest.n_roots);
        return py::array_t<uint8_t>(
            {m, static_cast<py::ssize_t>(deal::HIST_BYTES)},
            {static_cast<py::ssize_t>(deal::HIST_BYTES), static_cast<py::ssize_t>(1)},
            forest.root_hist_u8.data(),
            py::capsule([]() {}));
    }

    py::array_t<uint8_t> root_mask_view(int active_roots) {
        py::ssize_t m = std::min(active_roots, forest.n_roots);
        return py::array_t<uint8_t>(
            {m, static_cast<py::ssize_t>(forest.n_actions)},
            {static_cast<py::ssize_t>(forest.n_actions), static_cast<py::ssize_t>(1)},
            forest.root_mask.data(),
            py::capsule([]() {}));
    }

    void expand_roots(int active_roots, py::object root_priors_obj, float root_dir_eps = 0.0f) {
        const float* pr_ptr = nullptr;
        py::array_t<float, py::array::c_style | py::array::forcecast> pr_arr;
        if (!root_priors_obj.is_none()) {
            pr_arr = root_priors_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            pr_ptr = pr_arr.data();
        }
        py::gil_scoped_release release;
        forest.expand_roots(active_roots, pr_ptr, root_dir_eps);
    }

    void set_root_belief(int active_roots, py::object root_aux_probs_obj, float belief_beta = 0.0f) {
        const float* aux_ptr = nullptr;
        py::array_t<float, py::array::c_style | py::array::forcecast> aux_arr;
        if (!root_aux_probs_obj.is_none() && belief_beta > 0.0f) {
            aux_arr = root_aux_probs_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            aux_ptr = aux_arr.data();
        }
        py::gil_scoped_release release;
        forest.set_root_belief(active_roots, aux_ptr, belief_beta);
    }

    void set_use_es_log_map(bool flag) {
        forest.set_use_es_log_map(flag);
    }

    void set_obs_branch_passgo(bool flag) {
        forest.set_obs_branch_passgo(flag);
    }

    void set_root_dbr_respond(int active_roots, py::object probs18_obj) {
        if (probs18_obj.is_none()) {
            forest.set_root_dbr_respond(active_roots, nullptr);
            return;
        }
        auto arr = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(probs18_obj);
        if (!arr || arr.ndim() != 2 || arr.shape(1) != 18) {
            throw std::runtime_error("root_dbr_respond must be float32 array [R, 18]");
        }
        int use_r = std::min(active_roots, static_cast<int>(arr.shape(0)));
        forest.set_root_dbr_respond(use_r, arr.data());
    }

    void set_root_belief40(int active_roots, py::object root_p40_obj, float belief40_beta = 0.0f) {
        const float* p40_ptr = nullptr;
        py::array_t<float, py::array::c_style | py::array::forcecast> p40_arr;
        if (!root_p40_obj.is_none() && belief40_beta > 0.0f) {
            p40_arr = root_p40_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            p40_ptr = p40_arr.data();
        }
        py::gil_scoped_release release;
        forest.set_root_belief40(active_roots, p40_ptr, belief40_beta);
    }

    py::tuple root_belief_features(int active_roots) const {
        int m = std::min(active_roots, forest.n_roots);
        py::array_t<uint8_t> rem40({static_cast<py::ssize_t>(m), static_cast<py::ssize_t>(deal::N_KINDS)});
        py::array_t<uint8_t> opp_n(static_cast<py::ssize_t>(m));
        forest.get_root_belief_features(m, rem40.mutable_data(), opp_n.mutable_data());
        return py::make_tuple(rem40, opp_n);
    }

    int check_early_stop(int active_roots, int remaining_sims) {
        py::gil_scoped_release release;
        return forest.check_early_stop(active_roots, remaining_sims);
    }

    py::array_t<int32_t> leaf_root_idx_view() {
        py::ssize_t m = forest.n_leaves;
        return py::array_t<int32_t>(
            {m}, {static_cast<py::ssize_t>(sizeof(int32_t))},
            forest.leaf_root_idx.data(), py::capsule([]() {}));
    }

    py::array_t<uint8_t> leaf_is_own_seat_view() {
        py::ssize_t m = forest.n_leaves;
        return py::array_t<uint8_t>(
            {m}, {static_cast<py::ssize_t>(1)},
            forest.leaf_is_own_seat.data(), py::capsule([]() {}));
    }

    py::array_t<uint8_t> leaf_need_prior_view() {
        py::ssize_t m = forest.n_leaves;
        return py::array_t<uint8_t>(
            {m}, {static_cast<py::ssize_t>(1)},
            forest.leaf_need_prior.data(), py::capsule([]() {}));
    }

    void set_record_root_vals(bool v) {
        forest.record_root_vals = v;
    }

    int select_leaves(int active_roots) {
        py::gil_scoped_release release;
        return forest.select_leaves(active_roots);
    }

    int select_leaves_forced(
        int active_roots,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> forced_c_arr,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> world_base_arr) {
        int m = std::min(active_roots, forest.n_roots);
        if (forced_c_arr.size() < m || world_base_arr.size() < m) {
            throw std::invalid_argument("select_leaves_forced: array size < active_roots");
        }
        const int32_t* fc_ptr = forced_c_arr.data();
        const int32_t* wb_ptr = world_base_arr.data();
        py::gil_scoped_release release;
        return forest.select_leaves_forced(m, fc_ptr, wb_ptr);
    }

    py::tuple get_root_val_log(int root_idx) const {
        if (root_idx < 0 || root_idx >= forest.n_roots) {
            throw std::out_of_range("get_root_val_log: root_idx out of range");
        }
        const auto& log = forest.trees[static_cast<size_t>(root_idx)].root_val_log;
        py::ssize_t n = static_cast<py::ssize_t>(log.size());
        py::array_t<int32_t> ca(n);
        py::array_t<int32_t> wi(n);
        py::array_t<float> val(n);
        int32_t* p_ca = ca.mutable_data();
        int32_t* p_wi = wi.mutable_data();
        float* p_val = val.mutable_data();
        for (py::ssize_t i = 0; i < n; ++i) {
            p_ca[i] = log[static_cast<size_t>(i)].compact_a;
            p_wi[i] = log[static_cast<size_t>(i)].world_idx;
            p_val[i] = log[static_cast<size_t>(i)].val;
        }
        return py::make_tuple(ca, wi, val);
    }

    py::array_t<uint8_t> leaf_obs_view() {
        py::ssize_t m = forest.n_leaves;
        return py::array_t<uint8_t>(
            {m, static_cast<py::ssize_t>(deal::OBS_SIZE)},
            {static_cast<py::ssize_t>(deal::OBS_SIZE), static_cast<py::ssize_t>(1)},
            forest.leaf_obs_u8.data(),
            py::capsule([]() {}));
    }

    py::array_t<uint8_t> leaf_hist_view() {
        py::ssize_t m = forest.n_leaves;
        return py::array_t<uint8_t>(
            {m, static_cast<py::ssize_t>(deal::HIST_BYTES)},
            {static_cast<py::ssize_t>(deal::HIST_BYTES), static_cast<py::ssize_t>(1)},
            forest.leaf_hist_u8.data(),
            py::capsule([]() {}));
    }

    py::array_t<uint8_t> leaf_priv_view() {
        py::ssize_t m = forest.n_leaves;
        return py::array_t<uint8_t>(
            {m, static_cast<py::ssize_t>(deal::PRIV_OBS_SIZE)},
            {static_cast<py::ssize_t>(deal::PRIV_OBS_SIZE), static_cast<py::ssize_t>(1)},
            forest.leaf_priv_u8.data(),
            py::capsule([]() {}));
    }

    py::array_t<uint8_t> leaf_mask_view() {
        py::ssize_t m = forest.n_leaves;
        return py::array_t<uint8_t>(
            {m, static_cast<py::ssize_t>(forest.n_actions)},
            {static_cast<py::ssize_t>(forest.n_actions), static_cast<py::ssize_t>(1)},
            forest.leaf_mask.data(),
            py::capsule([]() {}));
    }

    void expand_and_backup(py::object priors_obj, py::object values_obj, uint64_t wave_idx) {
        const float* pr_ptr = nullptr;
        const float* val_ptr = nullptr;
        int priors_rows = -1;
        py::array_t<float, py::array::c_style | py::array::forcecast> pr_arr;
        py::array_t<float, py::array::c_style | py::array::forcecast> val_arr;
        if (!priors_obj.is_none()) {
            pr_arr = priors_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            if (pr_arr.ndim() != 2 || pr_arr.shape(1) != forest.n_actions) {
                throw std::invalid_argument("expand_and_backup: priors must have shape [rows, n_actions]");
            }
            priors_rows = static_cast<int>(pr_arr.shape(0));
            if (priors_rows != forest.n_leaves && priors_rows != forest.n_need_prior) {
                throw std::invalid_argument("expand_and_backup: priors rows must equal n_leaves or n_need_prior");
            }
            if (priors_rows > 0) {
                pr_ptr = pr_arr.data();
            }
        }
        if (!values_obj.is_none()) {
            val_arr = values_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            val_ptr = val_arr.data();
        }
        py::gil_scoped_release release;
        forest.expand_and_backup(pr_ptr, val_ptr, wave_idx, priors_rows);
    }

    py::tuple finish_search(
        int active_roots,
        float temperature = 0.0f,
        uint64_t sample_seed = 0,
        float q_weight = 0.0f,
        py::object root_aux_probs_obj = py::none(),
        float belief_beta = 0.0f) {
        int m = std::min(active_roots, forest.n_roots);
        const float* aux_ptr = nullptr;
        py::array_t<float, py::array::c_style | py::array::forcecast> aux_arr;
        if (!root_aux_probs_obj.is_none() && belief_beta > 0.0f) {
            aux_arr = root_aux_probs_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            aux_ptr = aux_arr.data();
        }
        {
            py::gil_scoped_release release;
            forest.finish_search(m, temperature, sample_seed, q_weight, aux_ptr, belief_beta);
        }
        py::array_t<int32_t> actions(m);
        py::array_t<float> pi({static_cast<py::ssize_t>(m), static_cast<py::ssize_t>(forest.n_actions)});
        py::array_t<float> v(m);
        py::array_t<int32_t> sims(m);
        std::memcpy(actions.mutable_data(), forest.out_actions.data(), static_cast<size_t>(m) * sizeof(int32_t));
        std::memcpy(pi.mutable_data(), forest.out_pi.data(),
                    static_cast<size_t>(m) * static_cast<size_t>(forest.n_actions) * sizeof(float));
        std::memcpy(v.mutable_data(), forest.out_v.data(), static_cast<size_t>(m) * sizeof(float));
        std::memcpy(sims.mutable_data(), forest.out_sims.data(), static_cast<size_t>(m) * sizeof(int32_t));
        return py::make_tuple(actions, pi, v, sims);
    }

    py::array_t<int32_t> to_full_arr() const {
        py::array_t<int32_t> arr(forest.n_actions);
        std::memcpy(arr.mutable_data(), forest.to_full, static_cast<size_t>(forest.n_actions) * sizeof(int32_t));
        return arr;
    }

    py::array_t<int32_t> to_compact_arr() const {
        py::array_t<int32_t> arr(deal::NUM_ACTIONS);
        std::memcpy(arr.mutable_data(), forest.to_compact, deal::NUM_ACTIONS * sizeof(int32_t));
        return arr;
    }

    py::array_t<int32_t> root_shortcuts(int active_roots) const {
        int m = std::min(active_roots, forest.n_roots);
        py::array_t<int32_t> arr(m);
        std::memcpy(arr.mutable_data(), forest.root_shortcut.data(), static_cast<size_t>(m) * sizeof(int32_t));
        return arr;
    }

    py::array_t<float> root_q(int active_roots) const {
        int m = std::min(active_roots, forest.n_roots);
        py::array_t<float> arr({static_cast<py::ssize_t>(m), static_cast<py::ssize_t>(forest.n_actions)});
        float* ptr = arr.mutable_data();
        const size_t total = static_cast<size_t>(m) * static_cast<size_t>(forest.n_actions);
        for (size_t i = 0; i < total; ++i) ptr[i] = -2.0f;
        for (int r = 0; r < m; ++r) {
            float* row = ptr + static_cast<size_t>(r) * static_cast<size_t>(forest.n_actions);
            int sc = forest.root_shortcut[static_cast<size_t>(r)];
            if (sc >= 0) {
                row[sc] = forest.out_v[static_cast<size_t>(r)];
                continue;
            }
            const auto& tr = forest.trees[static_cast<size_t>(r)];
            int p = forest.root_seat[static_cast<size_t>(r)];
            if (!tr.nodes.empty()) {
                for (int e = tr.nodes[0].first_edge; e >= 0;
                     e = tr.edges[static_cast<size_t>(e)].next_sibling) {
                    const auto& ed = tr.edges[static_cast<size_t>(e)];
                    if (ed.visits > 0) {
                        row[ed.compact_a] = ed.value_sum[p] / static_cast<float>(ed.visits);
                    }
                }
            }
        }
        return arr;
    }

    py::dict tree_stats(int active_roots) const {
        mcts::ISTreeStats s = forest.tree_stats(active_roots);
        py::dict d;
        d["total_nodes"] = s.total_nodes;
        d["total_edges"] = s.total_edges;
        d["sum_max_depth"] = s.sum_max_depth;
        d["non_shortcut_roots"] = s.non_shortcut_roots;
        d["max_depth"] = s.max_depth;
        d["min_avail_minus_visits"] = s.min_avail_minus_visits;
        d["max_residual_vloss"] = s.max_residual_vloss;
        return d;
    }
};


// ============================================================================
// F2 Track B: PyBind11 wrapper for committed::EPIMCBatchEngine
// ============================================================================
struct EPIMCBatchEnginePy {
    committed::EPIMCBatchEngine eng;
    std::vector<deal::DealState> scratch_roots;
    std::vector<uint16_t> scratch_free_masks;

    EPIMCBatchEnginePy(int n_roots, int n_players = 2, int K_worlds = 64,
                       int B0_max = 10, int B1_max = 4, int min_pg_bucket = 6,
                       int cfr_iters = 200, float pikl_tau = 0.08f, int n_threads = 4,
                       bool playmdeal_classic = true, bool anti_pingpong = true,
                       bool exact_det_win = true,
                       int opp_reply_b1 = 0, float opp_pikl_tau = 0.10f,
                       bool enable_d3_own_combo = false, float d3_split_thresh = 0.70f,
                       float own_pikl_tau = 0.030f)
        : eng(n_roots, n_players, K_worlds, B0_max, B1_max, min_pg_bucket,
              cfr_iters, pikl_tau, n_threads, playmdeal_classic, anti_pingpong, exact_det_win,
              opp_reply_b1, opp_pikl_tau, enable_d3_own_combo, d3_split_thresh, own_pikl_tau),
          scratch_roots(static_cast<size_t>(n_roots)),
          scratch_free_masks(static_cast<size_t>(n_roots) * 10, 0) {}

    void set_use_es_log_map(bool flag) { eng.use_es_log_map = flag; }

    void reset_roots_from_batch(const DealBatchCPP& batch, const std::vector<int>& env_indices,
                                const std::vector<uint64_t>& seeds) {
        int m = static_cast<int>(env_indices.size());
        if (m > eng.n_roots || static_cast<int>(seeds.size()) < m)
            throw std::invalid_argument("EPIMC reset_roots_from_batch: size mismatch");
        for (int i = 0; i < m; ++i) {
            size_t eidx = static_cast<size_t>(env_indices[static_cast<size_t>(i)]);
            scratch_roots[static_cast<size_t>(i)] = batch.envs[eidx];
            std::memcpy(scratch_free_masks.data() + static_cast<size_t>(i) * 10,
                        batch.env_free_masks[eidx].data(), 10 * sizeof(uint16_t));
        }
        py::gil_scoped_release release;
        eng.reset_roots(scratch_roots.data(), seeds.data(), m, scratch_free_masks.data());
    }

    void reset_roots_from_py_deals(const py::sequence& py_deals, const std::vector<uint64_t>& seeds,
                                   py::object py_hists_obj = py::none(),
                                   py::object root_free_masks_obj = py::none()) {
        int m = static_cast<int>(py::len(py_deals));
        if (m > eng.n_roots || static_cast<int>(seeds.size()) < m)
            throw std::invalid_argument("EPIMC reset_roots_from_py_deals: size mismatch");
        bool has_hists = !py_hists_obj.is_none();
        py::sequence py_hists;
        if (has_hists) py_hists = py_hists_obj.cast<py::sequence>();
        const uint16_t* ext_fm_ptr = nullptr;
        if (!root_free_masks_obj.is_none()) {
            auto fm_arr = root_free_masks_obj.cast<py::array_t<uint16_t, py::array::c_style | py::array::forcecast>>();
            if (fm_arr.size() >= static_cast<py::ssize_t>(m * 10)) {
                std::memcpy(scratch_free_masks.data(), fm_arr.data(), static_cast<size_t>(m) * 10 * sizeof(uint16_t));
                ext_fm_ptr = scratch_free_masks.data();
            }
        }
        for (int i = 0; i < m; ++i) {
            deal::DealState& st = scratch_roots[static_cast<size_t>(i)];
            copy_py_deal_to_state(py_deals[i], st);
            if (has_hists && !py_hists[i].is_none()) {
                auto ht = py_hists[i];
                auto buf = ht.attr("buf").cast<py::sequence>();
                for (int j = 0; j < deal::HIST_CAP; ++j) {
                    auto e = buf[j].cast<py::sequence>();
                    st.hist[j] = {
                        static_cast<uint8_t>(e[0].cast<int>()),
                        static_cast<uint8_t>(e[1].cast<int>()),
                        static_cast<uint8_t>(e[2].cast<int>()),
                        static_cast<uint8_t>(e[3].cast<int>()),
                    };
                }
                st.hist_head = static_cast<uint8_t>(ht.attr("head").cast<int>());
                st.hist_len = static_cast<uint8_t>(ht.attr("length").cast<int>());
            }
        }
        py::gil_scoped_release release;
        eng.reset_roots(scratch_roots.data(), seeds.data(), m, ext_fm_ptr);
    }

    py::array_t<uint8_t> root_obs_view(int active_roots) {
        int m = std::min(active_roots, eng.n_roots);
        return py::array_t<uint8_t>({m, deal::OBS_SIZE}, eng.root_obs_u8.data(), py::cast(this));
    }
    py::array_t<uint8_t> root_hist_view(int active_roots) {
        int m = std::min(active_roots, eng.n_roots);
        return py::array_t<uint8_t>({m, deal::HIST_BYTES}, eng.root_hist_u8.data(), py::cast(this));
    }
    py::array_t<uint8_t> root_mask_view(int active_roots) {
        int m = std::min(active_roots, eng.n_roots);
        return py::array_t<uint8_t>({m, eng.n_actions}, eng.root_mask.data(), py::cast(this));
    }
    py::tuple root_belief_features(int active_roots) {
        int m = std::min(active_roots, eng.n_roots);
        py::array_t<uint8_t> rem({m, deal::N_KINDS});
        py::array_t<uint8_t> opn({m});
        eng.get_root_belief_features(m, rem.mutable_data(), opn.mutable_data());
        return py::make_tuple(rem, opn);
    }
    void set_root_belief40(int active_roots, py::object p40_obj, float beta40) {
        if (p40_obj.is_none() || beta40 <= 0.0f) {
            eng.set_root_belief40(active_roots, nullptr, 0.0f);
            return;
        }
        auto arr = p40_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
        const float* ptr = arr.data();
        py::gil_scoped_release release;
        eng.set_root_belief40(active_roots, ptr, beta40);
    }
    int prepare_wave1(int active_roots, py::object root_priors_obj) {
        const float* ptr = nullptr;
        py::array_t<float, py::array::c_style | py::array::forcecast> arr;
        if (!root_priors_obj.is_none()) {
            arr = root_priors_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            ptr = arr.data();
        }
        py::gil_scoped_release release;
        return eng.prepare_wave1(active_roots, ptr);
    }
    py::array_t<uint8_t> d1_obs_view() {
        return py::array_t<uint8_t>({eng.n_d1, deal::OBS_SIZE}, eng.d1_obs_u8.data(), py::cast(this));
    }
    py::array_t<uint8_t> d1_hist_view() {
        return py::array_t<uint8_t>({eng.n_d1, deal::HIST_BYTES}, eng.d1_hist_u8.data(), py::cast(this));
    }
    py::array_t<uint8_t> d1_mask_view() {
        return py::array_t<uint8_t>({eng.n_d1, eng.n_actions}, eng.d1_mask.data(), py::cast(this));
    }
    int prepare_wave1b(int active_roots, py::object d1_priors_obj) {
        const float* ptr = nullptr;
        py::array_t<float, py::array::c_style | py::array::forcecast> arr;
        if (!d1_priors_obj.is_none()) {
            arr = d1_priors_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            ptr = arr.data();
        }
        py::gil_scoped_release release;
        return eng.prepare_wave1b(active_roots, ptr);
    }
    py::array_t<uint8_t> d1b_obs_view() {
        return py::array_t<uint8_t>({eng.n_d1b, deal::OBS_SIZE}, eng.d1b_obs_u8.data(), py::cast(this));
    }
    py::array_t<uint8_t> d1b_hist_view() {
        return py::array_t<uint8_t>({eng.n_d1b, deal::HIST_BYTES}, eng.d1b_hist_u8.data(), py::cast(this));
    }
    py::array_t<uint8_t> d1b_mask_view() {
        return py::array_t<uint8_t>({eng.n_d1b, eng.n_actions}, eng.d1b_mask.data(), py::cast(this));
    }
    int prepare_wave2(int active_roots, py::object d1_priors_obj, py::object d1b_priors_obj = py::none()) {
        const float* ptr = nullptr;
        const float* ptr1b = nullptr;
        py::array_t<float, py::array::c_style | py::array::forcecast> arr;
        py::array_t<float, py::array::c_style | py::array::forcecast> arr1b;
        if (!d1_priors_obj.is_none()) {
            arr = d1_priors_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            ptr = arr.data();
        }
        if (!d1b_priors_obj.is_none()) {
            arr1b = d1b_priors_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            ptr1b = arr1b.data();
        }
        py::gil_scoped_release release;
        return eng.prepare_wave2(active_roots, ptr, ptr1b);
    }
    py::array_t<uint8_t> d2_obs_view() {
        return py::array_t<uint8_t>({eng.n_d2, deal::OBS_SIZE}, eng.d2_obs_u8.data(), py::cast(this));
    }
    py::array_t<uint8_t> d2_hist_view() {
        return py::array_t<uint8_t>({eng.n_d2, deal::HIST_BYTES}, eng.d2_hist_u8.data(), py::cast(this));
    }
    py::array_t<uint8_t> d2_priv_view() {
        return py::array_t<uint8_t>({eng.n_d2, deal::PRIV_OBS_SIZE}, eng.d2_priv_u8.data(), py::cast(this));
    }
    py::array_t<uint8_t> d2_mask_view() {
        return py::array_t<uint8_t>({eng.n_d2, eng.n_actions}, eng.d2_mask.data(), py::cast(this));
    }
    py::array_t<uint8_t> d2_is_own_seat_view() const {
        py::array_t<uint8_t> out(eng.n_d2);
        auto* ptr = out.mutable_data();
        for (int i = 0; i < eng.n_d2; ++i) {
            ptr[i] = (static_cast<int>(eng.d2_states[static_cast<size_t>(i)].to_act) ==
                      static_cast<int>(eng.d2_root_seat[static_cast<size_t>(i)])) ? 1 : 0;
        }
        return out;
    }
    py::tuple d1_respond_meta_view(int active_roots) const {
        int m = std::min(active_roots, eng.n_roots);
        py::array_t<int32_t> r_idx(eng.n_d1);
        py::array_t<int32_t> b_idx(eng.n_d1);
        auto* rp = r_idx.mutable_data();
        auto* bp = b_idx.mutable_data();
        for (int i = 0; i < eng.n_d1; ++i) { rp[i] = -1; bp[i] = -1; }
        for (int r = 0; r < m; ++r) {
            const auto& rg = eng.roots[static_cast<size_t>(r)];
            if (rg.shortcut_action >= 0) continue;
            for (const auto& plan : rg.plans) {
                if (plan.mode != committed::D1_OPP_RESPOND) continue;
                for (int sl : plan.resp.resp_d1_slot) {
                    if (sl >= 0 && sl < eng.n_d1) {
                        rp[sl] = r;
                        bp[sl] = mcts::classify_respond_bucket(eng.d1_states[static_cast<size_t>(sl)]);
                    }
                }
            }
        }
        return py::make_tuple(r_idx, b_idx);
    }
    py::tuple solve_and_finish(int active_roots, py::object d2_vals_obj,
                               float temperature = 0.0f, uint64_t sample_seed = 0) {
        int m = std::min(active_roots, eng.n_roots);
        const float* ptr = nullptr;
        py::array_t<float, py::array::c_style | py::array::forcecast> arr;
        if (!d2_vals_obj.is_none()) {
            arr = d2_vals_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            ptr = arr.data();
        }
        {
            py::gil_scoped_release release;
            eng.solve_and_finish(m, ptr, temperature, sample_seed);
        }
        py::array_t<int32_t> acts({m});
        py::array_t<float> pi({m, eng.n_actions});
        py::array_t<float> v({m});
        py::array_t<int32_t> evs({m});
        std::memcpy(acts.mutable_data(), eng.out_actions.data(), static_cast<size_t>(m) * sizeof(int32_t));
        std::memcpy(pi.mutable_data(), eng.out_pi.data(), static_cast<size_t>(m * eng.n_actions) * sizeof(float));
        std::memcpy(v.mutable_data(), eng.out_v.data(), static_cast<size_t>(m) * sizeof(float));
        std::memcpy(evs.mutable_data(), eng.out_evals.data(), static_cast<size_t>(m) * sizeof(int32_t));
        return py::make_tuple(acts, pi, v, evs);
    }
    py::array_t<int32_t> to_full_arr() const {
        py::array_t<int32_t> a({eng.n_actions});
        std::memcpy(a.mutable_data(), eng.to_full, static_cast<size_t>(eng.n_actions) * sizeof(int32_t));
        return a;
    }
    py::array_t<int32_t> to_compact_arr() const {
        py::array_t<int32_t> a({deal::NUM_ACTIONS});
        std::memcpy(a.mutable_data(), eng.to_compact, static_cast<size_t>(deal::NUM_ACTIONS) * sizeof(int32_t));
        return a;
    }
};

PYBIND11_MODULE(mcts_ext, m) {
    m.doc() = "C++17 Determinized PUCT Information-Set MCTS for Monopoly Deal v6.2";

    m.attr("OBS_SIZE") = deal::OBS_SIZE;
    m.attr("PRIV_OBS_SIZE") = deal::PRIV_OBS_SIZE;
    m.attr("HIST_BYTES") = deal::HIST_BYTES;
    m.attr("V62_ACTIONS") = deal::V62_ACTIONS;
    m.attr("A_MOVE_HOUSE") = deal::A_MOVE_HOUSE;
    m.attr("A_MOVE_HOTEL") = deal::A_MOVE_HOTEL;
    m.attr("A_LAY_HOMELESS") = deal::A_LAY_HOMELESS;
    m.attr("A_ATTACH_HOMELESS") = deal::A_ATTACH_HOMELESS;
    m.attr("A_RELEASE_WANY") = deal::A_RELEASE_WANY;
    m.attr("A_SLY_HOMELESS") = deal::A_SLY_HOMELESS;
    m.attr("A_FORCED_HOMELESS") = deal::A_FORCED_HOMELESS;
    m.attr("A_GIVE_HOMELESS") = deal::A_GIVE_HOMELESS;
    m.attr("A_HOUSE") = deal::A_HOUSE;
    m.attr("A_HOTEL") = deal::A_HOTEL;
    m.attr("NUM_ACTIONS") = deal::NUM_ACTIONS;
    m.attr("N_KINDS") = deal::N_KINDS;
    m.attr("DECK_SIZE") = deal::DECK_SIZE;
    m.attr("PHASE_PLAY") = deal::PLAY;
    m.attr("PHASE_GIVE") = deal::GIVE;
    m.attr("PHASE_RESPOND") = deal::RESPOND;
    m.attr("PHASE_PAY") = deal::PAY;
    m.attr("PHASE_DISCARD") = deal::DISCARD;
    m.attr("PTYPE_MONEY") = deal::MONEY_T;
    m.attr("PTYPE_SLY") = deal::SLY_T;
    m.attr("PTYPE_FORCED") = deal::FORCED_T;
    m.attr("PTYPE_DEALB") = deal::DEALB_T;
    m.attr("A_JSN") = deal::A_JSN;
    m.attr("A_ACCEPT") = deal::A_ACCEPT;
    m.attr("COUNTS") = []() {
        py::array_t<int32_t> arr(deal::N_KINDS);
        int32_t* p = arr.mutable_data();
        for (int k = 0; k < deal::N_KINDS; ++k) p[k] = deal::COUNTS[k];
        return arr;
    }();

    py::class_<DealCPP>(m, "DealCPP")
        .def(py::init<int, uint64_t, int, int, bool, bool, bool>(),
             py::arg("n") = 4, py::arg("seed") = 0, py::arg("max_turns") = 200,
             py::arg("wild_cap") = -1, py::arg("all_wild_sets") = false,
             py::arg("double_any_rent") = true, py::arg("playmdeal_classic") = false)
        .def("reset", &DealCPP::reset)
        .def("step", &DealCPP::step)
        .def("load_from_py_deal", &DealCPP::load_from_py_deal)
        .def("clone", &DealCPP::clone)
        .def("determinize_copy", &DealCPP::determinize_copy)
        .def("determinize_weighted40_copy", &DealCPP::determinize_weighted40_copy)
        .def("legal_mask", &DealCPP::legal_mask)
        .def("observation_bytes", &DealCPP::observation_bytes)
        .def("history_bytes", &DealCPP::history_bytes)
        .def("returns", &DealCPP::returns)
        .def("eval_heuristic", &DealCPP::eval_heuristic)
        .def("kind_counts", &DealCPP::kind_counts)
        .def("total_cards", &DealCPP::total_cards)
        .def("hand_counts", &DealCPP::hand_counts)
        .def("hand_sum", &DealCPP::hand_sum)
        .def("sets", &DealCPP::sets)
        .def("bank_total", &DealCPP::bank_total)
        .def("has_one_step_win", &DealCPP::has_one_step_win)
        .def("can_win_det", &DealCPP::can_win_det)
        .def("find_det_win_action", &DealCPP::find_det_win_action)
        .def("action_is_immediate_win", &DealCPP::action_is_immediate_win)
        .def("fast_rollout_action", &DealCPP::fast_rollout_action)
        .def("check_invariants", &DealCPP::check_invariants)
        .def_property_readonly("n", [](const DealCPP& d) { return int(d.st.n); })
        .def_property_readonly("playmdeal_classic", [](const DealCPP& d) { return bool(d.st.playmdeal_classic); })
        .def_property_readonly("wild_cap", [](const DealCPP& d) { return int(d.st.wild_cap); })
        .def_property_readonly("wild_left", [](const DealCPP& d) { return int(d.st.wild_left); })
        .def_property_readonly("deck_len", [](const DealCPP& d) { return int(d.st.deck_len); })
        .def_property_readonly("n_disc", [](const DealCPP& d) { return int(d.st.n_disc); })
        .def_property_readonly("done", [](const DealCPP& d) { return bool(d.st.done); })
        .def_property_readonly("winner", [](const DealCPP& d) { return int(d.st.winner); })
        .def_property_readonly("to_act", [](const DealCPP& d) { return int(d.st.to_act); })
        .def_property_readonly("turn", [](const DealCPP& d) { return int(d.st.turn); })
        .def_property_readonly("turn_count", [](const DealCPP& d) { return int(d.st.turn_count); })
        .def_property_readonly("phase", [](const DealCPP& d) { return int(d.st.phase); })
        .def_property_readonly("plays", [](const DealCPP& d) { return int(d.st.plays); })
        .def_property_readonly("ptype", [](const DealCPP& d) { return int(d.st.ptype); })
        .def_property_readonly("actor", [](const DealCPP& d) { return int(d.st.actor); })
        .def_property_readonly("pt", [](const DealCPP& d) { return int(d.st.pt); })
        .def_property_readonly("parg0", [](const DealCPP& d) { return int(d.st.parg0); })
        .def_property_readonly("owed", [](const DealCPP& d) { return int(d.st.owed); });

    py::class_<DealBatchCPP>(m, "DealBatchCPP")
        .def(py::init<int, int, uint64_t, int, int, bool>(),
             py::arg("n_envs"), py::arg("n_players") = 4, py::arg("base_seed") = 0,
             py::arg("max_turns") = 200, py::arg("wild_cap") = -1,
             py::arg("playmdeal_classic") = false)
        .def_readonly("n_envs", &DealBatchCPP::n_envs)
        .def_readonly("n_players", &DealBatchCPP::n_players)
        .def_readonly("n_actions", &DealBatchCPP::n_actions)
        .def_readonly("playmdeal_classic", &DealBatchCPP::playmdeal_classic)
        .def("reset_env", &DealBatchCPP::reset_env)
        .def("step_env_compact", &DealBatchCPP::step_env_compact)
        .def("step_env_raw", &DealBatchCPP::step_env_raw)
        .def("auto_advance_all", &DealBatchCPP::auto_advance_all)
        .def("gather_obs_mask", &DealBatchCPP::gather_obs_mask)
        .def("gather_obs_mask_hist", &DealBatchCPP::gather_obs_mask_hist)
        .def("gather_priv_obs", &DealBatchCPP::gather_priv_obs)
        .def("done_flags", &DealBatchCPP::done_flags)
        .def("winners", &DealBatchCPP::winners)
        .def("to_acts", &DealBatchCPP::to_acts)
        .def("phases", &DealBatchCPP::phases)
        .def("plays", &DealBatchCPP::plays)
        .def("clone_env", &DealBatchCPP::clone_env)
        .def("ptypes", &DealBatchCPP::ptypes)
        .def("parg0s", &DealBatchCPP::parg0s)
        .def("env_has_one_step_win", &DealBatchCPP::env_has_one_step_win)
        .def("env_action_is_win", &DealBatchCPP::env_action_is_win)
        .def("env_bank_total", &DealBatchCPP::env_bank_total)
        .def("env_jsn_legal", &DealBatchCPP::env_jsn_legal)
        .def("turn_counts", &DealBatchCPP::turn_counts)
        .def("load_crn_worlds_from_py_deal", &DealBatchCPP::load_crn_worlds_from_py_deal)
        .def("step_batch_compact", &DealBatchCPP::step_batch_compact)
        .def("auto_advance_horizon", &DealBatchCPP::auto_advance_horizon,
             py::arg("indices"), py::arg("root_seat"), py::arg("target_tc"), py::arg("use_det_win") = true)
        .def("gather_obs_mask_hist_anti_pp", &DealBatchCPP::gather_obs_mask_hist_anti_pp)
        .def("gather_critic_from_seat", &DealBatchCPP::gather_critic_from_seat);

    py::class_<MCTSForestPy>(m, "MCTSForest")
        .def(py::init<int, int, int, float, int, float, int, bool, bool, bool>(),
             py::arg("n_roots"), py::arg("n_players") = 4, py::arg("n_dets") = 8,
             py::arg("c_puct") = 1.5f, py::arg("rollout_steps") = 12,
             py::arg("rollout_blend") = 1.0f, py::arg("n_threads") = 4,
             py::arg("playmdeal_classic") = false, py::arg("anti_pingpong") = true,
             py::arg("exact_det_win") = true)
        .def_property_readonly("n_roots", [](const MCTSForestPy& f) { return f.forest.n_roots; })
        .def_property_readonly("n_players", [](const MCTSForestPy& f) { return f.forest.n_players; })
        .def_property_readonly("n_dets", [](const MCTSForestPy& f) { return f.forest.n_dets; })
        .def_property_readonly("n_actions", [](const MCTSForestPy& f) { return f.forest.n_actions; })
        .def_property_readonly("n_leaves", [](const MCTSForestPy& f) { return f.forest.n_leaves; })
        .def_property_readonly("playmdeal_classic", [](const MCTSForestPy& f) { return f.forest.playmdeal_classic; })
        .def_property_readonly("anti_pingpong", [](const MCTSForestPy& f) { return f.forest.anti_pingpong; })
        .def_property_readonly("exact_det_win", [](const MCTSForestPy& f) { return f.forest.exact_det_win; })
        .def("reset_roots_from_deals", &MCTSForestPy::reset_roots_from_deals)
        .def("reset_roots_from_batch", &MCTSForestPy::reset_roots_from_batch)
        .def("reset_roots_from_py_deals", &MCTSForestPy::reset_roots_from_py_deals,
             py::arg("py_deals"), py::arg("seeds"), py::arg("py_hists") = py::none(),
             py::arg("root_free_masks") = py::none())
        .def("root_obs_view", &MCTSForestPy::root_obs_view)
        .def("root_hist_view", &MCTSForestPy::root_hist_view)
        .def("root_mask_view", &MCTSForestPy::root_mask_view)
        .def("expand_roots", &MCTSForestPy::expand_roots,
             py::arg("active_roots"), py::arg("root_priors"), py::arg("root_dir_eps") = 0.0f)
        .def("select_leaves", &MCTSForestPy::select_leaves)
        .def("leaf_obs_view", &MCTSForestPy::leaf_obs_view)
        .def("leaf_hist_view", &MCTSForestPy::leaf_hist_view)
        .def("leaf_priv_view", &MCTSForestPy::leaf_priv_view)
        .def("leaf_mask_view", &MCTSForestPy::leaf_mask_view)
        .def("expand_and_backup", &MCTSForestPy::expand_and_backup)
        .def("finish_search", &MCTSForestPy::finish_search,
             py::arg("active_roots"), py::arg("temperature") = 0.0f, py::arg("sample_seed") = 0,
             py::arg("q_weight") = 0.0f, py::arg("root_aux_probs") = py::none(),
             py::arg("belief_beta") = 0.0f)
        .def("to_full", &MCTSForestPy::to_full_arr)
        .def("to_compact", &MCTSForestPy::to_compact_arr)
        .def("root_shortcuts", &MCTSForestPy::root_shortcuts);

    py::class_<ISMCTSForestPy>(m, "ISMCTSForest")
        .def(py::init<int, int, int, float, int, float, int, bool, bool, bool, bool, bool, float, bool, int, float, int, float>(),
             py::arg("n_roots"), py::arg("n_players") = 4, py::arg("n_dets") = 16,
             py::arg("c_puct") = 1.5f, py::arg("rollout_steps") = 12,
             py::arg("rollout_blend") = 1.0f, py::arg("n_threads") = 4,
             py::arg("playmdeal_classic") = false, py::arg("anti_pingpong") = true,
             py::arg("exact_det_win") = true, py::arg("world_priors") = true,
             py::arg("use_cfr") = false, py::arg("cfr_alpha") = 4.0f,
             py::arg("cheat_oracle") = false,
             py::arg("cfr_burnin_sims") = 0, py::arg("cfr_power") = 0.0f,
             py::arg("vl_k") = 1, py::arg("vloss_weight") = 1.0f)
        .def_property_readonly("vl_k", [](const ISMCTSForestPy& f) { return f.forest.vl_k; })
        .def_property_readonly("vloss_weight", [](const ISMCTSForestPy& f) { return f.forest.vloss_weight; })
        .def_property_readonly("cheat_oracle", [](const ISMCTSForestPy& f) { return f.forest.cheat_oracle; })
        .def_property_readonly("cfr_burnin_sims", [](const ISMCTSForestPy& f) { return f.forest.cfr_burnin_sims; })
        .def_property_readonly("cfr_power", [](const ISMCTSForestPy& f) { return f.forest.cfr_power; })
        .def_property_readonly("n_roots", [](const ISMCTSForestPy& f) { return f.forest.n_roots; })
        .def_property_readonly("n_players", [](const ISMCTSForestPy& f) { return f.forest.n_players; })
        .def_property_readonly("n_dets", [](const ISMCTSForestPy& f) { return f.forest.n_dets; })
        .def_property_readonly("n_actions", [](const ISMCTSForestPy& f) { return f.forest.n_actions; })
        .def_property_readonly("n_leaves", [](const ISMCTSForestPy& f) { return f.forest.n_leaves; })
        .def_property_readonly("n_need_prior", [](const ISMCTSForestPy& f) { return f.forest.n_need_prior; })
        .def_property_readonly("playmdeal_classic", [](const ISMCTSForestPy& f) { return f.forest.playmdeal_classic; })
        .def_property_readonly("anti_pingpong", [](const ISMCTSForestPy& f) { return f.forest.anti_pingpong; })
        .def_property_readonly("exact_det_win", [](const ISMCTSForestPy& f) { return f.forest.exact_det_win; })
        .def_property_readonly("world_priors", [](const ISMCTSForestPy& f) { return f.forest.world_priors; })
        .def_property_readonly("use_cfr", [](const ISMCTSForestPy& f) { return f.forest.use_cfr; })
        .def_property_readonly("cfr_alpha", [](const ISMCTSForestPy& f) { return f.forest.cfr_alpha; })
        .def("reset_roots_from_deals", &ISMCTSForestPy::reset_roots_from_deals)
        .def("reset_roots_from_batch", &ISMCTSForestPy::reset_roots_from_batch)
        .def("reset_roots_from_py_deals", &ISMCTSForestPy::reset_roots_from_py_deals,
             py::arg("py_deals"), py::arg("seeds"), py::arg("py_hists") = py::none(),
             py::arg("root_free_masks") = py::none())
        .def("root_obs_view", &ISMCTSForestPy::root_obs_view)
        .def("root_hist_view", &ISMCTSForestPy::root_hist_view)
        .def("root_mask_view", &ISMCTSForestPy::root_mask_view)
        .def("expand_roots", &ISMCTSForestPy::expand_roots,
             py::arg("active_roots"), py::arg("root_priors"), py::arg("root_dir_eps") = 0.0f)
        .def("set_root_belief", &ISMCTSForestPy::set_root_belief,
             py::arg("active_roots"), py::arg("root_aux_probs"), py::arg("belief_beta") = 0.0f)
        .def("set_use_es_log_map", &ISMCTSForestPy::set_use_es_log_map, py::arg("flag") = false)
        .def("set_obs_branch_passgo", &ISMCTSForestPy::set_obs_branch_passgo, py::arg("flag") = false)
        .def("set_root_dbr_respond", &ISMCTSForestPy::set_root_dbr_respond,
             py::arg("active_roots"), py::arg("probs18") = py::none())
        .def("set_root_belief40", &ISMCTSForestPy::set_root_belief40,
             py::arg("active_roots"), py::arg("root_p40"), py::arg("belief40_beta") = 0.0f)
        .def("root_belief_features", &ISMCTSForestPy::root_belief_features)
        .def("check_early_stop", &ISMCTSForestPy::check_early_stop)
        .def("set_record_root_vals", &ISMCTSForestPy::set_record_root_vals)
        .def("select_leaves", &ISMCTSForestPy::select_leaves)
        .def("select_leaves_forced", &ISMCTSForestPy::select_leaves_forced)
        .def("get_root_val_log", &ISMCTSForestPy::get_root_val_log)
        .def("leaf_obs_view", &ISMCTSForestPy::leaf_obs_view)
        .def("leaf_hist_view", &ISMCTSForestPy::leaf_hist_view)
        .def("leaf_priv_view", &ISMCTSForestPy::leaf_priv_view)
        .def("leaf_mask_view", &ISMCTSForestPy::leaf_mask_view)
        .def("leaf_root_idx_view", &ISMCTSForestPy::leaf_root_idx_view)
        .def("leaf_is_own_seat_view", &ISMCTSForestPy::leaf_is_own_seat_view)
        .def("leaf_need_prior_view", &ISMCTSForestPy::leaf_need_prior_view)
        .def("expand_and_backup", &ISMCTSForestPy::expand_and_backup)
        .def("finish_search", &ISMCTSForestPy::finish_search,
             py::arg("active_roots"), py::arg("temperature") = 0.0f, py::arg("sample_seed") = 0,
             py::arg("q_weight") = 0.0f, py::arg("root_aux_probs") = py::none(),
             py::arg("belief_beta") = 0.0f)
        .def("to_full", &ISMCTSForestPy::to_full_arr)
        .def("to_compact", &ISMCTSForestPy::to_compact_arr)
        .def("root_shortcuts", &ISMCTSForestPy::root_shortcuts)
        .def("root_q", &ISMCTSForestPy::root_q)
        .def("tree_stats", &ISMCTSForestPy::tree_stats);

    py::class_<EPIMCBatchEnginePy>(m, "EPIMCBatchEngine")
        .def(py::init<int, int, int, int, int, int, int, float, int, bool, bool, bool, int, float, bool, float, float>(),
             py::arg("n_roots"), py::arg("n_players") = 2, py::arg("K_worlds") = 64,
             py::arg("B0_max") = 10, py::arg("B1_max") = 4, py::arg("min_pg_bucket") = 6,
             py::arg("cfr_iters") = 200, py::arg("pikl_tau") = 0.08f, py::arg("n_threads") = 4,
             py::arg("playmdeal_classic") = true, py::arg("anti_pingpong") = true,
             py::arg("exact_det_win") = true,
             py::arg("opp_reply_b1") = 0, py::arg("opp_pikl_tau") = 0.10f,
             py::arg("enable_d3_own_combo") = false, py::arg("d3_split_thresh") = 0.70f,
             py::arg("own_pikl_tau") = 0.030f)
        .def_property_readonly("n_roots", [](const EPIMCBatchEnginePy& f) { return f.eng.n_roots; })
        .def_property_readonly("n_actions", [](const EPIMCBatchEnginePy& f) { return f.eng.n_actions; })
        .def_property_readonly("n_d1", [](const EPIMCBatchEnginePy& f) { return f.eng.n_d1; })
        .def_property_readonly("n_d1b", [](const EPIMCBatchEnginePy& f) { return f.eng.n_d1b; })
        .def_property_readonly("n_d2", [](const EPIMCBatchEnginePy& f) { return f.eng.n_d2; })
        .def("set_use_es_log_map", &EPIMCBatchEnginePy::set_use_es_log_map, py::arg("flag") = false)
        .def("reset_roots_from_batch", &EPIMCBatchEnginePy::reset_roots_from_batch)
        .def("reset_roots_from_py_deals", &EPIMCBatchEnginePy::reset_roots_from_py_deals,
             py::arg("py_deals"), py::arg("seeds"), py::arg("py_hists") = py::none(),
             py::arg("root_free_masks") = py::none())
        .def("root_obs_view", &EPIMCBatchEnginePy::root_obs_view)
        .def("root_hist_view", &EPIMCBatchEnginePy::root_hist_view)
        .def("root_mask_view", &EPIMCBatchEnginePy::root_mask_view)
        .def("root_belief_features", &EPIMCBatchEnginePy::root_belief_features)
        .def("set_root_belief40", &EPIMCBatchEnginePy::set_root_belief40,
             py::arg("active_roots"), py::arg("root_p40"), py::arg("belief40_beta") = 0.0f)
        .def("prepare_wave1", &EPIMCBatchEnginePy::prepare_wave1,
             py::arg("active_roots"), py::arg("root_priors") = py::none())
        .def("d1_obs_view", &EPIMCBatchEnginePy::d1_obs_view)
        .def("d1_hist_view", &EPIMCBatchEnginePy::d1_hist_view)
        .def("d1_mask_view", &EPIMCBatchEnginePy::d1_mask_view)
        .def("prepare_wave1b", &EPIMCBatchEnginePy::prepare_wave1b,
             py::arg("active_roots"), py::arg("d1_priors") = py::none())
        .def("d1b_obs_view", &EPIMCBatchEnginePy::d1b_obs_view)
        .def("d1b_hist_view", &EPIMCBatchEnginePy::d1b_hist_view)
        .def("d1b_mask_view", &EPIMCBatchEnginePy::d1b_mask_view)
        .def("prepare_wave2", &EPIMCBatchEnginePy::prepare_wave2,
             py::arg("active_roots"), py::arg("d1_priors") = py::none(),
             py::arg("d1b_priors") = py::none())
        .def("d2_obs_view", &EPIMCBatchEnginePy::d2_obs_view)
        .def("d2_hist_view", &EPIMCBatchEnginePy::d2_hist_view)
        .def("d2_priv_view", &EPIMCBatchEnginePy::d2_priv_view)
        .def("d2_is_own_seat_view", &EPIMCBatchEnginePy::d2_is_own_seat_view)
        .def("d1_respond_meta_view", &EPIMCBatchEnginePy::d1_respond_meta_view)
        .def("d2_mask_view", &EPIMCBatchEnginePy::d2_mask_view)
        .def("solve_and_finish", &EPIMCBatchEnginePy::solve_and_finish,
             py::arg("active_roots"), py::arg("d2_values_col0") = py::none(),
             py::arg("temperature") = 0.0f, py::arg("sample_seed") = 0)
        .def("to_full", &EPIMCBatchEnginePy::to_full_arr)
        .def("to_compact", &EPIMCBatchEnginePy::to_compact_arr)
        .def("root_candidates", [](const EPIMCBatchEnginePy& f, int r) {
            if (r < 0 || r >= f.eng.n_roots) throw std::out_of_range("root_candidates: r out of range");
            const auto& rg = f.eng.roots[static_cast<size_t>(r)];
            py::list out;
            for (const auto& c : rg.last_cands) {
                out.append(py::make_tuple(c.compact_a, c.q_reg, c.q_raw, c.root_prior));
            }
            return out;
        })
        .def("root_b40_state", [](const EPIMCBatchEnginePy& f, int r) {
            if (r < 0 || r >= f.eng.n_roots) throw std::out_of_range("root_b40_state: r out of range");
            const auto& rg = f.eng.roots[static_cast<size_t>(r)];
            py::array_t<float> w(deal::N_KINDS);
            std::memcpy(w.mutable_data(), rg.belief40_w, deal::N_KINDS * sizeof(float));
            return py::make_tuple(w, rg.p40_jsn);
        });
}
