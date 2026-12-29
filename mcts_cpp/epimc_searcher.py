#!/usr/bin/env python3
"""F2 Track B: EPIMCSearcher — Drop-in Committed EPIMC (d=2) Searcher on top of committed_core.hpp."""
from __future__ import annotations

import os
from typing import Any, List, Optional, Tuple
import numpy as np
import torch

import mcts_ext
import net as deal_net
try:
    import belief40_runtime as b40_rt
except ImportError:
    b40_rt = None


class EPIMCSearcher:
    """Drop-in replacement for MCTSSearcher backed by C++17 committed::EPIMCBatchEngine."""

    def __init__(
        self,
        ckpt_path: str,
        n_roots: int = 1,
        n_players: int = 2,
        K_worlds: int = 64,
        B0_max: int = 10,
        B1_max: int = 4,
        min_pg_bucket: int = 6,
        cfr_iters: int = 200,
        pikl_tau: float = 0.08,
        n_threads: int = 4,
        device: str = "mps",
        prior_temp: float = 1.05,
        belief40_ckpt: Optional[str] = None,
        belief40_beta: float = 0.0,
        use_es_log_map: bool = False,
        use_v_win: bool = True,
        playmdeal_classic: bool = True,
        anti_pingpong: bool = True,
        exact_det_win: bool = True,
        opp_reply_b1: int = 0,
        opp_pikl_tau: float = 0.10,
        enable_d3_own_combo: bool = False,
        d3_split_thresh: float = 0.70,
        own_pikl_tau: float = 0.030,
        max_nn_batch: int = 2048,
        shared_net: Optional[Any] = None,
        shared_ckpt: Optional[Any] = None,
        shared_b40: Optional[Any] = None,
    ) -> None:
        self.device = torch.device(device)
        self.n_roots = int(n_roots)
        self.n_players = int(n_players)
        self.K_worlds = int(K_worlds)
        self.prior_temp = max(1e-3, float(prior_temp))
        self.use_v_win = bool(use_v_win)
        self.max_nn_batch = max(256, int(max_nn_batch))

        if shared_net is not None:
            self.net = shared_net
            self.ckpt = shared_ckpt
        else:
            self.net, self.ckpt = deal_net.load_checkpoint(
                ckpt_path, device=self.device, amp="none", include_critic=True
            )
            self.net.eval()
        self.use_gru = bool(getattr(self.net, "use_gru", False))
        self.use_history = bool(getattr(self.net, "use_history", False))
        self.net_n_actions = int(getattr(self.net, "n_actions", 886))

        self.b40_beta = float(belief40_beta)
        if shared_b40 is not None and self.b40_beta > 0.0:
            self.belief40_model = shared_b40
        elif belief40_ckpt and self.b40_beta > 0.0:
            from belief40_runtime import Belief40Model
            self.belief40_model = Belief40Model(belief40_ckpt, device=self.device)
        else:
            self.belief40_model = None

        self.eng = mcts_ext.EPIMCBatchEngine(
            n_roots=self.n_roots,
            n_players=self.n_players,
            K_worlds=self.K_worlds,
            B0_max=int(B0_max),
            B1_max=int(B1_max),
            min_pg_bucket=int(min_pg_bucket),
            cfr_iters=int(cfr_iters),
            pikl_tau=float(pikl_tau),
            n_threads=int(n_threads),
            playmdeal_classic=bool(playmdeal_classic),
            anti_pingpong=bool(anti_pingpong),
            exact_det_win=bool(exact_det_win),
            opp_reply_b1=int(opp_reply_b1),
            opp_pikl_tau=float(opp_pikl_tau),
            enable_d3_own_combo=bool(enable_d3_own_combo),
            d3_split_thresh=float(d3_split_thresh),
            own_pikl_tau=float(own_pikl_tau),
        )
        self.eng.set_use_es_log_map(bool(use_es_log_map))
        self.to_full = self.eng.to_full()
        self.to_compact = self.eng.to_compact()
        self.n_actions = int(self.eng.n_actions)
        self.last_root_h_new: Optional[torch.Tensor] = None
        self.last_root_b40_h_new: Optional[torch.Tensor] = None
        self.total_d1_evals = 0
        self.total_d1b_evals = 0
        self.total_d2_evals = 0
        self.total_searches = 0

        class _ForestShim:
            def __init__(self, parent: "EPIMCSearcher") -> None:
                self._p = parent
            def tree_stats(self, m: int) -> dict:
                return {"total_nodes": int(self._p.eng.n_d1 + self._p.eng.n_d1b + self._p.eng.n_d2), "non_shortcut_roots": int(m)}
        self.forest = _ForestShim(self)

    def reset_h(self, batch_size: int) -> Optional[torch.Tensor]:
        if not self.use_gru:
            return None
        return self.net.reset_h(batch_size, self.n_players, device=self.device)

    def reset_b40_h(self, batch_size: int) -> Optional[torch.Tensor]:
        if self.belief40_model is None:
            return None
        return self.belief40_model.reset_h(batch_size, self.n_players)

    @torch.inference_mode()
    def _eval_policy_chunked(
        self,
        obs_np: np.ndarray,
        hist_np: Optional[np.ndarray],
        mask_np: np.ndarray,
        h_prev: Optional[torch.Tensor] = None,
        temp: float = 1.0,
    ) -> Tuple[np.ndarray, Optional[torch.Tensor]]:
        n = int(obs_np.shape[0])
        if n == 0:
            return np.zeros((0, self.n_actions), dtype=np.float32), None
        out = np.zeros((n, self.n_actions), dtype=np.float32)
        h_new_out = None
        bs = self.max_nn_batch
        for s in range(0, n, bs):
            e = min(n, s + bs)
            obs_t = torch.from_numpy(obs_np[s:e]).to(self.device)
            hist_t = torch.from_numpy(hist_np[s:e]).to(self.device) if (self.use_history and hist_np is not None) else None
            full_m = torch.from_numpy(mask_np[s:e].astype(np.bool_, copy=False)).to(self.device)
            mask_t = full_m[:, : self.net_n_actions] if full_m.shape[1] > self.net_n_actions else full_m
            x_enc = self.net.encode_obs(obs_t)
            if self.use_gru and h_prev is not None:
                logits, _, h_new = self.net.forward_actor_step(
                    x_enc, mask_t, h_prev=h_prev[s:e], hist_u8=hist_t, return_aux=False
                )
                if s == 0 and e == n:
                    h_new_out = h_new
            elif self.use_gru:
                # Zero-init GRU for internal D1 states (stateless policy readout)
                h0 = self.net.reset_h(e - s, self.n_players, device=self.device)[:, 0, :]
                logits, _, _ = self.net.forward_actor_step(
                    x_enc, mask_t, h_prev=h0, hist_u8=hist_t, return_aux=False
                )
            elif self.use_history:
                logits, _ = self.net.forward_encoded(x_enc, mask_t, hist_u8=hist_t)
            else:
                logits, _ = self.net.forward_encoded(x_enc, mask_t)
            if full_m.shape[1] > self.net_n_actions:
                pad = torch.full((e - s, full_m.shape[1] - self.net_n_actions), -1e9, device=self.device, dtype=logits.dtype)
                logits = torch.cat([logits, pad], dim=-1)
            probs = torch.softmax(logits.float() / temp, dim=-1)
            out[s:e] = probs.cpu().numpy()
        return out, h_new_out

    @torch.inference_mode()
    def _eval_critic_col0_winprob(
        self,
        obs_np: np.ndarray,
        hist_np: Optional[np.ndarray],
        priv_np: np.ndarray,
    ) -> np.ndarray:
        """Evaluate XL26 privileged critic -> Col-0 win probability in [0, 1]."""
        n = int(obs_np.shape[0])
        if n == 0:
            return np.zeros((0,), dtype=np.float32)
        out = np.zeros((n,), dtype=np.float32)
        bs = self.max_nn_batch
        for s in range(0, n, bs):
            e = min(n, s + bs)
            obs_t = torch.from_numpy(obs_np[s:e]).to(self.device)
            priv_t = torch.from_numpy(priv_np[s:e]).to(self.device)
            hist_t = torch.from_numpy(hist_np[s:e]).to(self.device) if (self.use_history and hist_np is not None) else None
            x_enc = self.net.encode_obs(obs_t)
            if self.use_history:
                x_c = self.net.encode_critic_input(x_enc, priv_t, hist_u8=hist_t, obs_u8=obs_t)
            else:
                x_c = self.net.encode_critic_input(x_enc, priv_t, obs_u8=obs_t)
            if self.use_v_win and getattr(self.net, "v_win", None) is not None:
                vals = self.net.forward_critic_win_encoded(x_c)
            else:
                vals = self.net.forward_critic_encoded(x_c)
            # Map [-1, +1] -> [0, 1] win probability for Col-0 (to_act)
            v0 = 0.5 * (vals[:, 0].float() + 1.0)
            out[s:e] = torch.clamp(v0, 0.0, 1.0).cpu().numpy()
        return out

    def _run_search_active(
        self,
        m: int,
        temperature: float = 0.0,
        sample_seed: int = 0,
        root_h_prev: Optional[torch.Tensor] = None,
        root_b40_h_prev: Optional[torch.Tensor] = None,
        root_opp_sig: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Wave 0: root priors + optional belief-40
        r_obs = self.eng.root_obs_view(m)
        r_hist = self.eng.root_hist_view(m) if self.use_history else None
        r_mask = self.eng.root_mask_view(m)
        root_priors, h_new = self._eval_policy_chunked(r_obs, r_hist, r_mask, h_prev=root_h_prev, temp=self.prior_temp)
        self.last_root_h_new = h_new

        if self.belief40_model is not None and self.b40_beta > 0.0:
            rem40, opp_n = self.eng.root_belief_features(m)
            p40, b40_h_new = self.belief40_model.step(
                r_obs, self.eng.root_hist_view(m), rem40, opp_n,
                opp_sig_np=root_opp_sig, h_prev=root_b40_h_prev,
            )
            self.last_root_b40_h_new = b40_h_new
            self.eng.set_root_belief40(m, p40.astype(np.float32, copy=False), self.b40_beta)
        else:
            self.last_root_b40_h_new = None
            self.eng.set_root_belief40(m, None, 0.0)

        # Wave 1: Depth-1 policy evals (opp RESPOND JSN likelihoods + Pass Go bucket reps)
        n_d1 = self.eng.prepare_wave1(m, root_priors)
        self.total_d1_evals += int(n_d1)
        if n_d1 > 0:
            d1_priors, _ = self._eval_policy_chunked(
                self.eng.d1_obs_view(),
                self.eng.d1_hist_view() if self.use_history else None,
                self.eng.d1_mask_view(),
                h_prev=None,
                temp=1.0,  # un-tempered true neural pi_opp likelihoods!
            )
        else:
            d1_priors = None

        # Wave 1b (v2): Tiny rep-only policy evals for plays_left==1 3rd-play combo completion
        n_d1b = self.eng.prepare_wave1b(m, d1_priors)
        self.total_d1b_evals += int(n_d1b)
        if n_d1b > 0:
            d1b_priors, _ = self._eval_policy_chunked(
                self.eng.d1b_obs_view(),
                self.eng.d1b_hist_view() if self.use_history else None,
                self.eng.d1b_mask_view(),
                h_prev=None,
                temp=1.0,
            )
        else:
            d1b_priors = None

        # Wave 2: Depth-2/3 critic-only zero-sum Col-0 leaf evals
        n_d2 = self.eng.prepare_wave2(m, d1_priors, d1b_priors)
        self.total_d2_evals += int(n_d2)
        if n_d2 > 0:
            d2_vals = self._eval_critic_col0_winprob(
                self.eng.d2_obs_view(),
                self.eng.d2_hist_view() if self.use_history else None,
                self.eng.d2_priv_view(),
            )
        else:
            d2_vals = None

        # Wave 3: Exact 200-iter DCFR subgame solve + finish
        acts, pi, v, evs = self.eng.solve_and_finish(m, d2_vals, float(temperature), int(sample_seed))
        self.total_searches += m
        return acts, pi, v, evs

    def search_py_deals(
        self,
        py_deals: List[Any],
        seeds: List[int],
        temperature: float = 0.0,
        sample_seed: int = 0,
        py_hists: Optional[List[Any]] = None,
        root_h_prev: Optional[torch.Tensor] = None,
        root_free_masks: Optional[np.ndarray] = None,
        root_b40_h_prev: Optional[torch.Tensor] = None,
        root_opp_sig: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        m = len(py_deals)
        self.eng.reset_roots_from_py_deals(py_deals, [int(s) for s in seeds], py_hists, root_free_masks)
        return self._run_search_active(
            m, temperature=temperature, sample_seed=sample_seed,
            root_h_prev=root_h_prev, root_b40_h_prev=root_b40_h_prev,
            root_opp_sig=root_opp_sig,
        )

    def search_batch(
        self,
        batch: Any,
        env_indices: List[int],
        seeds: List[int],
        temperature: float = 0.0,
        sample_seed: int = 0,
        root_h_prev: Optional[torch.Tensor] = None,
        root_b40_h_prev: Optional[torch.Tensor] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        m = len(env_indices)
        self.eng.reset_roots_from_batch(batch, [int(i) for i in env_indices], [int(s) for s in seeds])
        return self._run_search_active(
            m, temperature=temperature, sample_seed=sample_seed,
            root_h_prev=root_h_prev, root_b40_h_prev=root_b40_h_prev,
        )


class HybridPassGoSearcher:
    """Routes Pass-Go-legal PLAY roots to EPIMC v3 and all other roots to Prod ISTree 64x64.

    Shares one single XL26 network + one single Belief40Model (ZERO extra VRAM) and maintains
    100% continuous per-slot GRU/b40 hidden states across hybrid routing boundaries.
    """

    def __init__(
        self,
        istree_searcher: Any,
        ckpt_path: str,
        n_roots: int = 1,
        n_players: int = 2,
        K_worlds: int = 96,
        B0_max: int = 10,
        B1_max: int = 4,
        min_pg_bucket: int = 6,
        cfr_iters: int = 200,
        pikl_tau: float = 0.08,
        n_threads: int = 4,
        device: str = "mps",
        prior_temp: float = 1.05,
        belief40_ckpt: Optional[str] = None,
        belief40_beta: float = 1.0,
        use_es_log_map: bool = False,
        use_v_win: bool = True,
        playmdeal_classic: bool = True,
        anti_pingpong: bool = True,
        exact_det_win: bool = True,
        opp_reply_b1: int = 0,
        opp_pikl_tau: float = 0.10,
        enable_d3_own_combo: bool = True,
        d3_split_thresh: float = 0.70,
        own_pikl_tau: float = 0.008,
        max_nn_batch: int = 2048,
    ) -> None:
        self.istree = istree_searcher
        self.epimc = EPIMCSearcher(
            ckpt_path,
            n_roots=n_roots,
            n_players=n_players,
            K_worlds=K_worlds,
            B0_max=B0_max,
            B1_max=B1_max,
            min_pg_bucket=min_pg_bucket,
            cfr_iters=cfr_iters,
            pikl_tau=pikl_tau,
            n_threads=n_threads,
            device=device,
            prior_temp=prior_temp,
            belief40_ckpt=belief40_ckpt,
            belief40_beta=belief40_beta,
            use_es_log_map=use_es_log_map,
            use_v_win=use_v_win,
            playmdeal_classic=playmdeal_classic,
            anti_pingpong=anti_pingpong,
            exact_det_win=exact_det_win,
            opp_reply_b1=opp_reply_b1,
            opp_pikl_tau=opp_pikl_tau,
            enable_d3_own_combo=enable_d3_own_combo,
            d3_split_thresh=d3_split_thresh,
            own_pikl_tau=own_pikl_tau,
            max_nn_batch=max_nn_batch,
            shared_net=istree_searcher.net,
            shared_ckpt=istree_searcher.ckpt,
            shared_b40=getattr(istree_searcher, "belief40_model", None),
        )
        self.device = self.istree.device
        self.net = self.istree.net
        self.ckpt = self.istree.ckpt
        self.use_gru = self.istree.use_gru
        self.use_history = self.istree.use_history
        self.belief40_model = getattr(self.istree, "belief40_model", None)
        self.to_full = self.istree.to_full
        self.to_compact = self.istree.to_compact
        self.n_actions = int(self.istree.n_actions)
        self.last_root_h_new: Optional[torch.Tensor] = None
        self.last_root_b40_h_new: Optional[torch.Tensor] = None
        self._last_pg_n = 0
        self._last_is_n = 0
        self.total_pg_routes = 0
        self.total_is_routes = 0

        import engine_v62 as _E
        self._E_PLAY = _E.PLAY
        self._E_A_PASSGO = _E.A_PASSGO

        class _HybridForestShim:
            def __init__(self, parent: "HybridPassGoSearcher") -> None:
                self._p = parent
            def tree_stats(self, m: int) -> dict:
                tot = 0
                nsr = 0
                if self._p._last_pg_n > 0:
                    st = self._p.epimc.forest.tree_stats(self._p._last_pg_n)
                    tot += int(st.get("total_nodes", 0))
                    nsr += int(st.get("non_shortcut_roots", 0))
                if self._p._last_is_n > 0:
                    st = self._p.istree.forest.tree_stats(self._p._last_is_n)
                    tot += int(st.get("total_nodes", 0))
                    nsr += int(st.get("non_shortcut_roots", 0))
                return {"total_nodes": tot, "non_shortcut_roots": max(1, nsr)}
        self.forest = _HybridForestShim(self)

    def reset_h(self, batch_size: int) -> Optional[torch.Tensor]:
        return self.istree.reset_h(batch_size)

    def reset_b40_h(self, batch_size: int) -> Optional[torch.Tensor]:
        return self.istree.reset_b40_h(batch_size)

    def _is_passgo_root(self, d: Any) -> bool:
        return (d.phase == self._E_PLAY) and (self._E_A_PASSGO in d.legal())

    def search_py_deals(
        self,
        py_deals: List[Any],
        seeds: List[int],
        temperature: float = 0.0,
        sample_seed: int = 0,
        py_hists: Optional[List[Any]] = None,
        root_h_prev: Optional[torch.Tensor] = None,
        root_free_masks: Optional[np.ndarray] = None,
        root_b40_h_prev: Optional[torch.Tensor] = None,
        root_opp_sig: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        m = len(py_deals)
        pg_pos: List[int] = []
        is_pos: List[int] = []
        for idx, d in enumerate(py_deals):
            if self._is_passgo_root(d):
                pg_pos.append(idx)
            else:
                is_pos.append(idx)

        self._last_pg_n = len(pg_pos)
        self._last_is_n = len(is_pos)
        self.total_pg_routes += len(pg_pos)
        self.total_is_routes += len(is_pos)

        # Fast-path: 100% one engine -> zero scatter overhead!
        if not pg_pos:
            res = self.istree.search_py_deals(
                py_deals, seeds, temperature=temperature, sample_seed=sample_seed,
                py_hists=py_hists, root_h_prev=root_h_prev, root_free_masks=root_free_masks,
                root_b40_h_prev=root_b40_h_prev, root_opp_sig=root_opp_sig,
            )
            self.last_root_h_new = self.istree.last_root_h_new
            self.last_root_b40_h_new = self.istree.last_root_b40_h_new
            return res
        if not is_pos:
            res = self.epimc.search_py_deals(
                py_deals, seeds, temperature=temperature, sample_seed=sample_seed,
                py_hists=py_hists, root_h_prev=root_h_prev, root_free_masks=root_free_masks,
                root_b40_h_prev=root_b40_h_prev, root_opp_sig=root_opp_sig,
            )
            self.last_root_h_new = self.epimc.last_root_h_new
            self.last_root_b40_h_new = self.epimc.last_root_b40_h_new
            return res

        # Mixed batch: run both cleanly & scatter back to exact original slot indices!
        acts_out = np.zeros((m,), dtype=np.int32)
        pi_out = np.zeros((m, self.n_actions), dtype=np.float32)
        v_out = np.zeros((m,), dtype=np.float32)
        evs_out = np.zeros((m,), dtype=np.int32)
        h_out = torch.empty_like(root_h_prev) if root_h_prev is not None else None
        b40_out = torch.empty_like(root_b40_h_prev) if root_b40_h_prev is not None else None

        def _run_slice(sub_sr: Any, pos: List[int]) -> None:
            sub_deals = [py_deals[i] for i in pos]
            sub_seeds = [seeds[i] for i in pos]
            sub_hists = [py_hists[i] for i in pos] if py_hists is not None else None
            pos_t = torch.tensor(pos, device=self.device, dtype=torch.long)
            sub_h = root_h_prev[pos_t] if root_h_prev is not None else None
            sub_b40 = root_b40_h_prev[pos_t] if root_b40_h_prev is not None else None
            sub_fm = root_free_masks[pos] if root_free_masks is not None else None
            sub_sig = root_opp_sig[pos] if root_opp_sig is not None else None
            a, p, v, ev = sub_sr.search_py_deals(
                sub_deals, sub_seeds, temperature=temperature, sample_seed=sample_seed,
                py_hists=sub_hists, root_h_prev=sub_h, root_free_masks=sub_fm,
                root_b40_h_prev=sub_b40, root_opp_sig=sub_sig,
            )
            pos_np = np.asarray(pos, dtype=np.int64)
            acts_out[pos_np] = a
            pi_out[pos_np] = p
            v_out[pos_np] = v
            evs_out[pos_np] = ev
            if h_out is not None and sub_sr.last_root_h_new is not None:
                h_out[pos_t] = sub_sr.last_root_h_new
            if b40_out is not None and sub_sr.last_root_b40_h_new is not None:
                b40_out[pos_t] = sub_sr.last_root_b40_h_new

        _run_slice(self.epimc, pg_pos)
        _run_slice(self.istree, is_pos)
        self.last_root_h_new = h_out
        self.last_root_b40_h_new = b40_out
        return acts_out, pi_out, v_out, evs_out
