#!/usr/bin/env python3
"""Multi-Model Ensemble EPIMC Searcher.

Provides:
  - ModelSpec & parse_ensemble_spec("path1@0.30@1.00;path2@0.25@1.05;...")
  - EnsembleEPIMCSearcher (drop-in subclass of EPIMCSearcher with per-model GRU states
    and zero-copy shared_nets support across depth presets).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import torch

import net as deal_net
from epimc_searcher import EPIMCSearcher


@dataclass
class ModelSpec:
    ckpt_path: str
    weight: float
    prior_temp: float


def parse_ensemble_spec(spec_str: str, default_temp: float = 1.05) -> List[ModelSpec]:
    """Parse 'path1@w1@pT1;path2@w2@pT2;...' (cross-platform safe for Windows C:\\ paths!)."""
    raw_items = [s.strip() for s in spec_str.split(";") if s.strip()]
    if not raw_items:
        raise ValueError("Empty ensemble spec")
    specs: List[ModelSpec] = []
    for item in raw_items:
        parts = [p.strip() for p in item.split("@")]
        path = parts[0]
        w = float(parts[1]) if len(parts) >= 2 and parts[1] else 1.0
        pt = float(parts[2]) if len(parts) >= 3 and parts[2] else float(default_temp)
        if w <= 0.0:
            raise ValueError(f"Non-positive ensemble weight {w} for {path}")
        specs.append(ModelSpec(ckpt_path=path, weight=w, prior_temp=max(1e-3, pt)))
    w_sum = sum(s.weight for s in specs)
    for s in specs:
        s.weight /= w_sum
    return specs


def ensemble_sha_summary(specs: Sequence[ModelSpec], n: int = 8) -> str:
    parts = []
    for s in specs:
        h = hashlib.sha256()
        with open(s.ckpt_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        parts.append(f"{h.hexdigest()[:n]}:{s.weight:.2f}@{s.prior_temp:.2f}")
    return "+".join(parts)


class EnsembleEPIMCSearcher(EPIMCSearcher):
    """Multi-model performance-weighted EPIMC searcher with separate per-model GRU states."""

    def __init__(
        self,
        specs: Sequence[ModelSpec],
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
        belief40_ckpt: Optional[str] = None,
        belief40_beta: float = 1.0,
        use_es_log_map: bool = False,
        use_v_win: bool = True,
        playmdeal_classic: bool = True,
        anti_pingpong: bool = True,
        exact_det_win: bool = True,
        opp_reply_b1: int = 0,
        opp_pikl_tau: float = 0.10,
        enable_d3_own_combo: bool = False,
        d3_split_thresh: float = 0.70,
        own_pikl_tau: float = 0.008,
        max_nn_batch: int = 2048,
        shared_nets: Optional[List[Any]] = None,
        shared_ckpts: Optional[List[Any]] = None,
        shared_b40: Optional[Any] = None,
    ) -> None:
        if not specs:
            raise ValueError("EnsembleEPIMCSearcher requires at least 1 ModelSpec")
        self.specs = list(specs)
        self.weights = [float(s.weight) for s in self.specs]
        self.prior_temps = [float(s.prior_temp) for s in self.specs]
        self.n_models = len(self.specs)

        # Initialize base EPIMCSearcher with model 0 (or shared_nets[0])
        super().__init__(
            ckpt_path=self.specs[0].ckpt_path,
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
            prior_temp=self.specs[0].prior_temp,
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
            shared_net=(shared_nets[0] if shared_nets is not None else None),
            shared_ckpt=(shared_ckpts[0] if shared_ckpts is not None else None),
            shared_b40=shared_b40,
        )

        if shared_nets is not None:
            self.nets = list(shared_nets)
            self.ckpts = list(shared_ckpts) if shared_ckpts is not None else [None] * self.n_models
        else:
            self.nets = [self.net]
            self.ckpts = [self.ckpt]
            for s in self.specs[1:]:
                net_i, ck_i = deal_net.load_checkpoint(
                    s.ckpt_path, device=self.device, amp="none", include_critic=True
                )
                net_i.eval()
                self.nets.append(net_i)
                self.ckpts.append(ck_i)

        self.model_use_gru = [bool(getattr(m, "use_gru", False)) for m in self.nets]
        self.model_use_hist = [bool(getattr(m, "use_history", False)) for m in self.nets]
        self.model_n_actions = [int(getattr(m, "n_actions", 886) or 886) for m in self.nets]
        self.use_gru = any(self.model_use_gru)
        self.use_history = any(self.model_use_hist)

        # Compute per-model GRU hidden slice dims so concatenated (B, P, sum(H_m)) works transparently!
        self.gru_dims: List[int] = []
        for m, ug in zip(self.nets, self.model_use_gru):
            if ug:
                h0 = m.reset_h(1, self.n_players, device=self.device)
                self.gru_dims.append(int(h0.shape[-1]))
            else:
                self.gru_dims.append(0)
        self.last_epistemic_std: float = 0.0

    def reset_h(self, batch_size: int) -> Optional[torch.Tensor]:
        if not self.use_gru:
            return None
        parts = []
        for m, ug in zip(self.nets, self.model_use_gru):
            if ug:
                parts.append(m.reset_h(batch_size, self.n_players, device=self.device))
        return torch.cat(parts, dim=-1) if parts else None

    def _split_h(self, h_cat: Optional[torch.Tensor]) -> List[Optional[torch.Tensor]]:
        if h_cat is None:
            return [None] * self.n_models
        out: List[Optional[torch.Tensor]] = []
        off = 0
        for d in self.gru_dims:
            if d > 0:
                out.append(h_cat[..., off : off + d])
                off += d
            else:
                out.append(None)
        return out

    @torch.inference_mode()
    def _eval_policy_chunked(
        self,
        obs_np: np.ndarray,
        hist_np: Optional[np.ndarray],
        mask_np: np.ndarray,
        h_prev: Optional[torch.Tensor] = None,
        temp: float = 1.0,
        use_model_temps: bool = False,
    ) -> Tuple[np.ndarray, Optional[torch.Tensor]]:
        n = int(obs_np.shape[0])
        if n == 0:
            return np.zeros((0, self.n_actions), dtype=np.float32), None
        out = np.zeros((n, self.n_actions), dtype=np.float32)
        h_splits = self._split_h(h_prev)
        h_new_per_model: List[Optional[torch.Tensor]] = [None] * self.n_models
        bs = self.max_nn_batch

        for s in range(0, n, bs):
            e = min(n, s + bs)
            obs_t = torch.from_numpy(obs_np[s:e]).to(self.device)
            hist_t = torch.from_numpy(hist_np[s:e]).to(self.device) if (self.use_history and hist_np is not None) else None
            full_m = torch.from_numpy(mask_np[s:e].astype(np.bool_, copy=False)).to(self.device)
            probs_acc = torch.zeros((e - s, self.n_actions), device=self.device, dtype=torch.float32)

            for mi, net_m in enumerate(self.nets):
                n_act_m = self.model_n_actions[mi]
                mask_t = full_m[:, :n_act_m] if full_m.shape[1] > n_act_m else full_m
                hm_hist = hist_t if self.model_use_hist[mi] else None
                x_enc = net_m.encode_obs(obs_t)
                hm_prev = h_splits[mi]
                if self.model_use_gru[mi] and hm_prev is not None:
                    logits, _, h_new = net_m.forward_actor_step(
                        x_enc, mask_t, h_prev=hm_prev[s:e], hist_u8=hm_hist, return_aux=False
                    )
                    if s == 0 and e == n:
                        h_new_per_model[mi] = h_new
                elif self.model_use_gru[mi]:
                    h0 = net_m.reset_h(e - s, self.n_players, device=self.device)[:, 0, :]
                    logits, _, _ = net_m.forward_actor_step(
                        x_enc, mask_t, h_prev=h0, hist_u8=hm_hist, return_aux=False
                    )
                elif self.model_use_hist[mi]:
                    logits, _ = net_m.forward_encoded(x_enc, mask_t, hist_u8=hm_hist)
                else:
                    logits, _ = net_m.forward_encoded(x_enc, mask_t)
                if full_m.shape[1] > n_act_m:
                    pad = torch.full((e - s, full_m.shape[1] - n_act_m), -1e9, device=self.device, dtype=logits.dtype)
                    logits = torch.cat([logits, pad], dim=-1)
                t_use = self.prior_temps[mi] if use_model_temps else float(temp)
                probs_m = torch.softmax(logits.float() / t_use, dim=-1)
                probs_acc.add_(probs_m, alpha=self.weights[mi])

            out[s:e] = probs_acc.cpu().numpy()

        h_new_out = None
        if any(h is not None for h in h_new_per_model):
            h_new_out = torch.cat([h for h in h_new_per_model if h is not None], dim=-1)
        return out, h_new_out

    @torch.inference_mode()
    def _eval_critic_col0_winprob(
        self,
        obs_np: np.ndarray,
        hist_np: Optional[np.ndarray],
        priv_np: np.ndarray,
    ) -> np.ndarray:
        n = int(obs_np.shape[0])
        if n == 0:
            self.last_epistemic_std = 0.0
            return np.zeros((0,), dtype=np.float32)
        out = np.zeros((n,), dtype=np.float32)
        std_sum = 0.0
        bs = self.max_nn_batch

        for s in range(0, n, bs):
            e = min(n, s + bs)
            obs_t = torch.from_numpy(obs_np[s:e]).to(self.device)
            priv_t = torch.from_numpy(priv_np[s:e]).to(self.device)
            hist_t = torch.from_numpy(hist_np[s:e]).to(self.device) if (self.use_history and hist_np is not None) else None
            v_acc = torch.zeros((e - s,), device=self.device, dtype=torch.float32)
            v_list = []

            for mi, net_m in enumerate(self.nets):
                x_enc = net_m.encode_obs(obs_t)
                if self.model_use_hist[mi]:
                    x_c = net_m.encode_critic_input(x_enc, priv_t, hist_u8=hist_t, obs_u8=obs_t)
                else:
                    x_c = net_m.encode_critic_input(x_enc, priv_t, obs_u8=obs_t)
                if self.use_v_win and getattr(net_m, "v_win", None) is not None:
                    vals = net_m.forward_critic_win_encoded(x_c)
                else:
                    vals = net_m.forward_critic_encoded(x_c)
                v0 = torch.clamp(0.5 * (vals[:, 0].float() + 1.0), 0.0, 1.0)
                v_acc.add_(v0, alpha=self.weights[mi])
                if self.n_models > 1:
                    v_list.append(v0)

            out[s:e] = v_acc.cpu().numpy()
            if len(v_list) > 1:
                v_stack = torch.stack(v_list, dim=0)
                std_sum += float(v_stack.std(dim=0, unbiased=False).sum().item())

        self.last_epistemic_std = std_sum / float(n) if self.n_models > 1 else 0.0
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
        # Wave 0: per-model temperature-calibrated ensemble root priors + shared b40
        r_obs = self.eng.root_obs_view(m)
        r_hist = self.eng.root_hist_view(m) if self.use_history else None
        r_mask = self.eng.root_mask_view(m)
        root_priors, h_new = self._eval_policy_chunked(
            r_obs, r_hist, r_mask, h_prev=root_h_prev, use_model_temps=True
        )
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

        # Wave 1: un-tempered ensemble policy for internal D1 states
        n_d1 = self.eng.prepare_wave1(m, root_priors)
        self.total_d1_evals += int(n_d1)
        if n_d1 > 0:
            d1_priors, _ = self._eval_policy_chunked(
                self.eng.d1_obs_view(),
                self.eng.d1_hist_view() if self.use_history else None,
                self.eng.d1_mask_view(),
                h_prev=None, temp=1.0, use_model_temps=False,
            )
        else:
            d1_priors = None

        # Wave 1b: optional rep-only 3rd-play combo completion
        n_d1b = self.eng.prepare_wave1b(m, d1_priors)
        self.total_d1b_evals += int(n_d1b)
        if n_d1b > 0:
            d1b_priors, _ = self._eval_policy_chunked(
                self.eng.d1b_obs_view(),
                self.eng.d1b_hist_view() if self.use_history else None,
                self.eng.d1b_mask_view(),
                h_prev=None, temp=1.0, use_model_temps=False,
            )
        else:
            d1b_priors = None

        # Wave 2: ensemble critic-only Col-0 leaf evals (every leaf across ALL M nets!)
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

        acts, pi, v, evs = self.eng.solve_and_finish(m, d2_vals, float(temperature), int(sample_seed))
        self.total_searches += m
        return acts, pi, v, evs
