"""Policy/value networks for Monopoly Deal engines (parameterized by engine: default engine_v62).

Input: raw uint8 observation (E.observation_bytes, e.g. OBS_SIZE = 1,628 for engine_v62). The network
scales obs_u8 on-device using registered buffers so actors and the learner move uint8 only (1/4 bytes).

Feature modes (`--features raw|derived`):
  - `raw`: scaled raw observation only (`OBS_SIZE` dims).
  - `derived`: appends 116 zero-leakage derived features computed directly on GPU/MPS inside `forward()`
    from `obs_u8` (0 extra wire bytes!):
      * Per-seat (5 seats x 20 = 100): sets/3, sets>=2 flag, 1-away colour count, 10x complete-colour
        indicators, bank total M, payable total M, smallest bank bill, empty-bank flag, bank>=owed flag,
        loose buildings count, pile-B card count.
      * Public remaining unseen counts (6): Deal Breaker (/2), JSN (/3), Sly (/3), Forced (/3),
        Double Rent (/2), Pass Go (/10) = clamp(COUNTS[k] - hand_self[k] - disc[k] - sum_i bank_i[k], 0).
      * Own hand & tempo (10): hand_size/7, can_empty_hand flag, empty-hand proximity, own JSN/DB/
        any-wild/dual-wild/total-wild counts, own hand cash M, plain-card completable-colour count.

Output: float32 masked logits over the compact action space (MASK_VALUE = -1e9 on illegal ids) and
float32 value head (per relative seat when single_v=False, scalar when single_v=True).

Sizes: small 2x256, medium 3x512, medium4 4x512, large 4x1024.
Archs: mlp (plain ReLU), ln_ortho (LayerNorm + ReLU + orthogonal init),
       res_ln_ortho (Pre-LN residual blocks + orthogonal init)."""
from contextlib import nullcontext
from dataclasses import dataclass, asdict
import math

import common
import torch
from torch import nn

from compact_actions import CompactMap

SIZES = {
    "small": (2, 256),
    "medium": (3, 512),
    "medium4": (4, 512),
    "wide": (4, 768),
    "wide4": (4, 768),
    "wide6": (6, 768),
    "wide8": (8, 768),
    "xlarge": (4, 768),
    "wide10": (10, 768),
    "large": (4, 1024),
    "large8": (8, 1024),
    "large10": (10, 1024),
    "xxl12": (12, 1280),
    "large12": (12, 1024),
}
ARCHS = ("mlp", "ln_ortho", "res_ln_ortho")
FEATURES = ("raw", "derived", "derived_v2", "derived_v3", "derived_v4", "derived_v5")
DERIVED_DIM = 116  # 5*20 per-seat + 6 public unseen key cards + 10 own hand/tempo
DERIVED_V2_DIM = 146  # derived (116) + 30 tactical cues (plays==0, 1-step win/comp, PAY exact bill match)
DERIVED_V3_DIM = 156  # derived_v2 (146) + 10 RESPOND/JSN threat, owed/bank, 1-step win & leader cues
DERIVED_V4_DIM = 172  # derived_v3 (156) + 16 exact-change subset-sum DP & zero-plays cues
DERIVED_V5_DIM = 204  # derived_v4 (172) + 32 steal/forced, opp 1-away, rent, multi-play win & deck cues
PRIV_DERIVED_DIM = 80  # 80 Critic-only privileged derived cues from obs_u8 + priv_obs_u8
HIST_CAP = 16
HIST_BYTES = 64  # 16 newest-first entries x 4 bytes [rel_seat, kind, rel_target, aux]
HIST_ARCHS = ("conv", "gemm", "attn")
MASK_VALUE = -1e9  # applied to float32 logits
AMP_MODES = ("none", "bf16", "fp16")


@dataclass
class NetConfig:
    size: str = "medium"  # small | medium | medium4 | large
    n_players: int = 2  # 2..5
    device: str = "cpu"  # cpu | mps | cuda | cuda:K
    amp: str = "none"  # none | bf16 | fp16
    engine: str = common.DEFAULT_ENGINE  # v5 | v6 | v61 | v62
    arch: str = "mlp"  # mlp | ln_ortho | res_ln_ortho
    features: str = "raw"  # raw | derived | derived_v2 | derived_v3 | derived_v4
    single_v: bool = False
    asym_critic: bool = False  # True: lean Actor (+ train-only aux belief head) + big privileged Critic on GPU
    critic_depth: int = 6
    critic_width: int = 1024
    critic_arch: str = "res_ln_ortho"
    use_history: bool = False  # True: encode 16-step relative-seat public action history (64 B)
    hist_dim: int = 128
    hist_arch: str = "conv"  # "conv" (backward compat) | "gemm" (FastHistoryEncoder) | "attn" (AttnHistoryEncoder)
    actor_v_head: bool = False  # True: train-only public search-value head distilled from MCTS mcts_v
    dist_critic: bool = False  # True: HL-Gauss distributional privileged critic over [v_min, v_max]
    v_bins: int = 51
    v_min: float = -1.25
    v_max: float = 1.25
    use_gru: bool = False  # True: full-game per-seat recurrent GRUCell(width, gru_dim) memory in Actor
    gru_dim: int = 256
    priv_derived: bool = False  # True: append 80 pure-tensorized privileged derived cues to Critic input ONLY
    dual_v_win: bool = False  # True: add unshaped (gamma=1.0, cost=0.0) HL-Gauss v_win Critic head for MCTS
    playmdeal_classic: bool = False  # True: PlayMDeal 1v1 Classic ruleset (+112 bldg moves + 24 homeless W_ANY actions)
    belief_fusion: bool = False  # XL-v2: zero-init residual adapters for belief_feat[124] (actor) & opp_sig[44] (critic)

    def __post_init__(self):
        if self.size not in SIZES:
            raise ValueError("size must be one of %s" % list(SIZES))
        if self.amp not in AMP_MODES:
            raise ValueError("amp must be one of %s" % (AMP_MODES,))
        if self.arch not in ARCHS:
            raise ValueError("arch must be one of %s" % (ARCHS,))
        if self.critic_arch not in ARCHS:
            raise ValueError("critic_arch must be one of %s" % (ARCHS,))
        if self.features not in FEATURES:
            raise ValueError("features must be one of %s" % (FEATURES,))
        if self.hist_arch not in HIST_ARCHS:
            raise ValueError("hist_arch must be one of %s" % (HIST_ARCHS,))
        if not 2 <= self.n_players <= 5:
            raise ValueError("n_players must be 2..5")
        self.engine = common.engine_key(self.engine)

    def engine_module(self):
        return common.load_engine(self.engine)

    @property
    def obs_size(self):
        return self.engine_module().OBS_SIZE

    @property
    def input_size(self):
        """Width of deterministic public observation encoding (`encode_obs(obs_u8)`)."""
        if self.features == "derived_v5":
            return self.obs_size + DERIVED_V5_DIM
        if self.features == "derived_v4":
            return self.obs_size + DERIVED_V4_DIM
        if self.features == "derived_v3":
            return self.obs_size + DERIVED_V3_DIM
        if self.features == "derived_v2":
            return self.obs_size + DERIVED_V2_DIM
        if self.features == "derived":
            return self.obs_size + DERIVED_DIM
        return self.obs_size

    @property
    def trunk_input_size(self):
        """Width fed into the Actor trunk (public `encode_obs` + optional `HistoryEncoder`)."""
        return self.input_size + (int(self.hist_dim) if self.use_history else 0)

    @property
    def n_actions(self):
        return CompactMap(self.n_players, self.engine_module(), playmdeal_classic=bool(getattr(self, "playmdeal_classic", False))).size

    @property
    def layers(self):
        return SIZES[self.size]

    def torch_device(self):
        return resolve_device(self.device)

    def autocast(self):
        """Autocast context for this config's device and amp mode (a no-op for amp='none')."""
        if self.amp == "none":
            return nullcontext()
        dtype = torch.bfloat16 if self.amp == "bf16" else torch.float16
        return torch.autocast(device_type=self.torch_device().type, dtype=dtype)

    def to_dict(self):
        return asdict(self)


def resolve_device(name):
    """'cpu', 'mps', 'cuda' or 'cuda:K' -> torch.device, with a clear error when it is not available."""
    dev = torch.device(name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested (%s) but torch.cuda.is_available() is False" % name)
    if dev.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False")
    return dev


def _ortho_init(layer, std=math.sqrt(2.0)):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class _ResBlock(nn.Module):
    """Pre-LN residual MLP block (unconstrained residual delta for clean gradient flow)."""

    def __init__(self, width):
        super().__init__()
        self.ln = nn.LayerNorm(width)
        self.fc1 = _ortho_init(nn.Linear(width, width), math.sqrt(2.0))
        self.fc2 = _ortho_init(nn.Linear(width, width), 0.5)

    def forward(self, x):
        return x + self.fc2(torch.relu(self.fc1(self.ln(x))))


class _DerivedFeatures(nn.Module):
    """Zero-leakage on-device derived feature extractor from raw uint8 observations (116 dims).

    Fuses all 85 linear reductions (colour totals, bank/payable M, loose/pile-B counts, public seen
    card counts, own hand stats) into a single GEMM `xf @ W_lin` for minimal CUDA/MPS launch overhead."""

    # Key public action card kinds: DB(25), JSN(26), SLY(27), FORCED(28), DOUBLE(33), PASS_GO(24)
    _KEY_KINDS = (25, 26, 27, 28, 33, 24)

    def __init__(self, E):
        super().__init__()
        self.seat_dim = E.SEAT  # 153
        self.o_disc = E._O_DISC  # 805
        self.o_misc = E._O_MISC  # 846
        self.o_owed = E._O_PEND + 10  # 866
        o_loose = getattr(E, "O_LOOSE", -1)
        o_pileb = getattr(E, "O_PILEB", -1)
        seat_b = getattr(E, "SEAT_B", 110)

        # Build single fused linear projection matrix W_lin [OBS_SIZE, 85]:
        #   0..50:  tot_a [5, 10]
        #   50..55: bank_m [5]
        #   55..60: bank_cnt [5]
        #   60..65: payable_m [5]
        #   65..70: loose_cnt_scaled [5]
        #   70..75: tab_b_cnt_scaled [5]
        #   75..81: key_seen [6]
        #   81:     hand_sz
        #   82:     own_dual_w_scaled
        #   83:     own_tot_w_scaled
        #   84:     own_cash_scaled
        W = torch.zeros((E.OBS_SIZE, 85), dtype=torch.float32)
        val_t = torch.tensor(E.VALUE, dtype=torch.float32)
        sval_t = torch.tensor(E.SLOT_VAL, dtype=torch.float32)
        for s in range(5):
            sb = 40 + s * self.seat_dim
            # tot_a[s, c]
            for c in range(10):
                W[sb + 40 + c * 9:sb + 40 + (c + 1) * 9, s * 10 + c] = 1.0
            # bank_m[s], bank_cnt[s]
            W[sb:sb + 40, 50 + s] = val_t
            W[sb:sb + 40, 55 + s] = 1.0
            # payable_m[s] = bank_m + tab_a*sval + 3*house_a + 4*hotel_a + loose + pile_b
            W[sb:sb + 40, 60 + s] = val_t
            W[sb + 40:sb + 130, 60 + s] = sval_t
            W[sb + 130:sb + 140, 60 + s] = 3.0
            W[sb + 140:sb + 150, 60 + s] = 4.0
            if o_loose >= 0:
                W[o_loose + s * 2, 60 + s] = 3.0
                W[o_loose + s * 2 + 1, 60 + s] = 4.0
                W[o_loose + s * 2:o_loose + s * 2 + 2, 65 + s] = 0.2
            if o_pileb >= 0:
                pb = o_pileb + s * seat_b
                W[pb:pb + 90, 60 + s] = sval_t
                W[pb + 90:pb + 100, 60 + s] = 3.0
                W[pb + 100:pb + 110, 60 + s] = 4.0
                W[pb:pb + 90, 70 + s] = 0.1
        # Public seen key action cards: hand + disc + sum_s bank[s]
        for ki, k in enumerate(self._KEY_KINDS):
            W[k, 75 + ki] = 1.0
            W[self.o_disc + k, 75 + ki] = 1.0
            for s in range(5):
                W[40 + s * self.seat_dim + k, 75 + ki] = 1.0
        # Own hand linear stats
        W[0:40, 81] = 1.0
        W[17:24, 82] = 0.25
        W[16:24, 83] = 0.2
        W[0:6, 84] = val_t[:6] * (1.0 / 15.0)

        self.register_buffer("W_lin", W)
        self.register_buffer("val_kind", val_t)  # [40]
        self.register_buffer("col_size", torch.tensor(E.SIZE, dtype=torch.float32))  # [10]
        key_tot = [E.COUNTS[k] for k in self._KEY_KINDS]
        self.register_buffer("key_tot", torch.tensor(key_tot, dtype=torch.float32))  # [6]
        self.register_buffer("key_inv", 1.0 / torch.tensor(key_tot, dtype=torch.float32))  # [6]

    def forward(self, xf):
        """xf: float32 unscaled obs [B, OBS_SIZE]. Returns float32 [B, 116]."""
        B = xf.shape[0]
        lin = torch.matmul(xf, self.W_lin)  # [B, 85] — single fused GEMM!
        tot_a = lin[:, :50].view(B, 5, 10)
        bank_m = lin[:, 50:55]
        bank_cnt = lin[:, 55:60]
        payable_m = lin[:, 60:65]
        loose_s = lin[:, 65:70]
        tab_b_s = lin[:, 70:75]
        key_seen = lin[:, 75:81]
        hand_sz = lin[:, 81]

        seats = xf[:, 40:40 + 5 * self.seat_dim].view(B, 5, self.seat_dim)
        bank = seats[:, :, :40]
        non_rb_a = tot_a - seats[:, :, 41:130:9]  # [B, 5, 10] non-rainbow coloured cards (plain + 2-colour wild)
        present = seats[:, :, 151]
        sets_cnt = seats[:, :, 152]

        comp_a = ((tot_a >= self.col_size) & (non_rb_a >= 1.0)).float()  # [B, 5, 10]
        one_away = ((comp_a < 0.5) & (tot_a >= (self.col_size - 1.0))).float().sum(dim=-1) * 0.2
        empty_bank = ((bank_cnt < 0.5) & (present > 0.5)).float()
        v_masked = torch.where(bank > 0.5, self.val_kind.view(1, 1, 40), bank.new_full((1, 1, 1), 11.0))
        min_bill = v_masked.min(dim=-1).values
        min_bill = torch.where(min_bill > 10.5, torch.zeros_like(min_bill), min_bill * 0.1)
        covers_owed = ((bank_m >= xf[:, self.o_owed:self.o_owed + 1]) & (present > 0.5)).float()

        seat_scalars = torch.stack((
            sets_cnt * (1.0 / 3.0),
            (sets_cnt >= 2.0).float(),
            one_away,
            bank_m * 0.05,
            payable_m * 0.025,
            min_bill,
            empty_bank,
            covers_owed,
            loose_s,
            tab_b_s,
        ), dim=-1)  # [B, 5, 10]
        seat_feats = torch.cat((seat_scalars, comp_a), dim=-1).reshape(B, 100)

        key_rem = torch.clamp(self.key_tot - key_seen, min=0.0) * self.key_inv  # [B, 6]

        plays = xf[:, self.o_misc]
        own_plain_h = xf[:, 6:16]
        can_comp_plain = ((comp_a[:, 0] < 0.5) & ((non_rb_a[:, 0] + own_plain_h) >= 1.0)
                          & ((tot_a[:, 0] + own_plain_h) >= self.col_size)).float().sum(dim=-1) * (1.0 / 3.0)
        own_feats = torch.stack((
            hand_sz * (1.0 / 7.0),
            ((hand_sz > 0.5) & (hand_sz <= plays)).float(),
            torch.clamp(plays - hand_sz, min=-3.0, max=3.0) * (1.0 / 3.0),
            xf[:, 26] * (1.0 / 3.0),
            xf[:, 25] * 0.5,
            xf[:, 16] * 0.5,
            lin[:, 82],
            lin[:, 83],
            lin[:, 84],
            can_comp_plain,
        ), dim=-1)  # [B, 10]

        return torch.cat((seat_feats, key_rem, own_feats), dim=-1)


class _DerivedFeaturesV2(nn.Module):
    """Enhanced 146-dim zero-leakage GPU feature extractor (derived + 30 tactical cues).

    Appends 30 cues after the exact 116-dim base features (0 extra wire bytes):
      - plays_is_zero, wild_left_is_zero (2): suppresses 0-play wild fidgeting
      - per-colour can_complete_from_hand[10] + scalar can_win_this_turn (11): fixes missed 1-step wins
      - PAY-phase denomination match cues (17): own bank availability for $1/$2/$3/$4/$5/$10 (6),
        signed (denom - owed)/10 per denom masked by PAY & availability (6), exact single-bill match
        flag, min non-negative overpay/10, bank shortfall/10, is_play_0_plays, wild_used_frac."""

    _DENOMS = (1.0, 2.0, 3.0, 4.0, 5.0, 10.0)

    def __init__(self, E):
        super().__init__()
        self.base = _DerivedFeatures(E)
        self.o_misc = E._O_MISC  # 846 (plays=846, wild_left=847, phase PLAY=851, PAY=854)
        self.o_owed = E._O_PEND + 10  # 866

        # Single fused GEMM W_v2 [OBS_SIZE, 16]:
        #   0..10: usable wilds in own hand per colour c (any-wild + matching dual wilds)
        #   10..16: own bank card count for each denomination value in (1, 2, 3, 4, 5, 10)
        W2 = torch.zeros((E.OBS_SIZE, 16), dtype=torch.float32)
        for c in range(10):
            W2[16, c] = 1.0  # any-colour wild usable on every colour
            for wk, cols in E.WCOL.items():
                if wk != 16 and c in cols:
                    W2[wk, c] = 1.0
        denom_map = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 10: 5}
        for k, v in enumerate(E.VALUE):
            di = denom_map.get(v)
            if di is not None:
                W2[40 + k, 10 + di] = 1.0  # seat 0 bank starts at offset 40

        self.register_buffer("W_v2", W2)
        self.register_buffer("denoms", torch.tensor(self._DENOMS, dtype=torch.float32))  # [6]

    def _forward_with_ctx(self, xf):
        """xf: float32 unscaled obs [B, OBS_SIZE]. Returns (v2_feats [B, 146], ctx dict)."""
        base_f = self.base(xf)  # [B, 116]
        B = xf.shape[0]
        # Reuse base linear reductions where convenient via small slice/W_v2
        aux = torch.matmul(xf, self.W_v2)  # [B, 16]
        wilds_hand_c = aux[:, :10]  # [B, 10]
        bank_den_cnt = aux[:, 10:16]  # [B, 6]

        plays = xf[:, self.o_misc]  # [B]
        wild_left = xf[:, self.o_misc + 1]  # [B]
        is_play = xf[:, self.o_misc + 5]  # [B]
        is_pay = xf[:, self.o_misc + 8]  # [B]
        owed = xf[:, self.o_owed:self.o_owed + 1]  # [B, 1]

        plays_zero = (plays < 0.5).float()
        wild_zero = (wild_left < 0.5).float()

        # Per-colour 1-turn hand completion (plain + usable wilds in hand) & instant win cue
        comp_self = base_f[:, 10:20]  # [B, 10] seat 0 comp_a from base_f (scalars 0..9, comp_a 10..19)
        sets_self = xf[:, 40 + 152]  # [B]
        tot_self_tab = xf[:, 40 + 40:40 + 130].view(B, 10, 9).sum(dim=-1)  # [B, 10]
        non_rb_self_tab = tot_self_tab - xf[:, 40 + 41:40 + 130:9]  # [B, 10]
        plain_hand = xf[:, 6:16]  # [B, 10]
        dual_hand_c = wilds_hand_c - xf[:, 16:17]  # [B, 10] exact per-colour 2-colour wilds (W2[16, c]==1)
        non_rb_hand_c = plain_hand + dual_hand_c  # [B, 10]
        col_sz = self.base.col_size  # [10]
        need_cards = torch.clamp(col_sz - tot_self_tab, min=0.0)
        can_comp_c = (
            (comp_self < 0.5)
            & ((non_rb_self_tab + non_rb_hand_c) >= 1.0)
            & ((plain_hand + wilds_hand_c) >= need_cards)
            & (need_cards >= 1.0)
            & (plays.unsqueeze(1) >= need_cards)
        ).float()  # [B, 10]
        can_win = ((sets_self >= 2.0) & (can_comp_c.sum(dim=-1) >= 1.0) & (plays >= 1.0)).float()

        # PAY-phase exact bill / overpay cues
        have_d = (bank_den_cnt >= 0.5).float()  # [B, 6]
        diff = self.denoms.unsqueeze(0) - owed  # [B, 6]
        signed_diff = torch.clamp(diff * 0.1, min=-1.0, max=1.0) * have_d * is_pay.unsqueeze(1)  # [B, 6]
        has_exact = ((have_d > 0.5) & (diff.abs() < 0.5)).any(dim=-1).float() * is_pay
        over_pos = torch.where((have_d > 0.5) & (diff >= -0.01), diff, diff.new_full((1, 1), 99.0))
        min_over = over_pos.min(dim=-1).values
        min_over = torch.where(min_over > 50.0, torch.zeros_like(min_over), min_over * 0.1) * is_pay
        bank_m_self = base_f[:, 3] * 20.0  # seat 0 bank_m
        shortfall = torch.clamp(owed[:, 0] - bank_m_self, min=0.0) * 0.1 * is_pay

        extra_scalars = torch.stack((
            plays_zero,
            wild_zero,
            can_win,
            has_exact,
            min_over,
            shortfall,
            is_play * plays_zero,
            is_play * torch.clamp(4.0 - wild_left, min=0.0, max=4.0) * 0.25,
        ), dim=-1)  # [B, 8]
        out = torch.cat((base_f, extra_scalars, can_comp_c, have_d, signed_diff), dim=-1)
        ctx = (comp_self, non_rb_self_tab, non_rb_hand_c, plain_hand, wilds_hand_c, need_cards, bank_m_self, plays, is_play, is_pay, owed[:, 0])
        return out, ctx

    def forward(self, xf):
        """xf: float32 unscaled obs [B, OBS_SIZE]. Returns float32 [B, 146]."""
        return self._forward_with_ctx(xf)[0]


class _DerivedFeaturesV3(nn.Module):
    """Enhanced 156-dim zero-leakage GPU feature extractor (derived_v2 + 10 RESPOND/win/leader cues).

    Zero extra GEMMs and zero extra wire bytes; reuses `_DerivedFeaturesV2` outputs directly:
      1. is_cheap_cash_covered_bill: RESPOND & MONEY_T & owed <= 2 & bank_m >= owed
      2. is_high_threat_respond: RESPOND & (DEALB | SLY | FORCED | (MONEY_T & owed > bank_m))
      3. is_deal_breaker_respond: RESPOND & DEALB_T
      4. is_med_cash_covered_bill: RESPOND & MONEY_T & 3 <= owed <= 5 & bank_m >= owed
      5. owed_over_bank: clamp(owed / max(1, bank_m), 0, 4) / 4 * (is_resp | is_pay)
      6. is_jsn_counter: RESPOND & jsn_n >= 1
      7. completes_3rd_set_now: PLAY & sets_self >= 2 & plays >= 1 & (1-step hand completion OR Deal Breaker win)
      8. opp_max_sets_is_2: any opponent currently has >= 2 complete sets
      9. is_resp_from_leader: RESPOND & pending actor has >= 2 complete sets
     10. my_prop_at_risk_respond: RESPOND & MONEY_T & owed > bank_m & sets_self >= 1"""

    def __init__(self, E):
        super().__init__()
        self.v2 = _DerivedFeaturesV2(E)
        self.seat_dim = E.SEAT  # 153
        self.o_misc = E._O_MISC  # 846
        self.o_pend = E._O_PEND  # 856
        self.ph_resp = int(getattr(E, "RESPOND", 2))
        self.t_money = int(getattr(E, "MONEY_T", 0))
        self.t_sly = int(getattr(E, "SLY_T", 1))
        self.t_forced = int(getattr(E, "FORCED_T", 2))
        self.t_dealb = int(getattr(E, "DEALB_T", 3))

    def forward(self, xf):
        """xf: float32 unscaled obs [B, OBS_SIZE]. Returns float32 [B, 156]."""
        v2_f, (comp_self, non_rb_self_tab, non_rb_hand_c, plain_hand, wilds_hand_c,
               need_cards, bank_m_self, plays, is_play, is_pay, owed) = self.v2._forward_with_ctx(xf)
        B = xf.shape[0]

        is_resp = xf[:, self.o_misc + 5 + self.ph_resp] > 0.5
        is_money = xf[:, self.o_pend + self.t_money] > 0.5
        is_sly = xf[:, self.o_pend + self.t_sly] > 0.5
        is_forced = xf[:, self.o_pend + self.t_forced] > 0.5
        is_dealb = xf[:, self.o_pend + self.t_dealb] > 0.5
        jsn_n = xf[:, self.o_pend + 11]

        seats_sets = xf[:, 40:40 + 5 * self.seat_dim].view(B, 5, self.seat_dim)[:, :, 152]  # [B, 5]
        sets_self = seats_sets[:, 0]
        opp_sets_max = seats_sets[:, 1:].max(dim=-1).values

        is_cheap_cash = (is_resp & is_money & (owed <= 2.0) & (bank_m_self >= owed)).float()
        is_high_threat = (is_resp & (is_dealb | is_sly | is_forced | (is_money & (owed > bank_m_self)))).float()
        is_db_resp = (is_resp & is_dealb).float()
        is_med_cash = (is_resp & is_money & (owed >= 3.0) & (owed <= 5.0) & (bank_m_self >= owed)).float()
        owed_over_bank = (
            torch.clamp(owed / torch.clamp(bank_m_self, min=1.0), min=0.0, max=4.0)
            * 0.25
            * (is_resp | (is_pay > 0.5)).float()
        )
        is_jsn_counter = (is_resp & (jsn_n >= 1.0)).float()

        # Immediate 1-action 3rd-set win (1-card hand completion or Deal Breaker on an opponent's complete set)
        one_step_hand = (
            (comp_self < 0.5)
            & ((non_rb_self_tab + non_rb_hand_c) >= 1.0)
            & (need_cards >= 0.5) & (need_cards <= 1.5)
            & ((plain_hand + wilds_hand_c) >= 1.0)
        ).any(dim=-1)
        one_step_db = (xf[:, 25] >= 1.0) & (opp_sets_max >= 1.0)
        completes_3rd_now = ((is_play > 0.5) & (sets_self >= 2.0) & (plays >= 1.0) & (one_step_hand | one_step_db)).float()

        opp_max_is_2 = (opp_sets_max >= 2.0).float()
        pend_actor_oh = xf[:, self.o_pend + 5:self.o_pend + 10]  # [B, 5]
        is_resp_from_leader = is_resp.float() * (pend_actor_oh * (seats_sets >= 2.0).float()).sum(dim=-1)
        prop_at_risk_resp = (is_resp & is_money & (owed > bank_m_self) & (sets_self >= 1.0)).float()

        v3_extra = torch.stack((
            is_cheap_cash,
            is_high_threat,
            is_db_resp,
            is_med_cash,
            owed_over_bank,
            is_jsn_counter,
            completes_3rd_now,
            opp_max_is_2,
            is_resp_from_leader,
            prop_at_risk_resp,
        ), dim=-1)  # [B, 10]
        return torch.cat((v2_f, v3_extra), dim=-1)


_V4_DENOMS = (1, 2, 3, 4, 5, 10)
_V4_DECK_CAPS = (15, 8, 15, 8, 4, 1)


def _build_redundant_binary_lut(cap, val):
    """Precompute minimal fixed shift list and bool LUT [cap+1, n_shifts] covering every subset 0..c."""
    max_k = 0
    while (1 << (max_k + 1)) - 1 <= cap:
        max_k += 1
    base_used = [False] * max_k
    rem_used = [False] * max_k
    for c in range(cap + 1):
        k = 0
        while (1 << (k + 1)) - 1 <= c:
            k += 1
        r = c - ((1 << k) - 1)
        for b in range(k):
            base_used[b] = True
        for b in range(max_k):
            if (r >> b) & 1:
                rem_used[b] = True
    shifts, cols = [], []
    for b in range(max_k):
        if base_used[b] and (1 << b) * val < 62:
            shifts.append((1 << b) * val)
            cols.append(("base", b))
    for b in range(max_k):
        if rem_used[b] and (1 << b) * val < 62:
            shifts.append((1 << b) * val)
            cols.append(("rem", b))
    lut = torch.zeros((cap + 1, len(shifts)), dtype=torch.bool)
    for c in range(cap + 1):
        k = 0
        while (1 << (k + 1)) - 1 <= c:
            k += 1
        r = c - ((1 << k) - 1)
        for idx, (kind, b) in enumerate(cols):
            lut[c, idx] = (b < k) if kind == "base" else bool((r >> b) & 1)
    return tuple(shifts), lut


class _DerivedFeaturesV4(nn.Module):
    """172-dim zero-leakage feature extractor = _DerivedFeaturesV3 (156) + Exact-Change DP & Zero-Plays (16).

    Appends 16 exact public self-state arithmetic cues (28 fixed int64 shift-OR ops, zero graph breaks):
      [0..5]  opt_pay_denom[0..5]   : 1.0 if denom ($1,$2,$3,$4,$5,$10) belongs to a minimal-overpay
                                      cash subset covering `owed` (or largest available cash denom
                                      on shortfall; 0.0 outside PAY).
      [6..11] single_exact_denom    : 1.0 if a single bank card of denom d pays `owed` with 0 overpay.
      [12]    can_pay_cash_only     : 1.0 if in PAY & bank_m_self >= owed.
      [13]    exact_change_possible : 1.0 if in PAY & 0-overpay cash subset exists.
      [14]    bank_surplus_norm     : clamp((bank_m_self - owed) / 10.0, -1.0, 2.0) * is_pay.
      [15]    zero_plays_flag       : 1.0 if in PLAY phase with plays_left == 0."""

    def __init__(self, E):
        super().__init__()
        self.v3 = _DerivedFeaturesV3(E)
        self.o_misc = int(E._O_MISC)
        self.o_pend = int(E._O_PEND)
        self.ph_play = int(getattr(E, "PLAY", 0))
        self.ph_pay = int(getattr(E, "PAY", 3))
        self.mask62 = (1 << 62) - 1

        m_denom = torch.zeros((E.N_KINDS, 6), dtype=torch.float32)
        for k in range(E.N_KINDS):
            v = int(E.VALUE[k])
            if v in _V4_DENOMS:
                m_denom[k, _V4_DENOMS.index(v)] = 1.0
        self.register_buffer("m_denom", m_denom, persistent=False)
        self.register_buffer("val_t", torch.tensor(E.VALUE, dtype=torch.float32), persistent=False)
        self.register_buffer("denom_vals", torch.tensor(_V4_DENOMS, dtype=torch.long), persistent=False)
        self.register_buffer("eye6", torch.eye(6, dtype=torch.long), persistent=False)

        self.shifts_per_j = []
        for j, (v, cap) in enumerate(zip(_V4_DENOMS, _V4_DECK_CAPS)):
            sh, lut = _build_redundant_binary_lut(cap, v)
            self.shifts_per_j.append((cap, sh))
            self.register_buffer(f"lut_{j}", lut, persistent=False)

    def _pay_and_play_features(self, xf, bank_m_self, is_play, is_pay, plays, owed):
        B = xf.shape[0]
        cnt = torch.matmul(xf[:, 40:80].float(), self.m_denom.float()).round().long()  # [B, 6]
        owed_l = owed.round().long().clamp(0, 50)
        pay_bool = (is_pay > 0.5) & (owed_l > 0)
        can_cash = (bank_m_self >= owed - 0.5) & pay_bool

        # 7 bank views: [0]=full bank, [1..6]=leave-one-out removing 1 card of denom j
        cnt7 = torch.cat(
            (cnt.unsqueeze(1), (cnt.unsqueeze(1) - self.eye6.unsqueeze(0)).clamp_min(0)),
            dim=1,
        )  # [B, 7, 6]

        # 28 fixed int64 bitshift-OR ops (graph-break-free, fuses cleanly under torch.compile)
        reach = torch.ones((B, 7), dtype=torch.int64, device=xf.device)
        m62 = self.mask62
        for j, (cap, sh_list) in enumerate(self.shifts_per_j):
            c = cnt7[:, :, j].clamp(0, cap)
            flags = getattr(self, f"lut_{j}")[c]  # [B, 7, n_sh]
            for s_idx, sh in enumerate(sh_list):
                reach = torch.where(flags[:, :, s_idx], reach | ((reach << sh) & m62), reach)

        # Exact min overpay in 0..10 (max card value is $10M -> optimal overpay <= 9)
        hi_all = (reach[:, 0] >> owed_l) & 0x7FF
        lsb_all = hi_all & (-hi_all)
        best_over = torch.where(
            hi_all > 0,
            torch.log2(lsb_all.clamp_min(1).float()).round().long(),
            torch.full_like(owed_l, 99),
        )

        v_row = self.denom_vals.unsqueeze(0)  # [1, 6]
        rem_owed = owed_l.unsqueeze(1) - v_row
        direct_over = (v_row - owed_l.unsqueeze(1)).clamp_min(0)
        rem_pos = rem_owed.clamp_min(0)
        hi_loo = (reach[:, 1:] >> rem_pos) & 0x7FF
        lsb_loo = hi_loo & (-hi_loo)
        sub_over = torch.where(
            hi_loo > 0,
            torch.log2(lsb_loo.clamp_min(1).float()).round().long(),
            torch.full_like(rem_pos, 99),
        )
        over_j = torch.where(rem_owed <= 0, direct_over, sub_over)
        has_j = cnt > 0

        is_opt_cash = has_j & (over_j == best_over.unsqueeze(1)) & (best_over.unsqueeze(1) < 99)
        val_if_has = torch.where(has_j, v_row.expand(B, 6), torch.zeros_like(cnt))
        max_avail = val_if_has.max(dim=-1, keepdim=True).values
        is_short_largest = has_j & (v_row == max_avail) & (max_avail > 0)

        opt_pay_denom = torch.where(
            can_cash.unsqueeze(1),
            is_opt_cash,
            torch.where(pay_bool.unsqueeze(1), is_short_largest, torch.zeros_like(has_j)),
        ).float()
        single_exact_denom = (pay_bool.unsqueeze(1) & has_j & (v_row == owed_l.unsqueeze(1))).float()
        can_pay_cash_only = can_cash.float()
        exact_change_possible = (can_cash & (best_over == 0)).float()
        bank_surplus_norm = torch.clamp((bank_m_self - owed) / 10.0, -1.0, 2.0) * pay_bool.float()
        zero_plays_flag = ((is_play > 0.5) & (plays < 0.5)).float()

        return torch.cat((
            opt_pay_denom,
            single_exact_denom,
            can_pay_cash_only.unsqueeze(-1),
            exact_change_possible.unsqueeze(-1),
            bank_surplus_norm.unsqueeze(-1),
            zero_plays_flag.unsqueeze(-1),
        ), dim=-1)  # [B, 16]

    def forward(self, xf):
        """xf: float32 unscaled obs [B, OBS_SIZE]. Returns float32 [B, 172]."""
        v3_f = self.v3(xf)
        bank_m_self = (xf[:, 40:80] * self.val_t).sum(dim=-1)
        plays = xf[:, self.o_misc]
        is_play = xf[:, self.o_misc + 5 + self.ph_play]
        is_pay = xf[:, self.o_misc + 5 + self.ph_pay]
        owed = xf[:, self.o_pend + 10]
        v4_extra = self._pay_and_play_features(xf, bank_m_self, is_play, is_pay, plays, owed)
        return torch.cat((v3_f, v4_extra), dim=-1)


def _build_rent_lut(E):
    """Build [10, 5] rent LUT indexed by min(tot, SIZE[c]) (0 -> 0)."""
    lut = torch.zeros((10, 5), dtype=torch.float32)
    for c in range(10):
        for k in range(1, E.SIZE[c] + 1):
            lut[c, k] = float(E.RENT[c][k - 1])
    return lut


def _build_slot_compat_mats(E):
    """Build [90, 10] float32 matrices mapping stealable slot s=c*9+j -> target color c2 compatibility.
    Returns (M_any [90, 10], M_nonrb [90, 10])."""
    m_any = torch.zeros((90, 10), dtype=torch.float32)
    m_nonrb = torch.zeros((90, 10), dtype=torch.float32)
    for s in range(90):
        if not E.SLOT_OK[s]:
            continue
        c, j = divmod(s, 9)
        if j == 0:
            m_any[s, c] = 1.0
            m_nonrb[s, c] = 1.0
        elif j == 1:
            m_any[s, :] = 1.0
        else:
            wk = 15 + j
            for c2 in E.WCOL[wk]:
                m_any[s, c2] = 1.0
                m_nonrb[s, c2] = 1.0
    return m_any, m_nonrb


def _compute_color_rent(tab_a, house_a, hotel_a, tab_b, house_b, hotel_b, col_size_l, rent_lut):
    """Exact per-color rent [..., 10] matching engine_v62.Deal.rent(p, c) (pile A & pile B max)."""
    # tab_*: [..., 10, 9]; house_*, hotel_*: [..., 10]
    tot_a = tab_a.sum(dim=-1)
    non_rb_a = tot_a - tab_a[..., 1]
    cnt_a = torch.minimum(tot_a.long(), col_size_l).clamp(0, 4)
    c_idx = torch.arange(10, device=tab_a.device)
    r_a = rent_lut[c_idx, cnt_a]
    comp_a = (tot_a >= col_size_l.float()) & (non_rb_a >= 1.0)
    r_a = torch.where(non_rb_a >= 1.0, r_a + torch.where(comp_a, 3.0 * house_a + 4.0 * hotel_a, 0.0), torch.zeros_like(r_a))

    tot_b = tab_b.sum(dim=-1)
    non_rb_b = tot_b - tab_b[..., 1]
    cnt_b = torch.minimum(tot_b.long(), col_size_l).clamp(0, 4)
    r_b = rent_lut[c_idx, cnt_b]
    comp_b = (tot_b >= col_size_l.float()) & (non_rb_b >= 1.0)
    r_b = torch.where(non_rb_b >= 1.0, r_b + torch.where(comp_b, 3.0 * house_b + 4.0 * hotel_b, 0.0), torch.zeros_like(r_b))
    return torch.maximum(r_a, r_b)


def _compute_max_rent_from_hand(hand_f, color_rent, plays_f, rent2_mat):
    """Exact max rent [...,] playable from hand_f [..., 40] given color_rent [..., 10] and plays_f [...]."""
    # rent2_mat: [5, 10] binary mapping rent2 card index 0..4 -> its 2 colors
    has_r2 = (hand_f[..., 34:39] >= 0.5).float()  # [..., 5]
    # Max rent achievable by each rent2 card across its 2 colors
    r2_avail_cols = (has_r2.unsqueeze(-1) * rent2_mat).max(dim=-2).values  # [..., 10]
    best_r2 = (color_rent * r2_avail_cols).max(dim=-1).values
    has_rany = (hand_f[..., 39] >= 0.5).float()
    best_rany = color_rent.max(dim=-1).values * has_rany
    base_max = torch.maximum(best_r2, best_rany)
    dbl_cnt = hand_f[..., 33].clamp(0.0, 2.0)
    usable_dbl = torch.minimum(dbl_cnt, torch.clamp(plays_f - 1.0, min=0.0)).round()
    mult = torch.where(usable_dbl >= 1.5, 4.0, torch.where(usable_dbl >= 0.5, 2.0, 1.0))
    return torch.where(plays_f >= 0.5, base_max * mult, torch.zeros_like(base_max)), (base_max > 0.5) & (dbl_cnt >= 0.5) & (plays_f >= 1.5)


class _DerivedFeaturesV5(nn.Module):
    """204-dim zero-leakage GPU feature extractor = _DerivedFeaturesV4 (172) + 32 tactical PLAY cues.

    Directly targets the #1 empirically measured Actor policy KL hotspots (FORCED_TAKE, DEAL_BREAKER,
    SLY_DEAL, WILD_MOVE, 2-2 endgame):
      [0..9]   can_steal_to_complete_c[0..9] : 1 if Sly (or Forced w/ giveable card) can steal an opp
                                               free-pile card usable to 1-step complete color c.
      [10..19] opp_1away_colors[0..9]        : 1 if any active opp has incomplete pile A at SIZE[c]-1.
      [20]     sly_or_forced_wins_now        : PLAY & plays>=1 & sets_self>=2 & any(can_steal_to_complete).
      [21]     max_own_rent_norm             : exact max rent (incl. Double Rent) / 20.0, clamp [0, 1.5].
      [22]     max_own_rent_exceeds_opp_bank : 1 if max_own_rent > min_active_opp_bank.
      [23]     has_double_rent_combo         : 1 if PLAY & plays>=2 & hold Double + matching Rent on owned color.
      [24]     can_multi_play_win_this_turn  : 1 if PLAY & sets_self>=2 & can complete 3rd set in 2..3 plays.
      [25]     can_complete_2_sets_this_turn : 1 if PLAY & sets_self==1 & plays>=2 & can complete 2 sets now.
      [26]     my_sets_vulnerable_to_db      : 1 if sets_self>=1 & own_jsn==0 & unseen DB > 0.
      [27]     my_exposed_1away_cnt_norm     : own incomplete colors at SIZE[c]-1 / 3.0 (clamp [0, 1]).
      [28]     deck_remaining_frac           : exact public remaining deck count / 106.0.
      [29]     my_hand_action_frac           : fraction of own hand that is action/rent cards (kinds 24..39).
      [30]     opp_bank_surplus_vs_my_rent   : clamp((min_opp_bank - max_own_rent)/10.0, -1, 2) * (max_own_rent>0).
      [31]     opp_2sets_and_i_have_jsn      : 1 if opp_sets_max>=2 & own_jsn>=1."""

    def __init__(self, E):
        super().__init__()
        self.v4 = _DerivedFeaturesV4(E)
        self.seat_dim = int(E.SEAT)
        self.o_disc = int(E._O_DISC)
        self.o_misc = int(E._O_MISC)
        self.o_loose = int(E.O_LOOSE)
        self.o_pileb = int(E.O_PILEB)
        self.seat_b = int(E.SEAT_B)
        self.ph_play = int(getattr(E, "PLAY", 0))

        self.register_buffer("col_size_l", torch.tensor(E.SIZE, dtype=torch.long), persistent=False)
        self.register_buffer("col_size_f", torch.tensor(E.SIZE, dtype=torch.float32), persistent=False)
        self.register_buffer("rent_lut", _build_rent_lut(E), persistent=False)
        m_any, m_nonrb = _build_slot_compat_mats(E)
        self.register_buffer("M_slot_any", m_any, persistent=False)
        self.register_buffer("M_slot_nonrb", m_nonrb, persistent=False)

        r2_mat = torch.zeros((5, 10), dtype=torch.float32)
        for ki in range(5):
            c1, c2 = E.RENT2[34 + ki]
            r2_mat[ki, c1] = 1.0
            r2_mat[ki, c2] = 1.0
        self.register_buffer("rent2_mat", r2_mat, persistent=False)

        w_opp = torch.zeros((40, 13), dtype=torch.float32)
        for wk, cols in E.WCOL.items():
            if wk != 16:
                for c in cols:
                    w_opp[wk, c] = 1.0
        w_opp[:6, 10] = torch.tensor(E.VALUE[:6], dtype=torch.float32)  # hand_cash_m
        w_opp[16:24, 11] = 1.0  # hand_wild_cnt
        w_opp[24:40, 12] = 1.0  # hand_act_cnt
        self.register_buffer("W_opp_lin", w_opp, persistent=False)

        w_deck = torch.zeros((40, 13), dtype=torch.float32)
        w_deck[:, :10] = w_opp[:, :10]  # deck_dual
        w_deck[:, 10] = 1.0  # deck_sz
        w_deck[16:24, 11] = 1.0  # deck_wild
        w_deck[:6, 12] = 1.0  # deck_money_cnt
        self.register_buffer("W_deck_lin", w_deck, persistent=False)
        self.register_buffer("val_t", torch.tensor(E.VALUE, dtype=torch.float32), persistent=False)

    def forward(self, xf):
        """xf: float32 unscaled obs [B, OBS_SIZE]. Returns float32 [B, 204]."""
        v4_f = self.v4(xf)
        B = xf.shape[0]
        seats = xf[:, 40:40 + 5 * self.seat_dim].view(B, 5, self.seat_dim)
        tab_a = seats[:, :, 40:130].view(B, 5, 10, 9)
        house_a = seats[:, :, 130:140]
        hotel_a = seats[:, :, 140:150]
        hand_sz_s = seats[:, :, 150]
        present = seats[:, :, 151] > 0.5
        sets_s = seats[:, :, 152]
        bank_cnt_s = seats[:, :, :40].sum(dim=-1)
        bank_m_s = (seats[:, :, :40] * self.val_t).sum(dim=-1)

        pile_b = xf[:, self.o_pileb:self.o_pileb + 5 * self.seat_b].view(B, 5, self.seat_b)
        tab_b = pile_b[:, :, :90].view(B, 5, 10, 9)
        house_b = pile_b[:, :, 90:100]
        hotel_b = pile_b[:, :, 100:110]
        loose = xf[:, self.o_loose:self.o_loose + 10].view(B, 5, 2)

        tot_a = tab_a.sum(dim=-1)
        non_rb_a = tot_a - tab_a[:, :, :, 1]
        comp_a = (tot_a >= self.col_size_f) & (non_rb_a >= 1.0)
        tot_b = tab_b.sum(dim=-1)
        non_rb_b = tot_b - tab_b[:, :, :, 1]
        comp_b = (tot_b >= self.col_size_f) & (non_rb_b >= 1.0)

        # Free pile per (seat, color, slot) matching engine_v62.free_pile(p, c)
        free_slots = torch.where(
            (~comp_a).unsqueeze(-1),
            tab_a,
            torch.where((~comp_b).unsqueeze(-1), tab_b, torch.zeros_like(tab_a)),
        )  # [B, 5, 10, 9]

        opp_present = present[:, 1:].float()  # [B, 4]
        opp_free = (free_slots[:, 1:] * opp_present[:, :, None, None]).sum(dim=1).reshape(B, 90)
        opp_steal_any_c = torch.matmul(opp_free, self.M_slot_any)  # [B, 10]
        opp_steal_nonrb_c = torch.matmul(opp_free, self.M_slot_nonrb)  # [B, 10]

        my_has_giveable = (free_slots[:, 0].sum(dim=(1, 2)) >= 0.5) | (loose[:, 0].sum(dim=-1) >= 0.5)
        has_steal_card = (xf[:, 27] >= 0.5) | ((xf[:, 28] >= 0.5) & my_has_giveable)

        comp_self = comp_a[:, 0]
        tot_self = tot_a[:, 0]
        non_rb_self = non_rb_a[:, 0]
        need_self = torch.clamp(self.col_size_f - tot_self, min=0.0)
        can_steal_comp_c = (
            has_steal_card.unsqueeze(1)
            & (~comp_self)
            & (need_self >= 0.5) & (need_self <= 1.5)
            & torch.where(non_rb_self >= 0.5, opp_steal_any_c >= 0.5, opp_steal_nonrb_c >= 0.5)
        ).float()  # [B, 10]

        opp_1away_c = (
            ((~comp_a[:, 1:]) & (tot_a[:, 1:] >= (self.col_size_f - 1.5)) & (tot_a[:, 1:] >= 0.5))
            & present[:, 1:].unsqueeze(-1)
        ).any(dim=1).float()  # [B, 10]

        plays = xf[:, self.o_misc]
        is_play = xf[:, self.o_misc + 5 + self.ph_play] > 0.5
        sets_self = sets_s[:, 0]
        opp_sets_s = sets_s[:, 1:] * opp_present
        opp_sets_max = opp_sets_s.max(dim=-1).values
        opp_sets_tot = opp_sets_s.sum(dim=-1)

        sly_or_forced_wins_now = (is_play & (plays >= 0.5) & (sets_self >= 1.5) & (can_steal_comp_c.sum(dim=-1) >= 0.5)).float()

        # Exact max own rent (incl. Double Rent)
        my_col_rent = _compute_color_rent(
            tab_a[:, 0], house_a[:, 0], hotel_a[:, 0],
            tab_b[:, 0], house_b[:, 0], hotel_b[:, 0],
            self.col_size_l, self.rent_lut,
        )  # [B, 10]
        max_rent_raw, has_dbl_combo = _compute_max_rent_from_hand(xf[:, :40], my_col_rent, plays, self.rent2_mat)
        max_own_rent = torch.where(is_play, max_rent_raw, torch.zeros_like(max_rent_raw))
        has_double_rent_combo = (is_play & has_dbl_combo).float()

        opp_banks_masked = torch.where(present[:, 1:], bank_m_s[:, 1:], bank_m_s.new_full((1, 1), 999.0))
        min_opp_bank = opp_banks_masked.min(dim=-1).values
        min_opp_bank = torch.where(min_opp_bank > 500.0, torch.zeros_like(min_opp_bank), min_opp_bank)
        max_own_rent_norm = torch.clamp(max_own_rent / 20.0, 0.0, 1.5)
        max_own_rent_exceeds_opp_bank = ((max_own_rent > 0.5) & (max_own_rent > min_opp_bank)).float()
        opp_bank_surplus_vs_my_rent = torch.clamp((min_opp_bank - max_own_rent) / 10.0, -1.0, 2.0) * (max_own_rent > 0.5).float()

        # Multi-play (2..3 card) same-turn win & 2-set-in-1-turn win
        plain_h = xf[:, 6:16]
        dual_h_c = torch.matmul(xf[:, :40], self.W_opp_lin[:, :10])
        any_w_h = xf[:, 16:17]
        usable_h_c = plain_h + dual_h_c + any_w_h
        non_rb_h_c = plain_h + dual_h_c
        can_comp_1step_c = (
            (~comp_self) & (need_self >= 0.5) & (need_self <= 1.5)
            & (usable_h_c >= 1.0) & ((non_rb_self + non_rb_h_c) >= 1.0)
        )
        can_comp_multi_c = (
            (~comp_self) & (need_self >= 1.5) & (need_self <= 3.5)
            & (plays.unsqueeze(1) >= need_self)
            & (usable_h_c >= need_self)
            & ((non_rb_self + non_rb_h_c) >= 1.0)
        )
        can_multi_play_win = (is_play & (sets_self >= 1.5) & (plays >= 1.5) & can_comp_multi_c.any(dim=-1)).float()
        n_1step = can_comp_1step_c.float().sum(dim=-1)
        own_db = xf[:, 25]
        can_comp_2_sets = (
            is_play & (sets_self >= 0.5) & (sets_self < 1.5) & (plays >= 1.5)
            & ((n_1step >= 2.0) | ((n_1step >= 1.0) & (own_db >= 0.5) & (opp_sets_max >= 0.5)) | ((own_db >= 1.5) & (opp_sets_tot >= 1.5)))
        ).float()

        # Unseen Deal Breaker flag from v4_f[:, 100] (base_f key_rem[0] = unseen DB / 2.0)
        unseen_db = v4_f[:, 100] > 0.01
        own_jsn = xf[:, 26]
        my_sets_vuln_db = ((sets_self >= 0.5) & (own_jsn < 0.5) & unseen_db).float()
        my_exp_1away_norm = torch.clamp(
            ((~comp_self) & (tot_self >= (self.col_size_f - 1.5)) & (tot_self >= 0.5)).float().sum(dim=-1) / 3.0,
            0.0, 1.0,
        )

        # Exact public remaining deck fraction (obs[_O_DISC + 40] == len(deck))
        deck_rem_frac = torch.clamp(xf[:, self.o_disc + 40], 0.0, 106.0) / 106.0

        my_hand_sz = xf[:, :40].sum(dim=-1).clamp_min(1.0)
        my_hand_act_frac = xf[:, 24:40].sum(dim=-1) / my_hand_sz
        opp_2sets_and_jsn = ((opp_sets_max >= 1.5) & (own_jsn >= 0.5)).float()

        scalars = torch.stack((
            sly_or_forced_wins_now,
            max_own_rent_norm,
            max_own_rent_exceeds_opp_bank,
            has_double_rent_combo,
            can_multi_play_win,
            can_comp_2_sets,
            my_sets_vuln_db,
            my_exp_1away_norm,
            deck_rem_frac,
            my_hand_act_frac,
            opp_bank_surplus_vs_my_rent,
            opp_2sets_and_jsn,
        ), dim=-1)  # [B, 12]
        return torch.cat((v4_f, can_steal_comp_c, opp_1away_c, scalars), dim=-1)  # [B, 204]


class _PrivDerivedFeatures(nn.Module):
    """80-dim pure-tensorized Critic-only privileged feature extractor from (obs_f, priv_f).

    NEVER exposed to the Actor. Zero extra wire bytes; eliminates raw-uint8 blind spots in the
    6x1024 Privileged Critic:
      [0..9]   opp_can_comp_1step_c[0..9]      : any active opp can 1-card complete color c from hidden hand
      [10..19] opp_can_comp_multi_c[0..9]      : any active opp can 1..3-card complete color c from hidden hand
      [20..29] opp_hand_usable_c[0..9]         : max opp (plain + dual_w + any_w) / 3.0 per color
      [30..45] per-opp (4x4) hidden summary    : [hand_cash/15, hand_wild/4, hand_action/5, can_win_next_multi]
      [46..55] opp tactical threat vs me (10)  : any_win_next_multi, opp_max_rent/20, opp_rent>my_bank,
                                                 my_bank_surplus_vs_opp_rent, opp_jsn/3, opp_db/2, opp_passgo/3,
                                                 opp_sly_forced/4, opp_dc_bday/4, jsn_advantage
      [56..63] opp resilience & steal (8)      : opp1_bank>=5, opp1_bank>=2, (opp1_bank+hand_cash)/25,
                                                 opp1_can_empty_hand(<=3), opp_has_house_hotel,
                                                 opp_can_steal_to_complete, opp_steal_wins_next, jsn_war_i_win
      [64..79] remaining deck richness (16)    : deck_size/106, deck_helps_my_incomplete_c[10],
                                                 deck_db/jsn/wild/passgo/money densities."""

    def __init__(self, E):
        super().__init__()
        self.seat_dim = int(E.SEAT)
        self.o_loose = int(E.O_LOOSE)
        self.o_pileb = int(E.O_PILEB)
        self.seat_b = int(E.SEAT_B)

        self.register_buffer("col_size_l", torch.tensor(E.SIZE, dtype=torch.long), persistent=False)
        self.register_buffer("col_size_f", torch.tensor(E.SIZE, dtype=torch.float32), persistent=False)
        self.register_buffer("rent_lut", _build_rent_lut(E), persistent=False)
        self.register_buffer("val_t", torch.tensor(E.VALUE, dtype=torch.float32), persistent=False)
        m_any, m_nonrb = _build_slot_compat_mats(E)
        self.register_buffer("M_slot_any", m_any, persistent=False)
        self.register_buffer("M_slot_nonrb", m_nonrb, persistent=False)

        r2_mat = torch.zeros((5, 10), dtype=torch.float32)
        for ki in range(5):
            c1, c2 = E.RENT2[34 + ki]
            r2_mat[ki, c1] = 1.0
            r2_mat[ki, c2] = 1.0
        self.register_buffer("rent2_mat", r2_mat, persistent=False)

        w_opp = torch.zeros((40, 13), dtype=torch.float32)
        for wk, cols in E.WCOL.items():
            if wk != 16:
                for c in cols:
                    w_opp[wk, c] = 1.0
        w_opp[:6, 10] = torch.tensor(E.VALUE[:6], dtype=torch.float32)  # hand_cash_m
        w_opp[16:24, 11] = 1.0  # hand_wild_cnt
        w_opp[24:40, 12] = 1.0  # hand_act_cnt
        self.register_buffer("W_opp_lin", w_opp, persistent=False)

        w_deck = torch.zeros((40, 13), dtype=torch.float32)
        w_deck[:, :10] = w_opp[:, :10]  # deck_dual
        w_deck[:, 10] = 1.0  # deck_sz
        w_deck[16:24, 11] = 1.0  # deck_wild
        w_deck[:6, 12] = 1.0  # deck_money_cnt
        self.register_buffer("W_deck_lin", w_deck, persistent=False)

    def forward(self, obs_f, priv_f):
        """obs_f: float32 unscaled obs [B, OBS_SIZE]; priv_f: float32 unscaled priv_obs [B, 220] -> [B, 80]."""
        B = obs_f.shape[0]
        seats = obs_f[:, 40:40 + 5 * self.seat_dim].view(B, 5, self.seat_dim)
        tab_a = seats[:, :, 40:130].view(B, 5, 10, 9)
        house_a = seats[:, :, 130:140]
        hotel_a = seats[:, :, 140:150]
        hand_sz_s = seats[:, :, 150]
        present = seats[:, :, 151] > 0.5
        sets_s = seats[:, :, 152]
        bank_m_s = (seats[:, :, :40] * self.val_t).sum(dim=-1)

        pile_b = obs_f[:, self.o_pileb:self.o_pileb + 5 * self.seat_b].view(B, 5, self.seat_b)
        tab_b = pile_b[:, :, :90].view(B, 5, 10, 9)
        house_b = pile_b[:, :, 90:100]
        hotel_b = pile_b[:, :, 100:110]
        loose = obs_f[:, self.o_loose:self.o_loose + 10].view(B, 5, 2)

        tot_a = tab_a.sum(dim=-1)
        non_rb_a = tot_a - tab_a[:, :, :, 1]
        comp_a = (tot_a >= self.col_size_f) & (non_rb_a >= 1.0)
        tot_b = tab_b.sum(dim=-1)
        non_rb_b = tot_b - tab_b[:, :, :, 1]
        comp_b = (tot_b >= self.col_size_f) & (non_rb_b >= 1.0)

        opp_hands = priv_f[:, :160].view(B, 4, 40)
        deck_cnts = priv_f[:, 160:200]  # [B, 40]
        opp_present = present[:, 1:]  # [B, 4]
        opp_pres_f = opp_present.float()

        opp_lin = torch.matmul(opp_hands, self.W_opp_lin)  # [B, 4, 13] single fused GEMM!
        opp_plain = opp_hands[:, :, 6:16]  # [B, 4, 10]
        opp_dual = opp_lin[:, :, :10]  # [B, 4, 10]
        opp_any_w = opp_hands[:, :, 16:17]  # [B, 4, 1]
        opp_usable = opp_plain + opp_dual + opp_any_w
        opp_nonrb_h = opp_plain + opp_dual

        opp_comp_a = comp_a[:, 1:]
        opp_tot_a = tot_a[:, 1:]
        opp_nonrb_a = non_rb_a[:, 1:]
        opp_need = torch.clamp(self.col_size_f - opp_tot_a, min=0.0)

        opp_comp_1 = (
            opp_present.unsqueeze(-1)
            & (~opp_comp_a)
            & (opp_need >= 0.5) & (opp_need <= 1.5)
            & (opp_usable >= 1.0)
            & ((opp_nonrb_a + opp_nonrb_h) >= 1.0)
        )  # [B, 4, 10]
        opp_comp_multi = (
            opp_present.unsqueeze(-1)
            & (~opp_comp_a)
            & (opp_need >= 0.5) & (opp_need <= 3.5)
            & (opp_usable >= opp_need)
            & ((opp_nonrb_a + opp_nonrb_h) >= 1.0)
        )  # [B, 4, 10]

        opp_can_comp_1step_c = opp_comp_1.any(dim=1).float()  # [B, 10]
        opp_can_comp_multi_c = opp_comp_multi.any(dim=1).float()  # [B, 10]
        opp_hand_usable_c = torch.clamp((opp_usable * opp_pres_f.unsqueeze(-1)).max(dim=1).values / 3.0, 0.0, 1.0)  # [B, 10]

        # Per-opponent 4x4 hidden summary (reusing fused opp_lin!)
        opp_cash_m = opp_lin[:, :, 10] * opp_pres_f  # [B, 4]
        opp_wild_cnt = opp_lin[:, :, 11] * opp_pres_f
        opp_act_cnt = opp_lin[:, :, 12] * opp_pres_f
        opp_sets = sets_s[:, 1:] * opp_pres_f
        sets_self = sets_s[:, 0]
        # Any other player has >=1 set for Deal Breaker win
        tot_sets_all = sets_s.sum(dim=-1, keepdim=True)
        other_has_set = (tot_sets_all - sets_s[:, 1:]) >= 0.5  # [B, 4]
        opp_has_db = opp_hands[:, :, 25] >= 0.5
        opp_n_1step = opp_comp_1.float().sum(dim=-1)  # [B, 4]
        opp_win_next_multi = (
            opp_present
            & (
                ((opp_sets >= 1.5) & (opp_comp_multi.any(dim=-1) | (opp_has_db & other_has_set)))
                | ((opp_sets >= 0.5) & (opp_sets < 1.5) & ((opp_n_1step >= 2.0) | ((opp_n_1step >= 1.0) & opp_has_db & other_has_set)))
            )
        ).float()  # [B, 4]
        per_opp_4x4 = torch.stack((
            torch.clamp(opp_cash_m / 15.0, 0.0, 2.0),
            torch.clamp(opp_wild_cnt / 4.0, 0.0, 2.0),
            torch.clamp(opp_act_cnt / 5.0, 0.0, 2.0),
            opp_win_next_multi,
        ), dim=-1).reshape(B, 16)

        # Opponent max rent threat vs me (assume full 3-play turn for opp)
        opp_col_rent = _compute_color_rent(
            tab_a[:, 1:], house_a[:, 1:], hotel_a[:, 1:],
            tab_b[:, 1:], house_b[:, 1:], hotel_b[:, 1:],
            self.col_size_l, self.rent_lut,
        )  # [B, 4, 10]
        plays3 = opp_hands.new_full((B, 4), 3.0)
        opp_rent_each, _ = _compute_max_rent_from_hand(opp_hands, opp_col_rent, plays3, self.rent2_mat)
        opp_max_rent = (opp_rent_each * opp_pres_f).max(dim=-1).values
        my_bank_m = bank_m_s[:, 0]
        my_jsn = obs_f[:, 26]
        opp_jsn_max = (opp_hands[:, :, 26] * opp_pres_f).max(dim=-1).values
        opp_db_max = (opp_hands[:, :, 25] * opp_pres_f).max(dim=-1).values
        opp_pg_max = (opp_hands[:, :, 24] * opp_pres_f).max(dim=-1).values
        opp_sf_max = ((opp_hands[:, :, 27] + opp_hands[:, :, 28]) * opp_pres_f).max(dim=-1).values
        opp_dcb_max = ((opp_hands[:, :, 29] + opp_hands[:, :, 30]) * opp_pres_f).max(dim=-1).values

        tactical_10 = torch.stack((
            opp_win_next_multi.max(dim=-1).values,
            torch.clamp(opp_max_rent / 20.0, 0.0, 1.5),
            ((opp_max_rent > 0.5) & (opp_max_rent > my_bank_m)).float(),
            torch.clamp((my_bank_m - opp_max_rent) / 10.0, -1.0, 2.0),
            torch.clamp(opp_jsn_max / 3.0, 0.0, 1.0),
            torch.clamp(opp_db_max / 2.0, 0.0, 1.0),
            torch.clamp(opp_pg_max / 3.0, 0.0, 1.0),
            torch.clamp(opp_sf_max / 4.0, 0.0, 1.0),
            torch.clamp(opp_dcb_max / 4.0, 0.0, 1.0),
            torch.clamp((my_jsn - opp_jsn_max) / 3.0, -1.0, 1.0),
        ), dim=-1)  # [B, 10]

        # Opponent resilience & steal-to-complete against me
        free_slots = torch.where(
            (~comp_a).unsqueeze(-1),
            tab_a,
            torch.where((~comp_b).unsqueeze(-1), tab_b, torch.zeros_like(tab_a)),
        )
        my_free = free_slots[:, 0].reshape(B, 90)
        my_steal_any_c = torch.matmul(my_free, self.M_slot_any)  # [B, 10]
        my_steal_nonrb_c = torch.matmul(my_free, self.M_slot_nonrb)  # [B, 10]
        opp_has_giveable = (free_slots[:, 1:].sum(dim=(2, 3)) >= 0.5) | (loose[:, 1:].sum(dim=-1) >= 0.5)
        opp_has_steal = (opp_hands[:, :, 27] >= 0.5) | ((opp_hands[:, :, 28] >= 0.5) & opp_has_giveable)
        opp_steal_comp = (
            opp_present.unsqueeze(-1)
            & opp_has_steal.unsqueeze(-1)
            & (~opp_comp_a)
            & (opp_need >= 0.5) & (opp_need <= 1.5)
            & torch.where(
                opp_nonrb_a >= 0.5,
                my_steal_any_c.unsqueeze(1) >= 0.5,
                my_steal_nonrb_c.unsqueeze(1) >= 0.5,
            )
        ).any(dim=-1)  # [B, 4]
        opp_can_steal_comp = opp_steal_comp.any(dim=-1).float()
        opp_steal_wins = (opp_steal_comp & (opp_sets >= 1.5)).any(dim=-1).float()

        opp1_bank = bank_m_s[:, 1]
        opp1_hsz = hand_sz_s[:, 1]
        opp_has_hh = (((opp_hands[:, :, 31] + opp_hands[:, :, 32]) * opp_pres_f).sum(dim=-1) >= 0.5).float()
        resil_8 = torch.stack((
            (opp1_bank >= 4.5).float(),
            (opp1_bank >= 1.5).float(),
            torch.clamp((opp1_bank + opp_cash_m[:, 0]) / 25.0, 0.0, 2.0),
            ((opp1_hsz >= 0.5) & (opp1_hsz <= 3.5)).float(),
            opp_has_hh,
            opp_can_steal_comp,
            opp_steal_wins,
            (my_jsn > opp_jsn_max).float(),
        ), dim=-1)  # [B, 8]

        # Remaining deck richness (16 dims, single fused GEMM!)
        dk_lin = torch.matmul(deck_cnts, self.W_deck_lin)  # [B, 13]
        deck_sz = dk_lin[:, 10]
        deck_denom = deck_sz.clamp_min(1.0)
        deck_plain = deck_cnts[:, 6:16]
        deck_dual = dk_lin[:, :10]
        deck_any_w = deck_cnts[:, 16:17]
        my_incomp_started = (~comp_a[:, 0]) & (tot_a[:, 0] >= 0.5)
        deck_helps_c = torch.where(
            my_incomp_started,
            (deck_plain + deck_dual + deck_any_w) / deck_denom.unsqueeze(-1),
            torch.zeros_like(deck_plain),
        )  # [B, 10]
        deck_scalars = torch.stack((
            deck_sz / 106.0,
            torch.clamp(deck_cnts[:, 25] / deck_denom * 10.0, 0.0, 2.0),
            torch.clamp(deck_cnts[:, 26] / deck_denom * 10.0, 0.0, 2.0),
            torch.clamp(dk_lin[:, 11] / deck_denom * 5.0, 0.0, 2.0),
            torch.clamp(deck_cnts[:, 24] / deck_denom * 5.0, 0.0, 2.0),
            torch.clamp(dk_lin[:, 12] / deck_denom * 2.0, 0.0, 2.0),
        ), dim=-1)  # [B, 6]

        return torch.cat((
            opp_can_comp_1step_c,
            opp_can_comp_multi_c,
            opp_hand_usable_c,
            per_opp_4x4,
            tactical_10,
            resil_8,
            deck_scalars[:, :1],
            deck_helps_c,
            deck_scalars[:, 1:],
        ), dim=-1)  # [B, 80]


class HistoryEncoder(nn.Module):
    """GPU-native 16-step public action history encoder (`hist_u8 [B, 64] -> [B, out_dim]`).

    Input layout (newest-first, matching DealState::history_bytes):
      slot i in 0..15 -> [rel_seat, kind, rel_target, aux]
      - rel_seat:   0..4 (255 = empty slot) -> mapped to 0..5
      - kind:       0..21 (empty -> 22)     -> mapped to 0..22
      - rel_target: 0..4 (255 = none/empty) -> mapped to 0..5
      - aux:        0..255 (exact uint8, covers all card kinds/slots/rent/pay/255)
    Architecture: per-slot embeddings (44d) + learned 16-step positional emb -> 2-layer
    temporal Conv1d (44->64->64, residual) -> [newest-4 concat (256d), recency-weighted
    valid pool (64d)] -> Linear(320, out_dim) + LayerNorm + ReLU."""

    def __init__(self, out_dim=128):
        super().__init__()
        self.out_dim = int(out_dim)
        self.emb_seat = nn.Embedding(6, 8)
        self.emb_kind = nn.Embedding(23, 16)
        self.emb_tgt = nn.Embedding(6, 8)
        self.emb_aux = nn.Embedding(256, 12)
        for emb in (self.emb_seat, self.emb_kind, self.emb_tgt, self.emb_aux):
            nn.init.normal_(emb.weight, mean=0.0, std=0.05)
        self.pos_emb = nn.Parameter(torch.zeros(1, HIST_CAP, 44))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        self.conv1 = nn.Conv1d(44, 64, kernel_size=3, padding=1)
        self.norm1 = nn.LayerNorm(64)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=3, padding=1)
        self.norm2 = nn.LayerNorm(64)
        self.pool_w = nn.Parameter(torch.linspace(1.0, 0.1, HIST_CAP))
        self.proj = nn.Sequential(
            _ortho_init(nn.Linear(64 * 5, self.out_dim), math.sqrt(2.0)),
            nn.LayerNorm(self.out_dim),
            nn.ReLU(),
        )
        empty = torch.tensor([255, 0, 255, 0] * HIST_CAP, dtype=torch.uint8)
        self.register_buffer("_empty_row", empty, persistent=False)

    def forward(self, hist_u8, batch_size=None, device=None):
        if hist_u8 is None:
            if batch_size is None:
                raise ValueError("batch_size required when hist_u8 is None")
            dev = device if device is not None else self._empty_row.device
            hist_u8 = self._empty_row.to(dev).unsqueeze(0).expand(batch_size, -1)
        B = hist_u8.shape[0]
        h = hist_u8.view(B, HIST_CAP, 4).long()
        seat_raw = h[:, :, 0]
        is_empty = seat_raw >= 5
        seat = torch.where(is_empty, 5, seat_raw)
        kind = torch.where(is_empty, 22, h[:, :, 1].clamp(0, 21))
        tgt_raw = h[:, :, 2]
        tgt = torch.where(tgt_raw >= 5, 5, tgt_raw)
        aux = h[:, :, 3]

        tok = torch.cat((
            self.emb_seat(seat),
            self.emb_kind(kind),
            self.emb_tgt(tgt),
            self.emb_aux(aux),
        ), dim=-1) + self.pos_emb  # [B, 16, 44]

        x = self.conv1(tok.transpose(1, 2)).transpose(1, 2)
        x = torch.relu(self.norm1(x))
        x = x + torch.relu(self.norm2(self.conv2(x.transpose(1, 2)).transpose(1, 2)))  # [B, 16, 64]

        valid = (~is_empty).to(x.dtype)  # [B, 16]
        w = torch.nn.functional.softplus(self.pool_w).to(x.dtype).unsqueeze(0) * valid
        denom = w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        pooled = (x * (w / denom).unsqueeze(-1)).sum(dim=1)  # [B, 64]
        recent = (x[:, :4, :] * valid[:, :4].unsqueeze(-1)).reshape(B, 256)  # newest 4 slots
        return self.proj(torch.cat((recent, pooled), dim=-1))


class FastHistoryEncoder(nn.Module):
    """Zero-Conv1d, zero-transpose pure-GEMM 16-step public action history encoder (`hist_arch='gemm'`).

    Uses a single fused nn.Embedding(291, slot_dim) across all 4 fields per slot
    (offsets [0, 6, 29, 35] for rel_seat[6], kind[23], rel_target[6], aux[256]),
    sums the 4 field embeddings + learned [16, slot_dim] positional emb, flattens to
    [B, 16*slot_dim], and runs pure Tensor-Core Linear+LN+ReLU with a residual block."""

    def __init__(self, out_dim=128, slot_dim=24):
        super().__init__()
        self.out_dim = int(out_dim)
        self.slot_dim = int(slot_dim)
        self.emb = nn.Embedding(291, self.slot_dim)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.05)
        self.pos_emb = nn.Parameter(torch.zeros(1, HIST_CAP, self.slot_dim))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
        self.fc1 = _ortho_init(nn.Linear(HIST_CAP * self.slot_dim, self.out_dim), math.sqrt(2.0))
        self.norm1 = nn.LayerNorm(self.out_dim)
        self.fc2 = _ortho_init(nn.Linear(self.out_dim, self.out_dim), math.sqrt(2.0))
        self.norm2 = nn.LayerNorm(self.out_dim)
        empty = torch.tensor([255, 0, 255, 0] * HIST_CAP, dtype=torch.uint8)
        self.register_buffer("_empty_row", empty, persistent=False)

    def forward(self, hist_u8, batch_size=None, device=None):
        if hist_u8 is None:
            if batch_size is None:
                raise ValueError("batch_size required when hist_u8 is None")
            dev = device if device is not None else self._empty_row.device
            hist_u8 = self._empty_row.to(dev).unsqueeze(0).expand(batch_size, -1)
        B = hist_u8.shape[0]
        h = hist_u8.view(B, HIST_CAP, 4).int()
        seat_raw = h[:, :, 0]
        is_empty = seat_raw >= 5
        idx0 = torch.where(is_empty, 5, seat_raw)
        idx1 = torch.where(is_empty, 28, h[:, :, 1].clamp(0, 21) + 6)
        tgt_raw = h[:, :, 2]
        idx2 = torch.where(tgt_raw >= 5, 34, tgt_raw + 29)
        idx3 = h[:, :, 3] + 35
        ids = torch.stack((idx0, idx1, idx2, idx3), dim=2)  # [B, 16, 4]
        tok = self.emb(ids).sum(dim=2) + self.pos_emb  # [B, 16, slot_dim]
        x = torch.relu(self.norm1(self.fc1(tok.reshape(B, HIST_CAP * self.slot_dim))))
        return x + torch.relu(self.norm2(self.fc2(x)))


class AttnHistoryEncoder(nn.Module):
    """FlashAttention temporal self-attention 16-step public action history encoder (`hist_arch='attn'`).

    Single fused nn.Embedding(291, 32) summed across (rel_seat, kind, rel_target, aux) + learned
    [16, 32] positional emb -> Pre-Norm 2-head Self-Attention via F.scaled_dot_product_attention
    (safely masking padded seat>=5 slots without NaN when all 16 slots are empty on turn 0)
    + Pre-Norm FFN (32->64->32) -> [newest-2 (64d), valid mean pool (32d), valid max pool (32d)]
    -> Linear(128, out_dim) + LayerNorm + ReLU."""

    def __init__(self, out_dim=128, slot_dim=32, n_heads=2, ffn_dim=64):
        super().__init__()
        self.out_dim = int(out_dim)
        self.slot_dim = int(slot_dim)
        self.n_heads = int(n_heads)
        self.head_dim = self.slot_dim // self.n_heads
        self.emb = nn.Embedding(291, self.slot_dim)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.05)
        self.pos_emb = nn.Parameter(torch.zeros(1, HIST_CAP, self.slot_dim))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        self.ln1 = nn.LayerNorm(self.slot_dim)
        self.qkv = _ortho_init(nn.Linear(self.slot_dim, 3 * self.slot_dim), 1.0)
        self.attn_proj = _ortho_init(nn.Linear(self.slot_dim, self.slot_dim), 0.5)

        self.ln2 = nn.LayerNorm(self.slot_dim)
        self.ffn1 = _ortho_init(nn.Linear(self.slot_dim, ffn_dim), math.sqrt(2.0))
        self.ffn2 = _ortho_init(nn.Linear(ffn_dim, self.slot_dim), 0.5)

        self.out_proj = nn.Sequential(
            _ortho_init(nn.Linear(self.slot_dim * 4, self.out_dim), math.sqrt(2.0)),
            nn.LayerNorm(self.out_dim),
            nn.ReLU(),
        )
        empty = torch.tensor([255, 0, 255, 0] * HIST_CAP, dtype=torch.uint8)
        self.register_buffer("_empty_row", empty, persistent=False)
        first_slot = torch.zeros((1, HIST_CAP), dtype=torch.bool)
        first_slot[0, 0] = True
        self.register_buffer("_first_slot", first_slot, persistent=False)

    def forward(self, hist_u8, batch_size=None, device=None):
        if hist_u8 is None:
            if batch_size is None:
                raise ValueError("batch_size required when hist_u8 is None")
            dev = device if device is not None else self._empty_row.device
            hist_u8 = self._empty_row.to(dev).unsqueeze(0).expand(batch_size, -1)
        B = hist_u8.shape[0]
        h = hist_u8.view(B, HIST_CAP, 4).int()
        seat_raw = h[:, :, 0]
        is_empty = seat_raw >= 5
        valid = ~is_empty
        idx0 = torch.where(is_empty, 5, seat_raw)
        idx1 = torch.where(is_empty, 28, h[:, :, 1].clamp(0, 21) + 6)
        tgt_raw = h[:, :, 2]
        idx2 = torch.where(tgt_raw >= 5, 34, tgt_raw + 29)
        idx3 = h[:, :, 3] + 35
        ids = torch.stack((idx0, idx1, idx2, idx3), dim=2)  # [B, 16, 4]
        x = self.emb(ids).sum(dim=2) + self.pos_emb  # [B, 16, 32]

        # Ensure slot 0 is always unmasked as a key so SDPA softmax never sees an all-False row on turn 0.
        key_valid = valid | self._first_slot
        attn_mask = key_valid[:, None, None, :]  # [B, 1, 1, 16] bool (True = attend)
        qkv = self.qkv(self.ln1(x))
        x = x.to(qkv.dtype)
        qkv = qkv.view(B, HIST_CAP, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, 16, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        y = y.transpose(1, 2).reshape(B, HIST_CAP, self.slot_dim)
        valid_f = valid.unsqueeze(-1).to(x.dtype)
        x = (x + self.attn_proj(y)) * valid_f
        x = (x + self.ffn2(torch.relu(self.ffn1(self.ln2(x))))) * valid_f

        newest2 = x[:, :2, :].reshape(B, 2 * self.slot_dim)
        valid_cnt = valid_f.sum(dim=1).clamp_min(1.0)
        mean_pool = x.sum(dim=1) / valid_cnt
        any_valid_f = valid.any(dim=1, keepdim=True).to(x.dtype)
        x_for_max = torch.where(valid.unsqueeze(-1), x, x.new_full((), -1e4))
        max_pool = x_for_max.max(dim=1).values * any_valid_f
        return self.out_proj(torch.cat((newest2, mean_pool, max_pool), dim=-1))


def _build_hist_encoder(cfg: NetConfig):
    if not cfg.use_history:
        return None
    if cfg.hist_arch == "attn":
        return AttnHistoryEncoder(cfg.hist_dim)
    if cfg.hist_arch == "gemm":
        return FastHistoryEncoder(cfg.hist_dim)
    return HistoryEncoder(cfg.hist_dim)


class PyHistTracker:
    """Bit-exact Python mirror of DealState::record_hist / history_bytes for engine_v62 CPU eval."""

    __slots__ = ("E", "buf", "head", "length")

    def __init__(self, E):
        self.E = E
        self.buf = [(255, 0, 255, 0)] * HIST_CAP
        self.head = 0
        self.length = 0

    def _push(self, seat, kind, target, aux):
        self.buf[self.head] = (seat & 0xFF, kind & 0xFF, target & 0xFF, aux & 0xFF)
        self.head = (self.head + 1) & (HIST_CAP - 1)
        if self.length < HIST_CAP:
            self.length += 1

    def record(self, g, a):
        """Record public action `a` taken in engine_v62.Deal state `g` BEFORE calling `g.step(a)`."""
        E = self.E
        p = g.to_act
        if a == E.A_END:
            self._push(p, 0, 255, 0)
        elif a < E.A_PROP:
            self._push(p, 1, 255, a - E.A_BANK)
        elif a < E.A_MOVE:
            self._push(p, 2, 255, a - E.A_PROP)
        elif a < E.A_PASSGO:
            self._push(p, 3, 255, (a - E.A_MOVE) % 10)
        elif a == E.A_PASSGO:
            self._push(p, 4, 255, 0)
        elif a < E.A_HOTEL:
            self._push(p, 5, 255, a - E.A_HOUSE)
        elif a < E.A_DEBT:
            self._push(p, 6, 255, a - E.A_HOTEL)
        elif a < E.A_BDAY:
            self._push(p, 7, g.opp(a - E.A_DEBT), 5)
        elif a == E.A_BDAY:
            self._push(p, 8, 255, 2)
        elif a < E.A_FORCED:
            r, s = divmod(a - E.A_SLY, 90)
            self._push(p, 9, g.opp(r), s)
        elif a < E.A_GIVE:
            r, s = divmod(a - E.A_FORCED, 90)
            self._push(p, 10, g.opp(r), s)
        elif a < E.A_DEALB:
            self._push(p, 11, g.f_target[0], a - E.A_GIVE)
        elif a < E.A_RENT2:
            r, c = divmod(a - E.A_DEALB, 10)
            self._push(p, 12, g.opp(r), c)
        elif a < E.A_RENTANY:
            x, d = divmod(a - E.A_RENT2, 3)
            k = 34 + x // 2
            amt = g.rent(p, E.RENT2[k][x % 2]) << d
            self._push(p, 13, 255, min(255, amt))
        elif a < E.A_JSN:
            x, d = divmod(a - E.A_RENTANY, 3)
            c, r = divmod(x, 4)
            amt = g.rent(p, c) << d
            self._push(p, 14, g.opp(r), min(255, amt))
        elif a == E.A_JSN:
            next_p = g.actor if p == g.pt else g.pt
            self._push(p, 15, next_p, g.jsn_n + 1)
        elif a == E.A_ACCEPT:
            self._push(p, 16, g.actor if g.actor >= 0 else 255, g.jsn_n)
        elif a < E.A_DISCARD:
            self._push(p, 17, g.actor if g.actor >= 0 else 255, (a - E.A_PAYBANK) & 0xFF)
        elif a < E.A_PLHOUSE:
            self._push(p, 18, 255, 255)  # never record discarded card kind
        elif a < E.A_PLHOTEL:
            self._push(p, 19, 255, a - E.A_PLHOUSE)
        elif a < E.A_PAYLHOUSE:
            self._push(p, 20, 255, a - E.A_PLHOTEL)
        elif a < E.A_SLYL:
            self._push(p, 17, g.actor if g.actor >= 0 else 255, 200 + (a - E.A_PAYLHOUSE))
        elif a < E.A_FORCEDL:
            r, b = divmod(a - E.A_SLYL, 2)
            self._push(p, 9, g.opp(r), E.LOOSE_ARG + b)
        elif a < E.V6_ACTIONS:
            r, b = divmod(a - E.A_FORCEDL, 2)
            self._push(p, 10, g.opp(r), E.LOOSE_ARG + b)
        elif a < E.A_PAYSLOTB:
            self._push(p, 3, 255, 10 + (a - E.A_MOVEB) % 10)
        elif a < E.A_HOUSEB:
            self._push(p, 17, g.actor if g.actor >= 0 else 255, 100 + ((a - E.A_PAYSLOTB) & 0x7F))
        elif a < E.A_PLHOUSEB:
            if a < E.A_HOTELB:
                self._push(p, 5, 255, 10 + (a - E.A_HOUSEB))
            else:
                self._push(p, 6, 255, 10 + (a - E.A_HOTELB))
        elif a < E.A_DEALBB:
            if a < E.A_PLHOTELB:
                self._push(p, 19, 255, 10 + (a - E.A_PLHOUSEB))
            else:
                self._push(p, 20, 255, 10 + (a - E.A_PLHOTELB))
        elif a < E.A_SWAP:
            r, c = divmod(a - E.A_DEALBB, 10)
            self._push(p, 12, g.opp(r), 10 + c)
        elif a < getattr(E, "A_MOVE_HOUSE", E.NUM_ACTIONS):
            c, _, _ = E.SWAPS[a - E.A_SWAP]
            self._push(p, 21, 255, c)
        elif a < E.A_MOVE_HOTEL:
            self._push(p, 19, 255, 20 + (a - E.A_MOVE_HOUSE))
        elif a < getattr(E, "A_LAY_HOMELESS", E.NUM_ACTIONS):
            self._push(p, 20, 255, 20 + (a - E.A_MOVE_HOTEL))
        elif a == E.A_LAY_HOMELESS:
            self._push(p, 2, 255, E.LOOSE_ARG)
        elif a < E.A_RELEASE_WANY:
            self._push(p, 3, 255, 20 + (a - E.A_ATTACH_HOMELESS))
        elif a < E.A_SLY_HOMELESS:
            self._push(p, 3, 255, 30 + (a - E.A_RELEASE_WANY))
        elif a < E.A_FORCED_HOMELESS:
            self._push(p, 9, g.opp(a - E.A_SLY_HOMELESS), E.LOOSE_ARG)
        elif a < E.A_GIVE_HOMELESS:
            self._push(p, 10, g.opp(a - E.A_FORCED_HOMELESS), E.LOOSE_ARG)
        else:
            self._push(p, 11, g.f_target[0], E.LOOSE_ARG)

    def write_into(self, p, n, out_row):
        """Fill uint8[64] `out_row` with newest-first relative-seat history from seat `p`."""
        length = self.length
        head = self.head
        buf = self.buf
        for i in range(HIST_CAP):
            base = i * 4
            if i < length:
                s, k, t, aux = buf[(head - 1 - i) & (HIST_CAP - 1)]
                out_row[base + 0] = (s - p + n) % n if s < n else 255
                out_row[base + 1] = k
                out_row[base + 2] = (t - p + n) % n if t < n else 255
                out_row[base + 3] = aux
            else:
                out_row[base + 0] = 255
                out_row[base + 1] = 0
                out_row[base + 2] = 255
                out_row[base + 3] = 0


def _build_trunk(in_dim, depth, width, arch):
    if arch == "res_ln_ortho":
        stem = [_ortho_init(nn.Linear(in_dim, width), math.sqrt(2.0)), nn.LayerNorm(width), nn.ReLU()]
        blocks = [_ResBlock(width) for _ in range(max(1, depth - 1))]
        return nn.Sequential(*(stem + blocks + [nn.LayerNorm(width)]))
    layers, d = [], in_dim
    for _ in range(depth):
        lin = nn.Linear(d, width)
        if arch == "ln_ortho":
            _ortho_init(lin, math.sqrt(2.0))
            layers += [lin, nn.LayerNorm(width), nn.ReLU()]
        else:
            layers += [lin, nn.ReLU()]
        d = width
    return nn.Sequential(*layers)


def hl_gauss_targets(targets, edges, sigma):
    """Compute HL-Gauss histogram target probabilities (Farebrother et al. 2024) over `edges` [K+1].

    targets: float tensor of any shape [...] -> returns float32 tensor [..., K] summing to 1.0."""
    y = targets.float().clamp(edges[0] + 0.5 * (edges[1] - edges[0]),
                              edges[-1] - 0.5 * (edges[1] - edges[0]))
    inv_s = 1.0 / (math.sqrt(2.0) * float(sigma))
    cdf = 0.5 * (1.0 + torch.erf((edges.to(y.device, dtype=torch.float32) - y.unsqueeze(-1)) * inv_s))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(1e-8)
    return probs / probs.sum(dim=-1, keepdim=True)


class PolicyValueNet(nn.Module):
    def __init__(self, cfg: NetConfig, actor_only=False):
        super().__init__()
        E = cfg.engine_module()
        depth, width = cfg.layers
        self.cfg = cfg
        self.width = int(width)
        self.single_v = cfg.single_v
        self.asym_critic = bool(cfg.asym_critic)
        self.actor_only = bool(actor_only) and self.asym_critic
        self.use_history = bool(cfg.use_history)
        self.dist_critic = bool(getattr(cfg, "dist_critic", False)) and self.asym_critic
        self.use_gru = bool(getattr(cfg, "use_gru", False))
        self.gru_dim = int(getattr(cfg, "gru_dim", 256)) if self.use_gru else 0
        self.use_priv_derived = bool(getattr(cfg, "priv_derived", False)) and self.asym_critic
        self.dual_v_win = bool(getattr(cfg, "dual_v_win", False)) and self.asym_critic
        self.belief_fusion = bool(getattr(cfg, "belief_fusion", False))
        if cfg.features == "derived_v5":
            self.derived = _DerivedFeaturesV5(E)
        elif cfg.features == "derived_v4":
            self.derived = _DerivedFeaturesV4(E)
        elif cfg.features == "derived_v3":
            self.derived = _DerivedFeaturesV3(E)
        elif cfg.features == "derived_v2":
            self.derived = _DerivedFeaturesV2(E)
        elif cfg.features == "derived":
            self.derived = _DerivedFeatures(E)
        else:
            self.derived = None
        in_dim = cfg.trunk_input_size

        self.hist_enc = _build_hist_encoder(cfg)
        self.body = _build_trunk(in_dim, depth, width, cfg.arch)
        if self.use_gru:
            self.gru = nn.GRUCell(width, self.gru_dim)
            self.gru_out = _ortho_init(nn.Linear(self.gru_dim, width), 0.5)
            self.gru_ln = nn.LayerNorm(width)
        else:
            self.gru = None
            self.gru_out = None
            self.gru_ln = None
        self.pi = nn.Linear(width, cfg.n_actions)
        if cfg.arch in ("ln_ortho", "res_ln_ortho"):
            _ortho_init(self.pi, 0.01)
        self.actor_v_head = (
            _ortho_init(nn.Linear(width, 1), 0.1)
            if (bool(getattr(cfg, "actor_v_head", False)) and not self.actor_only)
            else None
        )
        self.register_buffer("inv_scale", torch.from_numpy(1.0 / E.OBS_SCALE).float())
        self.register_buffer("obs_scale", torch.from_numpy(E.OBS_SCALE).float(), persistent=False)

        v_out = 1 if cfg.single_v else cfg.n_players
        self.v_out = int(v_out)
        self.v_bins = int(getattr(cfg, "v_bins", 51))
        self.v_min = float(getattr(cfg, "v_min", -1.25))
        self.v_max = float(getattr(cfg, "v_max", 1.25))
        if self.asym_critic:
            self.aux_dim = int(getattr(E, "PRIV_THREAT_PER_OPP", 5)) * (cfg.n_players - 1)
            if self.actor_only:
                self.aux_head = None
                self.critic_hist_enc = None
                self.priv_derived = None
                self.critic_body = None
                self.v = None
                self.v_win = None
            else:
                self.aux_head = _ortho_init(nn.Linear(width, self.aux_dim), 0.1)
                self.critic_hist_enc = _build_hist_encoder(cfg)
                self.priv_derived = _PrivDerivedFeatures(E) if self.use_priv_derived else None
                critic_in = in_dim + int(E.PRIV_OBS_SIZE) + (PRIV_DERIVED_DIM if self.priv_derived is not None else 0)
                self.critic_body = _build_trunk(critic_in, cfg.critic_depth, cfg.critic_width, cfg.critic_arch)
                if self.dist_critic:
                    bin_w = (self.v_max - self.v_min) / max(1, self.v_bins - 1)
                    self.v_sigma = 0.75 * bin_w
                    self.v = _ortho_init(nn.Linear(cfg.critic_width, v_out * self.v_bins), 0.1)
                    self.v_win = _ortho_init(nn.Linear(cfg.critic_width, v_out * self.v_bins), 0.1) if self.dual_v_win else None
                    self.register_buffer("v_support", torch.linspace(self.v_min, self.v_max, self.v_bins, dtype=torch.float32))
                    self.register_buffer("v_edges", torch.linspace(self.v_min - 0.5 * bin_w, self.v_max + 0.5 * bin_w, self.v_bins + 1, dtype=torch.float32))
                else:
                    self.v = _ortho_init(nn.Linear(cfg.critic_width, v_out), 1.0)
                    self.v_win = _ortho_init(nn.Linear(cfg.critic_width, v_out), 1.0) if self.dual_v_win else None
                self.register_buffer("priv_inv_scale", torch.from_numpy(1.0 / E.PRIV_OBS_SCALE).float())
        else:
            self.aux_dim = 0
            self.aux_head = None
            self.critic_hist_enc = None
            self.priv_derived = None
            self.critic_body = None
            self.v = nn.Linear(width, v_out)
            self.v_win = None
            if cfg.arch in ("ln_ortho", "res_ln_ortho"):
                _ortho_init(self.v, 1.0)

        if self.belief_fusion:
            self.belief_actor_proj = nn.Sequential(
                _ortho_init(nn.Linear(124, 256), math.sqrt(2.0)),
                nn.LayerNorm(256),
                nn.SiLU(),
                nn.Linear(256, width),
            )
            nn.init.zeros_(self.belief_actor_proj[-1].weight)
            nn.init.zeros_(self.belief_actor_proj[-1].bias)
            if self.critic_body is not None:
                self.belief_critic_proj = nn.Sequential(
                    _ortho_init(nn.Linear(44, 128), math.sqrt(2.0)),
                    nn.LayerNorm(128),
                    nn.SiLU(),
                    nn.Linear(128, cfg.critic_width),
                )
                nn.init.zeros_(self.belief_critic_proj[-1].weight)
                nn.init.zeros_(self.belief_critic_proj[-1].bias)
            else:
                self.belief_critic_proj = None
        else:
            self.belief_actor_proj = None
            self.belief_critic_proj = None

    def actor_broadcast_params(self):
        """Parameters broadcast to remote/local actors (excludes train-only Critic and Aux heads)."""
        if not self.asym_critic:
            return list(self.parameters())
        params = []
        if self.hist_enc is not None:
            params += list(self.hist_enc.parameters())
        params += list(self.body.parameters())
        if self.use_gru:
            params += list(self.gru.parameters()) + list(self.gru_out.parameters()) + list(self.gru_ln.parameters())
        if self.belief_actor_proj is not None:
            params += list(self.belief_actor_proj.parameters())
        params += list(self.pi.parameters())
        return params

    def actor_train_params(self):
        """Trainable Actor + Aux Opponent-Belief parameters (strictly disjoint from Critic)."""
        params = []
        if self.hist_enc is not None:
            params += list(self.hist_enc.parameters())
        params += list(self.body.parameters())
        if self.use_gru:
            params += list(self.gru.parameters()) + list(self.gru_out.parameters()) + list(self.gru_ln.parameters())
        if self.belief_actor_proj is not None:
            params += list(self.belief_actor_proj.parameters())
        params += list(self.pi.parameters())
        if self.aux_head is not None:
            params += list(self.aux_head.parameters())
        if self.actor_v_head is not None:
            params += list(self.actor_v_head.parameters())
        return params

    def critic_params(self):
        """Trainable Privileged Critic parameters (lives only on GPU learner)."""
        if self.critic_body is None or self.v is None:
            return []
        params = []
        if self.critic_hist_enc is not None:
            params += list(self.critic_hist_enc.parameters())
        params += list(self.critic_body.parameters()) + list(self.v.parameters())
        if self.v_win is not None:
            params += list(self.v_win.parameters())
        if self.belief_critic_proj is not None:
            params += list(self.belief_critic_proj.parameters())
        return params

    def encode_obs(self, obs_u8):
        """Convert uint8 obs [B, OBS_SIZE] -> scaled (+ optional GPU derived) float32 features [B, input_size]."""
        xf = obs_u8.float()
        x = xf * self.inv_scale
        if self.derived is not None:
            x = torch.cat((x, self.derived(xf)), dim=-1)
        return x

    def encode_critic_input(self, x_enc, priv_u8, hist_u8=None, obs_u8=None):
        """Build Privileged Critic input from public obs + optional hist + priv_u8 (+ optional priv_derived)."""
        dt = x_enc.dtype
        priv_f = priv_u8.float()
        priv_s = priv_f.to(dt) * self.priv_inv_scale.to(dt)
        parts = [x_enc]
        if self.critic_hist_enc is not None:
            ch = self.critic_hist_enc(hist_u8, batch_size=x_enc.shape[0], device=x_enc.device).to(dt)
            parts.append(ch)
        parts.append(priv_s)
        if self.priv_derived is not None:
            obs_f = obs_u8.float() if obs_u8 is not None else (x_enc[:, :self.obs_scale.shape[0]].float() * self.obs_scale).round()
            parts.append(self.priv_derived(obs_f, priv_f).to(dt))
        return torch.cat(parts, dim=-1)

    def _with_hist(self, x, hist_u8):
        if self.hist_enc is None:
            return x
        hf = self.hist_enc(hist_u8, batch_size=x.shape[0], device=x.device).to(x.dtype)
        return torch.cat((x, hf), dim=-1)

    def reset_h(self, batch_size, n_players=None, device=None, dtype=torch.float32):
        """Allocate zero per-seat recurrent hidden states [batch_size, n_players, gru_dim] (None if not use_gru)."""
        if not self.use_gru:
            return None
        P = int(self.cfg.n_players if n_players is None else n_players)
        dev = device if device is not None else self.inv_scale.device
        return torch.zeros((int(batch_size), P, self.gru_dim), device=dev, dtype=dtype)

    def _apply_gru_single(self, h_trunk, h_prev=None):
        """Apply single-step GRUCell + residual LayerNorm fusion to trunk features h_trunk [B, width]."""
        if not self.use_gru:
            return h_trunk, None
        if h_prev is None:
            h_prev = h_trunk.new_zeros((h_trunk.shape[0], self.gru_dim), dtype=torch.float32)
        h_new = self.gru(h_trunk.float(), h_prev.float())
        h_fused = self.gru_ln(h_trunk.float() + self.gru_out(h_new).float()).to(h_trunk.dtype)
        return h_fused, h_new

    def _fuse_actor_belief(self, h, belief_feat=None):
        if self.belief_actor_proj is None or belief_feat is None:
            return h
        return (h.float() + self.belief_actor_proj(belief_feat.float()).float()).to(h.dtype)

    def _fuse_critic_belief(self, hc, opp_sig=None):
        if self.belief_critic_proj is None or opp_sig is None:
            return hc
        return (hc.float() + self.belief_critic_proj(opp_sig.float()).float()).to(hc.dtype)

    def forward_actor_step(self, x, mask, h_prev=None, hist_u8=None, return_aux=False, belief_feat=None):
        """Single-step Actor forward with optional per-seat GRU hidden state `h_prev` [B, gru_dim].
        Returns (masked_logits, aux_logits_or_None, h_new_or_None)."""
        h_trunk = self.body(self._with_hist(x, hist_u8))
        h, h_new = self._apply_gru_single(h_trunk, h_prev=h_prev)
        h = self._fuse_actor_belief(h, belief_feat=belief_feat)
        logits = self.pi(h).float().masked_fill(~mask, MASK_VALUE)
        aux_logits = (self.aux_head(h).float() if (return_aux and self.aux_head is not None) else None)
        return logits, aux_logits, h_new

    def forward_actor_seq(self, x_enc_flat, mask_flat, h0, seat_tn, done_tn, hist_flat=None, return_aux=False, belief_feat_flat=None):
        """Sequence-chunked BPTT Actor forward over [T, B_env] with strict per-seat zero-leakage GRU.
        - Runs trunk & history encoder as one full [T*B_env] Tensor-Core batch.
        - Unrolls only GRUCell(width, gru_dim) over T steps, reading/writing ONLY h_cur[env, seat[t, env]]
          and resetting h_cur[env, :, :] = 0 whenever done[t, env] is True.
        Returns (masked_logits [T*B_env, A], aux_logits_or_None [T*B_env, aux_dim])."""
        T, B_env = seat_tn.shape
        h_trunk_flat = self.body(self._with_hist(x_enc_flat, hist_flat))
        if self.use_gru:
            P = h0.shape[1]
            h_trunk = h_trunk_flat.view(T, B_env, self.width)
            h_cur = h0.float()  # [B_env, P, gru_dim]
            eye = torch.eye(P, device=h_cur.device, dtype=torch.bool)
            h_outs = []
            for t in range(T):
                st = seat_tn[t].long()
                m_s = eye[st].unsqueeze(-1)  # [B_env, P, 1]
                h_prev = (h_cur * m_s).sum(dim=1)  # strictly ONLY acting seat's state
                h_new = self.gru(h_trunk[t].float(), h_prev)
                h_outs.append(h_new)
                h_cur = torch.where(m_s, h_new.unsqueeze(1), h_cur)
                h_cur = torch.where(done_tn[t][:, None, None], torch.zeros_like(h_cur), h_cur)
            h_seq = torch.stack(h_outs, dim=0).reshape(T * B_env, self.gru_dim)
            h = self.gru_ln(h_trunk_flat.float() + self.gru_out(h_seq).float()).to(h_trunk_flat.dtype)
        else:
            h = h_trunk_flat
        h = self._fuse_actor_belief(h, belief_feat=belief_feat_flat)
        logits = self.pi(h).float().masked_fill(~mask_flat, MASK_VALUE)
        aux_logits = (self.aux_head(h).float() if (return_aux and self.aux_head is not None) else None)
        return logits, aux_logits

    def step_h(self, obs_u8, mask, h_all, seat, hist_u8=None, done=None):
        """Eval/arena helper: strictly per-seat recurrent step on `h_all` [B, P, gru_dim].
        Reads/writes ONLY `h_all[b, seat[b]]`; resets `h_all[b, :, :] = 0` where `done[b]` is True.
        Returns (masked_logits [B, A], v_placeholder [B, v_out], h_all_next [B, P, gru_dim])."""
        x = self.encode_obs(obs_u8)
        if not self.use_gru or h_all is None:
            logits, v = self.forward_encoded(x, mask, hist_u8=hist_u8)
            return logits, v, h_all
        B, P, _ = h_all.shape
        st = seat.long() if torch.is_tensor(seat) else torch.as_tensor(seat, device=h_all.device, dtype=torch.long)
        eye = torch.eye(P, device=h_all.device, dtype=torch.bool)
        m_s = eye[st].unsqueeze(-1)  # [B, P, 1]
        h_prev = (h_all.float() * m_s).sum(dim=1)
        logits, _, h_new = self.forward_actor_step(x, mask, h_prev=h_prev, hist_u8=hist_u8)
        h_next = torch.where(m_s, h_new.to(h_all.dtype).unsqueeze(1), h_all)
        if done is not None:
            dn = done if torch.is_tensor(done) else torch.as_tensor(done, device=h_all.device, dtype=torch.bool)
            h_next = torch.where(dn[:, None, None], torch.zeros_like(h_next), h_next)
        v = logits.new_zeros((B, self.v_out))
        return logits, v, h_next

    def forward_encoded(self, x, mask, hist_u8=None, belief_feat=None):
        """Forward pass from pre-encoded public features x [B, input_size] and bool mask [B, n_actions].
        In asym_critic mode, NEVER accesses priv_obs or critic_body; returns zero placeholder values."""
        h_trunk = self.body(self._with_hist(x, hist_u8))
        h, _ = self._apply_gru_single(h_trunk, h_prev=None)
        h = self._fuse_actor_belief(h, belief_feat=belief_feat)
        logits = self.pi(h).float().masked_fill(~mask, MASK_VALUE)
        if self.asym_critic:
            return logits, logits.new_zeros((x.shape[0], self.v_out))
        return logits, self.v(h).float()

    def forward_actor_train(self, x, mask, hist_u8=None):
        """Train-time Actor forward from public features x -> (masked_logits, aux_opponent_belief_logits)."""
        h_trunk = self.body(self._with_hist(x, hist_u8))
        h, _ = self._apply_gru_single(h_trunk, h_prev=None)
        logits = self.pi(h).float().masked_fill(~mask, MASK_VALUE)
        aux_logits = self.aux_head(h).float() if self.aux_head is not None else None
        return logits, aux_logits

    def forward_actor_bc(self, x, mask, hist_u8=None, h_prev=None, belief_feat=None):
        """BC-step Actor forward (uses supplied root_h_prev when available, else zero-init GRU fallback)."""
        h_trunk = self.body(self._with_hist(x, hist_u8))
        h, _ = self._apply_gru_single(h_trunk, h_prev=h_prev)
        h = self._fuse_actor_belief(h, belief_feat=belief_feat)
        logits = self.pi(h).float().masked_fill(~mask, MASK_VALUE)
        v_pred = self.actor_v_head(h).float().squeeze(-1) if self.actor_v_head is not None else None
        return logits, v_pred

    def forward_critic_dist(self, x_c, opp_sig=None):
        """Train-time HL-Gauss Privileged Critic forward -> raw bin logits [B, v_out, v_bins]."""
        hc = self._fuse_critic_belief(self.critic_body(x_c), opp_sig=opp_sig)
        return self.v(hc).float().view(-1, self.v_out, self.v_bins)

    def forward_critic_both_dist(self, x_c, opp_sig=None):
        """Single-trunk Critic forward returning (v_ppo_dist, v_win_dist_or_None) with 0 extra trunk FLOPs."""
        hc = self._fuse_critic_belief(self.critic_body(x_c), opp_sig=opp_sig)
        vp = self.v(hc).float().view(-1, self.v_out, self.v_bins)
        vw = self.v_win(hc).float().view(-1, self.v_out, self.v_bins) if self.v_win is not None else None
        return vp, vw

    def forward_critic_win_encoded(self, x_c, opp_sig=None):
        """Unshaped win-value Critic forward [B, v_out] for MCTS leaf evaluation (falls back to v if no v_win)."""
        head = self.v_win if self.v_win is not None else self.v
        hc = self._fuse_critic_belief(self.critic_body(x_c), opp_sig=opp_sig)
        if self.dist_critic:
            logits = head(hc).float().view(-1, self.v_out, self.v_bins)
            probs = torch.softmax(logits, dim=-1)
            return (probs * self.v_support).sum(dim=-1)
        return head(hc).float()

    def forward_critic_encoded(self, x_c, opp_sig=None):
        """Train-time Privileged Critic forward -> per-seat expected values [B, v_out].
        In HL-Gauss distributional mode, returns softmax expectation over v_support automatically."""
        if self.dist_critic:
            logits = self.forward_critic_dist(x_c, opp_sig=opp_sig)
            probs = torch.softmax(logits, dim=-1)
            return (probs * self.v_support).sum(dim=-1)
        hc = self._fuse_critic_belief(self.critic_body(x_c), opp_sig=opp_sig)
        return self.v(hc).float()

    def forward(self, obs_u8, mask, hist_u8=None):
        """obs_u8: uint8 [B, OBS_SIZE]; mask: bool [B, n_actions]; optional hist_u8: uint8 [B, 64]."""
        return self.forward_encoded(self.encode_obs(obs_u8), mask, hist_u8=hist_u8)


def build(cfg: NetConfig, actor_only=False):
    return PolicyValueNet(cfg, actor_only=actor_only).to(cfg.torch_device())


def pack_weights(net, dtype=torch.bfloat16):
    """Serialize actor broadcast parameters of `net` into a contiguous bytes buffer (fast wire broadcast)."""
    chunks = []
    with torch.no_grad():
        for p in net.actor_broadcast_params():
            chunks.append(p.detach().to(device="cpu", dtype=dtype).contiguous().view(torch.uint8).numpy().tobytes())
    return b"".join(chunks)


def load_packed_weights(net, blob, dtype=torch.bfloat16):
    """Load packed parameter bytes produced by `pack_weights()` into `net` in-place."""
    elem_bytes = 2 if dtype in (torch.bfloat16, torch.float16) else 4
    mv = memoryview(blob)
    off = 0
    with torch.no_grad():
        for p in net.actor_broadcast_params():
            nbytes = p.numel() * elem_bytes
            raw = torch.frombuffer(bytearray(mv[off:off + nbytes]), dtype=torch.uint8)
            t = raw.view(dtype).view(p.shape)
            p.copy_(t.to(device=p.device, dtype=p.dtype))
            off += nbytes
    if off != len(blob):
        raise ValueError("weight blob size mismatch: consumed %d != %d" % (off, len(blob)))


def save_checkpoint(path, net, version=0, updates=0, samples=0, eval_res=None, extra=None):
    """Save a portable CPU float32 checkpoint readable by fleet_learner, fleet_actor, and diagnose_policy."""
    payload = {
        "model": {k: v.detach().cpu().float() for k, v in net.state_dict().items()},
        "net_cfg": net.cfg.to_dict(),
        "derived_v4": bool(net.cfg.features in ("derived_v4", "derived_v5")),
        "derived_v5": bool(net.cfg.features == "derived_v5"),
        "playmdeal_classic": bool(getattr(net.cfg, "playmdeal_classic", False)),
        "version": int(version),
        "updates": int(updates),
        "samples": int(samples),
    }
    if eval_res is not None:
        payload["eval"] = eval_res
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)


def expand_action_head_sd(sd, dst_n_actions, new_bias=-2.0):
    """Zero-loss ActionExpand of `pi.weight` / `pi.bias` from src_a -> dst_n_actions (0.00e+00 diff on 0..src_a-1)."""
    if "pi.weight" not in sd:
        return sd, 0
    src_a = int(sd["pi.weight"].shape[0])
    if src_a >= dst_n_actions:
        return sd, 0
    out = dict(sd)
    w_src = sd["pi.weight"]
    w_dst = torch.zeros((dst_n_actions, w_src.shape[1]), dtype=w_src.dtype)
    w_dst[:src_a] = w_src
    out["pi.weight"] = w_dst
    if "pi.bias" in sd and sd["pi.bias"].shape[0] == src_a:
        b_src = sd["pi.bias"]
        b_dst = torch.full((dst_n_actions,), float(new_bias), dtype=b_src.dtype)
        b_dst[:src_a] = b_src
        out["pi.bias"] = b_dst
    return out, (dst_n_actions - src_a)


def load_checkpoint(path, device="cpu", amp="none", include_critic=False):
    """Load checkpoint saved by `save_checkpoint()`; returns (net, ckpt_dict).
    For asymmetric checkpoints, loads Actor-only weights by default (zero Critic/priv_obs overhead at eval).
    Automatically applies zero-loss ActionExpand when loading legacy PlayMDeal checkpoints (e.g. 862 -> 886)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg_d = dict(ckpt["net_cfg"])
    cfg_d["device"] = device
    cfg_d["amp"] = amp
    cfg = NetConfig(**cfg_d)
    sd = ckpt["model"]
    dst_a = cfg.n_actions
    if cfg.playmdeal_classic and "pi.weight" in sd and int(sd["pi.weight"].shape[0]) < dst_a:
        sd, _ = expand_action_head_sd(sd, dst_a)
    if cfg.asym_critic and not include_critic:
        net = build(cfg, actor_only=True)
        own_keys = set(net.state_dict().keys())
        filtered = {k: v for k, v in sd.items() if k in own_keys}
        net.load_state_dict(filtered, strict=True)
        return net, ckpt
    net = build(cfg, actor_only=False)
    net.load_state_dict(sd, strict=True)
    return net, ckpt


def sample(logits, mask=None):
    """Masked sampling from softmax(logits) by Gumbel-max; returns (action, log-prob of that action).
    Clamps u to (1e-7, 1 - 1e-7) and applies -inf mask before argmax so an illegal action can never win."""
    u = torch.rand_like(logits).clamp_(1e-7, 1.0 - 1e-7)
    scores = logits - torch.log(-torch.log(u))
    if mask is not None:
        scores = scores.masked_fill(~mask, -float("inf"))
    act = torch.argmax(scores, dim=1)
    logp = torch.log_softmax(logits, dim=1).gather(1, act[:, None])[:, 0]
    return act, logp


def n_params(net):
    return sum(p.numel() for p in net.parameters())
