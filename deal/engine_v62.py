"""Rules engine for the property-set card game (2-5 players). Rules and card counts only.

Version 6.2: rule-identical to engine_v61, with two targeted upgrades for RL training:
  1. 3-5p observation fix: appends 6 entries after v6.1's unchanged 1,622-entry prefix:
       - O_PEND_TGT (5 entries, 1622..1626): relative one-hot of the pending target opponent
         ((self.pt - p) % n when ptype >= 0, or (self.f_target[0] - p) % n in GIVE; all zeros
         otherwise). Fixes missing target identity in 3-5p GIVE and actor-side RESPOND chains.
       - O_PEND_Q (1 entry, 1627): len(self.queue), remaining queued targets (0..4, scaled by 4.0).
     OBS_SIZE is 1,628. Also fixes OBS_SCALE wild_left divisor from 3.0 (v5) to 4.0 (v6+ default).
  2. Speedups: tracks per-player pile-B occupancy (_has_b, refreshed on _sets[p] < 0 so direct test
     table mutations remain safe), caches zero-copy memoryview slices for observation_bytes(),
     defers _refresh() in PLAY when plays == 0 and no rearrangements apply, and fast-paths A_PROP
     when pile A is incomplete and pile B is empty. Also deep-copies _tots inner lists in clone().

Version 6.1: engine_v6 plus two piles per colour (P1-P11). Everything in v6.1 rules, action layout
(3,463 ids), legal() sets, transitions, RNG stream, and returns() is preserved bit-for-bit.
"""
import random
from itertools import compress
from operator import itemgetter

import numpy as np

# ---- colours -------------------------------------------------------------------------------
BROWN, LBLUE, PINK, ORANGE, RED, YELLOW, GREEN, DBLUE, RAIL, UTIL = range(10)
COLOR_NAMES = ["brown", "lightblue", "pink", "orange", "red", "yellow", "green", "darkblue", "railroad", "utility"]
SIZE = [2, 3, 3, 3, 3, 3, 3, 2, 4, 2]
RENT = [[1, 2], [1, 2, 3], [1, 2, 4], [1, 3, 5], [2, 3, 6], [2, 4, 6], [2, 4, 7], [3, 8], [1, 2, 3, 4], [1, 2]]
PVAL = [1, 1, 2, 2, 3, 3, 4, 4, 2, 2]

# ---- card kinds ----------------------------------------------------------------------------
N_KINDS = 40
MONEY = range(0, 6)
PROP0 = 6  # kinds 6..15: plain property of colour k-6
W_ANY = 16  # kinds 16..23: property wilds
PASS_GO, DEAL_BREAKER, JSN, SLY, FORCED, DEBT, BIRTHDAY, HOUSE, HOTEL, DOUBLE = range(24, 34)
R_ANY = 39  # kinds 34..38: two-colour rent, 39: any-colour rent
KIND_NAMES = (["$1", "$2", "$3", "$4", "$5", "$10"] + ["prop:" + c for c in COLOR_NAMES]
              + ["wild:any", "wild:pink/orange", "wild:red/yellow", "wild:darkblue/green", "wild:green/railroad",
                 "wild:lightblue/railroad", "wild:lightblue/brown", "wild:railroad/utility"]
              + ["pass_go", "deal_breaker", "just_say_no", "sly_deal", "forced_deal", "debt_collector", "birthday",
                 "house", "hotel", "double_rent"]
              + ["rent:darkblue/green", "rent:red/yellow", "rent:pink/orange", "rent:lightblue/brown",
                 "rent:railroad/utility", "rent:any"])
COUNTS = [6, 5, 3, 3, 2, 1] + [2, 3, 3, 3, 3, 3, 3, 2, 4, 2] + [2, 2, 2, 1, 1, 1, 1, 1] \
    + [10, 2, 3, 3, 3, 3, 3, 3, 2, 2] + [2, 2, 2, 2, 2, 3]
VALUE = [1, 2, 3, 4, 5, 10] + PVAL + [0, 2, 3, 4, 4, 4, 1, 2] + [1, 5, 4, 3, 3, 3, 2, 3, 4, 1] + [1, 1, 1, 1, 1, 3]
WCOL = {16: tuple(range(10)), 17: (PINK, ORANGE), 18: (RED, YELLOW), 19: (DBLUE, GREEN), 20: (GREEN, RAIL),
        21: (LBLUE, RAIL), 22: (LBLUE, BROWN), 23: (RAIL, UTIL)}
RENT2 = {34: (DBLUE, GREEN), 35: (RED, YELLOW), 36: (PINK, ORANGE), 37: (LBLUE, BROWN), 38: (RAIL, UTIL)}
BANKABLE = [k for k in range(N_KINDS) if k < 6 or k >= 24]
assert sum(COUNTS) == 106 and len(COUNTS) == len(VALUE) == len(KIND_NAMES) == N_KINDS

# A "slot" s = c * 9 + j: j = 0 plain property of colour c, j = 1..8 wild kind 15 + j sitting in colour c.
N_SLOTS = 90
SLOT_KIND = [PROP0 + s // 9 if s % 9 == 0 else 15 + s % 9 for s in range(N_SLOTS)]
SLOT_VAL = [VALUE[k] for k in SLOT_KIND]
SLOT_OK = [s % 9 == 0 or s // 9 in WCOL[15 + s % 9] for s in range(N_SLOTS)]
C9 = [c * 9 for c in range(10)]
PAY_SLOTS = [s for s in range(N_SLOTS) if SLOT_OK[s] and s % 9 != 1]
WILD_SLOTS = [s for s in range(N_SLOTS) if SLOT_OK[s] and s % 9 != 0]

# ---- phases --------------------------------------------------------------------------------
PLAY, GIVE, RESPOND, PAY, DISCARD = range(5)
PHASE_NAMES = ["play", "give", "respond", "pay", "discard"]
MONEY_T, SLY_T, FORCED_T, DEALB_T = range(4)

# ---- action layout (identical to engine_v61) -----------------------------------------------
MAX_OPP = 4
A_END = 0
A_BANK = 1  # + kind
A_PROP = A_BANK + N_KINDS  # + slot: lay a property or wild from hand
A_MOVE = A_PROP + N_SLOTS  # + slot * 10 + new colour: move a wild already on the table
A_PASSGO = A_MOVE + N_SLOTS * 10
A_HOUSE = A_PASSGO + 1  # + colour
A_HOTEL = A_HOUSE + 10  # + colour
A_DEBT = A_HOTEL + 10  # + opp
A_BDAY = A_DEBT + MAX_OPP
A_SLY = A_BDAY + 1  # + opp * 90 + slot
A_FORCED = A_SLY + MAX_OPP * N_SLOTS  # + opp * 90 + slot (their card); then A_GIVE
A_GIVE = A_FORCED + MAX_OPP * N_SLOTS  # + slot (own card offered in the swap)
A_DEALB = A_GIVE + N_SLOTS  # + opp * 10 + colour
A_RENT2 = A_DEALB + MAX_OPP * 10  # + (rent kind - 34) * 6 + side * 3 + doubles
A_RENTANY = A_RENT2 + 30  # + colour * 12 + opp * 3 + doubles
A_JSN = A_RENTANY + 120
A_ACCEPT = A_JSN + 1
A_PAYBANK = A_ACCEPT + 1  # + kind
A_PAYSLOT = A_PAYBANK + N_KINDS  # + slot
A_PAYHOUSE = A_PAYSLOT + N_SLOTS  # + colour
A_PAYHOTEL = A_PAYHOUSE + 10  # + colour
A_DISCARD = A_PAYHOTEL + 10  # + kind
V5_ACTIONS = A_DISCARD + N_KINDS  # 2,249
A_PLHOUSE = V5_ACTIONS  # + colour
A_PLHOTEL = A_PLHOUSE + 10  # + colour
A_PAYLHOUSE = A_PLHOTEL + 10
A_PAYLHOTEL = A_PAYLHOUSE + 1
A_SLYL = A_PAYLHOTEL + 1  # + opp * 2 + b
A_FORCEDL = A_SLYL + MAX_OPP * 2  # + opp * 2 + b
V6_ACTIONS = A_FORCEDL + MAX_OPP * 2  # 2,287
LOOSE_ARG = N_SLOTS
A_MOVEB = V6_ACTIONS  # + slot * 10 + new colour
A_PAYSLOTB = A_MOVEB + N_SLOTS * 10  # + slot
A_PAYHOUSEB = A_PAYSLOTB + N_SLOTS  # + colour
A_PAYHOTELB = A_PAYHOUSEB + 10  # + colour
A_HOUSEB = A_PAYHOTELB + 10  # + colour
A_HOTELB = A_HOUSEB + 10  # + colour
A_PLHOUSEB = A_HOTELB + 10  # + colour
A_PLHOTELB = A_PLHOUSEB + 10  # + colour
A_DEALBB = A_PLHOTELB + 10  # + opp * 10 + colour
A_SWAP = A_DEALBB + MAX_OPP * 10  # + index into SWAPS
SWAPS = [(c, ja, jb) for c in range(10) for ja in range(9) for jb in range(9)
         if ja != jb and SLOT_OK[c * 9 + ja] and SLOT_OK[c * 9 + jb]]
SWAPS_BY_COLOR = [[(ja, jb, i) for i, (c2, ja, jb) in enumerate(SWAPS) if c2 == c] for c in range(10)]
V62_ACTIONS = A_SWAP + len(SWAPS)  # 3,463 (unchanged Hasbro action layout)
MOVE_BLDG_PAIRS = [(c1, c2) for c1 in range(8) for c2 in range(8) if c1 != c2]  # 56 ordered pairs
A_MOVE_HOUSE = V62_ACTIONS  # 3,463 + idx (PlayMDeal Classic free +3 move)
A_MOVE_HOTEL = A_MOVE_HOUSE + len(MOVE_BLDG_PAIRS)  # 3,519 + idx (PlayMDeal Classic free +4 move)
A_LAY_HOMELESS = A_MOVE_HOTEL + len(MOVE_BLDG_PAIRS)  # 3,575 (PlayMDeal Classic lay W_ANY homeless)
A_ATTACH_HOMELESS = A_LAY_HOMELESS + 1  # 3,576 + c (0..9): free attach homeless W_ANY -> occupied colour c
A_RELEASE_WANY = A_ATTACH_HOMELESS + 10  # 3,586 + c (0..9): free release W_ANY from colour c -> homeless
A_SLY_HOMELESS = A_RELEASE_WANY + 10  # 3,596 + r (0..3): steal opp homeless W_ANY
A_FORCED_HOMELESS = A_SLY_HOMELESS + MAX_OPP  # 3,600 + r (0..3): swap targeting opp homeless W_ANY
A_GIVE_HOMELESS = A_FORCED_HOMELESS + MAX_OPP  # 3,604: in GIVE phase, offer own homeless W_ANY
NUM_ACTIONS = A_GIVE_HOMELESS + 1  # 3,605
REFILL_ORDER = (0, 2, 3, 4, 5, 6, 7, 8, 1)  # B -> A: plain, two-colour wilds, any-colour wilds
OVERFLOW_ORDER = (1, 2, 3, 4, 5, 6, 7, 8, 0)  # excess A -> B: any-colour wilds, two-colour wilds, plain

MOVE_ACTS = {s: [A_MOVE + s * 10 + c2 for c2 in WCOL[15 + s % 9] if c2 != s // 9] for s in WILD_SLOTS}
MOVEB_ACTS = {s: [a - A_MOVE + A_MOVEB for a in acts] for s, acts in MOVE_ACTS.items()}
WILD_LAY = {k: [A_PROP + c * 9 + (k - 15) for c in WCOL[k]] for k in range(16, 24)}

# ---- observation layout --------------------------------------------------------------------
SEAT = 153
V5_OBS_SIZE = 40 + 5 * SEAT + 41 + 10 + 203  # 1,059
_O_DISC = 40 + 5 * SEAT
_O_MISC = _O_DISC + 41
_O_PEND = _O_MISC + 10
O_LOOSE = V5_OBS_SIZE
O_PEND_LOOSE = O_LOOSE + 10
V6_OBS_SIZE = O_PEND_LOOSE + 2  # 1,071
SEAT_B = 110
O_PILEB = V6_OBS_SIZE
O_PEND_DBB = O_PILEB + 5 * SEAT_B
V61_OBS_SIZE = O_PEND_DBB + 1  # 1,622: unchanged v6.1 prefix
O_PEND_TGT = V61_OBS_SIZE  # + rel_seat (0..4): target opponent in GIVE / RESPOND / PAY
O_PEND_Q = O_PEND_TGT + 5  # remaining queued targets len(self.queue) (0..4)
OBS_SIZE = O_PEND_Q + 1  # 1,628


def _obs_scale():
    """Divisors that bring every observation entry to roughly 0..1 for a network."""
    s = np.ones(OBS_SIZE, dtype=np.float32)
    for i in range(5):
        s[40 + i * SEAT + 150] = 7.0
        s[40 + i * SEAT + 152] = 3.0
        s[O_LOOSE + i * 2] = 3.0  # 3 House cards in the deck
        s[O_LOOSE + i * 2 + 1] = 2.0  # 2 Hotel cards
    s[_O_DISC + 40] = 106.0
    s[_O_MISC:_O_MISC + 3] = (3.0, 4.0, 200.0)  # v6.2: default wild_moves = 4
    s[_O_PEND + 10] = 10.0
    s[_O_PEND + 11] = 3.0
    s[O_PEND_Q] = 4.0  # up to 4 opponents queued
    return s


OBS_SCALE = _obs_scale()

KIND_RANGE = range(N_KINDS)
_EMPTY_SEATS = [bytes((5 - n) * SEAT) for n in range(6)]
_TAIL = V5_OBS_SIZE - _O_DISC - 40
_EMPTY_LOOSE = [bytes((5 - n) * 2) for n in range(6)]
_EMPTY_B = [bytes((5 - n) * SEAT_B) for n in range(6)]
_ZERO_B_SEAT = bytes(SEAT_B)
_ZERO_6 = bytes(6)
PRIV_OBS_SIZE = 220  # 4*40 opp hands + 40 deck counts + 4*5 opp threat flags (train-time Critic/Aux ONLY)
PRIV_THREAT_OFF = 200
PRIV_THREAT_PER_OPP = 5
_EMPTY_PRIV_HANDS = [bytes((5 - n) * N_KINDS) for n in range(6)]
_COL_WILDS = tuple(tuple(wk for wk, cols in WCOL.items() if c in cols) for c in range(10))
PRIV_OBS_SCALE = np.concatenate((
    np.tile(np.array(COUNTS, dtype=np.float32), 5),  # 4 opp hands + 1 deck, each scaled by card multiplicity
    np.ones(20, dtype=np.float32),                    # 4*5 binary opponent threat flags
)).astype(np.float32)
_COL_SLICES = [slice(k * 9, k * 9 + 9) for k in range(20)]
_COL_SLICES_A = _COL_SLICES[:10]
_EMPTY_10 = [0] * 10
_PAYSLOTB_ACTS = [A_PAYSLOTB + s for s in PAY_SLOTS]
_wild_get = itemgetter(*WILD_SLOTS)
_pay_get = itemgetter(*PAY_SLOTS)
_BANK_LO, _BANK_HI = range(A_BANK, A_BANK + 6), range(A_BANK + 24, A_BANK + 40)
_PROP_ACTS = range(A_PROP, A_PROP + N_SLOTS, 9)
_WILD_KINDS = range(16, 24)
_NINE = range(9)
_COLOR_SLICES = [slice(c9, c9 + 9) for c9 in C9]
_PAYBANK_LO, _PAYBANK_HI = range(A_PAYBANK, A_PAYBANK + 6), range(A_PAYBANK + 24, A_PAYBANK + 40)
_PAYSLOT_ACTS = [A_PAYSLOT + s for s in PAY_SLOTS]
_DISCARD_ACTS = range(A_DISCARD, A_DISCARD + N_KINDS)


class Deal:
    def __init__(self, n_players=2, seed=None, max_turns=200, wild_moves=None, all_wild_sets=False,
                 double_any_rent=True, deal=True, playmdeal_classic=False):
        assert 2 <= n_players <= 5
        self.n = n_players
        self.rng = random.Random(seed)
        self.max_turns = max_turns
        self.playmdeal_classic = bool(playmdeal_classic)
        if wild_moves is None:
            wild_moves = 6 if self.playmdeal_classic else 4
        self.wild_cap = wild_moves
        self.min_plain = 0 if all_wild_sets else 1
        self.double_any = double_any_rent
        n = self.n
        self.hand = [bytearray(N_KINDS) for _ in range(n)]
        self.bank = [bytearray(N_KINDS) for _ in range(n)]
        self.tab = [bytearray(2 * N_SLOTS) for _ in range(n)]  # pile A slots 0..89, pile B 90..179
        self.house = [bytearray(20) for _ in range(n)]  # per column: pile * 10 + colour
        self.hotel = [bytearray(20) for _ in range(n)]
        self.loose = [bytearray(2) for _ in range(n)]  # loose [Houses, Hotels] per player (L1)
        self.deck = [k for k in range(N_KINDS) for _ in range(COUNTS[k])]
        self.disc = bytearray(N_KINDS)  # the face-up play pile, by kind
        self.n_disc = 0
        self._sets = [-1] * n  # cached number of complete sets per player; -1 = recompute
        self._tots = [None] * n  # cached 20-col card counts, valid while _sets[p] >= 0
        self._has_b = [False] * n  # cached pile-B non-empty flag, valid while _sets[p] >= 0
        self._init_mv()
        self.turn = 0
        self.turn_count = 0
        self.plays = 0
        self.wild_left = 0
        self.phase = PLAY
        self.to_act = 0
        self.done = False
        self.winner = -1
        self.ptype = -1
        self.actor = -1
        self.queue = []
        self.pt = -1
        self.parg = None
        self.owed = 0
        self.jsn_n = 0
        self.f_target = None
        if deal:
            self.rng.shuffle(self.deck)
            for p in range(n):
                self._draw(p, 5)
            self._start_turn()

    _SCALARS = ("n", "max_turns", "wild_cap", "min_plain", "double_any", "playmdeal_classic", "n_disc", "turn",
                "turn_count", "plays", "wild_left", "phase", "to_act", "done", "winner", "ptype", "actor", "pt",
                "parg", "owed", "jsn_n", "f_target")

    def _init_mv(self):
        self._mv = [
            (memoryview(self.tab[p])[:90], memoryview(self.tab[p])[90:],
             memoryview(self.house[p])[:10], memoryview(self.house[p])[10:],
             memoryview(self.hotel[p])[:10], memoryview(self.hotel[p])[10:])
            for p in range(self.n)
        ]

    # ---- helpers ---------------------------------------------------------------------------
    def clone(self):
        o = Deal.__new__(Deal)
        d = o.__dict__
        s = self.__dict__
        for a in Deal._SCALARS:
            d[a] = s[a]
        o.rng = random.Random()
        o.rng.setstate(self.rng.getstate())
        o.hand = [h[:] for h in self.hand]
        o.bank = [b[:] for b in self.bank]
        o.tab = [t[:] for t in self.tab]
        o.house = [h[:] for h in self.house]
        o.hotel = [h[:] for h in self.hotel]
        o.loose = [x[:] for x in self.loose]
        o.deck, o.disc, o.queue = self.deck[:], self.disc[:], self.queue[:]
        o._sets = self._sets[:]
        o._tots = [x[:] if x is not None else None for x in self._tots]
        o._has_b = self._has_b[:]
        o._init_mv()
        return o

    def __getstate__(self):
        st = self.__dict__.copy()
        st.pop("_mv", None)
        return st

    def __setstate__(self, st):
        self.__dict__.update(st)
        self._init_mv()

    def _draw(self, p, k):
        deck = self.deck
        h = self.hand[p]
        for _ in range(k):
            if not deck:
                if not self.n_disc:
                    return
                disc = self.disc
                for kind in range(N_KINDS):
                    if disc[kind]:
                        deck.extend([kind] * disc[kind])
                        disc[kind] = 0
                self.n_disc = 0
                self.rng.shuffle(deck)
            h[deck.pop()] += 1

    def _start_turn(self):
        p = self.turn
        if self.sets(p) >= 3:  # a set completed during someone else's turn is claimed here
            self.done, self.winner = True, p
            return
        self._draw(p, 5 if sum(self.hand[p]) == 0 else 2)
        self.plays, self.wild_left, self.phase, self.to_act = 3, self.wild_cap, PLAY, p

    def total(self, p, c):
        """Cards of colour c in both piles."""
        t = self.tab[p]
        return sum(t[c * 9:c * 9 + 9]) + sum(t[90 + c * 9:99 + c * 9])

    def pile_total(self, p, col):
        """Cards in column col = pile * 10 + colour."""
        t = self.tab[p]
        return sum(t[col * 9:col * 9 + 9])

    def complete(self, p, c):
        """Pile A of colour c is complete (requires >= min_plain non-rainbow coloured cards)."""
        t = self.tab[p]
        a = c * 9
        ta = sum(t[a:a + 9])
        return ta >= SIZE[c] and (ta - t[a + 1]) >= self.min_plain

    def pile_complete(self, p, col):
        t = self.tab[p]
        b = col * 9
        tb = sum(t[b:b + 9])
        return tb >= SIZE[col % 10] and (tb - t[b + 1]) >= self.min_plain

    def free_pile(self, p, c):
        """The pile of colour c whose cards Sly / Forced Deal may take or give: 1 (B) if A is complete,
        else 0 (A); None if both are complete."""
        if not self.complete(p, c):
            return 0
        return None if self.pile_complete(p, 10 + c) else 1

    def _norm(self, p, c):
        """Restore the invariants of colour c of player p after a table change: refill A from B (P4),
        move the excess of a complete A to B (P5), send buildings of incomplete piles loose (P6)."""
        t = self.tab[p]
        a = c * 9
        b = a + 90
        size = SIZE[c]
        mp = self.min_plain
        ta = sum(t[a:a + 9])
        nra = ta - t[a + 1]
        if not (nra >= mp and ta >= size) and any(t[b:b + 9]):
            for j in REFILL_ORDER:
                while t[b + j] and not (nra >= mp and ta >= size):
                    t[b + j] -= 1
                    t[a + j] += 1
                    ta += 1
                    if j != 1:
                        nra += 1
        if ta > size and nra >= mp:
            for j in OVERFLOW_ORDER:
                while ta > size and t[a + j] and (j == 1 or nra > mp):
                    t[a + j] -= 1
                    t[b + j] += 1
                    ta -= 1
                    if j != 1:
                        nra -= 1
        if self.playmdeal_classic and nra == 0 and (t[a + 1] or t[b + 1]):
            # PlayMDeal Classic: Rainbow W_ANY cannot remain on an empty colour (0 non-W_ANY cards) -> pop to homeless loose[p][0]
            self.loose[p][0] += t[a + 1] + t[b + 1]
            t[a + 1] = 0
            t[b + 1] = 0
        hs, ht = self.house[p], self.hotel[p]
        for col in (c, c + 10):
            if (hs[col] or ht[col]) and not self.pile_complete(p, col):
                if self.playmdeal_classic:
                    self.bank[p][HOUSE] += hs[col]
                    self.bank[p][HOTEL] += ht[col]
                else:
                    lo = self.loose[p]
                    lo[0] += hs[col]
                    lo[1] += ht[col]
                hs[col] = ht[col] = 0
        self._sets[p] = -1

    def _land(self, p, c, j):
        """P3: a card of kind slot j arrives in colour c of player p."""
        t = self.tab[p]
        a = c * 9
        ta = sum(t[a:a + 9])
        if (ta - t[a + 1]) >= self.min_plain and ta >= SIZE[c]:
            t[a + 90 + j] += 1
            self._sets[p] = -1
        else:
            t[a + j] += 1
            if ta + 1 > SIZE[c] or any(self._mv[p][1]):
                self._norm(p, c)
            else:
                self._sets[p] = -1

    def _take(self, p, s):
        """A card of colour slot s leaves player p's free pile (Sly / Forced Deal)."""
        pile = self.free_pile(p, s // 9)
        self.tab[p][pile * 90 + s] -= 1
        self._norm(p, s // 9)

    def can_take(self, p, s):
        """May the card of colour slot s be taken from (or given by) player p? (P8)"""
        pile = self.free_pile(p, s // 9)
        return pile is not None and self.tab[p][pile * 90 + s] > 0

    def sets(self, p):
        """Number of colours in which player p holds a complete set (cached until their table changes)."""
        k = self._sets[p]
        if k < 0:
            self._refresh(p)
            k = self._sets[p]
        return k

    def _refresh(self, p):
        """Recompute player p's cached per-colour card totals, _has_b, and set count; returns the totals.
        All three caches are valid exactly while _sets[p] >= 0 (every table change resets it to -1)."""
        t = self.tab[p]
        hb = any(self._mv[p][1])
        self._has_b[p] = hb
        if hb:
            tots = list(map(sum, map(t.__getitem__, _COL_SLICES)))
        else:
            tots = list(map(sum, map(t.__getitem__, _COL_SLICES_A))) + _EMPTY_10
        mp = self.min_plain
        k = 0
        for tot, size, rbow in zip(tots, SIZE, t[1:90:9]):
            if tot >= size and (tot - rbow) >= mp:
                k += 1
        self._tots[p] = tots
        self._sets[p] = k
        return tots

    def count_sets(self, p):
        t = self.tab[p]
        mp = self.min_plain
        k = 0
        for c in range(10):
            c9 = c * 9
            tot = sum(t[c9:c9 + 9])
            if tot >= SIZE[c] and (tot - t[c9 + 1]) >= mp:
                k += 1
        return k

    def _pile_rent(self, p, col):
        t = self.tab[p]
        b = col * 9
        c = col % 10
        tot = sum(t[b:b + 9])
        if tot - t[b + 1] < 1:  # nothing there, or only any-colour wilds
            return 0
        if tot >= SIZE[c]:
            r = RENT[c][SIZE[c] - 1]
            if (tot - t[b + 1]) >= self.min_plain:
                r += 3 * self.house[p][col] + 4 * self.hotel[p][col]
            return r
        return RENT[c][tot - 1]

    def rent(self, p, c):
        """P11: the better of the two piles."""
        return max(self._pile_rent(p, c), self._pile_rent(p, c + 10))

    def _payable(self, p):
        if any(self.bank[p]) or any(self.house[p]) or any(self.hotel[p]) or ((not self.playmdeal_classic) and any(self.loose[p])):
            return True
        t = self.tab[p]
        hb = self._has_b[p] if self._sets[p] >= 0 else any(self._mv[p][1])
        if hb:
            for s in PAY_SLOTS:
                if t[s] or t[s + 90]:
                    return True
        else:
            for s in PAY_SLOTS:
                if t[s]:
                    return True
        return False

    def opp(self, r):
        return (self.to_act + 1 + r) % self.n

    def card_totals(self):
        tot = list(self.disc)
        for k in self.deck:
            tot[k] += 1
        for p in range(self.n):
            for k in range(N_KINDS):
                tot[k] += self.hand[p][k] + self.bank[p][k]
            t = self.tab[p]
            for s in range(N_SLOTS):
                tot[SLOT_KIND[s]] += t[s] + t[s + 90]
            tot[HOUSE] += sum(self.house[p])
            tot[HOTEL] += sum(self.hotel[p])
            if self.playmdeal_classic:
                tot[W_ANY] += self.loose[p][0]
            else:
                tot[HOUSE] += self.loose[p][0]
                tot[HOTEL] += self.loose[p][1]
        return tot

    # ---- legal actions ---------------------------------------------------------------------
    def legal_actions(self):
        return sorted(self.legal())

    def legal_mask(self, legal=None, out=None):
        """Boolean mask over all NUM_ACTIONS ids."""
        if legal is None:
            legal = self.legal()
        mb = bytearray(NUM_ACTIONS)
        for a in legal:
            mb[a] = 1
        if out is None:
            return np.frombuffer(mb, dtype=np.bool_)
        out[:] = np.frombuffer(mb, dtype=np.bool_)
        return out

    def legal(self):
        """Legal actions for the player to act, in no particular order."""
        if self.done:
            return []
        p = self.to_act
        h = self.hand[p]
        ph = self.phase
        if ph == PLAY:
            out = [A_END]
            tab = self.tab[p]
            mp = self.min_plain
            tots = None
            has_b = False
            if self.wild_left > 0:  # rearrangements (P7)
                tots = self._tots[p] if self._sets[p] >= 0 else self._refresh(p)
                has_b = self._has_b[p]
                if sum(tots[:10]) != sum(tab[:90:9]):  # some wild card in pile A
                    for s in compress(WILD_SLOTS, _wild_get(tab)):
                        if self.playmdeal_classic and (s % 9) == 1:
                            c_src = s // 9
                            for c2 in range(10):
                                if c2 != c_src and (tots[c2] - tab[c2 * 9 + 1]) > 0:
                                    out.append(A_MOVE + s * 10 + c2)
                        else:
                            out.extend(MOVE_ACTS[s])
                if has_b:
                    if sum(tots[10:]) != sum(tab[90::9]):
                        tb = tab[90:]
                        for s in compress(WILD_SLOTS, _wild_get(tb)):
                            if self.playmdeal_classic and (s % 9) == 1:
                                c_src = s // 9
                                for c2 in range(10):
                                    if c2 != c_src and (tots[c2] - tab[c2 * 9 + 1]) > 0:
                                        out.append(A_MOVEB + s * 10 + c2)
                            else:
                                out.extend(MOVEB_ACTS[s])
                    for c in range(10):
                        if tots[10 + c]:
                            a = c * 9
                            nra = tots[c] - tab[a + 1]
                            for ja, jb, i in SWAPS_BY_COLOR[c]:
                                if tab[a + ja] and tab[a + 90 + jb] and (ja == 1 or jb != 1 or nra > mp):
                                    out.append(A_SWAP + i)
                lo = self.loose[p]
                if not self.playmdeal_classic and (lo[0] or lo[1]):  # L4: placing a loose building (Hasbro only)
                    house, hotel = self.house[p], self.hotel[p]
                    for c in range(8):
                        if (tots[c] - tab[c * 9 + 1]) >= mp and tots[c] >= SIZE[c]:
                            if lo[0] and not house[c]:
                                out.append(A_PLHOUSE + c)
                            if lo[1] and house[c] and not hotel[c]:
                                out.append(A_PLHOTEL + c)
                        if has_b and (tots[c + 10] - tab[(c + 10) * 9 + 1]) >= mp and tots[c + 10] >= SIZE[c]:
                            if lo[0] and not house[c + 10]:
                                out.append(A_PLHOUSEB + c)
                            if lo[1] and house[c + 10] and not hotel[c + 10]:
                                out.append(A_PLHOTELB + c)
                if self.playmdeal_classic:
                    if lo[0]:
                        for c in range(10):
                            if (tots[c] - tab[c * 9 + 1]) > 0:
                                out.append(A_ATTACH_HOMELESS + c)
                    for c in range(10):
                        if tab[c * 9 + 1] or (has_b and tab[90 + c * 9 + 1]):
                            out.append(A_RELEASE_WANY + c)
                    house, hotel = self.house[p], self.hotel[p]
                    if any(house[:8]) or any(hotel[:8]):
                        comp8 = [(tots[c] - tab[c * 9 + 1]) >= mp and tots[c] >= SIZE[c] for c in range(8)]
                        for idx_p, (c1, c2) in enumerate(MOVE_BLDG_PAIRS):
                            if comp8[c2]:
                                if house[c1] and not house[c2]:
                                    out.append(A_MOVE_HOUSE + idx_p)
                                if hotel[c1] and not hotel[c2]:
                                    out.append(A_MOVE_HOTEL + idx_p)
            plays = self.plays
            if plays <= 0:
                return out
            out += compress(_BANK_LO, h)
            out += compress(_BANK_HI, h[24:])
            out += compress(_PROP_ACTS, h[6:16])
            for k in compress(_WILD_KINDS, h[16:24]):
                if self.playmdeal_classic and k == W_ANY:
                    out.append(A_LAY_HOMELESS)
                else:
                    out += WILD_LAY[k]
            if h[PASS_GO]:
                out.append(A_PASSGO)
            if tots is None:
                tots = self._tots[p] if self._sets[p] >= 0 else self._refresh(p)
                has_b = self._has_b[p]
            if h[HOUSE] or h[HOTEL]:
                house, hotel = self.house[p], self.hotel[p]
                for c in range(8):
                    if (tots[c] - tab[c * 9 + 1]) >= mp and tots[c] >= SIZE[c]:
                        if h[HOUSE] and not house[c]:
                            out.append(A_HOUSE + c)
                        if h[HOTEL] and (house[c] or self.playmdeal_classic) and not hotel[c]:
                            out.append(A_HOTEL + c)
                    if has_b and (tots[c + 10] - tab[(c + 10) * 9 + 1]) >= mp and tots[c + 10] >= SIZE[c]:
                        if h[HOUSE] and not house[c + 10]:
                            out.append(A_HOUSEB + c)
                        if h[HOTEL] and (house[c + 10] or self.playmdeal_classic) and not hotel[c + 10]:
                            out.append(A_HOTELB + c)
            n_opp = self.n - 1
            if h[DEBT]:
                out += range(A_DEBT, A_DEBT + n_opp)
            if h[BIRTHDAY]:
                out.append(A_BDAY)
            sly, forced, dealb = h[SLY], h[FORCED], h[DEAL_BREAKER]
            if forced:
                forced = bool(self.playmdeal_classic and self.loose[p][0])
                if not forced:
                    for c in range(10):
                        if (tots[c] - tab[c * 9 + 1]) >= mp and tots[c] >= SIZE[c]:
                            tb_ = tots[10 + c]
                            if tb_ and not (tb_ >= SIZE[c] and (tb_ - tab[90 + c * 9 + 1]) >= mp):
                                forced = True
                                break
                        elif tots[c]:
                            forced = True
                            break
            if sly or forced or dealb:
                n = self.n
                for r in range(n_opp):
                    t = p + 1 + r
                    if t >= n:
                        t -= n
                    tt = self.tab[t]
                    ttot = self._tots[t] if self._sets[t] >= 0 else self._refresh(t)
                    for c in range(10):
                        c9 = c * 9
                        if ttot[c] >= SIZE[c] and (ttot[c] - tt[c9 + 1]) >= mp:
                            if dealb:
                                out.append(A_DEALB + r * 10 + c)
                            tb_ = ttot[10 + c]
                            if not tb_:
                                continue
                            if tb_ >= SIZE[c] and (tb_ - tt[90 + c9 + 1]) >= mp:
                                if dealb:
                                    out.append(A_DEALBB + r * 10 + c)
                                continue
                            if self.playmdeal_classic:
                                continue  # PlayMDeal locks all cards in a complete color group against Steal/Swap
                            row = tt[90 + c9:99 + c9]
                        elif ttot[c]:
                            row = tt[c9:c9 + 9]
                        else:
                            continue
                        bs = A_SLY + r * 90 + c9
                        bf = A_FORCED + r * 90 + c9
                        for j in compress(_NINE, row):
                            if sly:
                                out.append(bs + j)
                            if forced:
                                out.append(bf + j)
                    lo = self.loose[t]
                    if self.playmdeal_classic:
                        if lo[0]:
                            if sly:
                                out.append(A_SLY_HOMELESS + r)
                            if forced:
                                out.append(A_FORCED_HOMELESS + r)
                    else:
                        for b in (0, 1):
                            if lo[b]:
                                if sly:
                                    out.append(A_SLYL + r * 2 + b)
                                if forced:
                                    out.append(A_FORCEDL + r * 2 + b)
            if h[34] or h[35] or h[36] or h[37] or h[38] or h[R_ANY]:
                maxd = min(h[DOUBLE], plays - 1)
                for k in range(34, 39):
                    if h[k]:
                        cols = RENT2[k]
                        for side in (0, 1):
                            c = cols[side]
                            if tots[c] - tab[c * 9 + 1] >= 1 or (has_b and tots[10 + c] - tab[91 + c * 9] >= 1):
                                base = A_RENT2 + (k - 34) * 6 + side * 3
                                out += range(base, base + maxd + 1)
                if h[R_ANY]:
                    md = maxd if self.double_any else 0
                    for c in range(10):
                        if tots[c] - tab[c * 9 + 1] >= 1 or (has_b and tots[10 + c] - tab[91 + c * 9] >= 1):
                            for r in range(n_opp):
                                base = A_RENTANY + c * 12 + r * 3
                                out += range(base, base + md + 1)
            return out
        if ph == RESPOND:
            return [A_JSN, A_ACCEPT] if h[JSN] else [A_ACCEPT]
        if ph == PAY:
            bank = self.bank[p]
            out = list(compress(_PAYBANK_LO, bank))
            out += compress(_PAYBANK_HI, bank[24:])
            tab = self.tab[p]
            out += compress(_PAYSLOT_ACTS, _pay_get(tab))
            hb = self._has_b[p] if self._sets[p] >= 0 else any(self._mv[p][1])
            if hb:
                out += compress(_PAYSLOTB_ACTS, _pay_get(tab[90:]))
            house, hotel = self.house[p], self.hotel[p]
            if any(house) or any(hotel):
                for c in range(8):
                    if hotel[c]:
                        out.append(A_PAYHOTEL + c)
                    if house[c]:
                        out.append(A_PAYHOUSE + c)
                    if hotel[c + 10]:
                        out.append(A_PAYHOTELB + c)
                    if house[c + 10]:
                        out.append(A_PAYHOUSEB + c)
            if not self.playmdeal_classic:
                lo = self.loose[p]
                if lo[0]:
                    out.append(A_PAYLHOUSE)
                if lo[1]:
                    out.append(A_PAYLHOTEL)
            return out
        if ph == DISCARD:
            return list(compress(_DISCARD_ACTS, h))
        out = [A_GIVE + s for s in range(N_SLOTS) if self.can_take(p, s)]  # GIVE
        if self.playmdeal_classic and self.loose[p][0]:
            out.append(A_GIVE_HOMELESS)
        return out

    # ---- applying actions ------------------------------------------------------------------
    def _use(self, p, k):
        self.hand[p][k] -= 1
        self.disc[k] += 1
        self.n_disc += 1

    def step(self, a):
        p = self.to_act
        h = self.hand[p]
        if a == A_END:
            if sum(h) > 7:
                self.phase = DISCARD
            else:
                self._next_turn()
            return
        if a < A_PROP:
            k = a - A_BANK
            h[k] -= 1
            self.bank[p][k] += 1
            self.plays -= 1
            return
        if a < A_MOVE:
            s = a - A_PROP
            h[SLOT_KIND[s]] -= 1
            c = s // 9
            j = s % 9
            t = self.tab[p]
            a9 = c * 9
            ta = sum(t[a9:a9 + 9])
            if (ta - t[a9 + 1]) >= self.min_plain and ta >= SIZE[c]:
                t[a9 + 90 + j] += 1
                self._sets[p] = -1
            else:
                t[a9 + j] += 1
                if ta + 1 > SIZE[c] or any(self._mv[p][1]):
                    self._norm(p, c)
                else:
                    self._sets[p] = -1
            self.plays -= 1
        elif a < A_PASSGO:
            s, c2 = divmod(a - A_MOVE, 10)
            self.tab[p][s] -= 1
            self.wild_left -= 1
            self._norm(p, s // 9)
            self._land(p, c2, s % 9)
        elif a == A_PASSGO:
            self._use(p, PASS_GO)
            self.plays -= 1
            self._draw(p, 2)
            return
        elif a < A_HOTEL:
            h[HOUSE] -= 1
            self.house[p][a - A_HOUSE] = 1
            self.plays -= 1
            return
        elif a < A_DEBT:
            h[HOTEL] -= 1
            self.hotel[p][a - A_HOTEL] = 1
            self.plays -= 1
            return
        elif a < A_BDAY:
            self._use(p, DEBT)
            self.plays -= 1
            self._begin(MONEY_T, p, [(self.opp(a - A_DEBT), 5)])
        elif a == A_BDAY:
            self._use(p, BIRTHDAY)
            self.plays -= 1
            self._begin(MONEY_T, p, [((p + i) % self.n, 2) for i in range(1, self.n)])
        elif a < A_FORCED:
            r, s = divmod(a - A_SLY, 90)
            self._use(p, SLY)
            self.plays -= 1
            self._begin(SLY_T, p, [(self.opp(r), s)])
        elif a < A_GIVE:
            r, s = divmod(a - A_FORCED, 90)
            self._use(p, FORCED)
            self.plays -= 1
            self.f_target = (self.opp(r), s)
            self.phase = GIVE
            return
        elif a < A_DEALB:
            t, s = self.f_target
            self.f_target = None
            self._begin(FORCED_T, p, [(t, (s, a - A_GIVE))])
        elif a < A_RENT2:
            r, c = divmod(a - A_DEALB, 10)
            self._use(p, DEAL_BREAKER)
            self.plays -= 1
            self._begin(DEALB_T, p, [(self.opp(r), c)])
        elif a < A_RENTANY:
            x, d = divmod(a - A_RENT2, 3)
            ki, side = divmod(x, 2)
            k = 34 + ki
            amt = self.rent(p, RENT2[k][side]) << d
            self._use(p, k)
            for _ in range(d):
                self._use(p, DOUBLE)
            self.plays -= 1 + d
            self._begin(MONEY_T, p, [((p + i) % self.n, amt) for i in range(1, self.n)])
        elif a < A_JSN:
            x, d = divmod(a - A_RENTANY, 3)
            c, r = divmod(x, 4)
            amt = self.rent(p, c) << d
            self._use(p, R_ANY)
            for _ in range(d):
                self._use(p, DOUBLE)
            self.plays -= 1 + d
            self._begin(MONEY_T, p, [(self.opp(r), amt)])
        elif a == A_JSN:
            self._use(p, JSN)
            self.jsn_n += 1
            self.to_act = self.actor if p == self.pt else self.pt
            return
        elif a == A_ACCEPT:
            self._chain_end()
        elif a < A_DISCARD:
            self._pay(p, a)
        elif a < A_PLHOUSE:
            k = a - A_DISCARD
            h[k] -= 1
            if self.playmdeal_classic:
                self.disc[k] += 1
                self.n_disc += 1
            else:
                self.deck.insert(0, k)
            if sum(h) <= 7:
                self._next_turn()
            return
        elif a < A_PLHOTEL:
            self.loose[p][0] -= 1
            self.house[p][a - A_PLHOUSE] = 1
            self.wild_left -= 1
            return
        elif a < A_PAYLHOUSE:
            self.loose[p][1] -= 1
            self.hotel[p][a - A_PLHOTEL] = 1
            self.wild_left -= 1
            return
        elif a < A_SLYL:
            self._pay(p, a)
        elif a < A_FORCEDL:
            r, b = divmod(a - A_SLYL, 2)
            self._use(p, SLY)
            self.plays -= 1
            self._begin(SLY_T, p, [(self.opp(r), LOOSE_ARG + b)])
        elif a < V6_ACTIONS:
            r, b = divmod(a - A_FORCEDL, 2)
            self._use(p, FORCED)
            self.plays -= 1
            self.f_target = (self.opp(r), LOOSE_ARG + b)
            self.phase = GIVE
            return
        elif a < A_PAYSLOTB:
            s, c2 = divmod(a - A_MOVEB, 10)
            self.tab[p][90 + s] -= 1
            self.wild_left -= 1
            self._norm(p, s // 9)
            self._land(p, c2, s % 9)
        elif a < A_HOUSEB:
            self._pay(p, a)
        elif a < A_PLHOUSEB:
            if a < A_HOTELB:
                h[HOUSE] -= 1
                self.house[p][10 + a - A_HOUSEB] = 1
            else:
                h[HOTEL] -= 1
                self.hotel[p][10 + a - A_HOTELB] = 1
            self.plays -= 1
            return
        elif a < A_DEALBB:
            if a < A_PLHOTELB:
                self.loose[p][0] -= 1
                self.house[p][10 + a - A_PLHOUSEB] = 1
            else:
                self.loose[p][1] -= 1
                self.hotel[p][10 + a - A_PLHOTELB] = 1
            self.wild_left -= 1
            return
        elif a < A_SWAP:
            r, c = divmod(a - A_DEALBB, 10)
            self._use(p, DEAL_BREAKER)
            self.plays -= 1
            self._begin(DEALB_T, p, [(self.opp(r), 10 + c)])
        elif a < A_MOVE_HOUSE:
            c, ja, jb = SWAPS[a - A_SWAP]
            t = self.tab[p]
            a9 = c * 9
            t[a9 + ja] -= 1
            t[a9 + 90 + ja] += 1
            t[a9 + 90 + jb] -= 1
            t[a9 + jb] += 1
            self.wild_left -= 1
            self._norm(p, c)
        elif a < A_MOVE_HOTEL:
            c1, c2 = MOVE_BLDG_PAIRS[a - A_MOVE_HOUSE]
            self.house[p][c1] = 0
            self.house[p][c2] = 1
            self.wild_left -= 1
            return
        elif a < A_LAY_HOMELESS:
            c1, c2 = MOVE_BLDG_PAIRS[a - A_MOVE_HOTEL]
            self.hotel[p][c1] = 0
            self.hotel[p][c2] = 1
            self.wild_left -= 1
            return
        elif a == A_LAY_HOMELESS:
            h[W_ANY] -= 1
            self.loose[p][0] += 1
            self.plays -= 1
            return
        elif a < A_RELEASE_WANY:
            c = a - A_ATTACH_HOMELESS
            self.loose[p][0] -= 1
            self.wild_left -= 1
            self._land(p, c, 1)
        elif a < A_SLY_HOMELESS:
            c = a - A_RELEASE_WANY
            if self.tab[p][90 + c * 9 + 1]:
                self.tab[p][90 + c * 9 + 1] -= 1
            else:
                self.tab[p][c * 9 + 1] -= 1
            self.loose[p][0] += 1
            self.wild_left -= 1
            self._norm(p, c)
            return
        elif a < A_FORCED_HOMELESS:
            r = a - A_SLY_HOMELESS
            self._use(p, SLY)
            self.plays -= 1
            self._begin(SLY_T, p, [(self.opp(r), LOOSE_ARG)])
        elif a < A_GIVE_HOMELESS:
            r = a - A_FORCED_HOMELESS
            self._use(p, FORCED)
            self.plays -= 1
            self.f_target = (self.opp(r), LOOSE_ARG)
            self.phase = GIVE
            return
        else:  # A_GIVE_HOMELESS
            t, s = self.f_target
            self.f_target = None
            self._begin(FORCED_T, p, [(t, (s, LOOSE_ARG))])
        t = self.turn
        if self.sets(t) >= 3:
            self.done, self.winner = True, t

    def _next_turn(self):
        self.turn_count += 1
        if self.turn_count >= self.max_turns:
            self.done = True
            return
        self.turn = (self.turn + 1) % self.n
        self._start_turn()

    # ---- pending actions: respond, pay, transfer -------------------------------------------
    def _begin(self, typ, actor, queue):
        self.ptype, self.actor, self.queue = typ, actor, queue
        self._next_target()

    def _next_target(self):
        q = self.queue
        while q:
            t, arg = q.pop(0)
            self.pt, self.parg = t, arg
            if self.ptype == MONEY_T and not self._payable(t):
                continue
            self.phase, self.to_act, self.jsn_n = RESPOND, t, 0
            return
        self.ptype, self.actor, self.pt, self.parg, self.owed, self.jsn_n = -1, -1, -1, None, 0, 0
        self.phase, self.to_act = PLAY, self.turn

    def _chain_end(self):
        if self.jsn_n % 2 == 1 or not self._resolve():
            self._next_target()

    def _resolve(self):
        """Apply the pending action to the current target. True if a payment is now waiting."""
        typ, actor, t, arg = self.ptype, self.actor, self.pt, self.parg
        if typ == MONEY_T:
            self.phase, self.to_act, self.owed = PAY, t, arg
            return True
        if typ == SLY_T:
            if arg >= LOOSE_ARG:
                self.loose[t][arg - LOOSE_ARG] -= 1
                self.loose[actor][arg - LOOSE_ARG] += 1
            else:
                self._take(t, arg)
                if self.playmdeal_classic and (arg % 9) == 1:
                    self.loose[actor][0] += 1
                else:
                    self._land(actor, arg // 9, arg % 9)
        elif typ == FORCED_T:
            s, s2 = arg
            if s >= LOOSE_ARG:
                self.loose[t][s - LOOSE_ARG] -= 1
            else:
                self._take(t, s)
            if s2 >= LOOSE_ARG:
                self.loose[actor][s2 - LOOSE_ARG] -= 1
            else:
                self._take(actor, s2)
            if s >= LOOSE_ARG:
                self.loose[actor][s - LOOSE_ARG] += 1
            elif self.playmdeal_classic and (s % 9) == 1:
                self.loose[actor][0] += 1
            else:
                self._land(actor, s // 9, s % 9)
            if s2 >= LOOSE_ARG:
                self.loose[t][s2 - LOOSE_ARG] += 1
            elif self.playmdeal_classic and (s2 % 9) == 1:
                self.loose[t][0] += 1
            else:
                c_land = s2 // 9
                j2 = s2 % 9
                if self.playmdeal_classic and j2 >= 2:
                    c1, c2 = WCOL[15 + j2]
                    c_alt = c2 if c_land == c1 else c1
                    ta_o = self.pile_total(t, c_land)
                    comp_o = (not self.complete(t, c_land) and ta_o + 1 >= SIZE[c_land]
                              and (ta_o - self.tab[t][c_land * 9 + 1] + 1) >= self.min_plain)
                    if comp_o:
                        ta_a = self.pile_total(t, c_alt)
                        comp_a = (not self.complete(t, c_alt) and ta_a + 1 >= SIZE[c_alt]
                                  and (ta_a - self.tab[t][c_alt * 9 + 1] + 1) >= self.min_plain)
                        if not comp_a:
                            c_land = c_alt
                self._land(t, c_land, j2)
        else:
            self._deal_breaker(actor, t, arg)
        return False

    def _deal_breaker(self, actor, t, col):
        c = col % 10
        tt, ta = self.tab[t], self.tab[actor]
        b = col * 9
        cards = tt[b:b + 9]
        tt[b:b + 9] = bytes(9)
        hs, ht = self.house, self.hotel
        h_in, t_in = hs[t][col], ht[t][col]
        hs[t][col] = ht[t][col] = 0
        self._norm(t, c)
        a = c * 9
        if not any(ta[a:a + 9]):
            dest = 0
            ta[a:a + 9] = cards
        elif not self.complete(actor, c):
            dest = 0
            ta[a + 90:a + 99] = ta[a:a + 9]
            ta[a:a + 9] = cards
        else:
            dest = 1
            for j in range(9):
                ta[a + 90 + j] += cards[j]
        dcol = dest * 10 + c
        lo = self.loose[actor]
        if h_in:
            if self.pile_complete(actor, dcol) and not hs[actor][dcol]:
                hs[actor][dcol] = 1
            elif self.playmdeal_classic:
                self.bank[actor][HOUSE] += 1
            else:
                lo[0] += 1
        if t_in:
            if self.pile_complete(actor, dcol) and (hs[actor][dcol] or self.playmdeal_classic) and not ht[actor][dcol]:
                ht[actor][dcol] = 1
            elif self.playmdeal_classic:
                self.bank[actor][HOTEL] += 1
            else:
                lo[1] += 1
        self._norm(actor, c)

    def _pay(self, p, a):
        payee = self.actor
        if a < A_PAYSLOT:
            k = a - A_PAYBANK
            self.bank[p][k] -= 1
            self.bank[payee][k] += 1
            v = VALUE[k]
        elif a < A_PAYHOUSE or A_PAYSLOTB <= a < A_PAYHOUSEB:
            s, pile = (a - A_PAYSLOT, 0) if a < A_PAYHOUSE else (a - A_PAYSLOTB, 1)
            self.tab[p][pile * 90 + s] -= 1
            self._norm(p, s // 9)
            self._land(payee, s // 9, s % 9)
            v = SLOT_VAL[s]
        elif a < A_PAYHOTEL or A_PAYHOUSEB <= a < A_PAYHOTELB:
            col = a - A_PAYHOUSE if a < A_PAYHOTEL else 10 + a - A_PAYHOUSEB
            self.house[p][col] = 0
            if not self.playmdeal_classic and self.hotel[p][col]:
                self.hotel[p][col] = 0
                self.loose[p][1] += 1
            self.bank[payee][HOUSE] += 1
            v = 3
        elif a < A_DISCARD or A_PAYHOTELB <= a < A_HOUSEB:
            col = a - A_PAYHOTEL if a < A_DISCARD else 10 + a - A_PAYHOTELB
            self.hotel[p][col] = 0
            self.bank[payee][HOTEL] += 1
            v = 4
        elif a == A_PAYLHOUSE:
            self.loose[p][0] -= 1
            self.bank[payee][HOUSE] += 1
            v = 3
        else:
            self.loose[p][1] -= 1
            self.bank[payee][HOTEL] += 1
            v = 4
        self.owed -= v
        if self.owed <= 0 or not self._payable(p):
            self.owed = 0
            self._next_target()

    # ---- results, observation, text --------------------------------------------------------
    def returns(self):
        if self.winner < 0:
            return [0.0] * self.n
        lose = -1.0 / (self.n - 1)
        return [1.0 if p == self.winner else lose for p in range(self.n)]

    def observation(self, p, out=None):
        """What player p may know (uint8, OBS_SIZE = 1,628). Divide by OBS_SCALE for a network.
        First 1,622 entries are identical to engine_v61; appended v6.2 tail (6 entries):
          O_PEND_TGT (5): relative one-hot of pending target seat in GIVE / RESPOND / PAY;
          O_PEND_Q   (1): remaining queued targets len(self.queue) (0..4)."""
        b = self.observation_bytes(p)
        if out is None:
            return np.frombuffer(b, dtype=np.uint8)
        out[:] = np.frombuffer(b, dtype=np.uint8)
        return out

    def observation_bytes(self, p):
        """The observation of player p as a bytearray of OBS_SIZE bytes (same content as observation())."""
        n = self.n
        hand, bank, mv = self.hand, self.bank, self._mv
        parts = [hand[p]]
        for i in range(n):
            q = p + i
            if q >= n:
                q -= n
            ta, _, ha, _, hta, _ = mv[q]
            # self.sets(q) ensures _refresh(q) has run whenever _sets[q] < 0, updating _has_b[q]
            parts += (bank[q], ta, ha, hta, bytes((sum(hand[q]), 1, self.sets(q))))
        if n < 5:
            parts.append(_EMPTY_SEATS[n])
        parts.append(self.disc)
        tail = bytearray(_TAIL)
        tail[0] = len(self.deck)
        tail[1] = self.plays
        tail[2] = self.wild_left
        tail[3] = min(self.turn_count, 255)
        if self.turn == p:
            tail[4] = 1
        if self.to_act == p:
            tail[5] = 1
        tail[6 + self.phase] = 1
        o = 11
        typ = self.ptype
        pend_loose_0 = 0
        pend_loose_1 = 0
        tgt = -1
        if typ >= 0:
            tail[o + typ] = 1
            tail[o + 5 + (self.actor - p) % n] = 1
            tail[o + 11] = self.jsn_n
            tgt = self.pt
            if tgt == p:
                tail[o + 12] = 1
            arg = self.parg
            if typ == MONEY_T:
                tail[o + 10] = min(self.owed if self.phase == PAY else arg, 255)
            elif typ == SLY_T:
                if arg >= LOOSE_ARG:
                    if arg == LOOSE_ARG:
                        pend_loose_0 = 1
                    else:
                        pend_loose_1 = 1
                else:
                    tail[o + 13 + arg] = 1
            elif typ == FORCED_T:
                if arg[0] >= LOOSE_ARG:
                    if arg[0] == LOOSE_ARG:
                        pend_loose_0 = 1
                    else:
                        pend_loose_1 = 1
                else:
                    tail[o + 13 + arg[0]] = 1
                if arg[1] >= LOOSE_ARG:
                    pend_loose_1 = 1
                else:
                    tail[o + 103 + arg[1]] = 1
            else:
                tail[o + 193 + arg % 10] = 1
        elif self.phase == GIVE:
            tail[o + FORCED_T] = 1
            tail[o + 5 + (self.turn - p) % n] = 1
            tgt = self.f_target[0]
            s = self.f_target[1]
            if s >= LOOSE_ARG:
                if s == LOOSE_ARG:
                    pend_loose_0 = 1
                else:
                    pend_loose_1 = 1
            else:
                tail[o + 13 + s] = 1
        parts.append(tail)
        loose = self.loose
        for i in range(n):
            q = p + i
            if q >= n:
                q -= n
            parts.append(loose[q])
        if n < 5:
            parts.append(_EMPTY_LOOSE[n])
        parts.append(bytes((pend_loose_0, pend_loose_1)))
        has_b = self._has_b
        for i in range(n):
            q = p + i
            if q >= n:
                q -= n
            if has_b[q]:
                _, tb, _, hb, _, htb = mv[q]
                parts += (tb, hb, htb)
            else:
                parts.append(_ZERO_B_SEAT)
        if n < 5:
            parts.append(_EMPTY_B[n])
        parts.append(b"\x01" if typ == DEALB_T and self.parg >= 10 else b"\x00")
        # v6.2 tail (6 bytes): relative pending target one-hot (5) + remaining queue length (1)
        if tgt >= 0:
            v62 = bytearray(6)
            v62[(tgt - p) % n] = 1
            v62[5] = len(self.queue)
            parts.append(v62)
        else:
            parts.append(_ZERO_6)
        return bytearray().join(parts)

    def privileged_obs_bytes(self, p):
        """Train-time privileged observation (220 uint8 bytes) from player p's relative seat order.
        NEVER exposed to Actor networks; used strictly by the Privileged Critic & Aux heads:
          - [0:160]   relative opponents i=1..4 hidden hands (4 x 40 uint8 counts, 0-padded for i>=n)
          - [160:200] remaining deck card-kind counts (40 uint8)
          - [200:220] per-opponent binary threat flags (4 x 5 uint8, 0-padded for i>=n):
                      [has_jsn, has_db, has_steal(sly/fd), has_rent_or_dc, can_win_1step_from_hand]."""
        n = self.n
        hand = self.hand
        parts = []
        threats = bytearray(20)
        sets_all = [self.sets(q) for q in range(n)]
        any_sets = [sum(1 for j in range(n) if j != q and sets_all[j] >= 1) > 0 for q in range(n)]
        for i in range(1, n):
            q = p + i
            if q >= n:
                q -= n
            hq = hand[q]
            parts.append(hq)
            base = (i - 1) * 5
            if hq[26]:
                threats[base] = 1
            if hq[25]:
                threats[base + 1] = 1
            if hq[27] or hq[28]:
                threats[base + 2] = 1
            if hq[29] or hq[30] or hq[34] or hq[35] or hq[36] or hq[37] or hq[38] or hq[39]:
                threats[base + 3] = 1
            if sets_all[q] >= 2:
                win1 = bool(hq[25] and any_sets[q])
                if not win1:
                    tq = self._tots[q]
                    tabq = self.tab[q]
                    for c in range(10):
                        sz = SIZE[c]
                        if tq[c] == sz - 1:
                            has_nr = (tq[c] - tabq[c * 9 + 1]) >= self.min_plain
                            if hq[6 + c]:
                                win1 = True
                                break
                            for wk in _COL_WILDS[c]:
                                if hq[wk] and (has_nr or wk != W_ANY):
                                    win1 = True
                                    break
                            if win1:
                                break
                if win1:
                    threats[base + 4] = 1
        if n < 5:
            parts.append(_EMPTY_PRIV_HANDS[n])
        dk = bytearray(N_KINDS)
        for c in self.deck:
            dk[c] += 1
        parts.append(dk)
        parts.append(threats)
        return bytearray().join(parts)

    def action_str(self, a):
        sl = lambda s: "%s[%s]" % (COLOR_NAMES[s // 9], "plain" if s % 9 == 0 else KIND_NAMES[15 + s % 9])
        if a == A_END:
            return "end_turn"
        if a < A_PROP:
            return "bank " + KIND_NAMES[a - A_BANK]
        if a < A_MOVE:
            return "lay " + sl(a - A_PROP)
        if a < A_PASSGO:
            return "move %s -> %s" % (sl((a - A_MOVE) // 10), COLOR_NAMES[(a - A_MOVE) % 10])
        if a == A_PASSGO:
            return "pass_go"
        if a < A_HOTEL:
            return "house on " + COLOR_NAMES[a - A_HOUSE]
        if a < A_DEBT:
            return "hotel on " + COLOR_NAMES[a - A_HOTEL]
        if a < A_BDAY:
            return "debt_collector opp%d" % (a - A_DEBT)
        if a == A_BDAY:
            return "birthday"
        if a < A_FORCED:
            return "sly_deal opp%d %s" % ((a - A_SLY) // 90, sl((a - A_SLY) % 90))
        if a < A_GIVE:
            return "forced_deal opp%d take %s" % ((a - A_FORCED) // 90, sl((a - A_FORCED) % 90))
        if a < A_DEALB:
            return "forced_deal give " + sl(a - A_GIVE)
        if a < A_RENT2:
            return "deal_breaker opp%d %s" % ((a - A_DEALB) // 10, COLOR_NAMES[(a - A_DEALB) % 10])
        if a < A_RENTANY:
            x, d = divmod(a - A_RENT2, 3)
            return "rent %s x%d" % (COLOR_NAMES[RENT2[34 + x // 2][x % 2]], 1 << d)
        if a < A_JSN:
            x, d = divmod(a - A_RENTANY, 3)
            return "rent_any %s opp%d x%d" % (COLOR_NAMES[x // 4], x % 4, 1 << d)
        if a == A_JSN:
            return "just_say_no"
        if a == A_ACCEPT:
            return "accept"
        if a < A_PAYSLOT:
            return "pay " + KIND_NAMES[a - A_PAYBANK]
        if a < A_PAYHOUSE:
            return "pay " + sl(a - A_PAYSLOT)
        if a < A_PAYHOTEL:
            return "pay house from " + COLOR_NAMES[a - A_PAYHOUSE]
        if a < A_DISCARD:
            return "pay hotel from " + COLOR_NAMES[a - A_PAYHOTEL]
        if a < A_PLHOUSE:
            return "discard " + KIND_NAMES[a - A_DISCARD]
        if a < A_PLHOTEL:
            return "place loose house on " + COLOR_NAMES[a - A_PLHOUSE]
        if a < A_PAYLHOUSE:
            return "place loose hotel on " + COLOR_NAMES[a - A_PLHOTEL]
        if a == A_PAYLHOUSE:
            return "pay loose house"
        if a == A_PAYLHOTEL:
            return "pay loose hotel"
        bld = ("house", "hotel")
        if a < A_FORCEDL:
            return "sly_deal opp%d loose %s" % ((a - A_SLYL) // 2, bld[(a - A_SLYL) % 2])
        if a < V6_ACTIONS:
            return "forced_deal opp%d take loose %s" % ((a - A_FORCEDL) // 2, bld[(a - A_FORCEDL) % 2])
        if a < A_PAYSLOTB:
            return "move second-pile %s -> %s" % (sl((a - A_MOVEB) // 10), COLOR_NAMES[(a - A_MOVEB) % 10])
        if a < A_PAYHOUSEB:
            return "pay second-pile " + sl(a - A_PAYSLOTB)
        if a < A_PAYHOTELB:
            return "pay house from second-pile " + COLOR_NAMES[a - A_PAYHOUSEB]
        if a < A_HOUSEB:
            return "pay hotel from second-pile " + COLOR_NAMES[a - A_PAYHOTELB]
        if a < A_HOTELB:
            return "house on second-pile " + COLOR_NAMES[a - A_HOUSEB]
        if a < A_PLHOUSEB:
            return "hotel on second-pile " + COLOR_NAMES[a - A_HOTELB]
        if a < A_PLHOTELB:
            return "place loose house on second-pile " + COLOR_NAMES[a - A_PLHOUSEB]
        if a < A_DEALBB:
            return "place loose hotel on second-pile " + COLOR_NAMES[a - A_PLHOTELB]
        if a < A_SWAP:
            return "deal_breaker opp%d second-pile %s" % ((a - A_DEALBB) // 10, COLOR_NAMES[(a - A_DEALBB) % 10])
        if a < A_MOVE_HOUSE:
            c, ja, jb = SWAPS[a - A_SWAP]
            kn = lambda j: "plain" if j == 0 else KIND_NAMES[15 + j]
            return "swap %s: %s to second pile, %s to complete pile" % (COLOR_NAMES[c], kn(ja), kn(jb))
        if a < A_MOVE_HOTEL:
            c1, c2 = MOVE_BLDG_PAIRS[a - A_MOVE_HOUSE]
            return "move house %s -> %s" % (COLOR_NAMES[c1], COLOR_NAMES[c2])
        if a < A_LAY_HOMELESS:
            c1, c2 = MOVE_BLDG_PAIRS[a - A_MOVE_HOTEL]
            return "move hotel %s -> %s" % (COLOR_NAMES[c1], COLOR_NAMES[c2])
        if a == A_LAY_HOMELESS:
            return "lay wild:any homeless"
        if a < A_RELEASE_WANY:
            return "attach homeless wild:any -> %s" % COLOR_NAMES[a - A_ATTACH_HOMELESS]
        if a < A_SLY_HOMELESS:
            return "release wild:any from %s -> homeless" % COLOR_NAMES[a - A_RELEASE_WANY]
        if a < A_FORCED_HOMELESS:
            return "sly opp%d homeless wild:any" % (a - A_SLY_HOMELESS)
        if a < A_GIVE_HOMELESS:
            return "forced opp%d homeless wild:any" % (a - A_FORCED_HOMELESS)
        return "give homeless wild:any"

    def _pile_str(self, p, col):
        c = col % 10
        tot = self.pile_total(p, col)
        return "%d/%d%s%s%s" % (tot, SIZE[c], " complete" if self.pile_complete(p, col) else "",
                                " +house" if self.house[p][col] else "", " +hotel" if self.hotel[p][col] else "")

    def __str__(self):
        cnt = lambda arr: ", ".join("%s x%d" % (KIND_NAMES[k], n) for k, n in enumerate(arr) if n) or "-"
        lines = ["turn %d  player %d's turn  phase=%s  to_act=%d  plays=%d  deck=%d play_pile=%d" % (
            self.turn_count, self.turn, PHASE_NAMES[self.phase], self.to_act, self.plays, len(self.deck), self.n_disc)]
        for p in range(self.n):
            props = []
            for c in range(10):
                if self.total(p, c):
                    text = "%s %s" % (COLOR_NAMES[c], self._pile_str(p, c))
                    if self.pile_total(p, c + 10):
                        text += " | second pile " + self._pile_str(p, c + 10)
                    props.append(text)
            lo = self.loose[p]
            if self.playmdeal_classic:
                loose = " | homeless wild:any x%d" % lo[0] if lo[0] else ""
            else:
                loose = " | loose: house x%d, hotel x%d" % (lo[0], lo[1]) if lo[0] or lo[1] else ""
            lines.append("P%d hand: %s | bank: %s | table: %s%s" % (p, cnt(self.hand[p]), cnt(self.bank[p]),
                                                                    "; ".join(props) or "-", loose))
        return "\n".join(lines)
