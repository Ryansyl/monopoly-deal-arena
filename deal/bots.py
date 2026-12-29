"""Engine-parameterized reference bots for Monopoly Deal (engine_v61 / engine_v62 compatible).

Provides:
  - random_bot(g, la, rng): uniform random legal action.
  - rule_bot_v1(g, la, rng): v6.1/v6.2-safe baseline (also aliased as `rule_bot`).
  - rule_bot_v2(g, la, rng): upgraded non-ML benchmark incorporating audit fixes + LLM playthrough insights:
      * Smart Just Say No threat gating (no JSN spam on cheap cash-covered bills)
      * Exact subset-sum bank payment (avoids large-bill overpayment) + strict fallback hierarchy
      * Pile-aware Sly / Forced Deal / Deal Breaker targeting (plain-card & own-complete checks, leader-first)
      * Wild-card rent-inflation lookahead (move wild -> charge rent -> restore within rearrangement cap)
      * Defensive wild parking & v6.1 swap_spares protection + pile-B building value check
      * Dead-card banking, 5-card empty-hand draw tempo, and utility-based discard ranking
"""
import importlib
import os
import random
import sys
import time


def _eng(g):
    """Resolve the engine module from a Deal instance so bots work identically on v6.1 and v6.2."""
    return sys.modules[type(g).__module__]


def _default_engine():
    key = os.environ.get("DEAL_ENGINE", "v62").strip().lower()
    mod_name = {"v5": "engine_v5", "v6": "engine_v6", "v61": "engine_v61", "v62": "engine_v62"}.get(key, "engine_v62")
    return importlib.import_module(mod_name)


def _tab_slot(g, p, pile, s):
    if hasattr(g, "tab_a"):
        return g.tab_b[p][s] if pile else g.tab_a[p][s]
    return g.tab[p][pile * 90 + s]


def _plain_a(g, p, c):
    if hasattr(g, "tab_a"):
        return g.tab_a[p][c * 9]
    return g.tab[p][c * 9]


def _bank_total(g, E, p):
    b = g.bank[p]
    val = E.VALUE
    tot = 0
    for k in range(E.N_KINDS):
        if b[k]:
            tot += b[k] * val[k]
    return tot


def _payable_total(g, E, p):
    tot = _bank_total(g, E, p)
    tot += 3 * (sum(g.house[p]) + g.loose[p][0]) + 4 * (sum(g.hotel[p]) + g.loose[p][1])
    sv = E.SLOT_VAL
    if hasattr(g, "tab_a"):
        ta, tb = g.tab_a[p], g.tab_b[p]
        for s in E.PAY_SLOTS:
            c = ta[s] + tb[s]
            if c:
                tot += c * sv[s]
    else:
        t = g.tab[p]
        for s in E.PAY_SLOTS:
            c = t[s] + t[s + 90]
            if c:
                tot += c * sv[s]
    return tot


def _pile_rent_if(g, E, p, c, delta_cards, delta_non_any, add_plain=0):
    """Estimate pile-A rent of colour c after a hypothetical card addition/removal."""
    tot = g.pile_total(p, c) + delta_cards
    if tot <= 0:
        return 0
    any_w = _tab_slot(g, p, 0, c * 9 + 1)
    non_any = (tot - any_w) + delta_non_any
    if non_any < 1:
        return 0
    sz = E.SIZE[c]
    if tot >= sz:
        r = E.RENT[c][sz - 1]
        if _plain_a(g, p, c) + add_plain >= g.min_plain:
            r += 3 * g.house[p][c] + 4 * g.hotel[p][c]
        return r
    return E.RENT[c][tot - 1]


def random_bot(g, la, rng):
    return rng.choice(la)


def rule_bot_v1(g, la, rng):
    """v6.1/v6.2-safe baseline (mirrors llm/bots_v61.py)."""
    E = _eng(g)
    p = g.to_act
    best, best_score = la[0], -1e9
    for a in la:
        if a == E.A_END:
            s = 0.0
        elif a < E.A_PROP:
            k = a - E.A_BANK
            s = 20 + E.VALUE[k] if k < 6 else -5
        elif a < E.A_MOVE:
            c = (a - E.A_PROP) // 9
            have = g.total(p, c)
            if have >= E.SIZE[c]:
                s = 1.0
            else:
                s = 60 + 25 * (have + 1) / E.SIZE[c] + (30 if have + 1 == E.SIZE[c] else 0)
        elif a < E.A_PASSGO or E.A_MOVEB <= a < E.A_PAYSLOTB:
            sl, c2 = divmod(a - (E.A_MOVE if a < E.A_PASSGO else E.A_MOVEB), 10)
            c = sl // 9
            from_b = a >= E.A_MOVEB
            gain = (g.pile_total(p, c2) + 1 == E.SIZE[c2] and _plain_a(g, p, c2) >= g.min_plain
                    and (from_b or not g.complete(p, c)))
            s = 90 if gain else -10
        elif a == E.A_PASSGO:
            s = 70
        elif a < E.A_DEBT or E.A_HOUSEB <= a < E.A_PLHOUSEB:
            s = 40
        elif E.A_PLHOUSE <= a < E.A_PAYLHOUSE or E.A_PLHOUSEB <= a < E.A_DEALBB:
            s = 85
        elif a < E.A_BDAY:
            s = 45
        elif a == E.A_BDAY:
            s = 44
        elif a < E.A_FORCED:
            c = ((a - E.A_SLY) % 90) // 9
            s = 75 + (40 if g.total(p, c) + 1 >= E.SIZE[c] else 0)
        elif E.A_SLYL <= a < E.A_FORCEDL:
            s = 72
        elif a < E.A_GIVE:
            c = ((a - E.A_FORCED) % 90) // 9
            s = 10 + (60 if g.total(p, c) + 1 >= E.SIZE[c] else 0)
        elif E.A_FORCEDL <= a < E.V6_ACTIONS:
            s = 5
        elif a < E.A_DEALB:
            c = (a - E.A_GIVE) // 9
            s = -g.total(p, c) / E.SIZE[c]
        elif a < E.A_RENT2 or E.A_DEALBB <= a < E.A_SWAP:
            s = 200
        elif a < E.A_RENTANY:
            x, d = divmod(a - E.A_RENT2, 3)
            amt = g.rent(p, E.RENT2[34 + x // 2][x % 2]) << d
            s = 30 + 4 * amt if amt >= 2 else -1
        elif a < E.A_JSN:
            x, d = divmod(a - E.A_RENTANY, 3)
            amt = g.rent(p, x // 4) << d
            s = 28 + 4 * amt if amt >= 3 else -1
        elif a == E.A_JSN:
            s = 1.0
        elif a == E.A_ACCEPT:
            s = 0.0
        elif a < E.A_PAYSLOT:
            v = E.VALUE[a - E.A_PAYBANK]
            s = 100 - abs(v - g.owed) - (0 if v >= g.owed else 20)
        elif a < E.A_PAYHOUSE:
            c = (a - E.A_PAYSLOT) // 9
            s = 20 - 10 * g.total(p, c) / E.SIZE[c]
        elif E.A_PAYSLOTB <= a < E.A_PAYHOUSEB:
            s = 25
        elif a < E.A_DISCARD or E.A_PAYHOUSEB <= a < E.A_HOUSEB or E.A_PAYLHOUSE <= a < E.A_SLYL:
            s = 30
        elif a < E.A_PLHOUSE:
            k = a - E.A_DISCARD
            s = -E.VALUE[k] - (10 if 6 <= k < 24 else 0)
        else:
            s = -20
        s += rng.random() * 0.01
        if s > best_score:
            best, best_score = a, s
    return best


rule_bot = rule_bot_v1


def _best_bank_pay_kinds(g, E, p, owed):
    """Return set of bank card kinds belonging to a minimal-overpay subset covering `owed`.

    Returns None if total bank < owed (caller should pay largest bank cards first).
    """
    b = g.bank[p]
    val = E.VALUE
    items = []  # (value, is_money, kind)
    total = 0
    for k in range(E.N_KINDS):
        cnt = b[k]
        if cnt:
            v = val[k]
            total += cnt * v
            cap = min(cnt, (owed + v - 1) // v)
            is_m = 1 if k < 6 else 0
            for _ in range(cap):
                items.append((v, is_m, k))
    if total < owed:
        return None
    lim = owed + 10
    if len(items) > 18:
        items.sort(key=lambda x: (-x[0], x[1]))
        items = items[:18]
    dp = {0: (0, 0)}
    best_sum = 10**9
    best_pen = 10**9
    best_mask = 0
    for idx, (v, is_m, k) in enumerate(items):
        bit = 1 << idx
        card_pen = (5 - min(v, 4)) if is_m else 0
        nxt = {}
        for s, (pen, mask) in dp.items():
            ns = s + v
            npen = pen + card_pen
            if ns >= owed:
                if ns < best_sum or (ns == best_sum and npen < best_pen):
                    best_sum = ns
                    best_pen = npen
                    best_mask = mask | bit
            elif ns < best_sum and ns <= lim:
                prev = dp.get(ns)
                if prev is None or npen < prev[0]:
                    prev2 = nxt.get(ns)
                    if prev2 is None or npen < prev2[0]:
                        nxt[ns] = (npen, mask | bit)
        if nxt:
            dp.update(nxt)
    if best_mask == 0:
        return None
    chosen = set()
    for idx, (v, is_m, k) in enumerate(items):
        if best_mask & (1 << idx):
            chosen.add(k)
    return chosen


def rule_bot_v2(g, la, rng):
    """Upgraded v6.1/v6.2 rule-based benchmark bot."""
    if len(la) == 1:
        return la[0]
    E = _eng(g)
    p = g.to_act
    n = g.n
    ph = g.phase
    hand = g.hand[p]

    # ---- RESPOND phase: smart Just Say No threat gating ----
    if ph == E.RESPOND:
        if E.A_JSN not in la:
            return E.A_ACCEPT
        ptype = g.ptype
        actor = g.actor
        pt = g.pt
        jsn_n = g.jsn_n
        actor_sets = g.sets(actor)
        my_sets = g.sets(p)
        use_jsn = False
        if p == pt and jsn_n % 2 == 0:
            if ptype == E.DEALB_T:
                use_jsn = True
            elif ptype in (E.SLY_T, E.FORCED_T):
                arg = g.parg
                loose_arg = getattr(E, "LOOSE_ARG", 90)
                s_take = arg[0] if ptype == E.FORCED_T else arg
                if s_take >= loose_arg:
                    bld = s_take - loose_arg
                    use_jsn = (bld == 1 and my_sets >= 1) or actor_sets >= 2
                else:
                    c, j = s_take // 9, s_take % 9
                    actor_completes = (not g.complete(actor, c) and g.pile_total(actor, c) + 1 >= E.SIZE[c]
                                       and (_plain_a(g, actor, c) >= g.min_plain or j == 0))
                    if ptype == E.FORCED_T:
                        use_jsn = (j == 1 or (actor_completes and actor_sets >= 2)
                                   or (actor_completes and my_sets >= 1)
                                   or (not g.complete(p, c) and g.pile_total(p, c) == E.SIZE[c] - 1 and E.SIZE[c] <= 3))
                    else:
                        use_jsn = (j == 1 or actor_completes
                                   or (not g.complete(p, c) and g.pile_total(p, c) == E.SIZE[c] - 1))
            elif ptype == E.MONEY_T:
                owed = g.parg if isinstance(g.parg, int) else 0
                my_bank = _bank_total(g, E, p)
                if owed >= 8:
                    use_jsn = True
                elif owed > my_bank:
                    shortfall = owed - my_bank
                    cushion = 3 * g.loose[p][0] + 4 * g.loose[p][1]
                    for c in range(10):
                        if g.pile_total(p, 10 + c) > 0:
                            cushion += 2 * g.pile_total(p, 10 + c)
                    if shortfall > cushion and (my_sets >= 1 or owed >= 5 or actor_sets >= 2):
                        use_jsn = True
                    elif shortfall > cushion and owed >= 4 and my_bank == 0:
                        near = sum(1 for c in range(10) if not g.complete(p, c) and g.pile_total(p, c) >= E.SIZE[c] - 1)
                        if near >= 1:
                            use_jsn = True
        elif p == actor and jsn_n % 2 == 1:
            if ptype == E.DEALB_T:
                c = g.parg % 10
                if my_sets >= 2 and not g.complete(p, c):
                    use_jsn = True
                elif g.sets(pt) >= 2:
                    use_jsn = True
                elif not g.complete(p, c) and hand[E.JSN] >= 2:
                    use_jsn = True
            elif ptype in (E.SLY_T, E.FORCED_T):
                arg = g.parg
                loose_arg = getattr(E, "LOOSE_ARG", 90)
                s_take = arg[0] if ptype == E.FORCED_T else arg
                if s_take < loose_arg:
                    c, j = s_take // 9, s_take % 9
                    if (my_sets >= 2 and not g.complete(p, c) and g.pile_total(p, c) + 1 >= E.SIZE[c]
                            and (_plain_a(g, p, c) >= g.min_plain or j == 0)):
                        use_jsn = True
            elif ptype == E.MONEY_T:
                owed = g.parg if isinstance(g.parg, int) else 0
                if owed >= 10 or (owed >= 6 and g.sets(pt) >= 2 and _bank_total(g, E, pt) < owed):
                    use_jsn = True
        return E.A_JSN if use_jsn else E.A_ACCEPT

    # ---- PAY phase: exact subset-sum bank + strict fallback hierarchy ----
    if ph == E.PAY:
        owed = g.owed
        payee = g.actor
        payee_sets = g.sets(payee)
        opt_bank = _best_bank_pay_kinds(g, E, p, owed)
        best, best_score = la[0], -1e9
        for a in la:
            if a < E.A_PAYSLOT:
                k = a - E.A_PAYBANK
                v = E.VALUE[k]
                if opt_bank is not None:
                    if k in opt_bank:
                        s = 200.0 + (2.0 if k >= 6 else 0.0) + 0.1 * v
                    else:
                        s = 120.0 - abs(v - owed)
                else:
                    s = 180.0 + v + (1.0 if k >= 6 else 0.0)
            elif a == E.A_PAYLHOUSE or a == E.A_PAYLHOTEL:
                v = 3 if a == E.A_PAYLHOUSE else 4
                s = 90.0 - abs(v - owed) * 0.5 + (2.0 if a == E.A_PAYLHOUSE else 0.0)
            elif E.A_PAYSLOTB <= a < E.A_PAYHOUSEB:
                sl = a - E.A_PAYSLOTB
                c, j = sl // 9, sl % 9
                v = E.SLOT_VAL[sl]
                payee_comp = (not g.complete(payee, c) and g.pile_total(payee, c) + 1 >= E.SIZE[c]
                              and (_plain_a(g, payee, c) >= g.min_plain or j == 0))
                s = 70.0 - 0.5 * v - (12.0 if j > 0 else 0.0)
                if payee_comp:
                    s -= 90.0 if payee_sets >= 2 else 35.0
                if g.pile_complete(p, 10 + c):
                    s -= 15.0
            elif E.A_PAYHOUSEB <= a < E.A_HOUSEB:
                s = 55.0
            elif a < E.A_PAYHOUSE:
                sl = a - E.A_PAYSLOT
                c, j = sl // 9, sl % 9
                v = E.SLOT_VAL[sl]
                comp = g.complete(p, c)
                payee_comp = (not g.complete(payee, c) and g.pile_total(payee, c) + 1 >= E.SIZE[c]
                              and (_plain_a(g, payee, c) >= g.min_plain or j == 0))
                if comp:
                    refills = (g.pile_total(p, 10 + c) > 0
                               and (_plain_a(g, p, c) - (1 if j == 0 else 0) + _tab_slot(g, p, 1, c * 9) >= g.min_plain))
                    s = 50.0 if refills else (-40.0 - 10.0 * (g.house[p][c] + g.hotel[p][c]))
                else:
                    prog = g.pile_total(p, c) / E.SIZE[c]
                    s = 40.0 - 25.0 * prog - (10.0 if j > 0 else 0.0) - 0.5 * v
                if payee_comp:
                    s -= 100.0 if payee_sets >= 2 else 35.0
            else:
                c = a - (E.A_PAYHOUSE if a < E.A_PAYHOTEL else E.A_PAYHOTEL)
                makes_loose = (a < E.A_PAYHOTEL and g.hotel[p][c])
                s = 22.0 - (12.0 if makes_loose else 0.0)
            s += rng.random() * 0.01
            if s > best_score:
                best, best_score = a, s
        return best

    # ---- GIVE phase (Forced Deal) ----
    if ph == E.GIVE:
        tgt = g.f_target[0]
        tgt_sets = g.sets(tgt)
        best, best_score = la[0], -1e9
        for a in la:
            sl = a - E.A_GIVE
            c, j = sl // 9, sl % 9
            is_spare = (g.free_pile(p, c) == 1)
            tgt_comp = (not g.complete(tgt, c) and g.pile_total(tgt, c) + 1 >= E.SIZE[c]
                        and (_plain_a(g, tgt, c) >= g.min_plain or j == 0))
            if is_spare:
                s = 50.0 - (25.0 if j == 1 else (10.0 if j > 0 else 0.0))
            else:
                prog = g.pile_total(p, c) / E.SIZE[c]
                s = 10.0 - 25.0 * prog - (35.0 if j == 1 else (12.0 if j > 0 else 0.0)) - 0.5 * E.SLOT_VAL[sl]
            if tgt_comp:
                s -= 120.0 if tgt_sets >= 2 else 45.0
            s += rng.random() * 0.01
            if s > best_score:
                best, best_score = a, s
        return best

    # ---- DISCARD phase ----
    if ph == E.DISCARD:
        my_sets = g.sets(p)
        best, best_score = la[0], -1e9
        for a in la:
            k = a - E.A_DISCARD
            if k < 6:
                s = 30.0 - 2.5 * E.VALUE[k]
            elif k < 16:
                c = k - 6
                if g.complete(p, c):
                    s = 35.0
                else:
                    have = g.pile_total(p, c)
                    if have + 1 == E.SIZE[c]:
                        s = -40.0
                    else:
                        s = 12.0 - 15.0 * (have / E.SIZE[c]) - (4.0 if E.SIZE[c] == 2 else 0.0)
            elif k == 16:
                s = -80.0
            elif k < 24:
                cs = E.WCOL[k]
                completes = any(not g.complete(p, c) and g.pile_total(p, c) + 1 == E.SIZE[c]
                                and _plain_a(g, p, c) >= g.min_plain for c in cs)
                s = -55.0 if completes else -25.0
            elif k == E.PASS_GO:
                s = -45.0
            elif k == E.DEAL_BREAKER:
                s = -75.0
            elif k == E.JSN:
                s = -70.0
            elif k == E.SLY:
                s = -35.0
            elif k == E.FORCED:
                s = -5.0
            elif k == E.DEBT:
                s = -10.0
            elif k == E.BIRTHDAY:
                s = 5.0
            elif k == E.HOUSE:
                s = -8.0 if my_sets >= 1 else 22.0
            elif k == E.HOTEL:
                has_h = any(g.house[p][c] and not g.hotel[p][c] for c in range(8))
                s = -10.0 if has_h else 26.0
            elif k == E.DOUBLE:
                has_rent = any(hand[rk] for rk in range(34, 40))
                s = 0.0 if has_rent else 28.0
            elif k < 39:
                c0, c1 = E.RENT2[k]
                mr = max(g.rent(p, c0), g.rent(p, c1))
                s = 28.0 if mr == 0 else (18.0 - 3.0 * mr)
            else:
                mr = max(g.rent(p, c) for c in range(10))
                s = 10.0 - 2.0 * mr
            s += rng.random() * 0.01
            if s > best_score:
                best, best_score = a, s
        return best

    # ---- PLAY phase ----
    my_sets = g.sets(p)
    my_bank = _bank_total(g, E, p)
    hand_size = sum(hand)
    can_empty_hand = (hand_size <= g.plays)

    opp_sets = [g.sets(q) for q in range(n)]
    opp_bank = [_bank_total(g, E, q) for q in range(n)]
    opp_pay = [_payable_total(g, E, q) for q in range(n)]
    max_opp_sets = max(opp_sets[q] for q in range(n) if q != p)
    total_opp_pay = sum(opp_pay[q] for q in range(n) if q != p)

    my_rent = [g.rent(p, c) for c in range(10)]
    rent_colours = [False] * 10
    has_any_rent = hand[39] > 0
    for rk in range(34, 39):
        if hand[rk]:
            c0, c1 = E.RENT2[rk]
            rent_colours[c0] = True
            rent_colours[c1] = True
    cur_best_rent2 = 0
    for rk in range(34, 39):
        if hand[rk]:
            c0, c1 = E.RENT2[rk]
            cur_best_rent2 = max(cur_best_rent2, my_rent[c0], my_rent[c1])
    cur_best_rent_any = max(my_rent) if has_any_rent else 0
    has_rent_card = (cur_best_rent2 > 0 or has_any_rent or any(hand[rk] for rk in range(34, 39)))

    best_give_quality = -1e9
    for c in range(10):
        fp = g.free_pile(p, c)
        if fp is not None:
            for j in range(9):
                if _tab_slot(g, p, fp, c * 9 + j):
                    q = (30.0 if fp == 1 else (0.0 - 20.0 * g.pile_total(p, c) / E.SIZE[c])) - (
                        30.0 if j == 1 else (10.0 if j > 0 else 0.0))
                    if q > best_give_quality:
                        best_give_quality = q

    lethal_colours = set()
    need_sets = 3 - my_sets
    if 1 <= need_sets <= g.plays and g.plays >= 2:
        cand = []
        for c in range(10):
            if g.complete(p, c):
                continue
            need = E.SIZE[c] - g.pile_total(p, c)
            if need <= 0 or need > g.plays:
                continue
            plain_have = _plain_a(g, p, c)
            plain_hand = hand[E.PROP0 + c]
            if plain_have + plain_hand < g.min_plain:
                continue
            w_hand = hand[E.W_ANY]
            for wk in range(17, 24):
                if hand[wk] and c in E.WCOL[wk]:
                    w_hand += hand[wk]
            if plain_hand + w_hand >= need:
                cand.append((need, c))
        cand.sort()
        if len(cand) >= need_sets and sum(x[0] for x in cand[:need_sets]) <= g.plays:
            if need_sets == 1:
                lethal_colours.add(cand[0][1])
            else:
                rem_plays = g.plays
                rem_any = hand[E.W_ANY]
                rem_dual = {wk: hand[wk] for wk in range(17, 24)}
                picked = []
                for need, c in cand:
                    if len(picked) == need_sets or need > rem_plays:
                        break
                    use_p = min(need, hand[E.PROP0 + c])
                    if _plain_a(g, p, c) + use_p < g.min_plain:
                        continue
                    left = need - use_p
                    used_d = []
                    for wk in range(17, 24):
                        if left > 0 and rem_dual[wk] > 0 and c in E.WCOL[wk]:
                            take = min(left, rem_dual[wk])
                            rem_dual[wk] -= take
                            used_d.append((wk, take))
                            left -= take
                    if left > 0 and rem_any >= left:
                        rem_any -= left
                        left = 0
                    if left == 0:
                        rem_plays -= need
                        picked.append(c)
                    else:
                        for wk, take in used_d:
                            rem_dual[wk] += take
                if len(picked) == need_sets:
                    lethal_colours.update(picked)

    db_seen = g.disc[E.DEAL_BREAKER] + sum(g.bank[q][E.DEAL_BREAKER] for q in range(n)) + hand[E.DEAL_BREAKER]
    db_live = db_seen < 2
    have_jsn = hand[E.JSN] > 0

    best, best_score = la[0], -1e9
    for a in la:
        if a == E.A_END:
            s = 0.0
        elif a < E.A_PROP:
            k = a - E.A_BANK
            v = E.VALUE[k]
            if k < 6:
                buf_bonus = 35.0 if my_bank < 5 else (18.0 if my_bank < 10 else 4.0)
                s = 28.0 + buf_bonus + 1.5 * v + (35.0 if can_empty_hand else 0.0)
            else:
                dead = False
                if k == E.HOTEL:
                    dead = not any(g.house[p][c] and not g.hotel[p][c] for c in range(8))
                elif k == E.HOUSE:
                    dead = (my_sets == 0) or (my_bank < 4 and not any(rent_colours[c] and g.complete(p, c) for c in range(8)))
                elif k == E.DOUBLE:
                    dead = not any(hand[rk] for rk in range(34, 40))
                elif 34 <= k < 39:
                    c0, c1 = E.RENT2[k]
                    dead = (g.total(p, c0) == 0 and g.total(p, c1) == 0)
                elif k == E.FORCED:
                    dead = (best_give_quality < -15.0)
                elif k == E.BIRTHDAY:
                    dead = (total_opp_pay == 0)
                elif k == E.DEBT:
                    dead = (total_opp_pay == 0)
                if dead:
                    s = 25.0 + 3.0 * v + (20.0 if my_bank < 8 else 0.0) + (35.0 if can_empty_hand else 0.0)
                elif can_empty_hand and k not in (E.DEAL_BREAKER, E.JSN, E.PASS_GO, E.SLY):
                    s = 40.0 + 2.0 * v
                elif my_bank == 0 and k in (E.HOTEL, E.HOUSE, E.FORCED) and my_sets == 0:
                    s = 18.0 + 2.0 * v
                else:
                    s = -12.0
        elif a < E.A_MOVE:
            sl = a - E.A_PROP
            c, j = sl // 9, sl % 9
            comp = g.complete(p, c)
            have = g.pile_total(p, c)
            sz = E.SIZE[c]
            completes_now = (not comp and have + 1 >= sz and (_plain_a(g, p, c) >= g.min_plain or j == 0))
            if completes_now and my_sets >= 2:
                s = 950.0
            elif c in lethal_colours and not comp:
                s = 650.0 + (20.0 if j == 0 else 0.0) + 10.0 * (have / sz)
            elif comp:
                s = 12.0 if can_empty_hand else (2.0 if j == 0 else -4.0)
            elif completes_now:
                s = 115.0 + 3.0 * E.RENT[c][sz - 1]
                if my_bank < 3 and db_live and not have_jsn and my_sets == 0 and max_opp_sets == 0:
                    s -= 20.0
            else:
                prog = (have + 1) / sz
                s = 58.0 + 32.0 * prog + (8.0 if sz == 2 else 0.0)
                if j == 1 and have == 0:
                    s -= 35.0
                elif j > 0 and have == 0:
                    s -= 12.0
                if j == 0 and _plain_a(g, p, c) == 0 and have > 0:
                    s += 15.0
                if rent_colours[c] and (have > 0 or j != 1):
                    s += 10.0
        elif a < E.A_PASSGO or E.A_MOVEB <= a < E.A_PAYSLOTB:
            from_b = a >= E.A_MOVEB
            sl, c2 = divmod(a - (E.A_MOVE if not from_b else E.A_MOVEB), 10)
            c, j = sl // 9, sl % 9
            comp_from = g.complete(p, c)
            comp_to = g.complete(p, c2)
            breaks_from = False
            if not from_b and comp_from:
                rem_a = g.pile_total(p, c) - 1
                refill = g.pile_total(p, 10 + c) > 0
                breaks_from = (rem_a < E.SIZE[c] and not refill)
            completes_to = (not comp_to and g.pile_total(p, c2) + 1 >= E.SIZE[c2] and _plain_a(g, p, c2) >= g.min_plain)
            if completes_to and not breaks_from:
                s = 980.0 if my_sets >= 2 else 155.0
            elif completes_to and breaks_from:
                if (not g.house[p][c] and not g.hotel[p][c]
                        and (rent_colours[c2] or has_any_rent) and E.RENT[c2][-1] > E.RENT[c][-1]):
                    s = 65.0
                else:
                    s = -25.0
            elif not breaks_from and from_b and not comp_to and g.pile_total(p, c2) > 0:
                s = 45.0 + 15.0 * (g.pile_total(p, c2) / E.SIZE[c2])
            elif (has_rent_card and g.plays >= 1 and total_opp_pay >= 3
                  and (not breaks_from or (g.wild_left >= 2 and not g.house[p][c] and not g.hotel[p][c]))):
                can_charge_c2 = rent_colours[c2] or has_any_rent
                if can_charge_c2 and not comp_to:
                    new_r = _pile_rent_if(g, E, p, c2, 1, 0 if j == 1 else 1)
                    base_best = cur_best_rent_any if (has_any_rent and not rent_colours[c2]) else max(cur_best_rent2, cur_best_rent_any)
                    if new_r >= max(4, base_best + 2):
                        s = 120.0 + 5.0 * (new_r - base_best)
                    else:
                        s = -18.0
                else:
                    s = -18.0
            elif not breaks_from and not comp_from and comp_to and j == 1 and g.pile_total(p, c) == 1:
                s = -15.0
            else:
                s = -20.0
        elif a == E.A_PASSGO:
            s = 88.0 + (15.0 if hand_size <= 3 else 0.0) + (12.0 if my_sets >= 2 else 0.0)
        elif a < E.A_DEBT or E.A_HOUSEB <= a < E.A_PLHOUSEB:
            is_b = (a >= E.A_HOUSEB)
            is_hotel = (E.A_HOTEL <= a < E.A_DEBT) or (a >= E.A_HOTELB)
            c = a - (E.A_HOTELB if (is_b and is_hotel) else (E.A_HOUSEB if is_b else (E.A_HOTEL if is_hotel else E.A_HOUSE)))
            bonus = 4 if is_hotel else 3
            if is_b:
                gain = (g._pile_rent(p, 10 + c) + bonus) - my_rent[c]
                s = (45.0 + 4.0 * gain) if gain > 0 else -15.0
            else:
                has_match_rent = rent_colours[c] or has_any_rent
                s = 58.0 if has_match_rent else (22.0 if my_bank >= 6 else 12.0)
        elif E.A_PLHOUSE <= a < E.A_PAYLHOUSE or E.A_PLHOUSEB <= a < E.A_DEALBB:
            is_b = (a >= E.A_PLHOUSEB)
            is_hotel = (E.A_PLHOTEL <= a < E.A_PAYLHOUSE) or (a >= E.A_PLHOTELB)
            c = a - (E.A_PLHOTELB if (is_b and is_hotel) else (E.A_PLHOUSEB if is_b else (E.A_PLHOTEL if is_hotel else E.A_PLHOUSE)))
            if is_b:
                bonus = 4 if is_hotel else 3
                gain = (g._pile_rent(p, 10 + c) + bonus) - my_rent[c]
                s = 92.0 if gain > 0 else 5.0
            else:
                s = 120.0 + (15.0 if (rent_colours[c] or has_any_rent) else 0.0)
        elif a < E.A_BDAY:
            t = g.opp(a - E.A_DEBT)
            exp = min(5, opp_pay[t])
            if exp == 0:
                s = -10.0
            else:
                forces_prop = 14.0 if opp_bank[t] < 5 else 0.0
                s = 32.0 + 7.0 * exp + forces_prop + 8.0 * opp_sets[t]
        elif a == E.A_BDAY:
            exp = sum(min(2, opp_pay[q]) for q in range(n) if q != p)
            if exp == 0:
                s = -10.0
            else:
                prop_hits = sum(1 for q in range(n) if q != p and opp_pay[q] > 0 and opp_bank[q] < 2)
                s = 30.0 + 6.5 * exp + 9.0 * prop_hits
        elif a < E.A_FORCED:
            r, sl = divmod(a - E.A_SLY, 90)
            t = g.opp(r)
            c, j = sl // 9, sl % 9
            completes = (not g.complete(p, c) and g.pile_total(p, c) + 1 >= E.SIZE[c]
                         and (_plain_a(g, p, c) >= g.min_plain or j == 0))
            if completes and my_sets >= 2:
                s = 880.0
            elif completes:
                s = 145.0 + 10.0 * opp_sets[t] + 2.0 * E.RENT[c][-1]
            else:
                my_have = 0 if g.complete(p, c) else g.pile_total(p, c)
                opp_near = 18.0 if (not g.complete(t, c) and g.pile_total(t, c) >= E.SIZE[c] - 1) else 0.0
                wild_val = 45.0 if j == 1 else (18.0 if j > 0 else 0.0)
                s = 68.0 + 18.0 * (my_have / E.SIZE[c]) + wild_val + opp_near + 10.0 * opp_sets[t]
                if g.complete(p, c) and j == 0:
                    s -= 25.0
        elif E.A_SLYL <= a < E.A_FORCEDL:
            r, bld = divmod(a - E.A_SLYL, 2)
            t = g.opp(r)
            s = 62.0 + (12.0 if bld == 1 else 0.0) + (15.0 if my_sets >= 1 else 0.0) + 6.0 * opp_sets[t]
        elif a < E.A_GIVE:
            r, sl = divmod(a - E.A_FORCED, 90)
            t = g.opp(r)
            c, j = sl // 9, sl % 9
            completes = (not g.complete(p, c) and g.pile_total(p, c) + 1 >= E.SIZE[c]
                         and (_plain_a(g, p, c) >= g.min_plain or j == 0))
            if completes and my_sets >= 2:
                s = 860.0
            elif completes:
                s = 135.0 + 0.5 * best_give_quality + 8.0 * opp_sets[t]
            else:
                my_have = 0 if g.complete(p, c) else g.pile_total(p, c)
                opp_near = 15.0 if (not g.complete(t, c) and g.pile_total(t, c) >= E.SIZE[c] - 1) else 0.0
                wild_val = 38.0 if j == 1 else (14.0 if j > 0 else 0.0)
                s = 22.0 + 25.0 * (my_have / E.SIZE[c]) + wild_val + opp_near + 0.8 * best_give_quality + 6.0 * opp_sets[t]
                if g.complete(p, c) and j == 0:
                    s -= 35.0
        elif E.A_FORCEDL <= a < E.V6_ACTIONS:
            r, bld = divmod(a - E.A_FORCEDL, 2)
            s = 18.0 + (12.0 if bld == 1 else 0.0) + 0.8 * best_give_quality
        elif a < E.A_RENT2 or E.A_DEALBB <= a < E.A_SWAP:
            is_b = (a >= E.A_DEALBB)
            r, c = divmod(a - (E.A_DEALBB if is_b else E.A_DEALB), 10)
            t = g.opp(r)
            col = 10 + c if is_b else c
            already_own = g.complete(p, c)
            bld_val = 15.0 * g.house[t][col] + 20.0 * g.hotel[t][col]
            if not already_own and my_sets >= 2:
                s = 900.0 + 20.0 * opp_sets[t]
            elif not already_own:
                s = 230.0 + 35.0 * opp_sets[t] + bld_val + 3.0 * E.RENT[c][-1]
            elif opp_sets[t] >= 2:
                s = 150.0 + bld_val
            else:
                s = 15.0 + bld_val * 0.5
        elif a < E.A_RENTANY:
            x, d = divmod(a - E.A_RENT2, 3)
            c = E.RENT2[34 + x // 2][x % 2]
            base_amt = my_rent[c]
            amt = base_amt << d
            exp = sum(min(amt, opp_pay[q]) for q in range(n) if q != p)
            if exp == 0 or (d > 0 and base_amt < 3):
                s = -15.0
            else:
                prop_hits = sum(1 for q in range(n) if q != p and opp_pay[q] > 0 and opp_bank[q] < amt)
                big_bonus = 95.0 if (amt >= 4 and exp >= 3) else 0.0
                s = 40.0 + 7.5 * exp + 10.0 * prop_hits + big_bonus - (18.0 * d if exp < amt * 1.1 else 0.0)
        elif a < E.A_JSN:
            x, d = divmod(a - E.A_RENTANY, 3)
            c, r = divmod(x, 4)
            t = g.opp(r)
            base_amt = my_rent[c]
            amt = base_amt << d
            exp = min(amt, opp_pay[t])
            if exp == 0 or (d > 0 and base_amt < 3):
                s = -15.0
            else:
                forces_prop = 16.0 if opp_bank[t] < amt else 0.0
                big_bonus = 95.0 if (amt >= 4 and exp >= 3) else 0.0
                s = 38.0 + 8.5 * exp + forces_prop + 10.0 * opp_sets[t] + big_bonus - (18.0 * d if exp < amt else 0.0)
        else:
            c, ja, jb = E.SWAPS[a - E.A_SWAP]
            val_a = 100 if ja == 1 else (30 if ja > 0 else 0)
            val_b = 100 if jb == 1 else (30 if jb > 0 else 0)
            if val_b > val_a:
                s = 75.0 + (val_b - val_a) * 0.2
            else:
                s = -25.0
        s += rng.random() * 0.01
        if s > best_score:
            best, best_score = a, s
    return best


BOTS = {
    "random_bot": random_bot,
    "rule_bot": rule_bot_v1,
    "rule_bot_v1": rule_bot_v1,
    "rule_bot_v2": rule_bot_v2,
}


def match(bots, games, seed=0, n_players=None, engine=None, **opts):
    """Play `games` rotating-seat games on `engine` (default engine_v62); return stats dict."""
    if engine is None:
        engine = _default_engine()
    rng = random.Random(seed)
    n = n_players or len(bots)
    wins = [0] * len(bots)
    seat_wins = [0] * n
    draws = 0
    dec_counts = [0] * len(bots)
    dec_time = [0.0] * len(bots)
    for i in range(games):
        g = engine.Deal(n, seed=rng.randrange(1 << 30), **opts)
        seat_bot = [(s + i) % len(bots) for s in range(n)]
        while not g.done:
            la = g.legal()
            bi = seat_bot[g.to_act]
            t0 = time.perf_counter()
            a = bots[bi](g, la, rng)
            dec_time[bi] += time.perf_counter() - t0
            dec_counts[bi] += 1
            if a not in la:
                raise AssertionError("illegal action %s by bot %d in phase %d" % (a, bi, g.phase))
            g.step(a)
        if g.winner < 0:
            draws += 1
        else:
            wins[seat_bot[g.winner]] += 1
            seat_wins[g.winner] += 1
    ms_per_dec = [round(1000.0 * dec_time[i] / max(1, dec_counts[i]), 4) for i in range(len(bots))]
    return dict(games=games, n=n, wins=wins, draws=draws, seat_wins=seat_wins,
                decisions=dec_counts, ms_per_dec=ms_per_dec)


if __name__ == "__main__":
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    E = _default_engine()
    print("=== bots.py benchmark on %s (%d games per matchup) ===" % (E.__name__, games))
    for name, lineup, seed in [
        ("2p v2 vs v1", [rule_bot_v2, rule_bot_v1], 101),
        ("2p v2 vs random", [rule_bot_v2, random_bot], 102),
        ("2p v1 vs random", [rule_bot_v1, random_bot], 103),
        ("4p 1x v2 vs 3x v1", [rule_bot_v2, rule_bot_v1, rule_bot_v1, rule_bot_v1], 104),
        ("4p 1x v2 vs 3x random", [rule_bot_v2, random_bot, random_bot, random_bot], 106),
    ]:
        r = match(lineup, games, seed=seed, engine=E)
        print(f"{name:22s}: b0={r['wins'][0]} ({100*r['wins'][0]/games:5.1f}%) wins={r['wins']}, draws={r['draws']} | ms/dec={r['ms_per_dec'][:2]}")
