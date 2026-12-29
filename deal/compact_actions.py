"""Compact action space for the property-deal engines (v4 and v5 share the action layout; v6 keeps it
and appends the loose-building blocks; v6.1 keeps v6's and appends the pile-B and swap blocks).

The engine's ids run to NUM_ACTIONS (2,249 for v4/v5, 2,287 for v6), but most can never be legal: a lay
or steal on a slot where that wild cannot sit, a target seat that does not exist at this player count,
money that is not bankable, and so on. static_actions(n_players, engine) lists the ids legal() can emit,
derived block by block from the action layout, the same way legal() builds them (see the comments). The
compact ids are those ids in increasing order, so sorting compact ids sorts the full ids too. The v5 map
is a prefix of the v6 map: every v6-only id is above 2,248.

Usage:  cm = CompactMap(n_players[, engine]);  cm.size;  cm.to_full[c] -> full id;  cm.to_compact[a] -> compact
        id (-1 for an id that can never be legal at this player count). engine defaults to engine_v5."""
import numpy as np

import engine_v62 as engine_v5


def static_actions(n_players, engine=engine_v5, playmdeal_classic=False):
    """Every action id that engine legal() can produce at this player count (any rule option)."""
    E = engine
    n_opp = n_players - 1
    ok_slots = [s for s in range(E.N_SLOTS) if E.SLOT_OK[s]]  # where a card can sit on a table
    acts = {E.A_END}
    acts |= {E.A_BANK + k for k in E.BANKABLE}  # money and action cards may be banked
    acts |= {E.A_PROP + s for s in ok_slots}  # plain property in its colour, a wild in one of its colours
    acts |= {a for s in E.WILD_SLOTS for a in E.MOVE_ACTS[s]}  # a wild moves to another of its colours
    acts.add(E.A_PASSGO)
    acts |= {E.A_HOUSE + c for c in range(8)} | {E.A_HOTEL + c for c in range(8)}  # not on rail / utility
    acts |= {E.A_DEBT + r for r in range(n_opp)}
    acts.add(E.A_BDAY)
    for r in range(n_opp):
        acts |= {E.A_SLY + r * 90 + s for s in ok_slots} | {E.A_FORCED + r * 90 + s for s in ok_slots}
        acts |= {E.A_DEALB + r * 10 + c for c in range(10)}
        acts |= {E.A_RENTANY + c * 12 + r * 3 + d for c in range(10) for d in range(3)}
    acts |= {E.A_GIVE + s for s in ok_slots}
    acts |= set(range(E.A_RENT2, E.A_RENT2 + 30))  # 5 two-colour rents x 2 sides x 0-2 doubles
    acts |= {E.A_JSN, E.A_ACCEPT}
    acts |= {E.A_PAYBANK + k for k in E.BANKABLE}
    acts |= {E.A_PAYSLOT + s for s in E.PAY_SLOTS}  # any-colour wilds are worth nothing and are not paid
    acts |= {E.A_PAYHOUSE + c for c in range(8)} | {E.A_PAYHOTEL + c for c in range(8)}
    acts |= {E.A_DISCARD + k for k in range(E.N_KINDS)}
    if hasattr(E, "A_PLHOUSE"):  # v6 loose buildings
        acts |= {E.A_PLHOUSE + c for c in range(8)} | {E.A_PLHOTEL + c for c in range(8)}  # not on rail / utility
        acts |= {E.A_PAYLHOUSE, E.A_PAYLHOTEL}
        for r in range(n_opp):
            acts |= {E.A_SLYL + r * 2 + b for b in (0, 1)} | {E.A_FORCEDL + r * 2 + b for b in (0, 1)}
    if hasattr(E, "A_MOVEB"):  # v6.1 pile B and swaps
        acts |= {a - E.A_MOVE + E.A_MOVEB for s in E.WILD_SLOTS for a in E.MOVE_ACTS[s]}  # wild leaves pile B
        acts |= {E.A_PAYSLOTB + s for s in E.PAY_SLOTS}
        for base in (E.A_PAYHOUSEB, E.A_PAYHOTELB, E.A_HOUSEB, E.A_HOTELB, E.A_PLHOUSEB, E.A_PLHOTELB):
            acts |= {base + c for c in range(8)}  # buildings: not on rail / utility
        acts |= {E.A_DEALBB + r * 10 + c for r in range(n_opp) for c in range(10)}
        acts |= set(range(E.A_SWAP, E.A_SWAP + len(E.SWAPS)))
    if playmdeal_classic and hasattr(E, "A_MOVE_HOUSE"):  # PlayMDeal Classic free +3/+4 moves
        acts |= set(range(E.A_MOVE_HOUSE, E.A_MOVE_HOUSE + len(E.MOVE_BLDG_PAIRS)))
        acts |= set(range(E.A_MOVE_HOTEL, E.A_MOVE_HOTEL + len(E.MOVE_BLDG_PAIRS)))
    if playmdeal_classic and hasattr(E, "A_LAY_HOMELESS"):  # PlayMDeal Classic native homeless Rainbow W_ANY (24 acts in 2p -> 886)
        acts.add(E.A_LAY_HOMELESS)
        acts |= {E.A_ATTACH_HOMELESS + c for c in range(10)}
        acts |= {E.A_RELEASE_WANY + c for c in range(10)}
        for r in range(n_opp):
            acts.add(E.A_SLY_HOMELESS + r)
            acts.add(E.A_FORCED_HOMELESS + r)
        acts.add(E.A_GIVE_HOMELESS)
    return sorted(acts)


class CompactMap:
    def __init__(self, n_players, engine=engine_v5, playmdeal_classic=False):
        self.n_players = n_players
        self.playmdeal_classic = bool(playmdeal_classic)
        full = static_actions(n_players, engine, playmdeal_classic=self.playmdeal_classic)
        self.size = len(full)
        self.to_full = np.array(full, dtype=np.int64)
        self.to_compact = np.full(engine.NUM_ACTIONS, -1, dtype=np.int64)
        self.to_compact[self.to_full] = np.arange(self.size)
        self.to_full_list = full  # plain lists index faster than numpy from Python loops
        self.to_compact_list = self.to_compact.tolist()
