"""Bitmask game engine for 2-player Podkidnoy Durak.

Rules are documented in docs/rules.md. Summary of the variant choices:
    - 36-card deck, 6 cards each, face-up trump at the bottom of the talon (drawn last).
    - Lowest trump attacks first (random if no one holds a trump). No trump-6 exchange.
    - One card at a time: the attacker plays a card, the defender beats it or picks up,
      the attacker then throws in a card of a rank already on the table or stops.
    - Bout cap: at most min(6, defender's hand size at the start of the bout) attack cards.
    - After the defender picks up, the attacker may add more cards of ranks on the
      table (phase PICKUP), within the same cap, then the defender takes everything.
    - Draw back to 6: attacker first, then defender.
    - Game ends only at the end of a bout. With the talon empty, a player whose hand is
      empty is out. If both are out at once the game is a draw.

State representation (plain Python ints, bit i = card id i):
    hands[p]        bitmask of player p's hand
    known[p]        subset of hands[p] that the opponent has seen (picked-up cards and
                    the face-up trump if p drew it)
    table_atk       bitmask of attack cards this bout
    table_def       bitmask of defence cards this bout
    table_def_for   list[36]: table_def_for[atk] = def card covering it, -1 if uncovered
    discard         bitmask of discarded cards
    deck            list of card ids, deck[-1] is drawn next, deck[0] is the face-up trump
"""

import random

import numpy as np

from engine.fast_card import NUM_CARDS, beats, card_rank, card_suit

HAND_SIZE = 6
MAX_BOUT_CARDS = 6
PHASE_ATTACK = 0  # attacker to play (lead, throw in, or stop)
PHASE_DEFEND = 1  # defender to beat the uncovered card or pick up
PHASE_PICKUP = 2  # defender has chosen to pick up; attacker may add cards, then stop
NO_WINNER = -1
DRAW = 2
# Flat action space: 0-35 play that card id, 36 stop, 37 pick up.
ACTION_DIM = 38
STOP = 36
PICK_UP = 37

# Precomputed tables (pure Python lookups are faster than njit calls from Python).
RANK = [card_rank(c) for c in range(NUM_CARDS)]
SUIT = [card_suit(c) for c in range(NUM_CARDS)]
RANK_MASK = [0] * 9  # RANK_MASK[r-6] = bitmask of the four cards of rank r
for _c in range(NUM_CARDS):
    RANK_MASK[RANK[_c] - 6] |= 1 << _c
# BEATERS[trump][atk] = bitmask of cards that beat atk
BEATERS = [[0] * NUM_CARDS for _ in range(4)]
for _t in range(4):
    for _a in range(NUM_CARDS):
        for _d in range(NUM_CARDS):
            if beats(_d, _a, _t):
                BEATERS[_t][_a] |= 1 << _d


def bits(mask: int) -> list[int]:
    """Card ids set in mask, ascending."""
    out = []
    while mask:
        low = mask & -mask
        out.append(low.bit_length() - 1)
        mask ^= low
    return out


def rank_cover(mask: int) -> int:
    """Bitmask of all cards whose rank appears in mask."""
    out = 0
    for rank_mask in RANK_MASK:
        if mask & rank_mask:
            out |= rank_mask
    return out


class FastGameState:
    """Game state. All masks are Python ints."""

    def __init__(self, num_players: int = 2, seed: int | None = None):
        if num_players != 2:
            raise ValueError("Only 2-player Durak is supported.")
        rng = random.Random(seed)

        deck = list(range(NUM_CARDS))
        rng.shuffle(deck)

        # deck[0] is the face-up trump card; it is drawn last.
        self.trump_card = deck[0]
        self.trump_suit = SUIT[deck[0]]

        self.hands = [0, 0]
        pos = NUM_CARDS - 1
        for player in range(2):
            for _ in range(HAND_SIZE):
                self.hands[player] |= 1 << deck[pos]
                pos -= 1
        self.deck: list[int] = deck[: pos + 1]

        lowest_rank = 999
        attacker = -1
        for player in range(2):
            for cid in bits(self.hands[player]):
                if SUIT[cid] == self.trump_suit and RANK[cid] < lowest_rank:
                    lowest_rank = RANK[cid]
                    attacker = player
        if attacker == -1:
            attacker = rng.randint(0, 1)

        self.attacker_id = attacker
        self.defender_id = 1 - attacker
        self.phase = PHASE_ATTACK
        self.table_atk = 0
        self.table_def = 0
        self.table_def_for = [-1] * NUM_CARDS
        self.discard = 0
        self.known = [0, 0]
        self.first_defense_completed = 0
        # Max attack cards allowed on the table this bout (fixed at bout start).
        self.bout_cap = min(MAX_BOUT_CARDS, self.hands[self.defender_id].bit_count())
        self.winner = NO_WINNER

    @property
    def done(self) -> bool:
        return self.winner != NO_WINNER

    @property
    def current_player(self) -> int:
        return self.defender_id if self.phase == PHASE_DEFEND else self.attacker_id

    @property
    def uncovered_atk(self) -> int:
        """Bitmask of attack cards not yet covered."""
        result = 0
        for cid in bits(self.table_atk):
            if self.table_def_for[cid] == -1:
                result |= 1 << cid
        return result

    def throwable(self) -> int:
        """Bitmask of attacker cards that may be thrown in now (ignores phase)."""
        if self.table_atk.bit_count() >= self.bout_cap:
            return 0
        return self.hands[self.attacker_id] & rank_cover(self.table_atk | self.table_def)


class FastGame:
    """Action layer over FastGameState."""

    def __init__(self, num_players: int = 2, seed: int | None = None):
        self.state = FastGameState(num_players, seed)

    # ------------------------------------------------------------------ queries
    def get_legal_actions(self) -> list:
        """Legal actions as tuples: ("attack", c), ("throw_in", c), ("stop", -1),
        ("defend", atk, def), ("pick_up", -1). In PICKUP phase, "throw_in" adds a card
        for the defender to take and "stop" ends the bout."""
        s = self.state
        if s.done:
            return []
        if s.phase == PHASE_ATTACK and not s.table_atk:
            return [("attack", c) for c in bits(s.hands[s.attacker_id])]
        if s.phase in (PHASE_ATTACK, PHASE_PICKUP):
            return [("throw_in", c) for c in bits(s.throwable())] + [("stop", -1)]
        legal = []
        hand = s.hands[s.defender_id]
        for atk in bits(s.uncovered_atk):
            for d in bits(hand & BEATERS[s.trump_suit][atk]):
                legal.append(("defend", atk, d))
        legal.append(("pick_up", -1))
        return legal

    def legal_mask(self) -> np.ndarray:
        """bool[ACTION_DIM] mask over flat actions: 0-35 card, 36 stop, 37 pick up."""
        mask = np.zeros(ACTION_DIM, dtype=np.bool_)
        s = self.state
        if s.done:
            return mask
        if s.phase == PHASE_DEFEND:
            beat = 0
            for atk in bits(s.uncovered_atk):
                beat |= BEATERS[s.trump_suit][atk]
            for c in bits(s.hands[s.defender_id] & beat):
                mask[c] = True
            mask[PICK_UP] = True
        elif not s.table_atk:
            for c in bits(s.hands[s.attacker_id]):
                mask[c] = True
        else:
            for c in bits(s.throwable()):
                mask[c] = True
            mask[STOP] = True
        return mask

    # ------------------------------------------------------------------ actions
    def step(self, action: int) -> None:
        """Apply a flat action index (see legal_mask)."""
        s = self.state
        if action == PICK_UP:
            self.pick_up()
        elif action == STOP:
            self.stop()
        elif s.phase == PHASE_DEFEND:
            # One card at a time: exactly one uncovered attack card in DEFEND phase.
            self.defend(s.uncovered_atk.bit_length() - 1, action)
        elif s.table_atk:
            self.throw_in(action)
        else:
            self.attack(action)

    def _play_attack_card(self, cid: int) -> None:
        s = self.state
        if not (s.hands[s.attacker_id] >> cid) & 1:
            raise ValueError(f"Card {cid} not in attacker's hand.")
        s.hands[s.attacker_id] &= ~(1 << cid)
        s.known[s.attacker_id] &= ~(1 << cid)
        s.table_atk |= 1 << cid

    def attack(self, cid: int) -> None:
        """Lead the first card of a bout."""
        s = self.state
        if s.done or s.phase != PHASE_ATTACK:
            raise ValueError("Cannot attack now.")
        if s.table_atk:
            raise ValueError("Table not empty: use throw_in.")
        self._play_attack_card(cid)
        s.phase = PHASE_DEFEND

    def throw_in(self, cid: int) -> None:
        """Add a card of a rank already on the table (ATTACK or PICKUP phase)."""
        s = self.state
        if s.done or s.phase == PHASE_DEFEND:
            raise ValueError("Cannot throw in during DEFEND phase.")
        if not s.table_atk:
            raise ValueError("Table empty: use attack.")
        if not (s.throwable() >> cid) & 1:
            if not (s.table_atk | s.table_def) & RANK_MASK[RANK[cid] - 6]:
                raise ValueError("Card rank must match a rank on the table.")
            if s.table_atk.bit_count() >= s.bout_cap:
                raise ValueError("Throw-in limit reached.")
            raise ValueError(f"Card {cid} not in attacker's hand.")
        self._play_attack_card(cid)
        if s.phase == PHASE_ATTACK:
            s.phase = PHASE_DEFEND

    def defend(self, atk_cid: int, def_cid: int) -> None:
        """Cover atk_cid with def_cid."""
        s = self.state
        if s.done or s.phase != PHASE_DEFEND:
            raise ValueError("Cannot defend now.")
        if s.table_def_for[atk_cid] != -1 or not (s.table_atk >> atk_cid) & 1:
            raise ValueError(f"Card {atk_cid} is not an uncovered attack card.")
        if not (s.hands[s.defender_id] >> def_cid) & 1:
            raise ValueError(f"Card {def_cid} not in defender's hand.")
        if not beats(def_cid, atk_cid, s.trump_suit):
            raise ValueError(f"Defense card {def_cid} does not beat attack card {atk_cid}.")
        s.hands[s.defender_id] &= ~(1 << def_cid)
        s.known[s.defender_id] &= ~(1 << def_cid)
        s.table_def |= 1 << def_cid
        s.table_def_for[atk_cid] = def_cid
        s.phase = PHASE_ATTACK
        # Bout ends automatically if the attacker cannot continue: either no card can be
        # added (cap reached or no matching rank) -- then "stop" is the only legal move,
        # which we still leave to the agent for a uniform interface -- or a player is
        # out with the talon empty (game end, resolved here).
        if not s.deck and (s.hands[s.attacker_id] == 0 or s.hands[s.defender_id] == 0):
            self._end_bout(defended=True)

    def pick_up(self) -> None:
        """Defender gives up the bout. The attacker may then add cards (PICKUP phase)."""
        s = self.state
        if s.done or s.phase != PHASE_DEFEND:
            raise ValueError("Cannot pick up now.")
        s.phase = PHASE_PICKUP
        if not s.throwable():
            self._end_bout(defended=False)

    def stop(self) -> None:
        """ATTACK phase: end the bout after a successful defence (cards discarded).
        PICKUP phase: finish adding cards; the defender takes the table."""
        s = self.state
        if s.done or s.phase == PHASE_DEFEND or not s.table_atk:
            raise ValueError("Cannot stop now.")
        self._end_bout(defended=(s.phase == PHASE_ATTACK))

    # ------------------------------------------------------------------ internals
    def _end_bout(self, defended: bool) -> None:
        s = self.state
        table = s.table_atk | s.table_def
        if defended:
            if s.uncovered_atk:
                raise ValueError("Cannot stop: not all attack cards are covered.")
            s.discard |= table
            s.first_defense_completed = 1
        else:
            s.hands[s.defender_id] |= table
            s.known[s.defender_id] |= table
        s.table_atk = 0
        s.table_def = 0
        s.table_def_for = [-1] * NUM_CARDS
        s.phase = PHASE_ATTACK

        self._draw_phase()

        if not s.deck:
            a_out = s.hands[s.attacker_id] == 0
            d_out = s.hands[s.defender_id] == 0
            if a_out and d_out:
                s.winner = DRAW
                return
            if a_out:
                s.winner = s.attacker_id
                return
            if d_out:
                s.winner = s.defender_id
                return

        if defended:
            s.attacker_id, s.defender_id = s.defender_id, s.attacker_id
        s.bout_cap = min(MAX_BOUT_CARDS, s.hands[s.defender_id].bit_count())

    def _draw_phase(self) -> None:
        """Draw up to HAND_SIZE: attacker first, then defender."""
        s = self.state
        for player in (s.attacker_id, s.defender_id):
            while s.deck and s.hands[player].bit_count() < HAND_SIZE:
                c = s.deck.pop()
                s.hands[player] |= 1 << c
                if c == s.trump_card:
                    s.known[player] |= 1 << c  # the face-up trump is public
