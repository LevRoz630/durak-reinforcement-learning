# Rules implemented: 2-player Podkidnoy Durak

Reference: pagat.com, "Podkidnoy Durak" (https://www.pagat.com/beating/podkidnoy_durak.html, read 7 Dec 2026).
Engine: `src/engine/fast_game_state.py`. Every choice below that departs from pagat's main rule, or picks between options pagat lists, is marked **Variant choice**.

## Cards and deal

- 36-card deck: ranks 6, 7, 8, 9, 10, J, Q, K, A in four suits. Card id = suit * 9 + (rank - 6).
- Each player is dealt 6 cards. The next card is turned face up and fixes the trump suit; it lies at the bottom of the talon and is drawn last. Its identity is public for the whole game.
- A card beats another if it is the same suit and higher, or if it is a trump and the other is not.

## Who attacks first

- The holder of the lowest trump attacks first. If neither player holds a trump, the first attacker is chosen at random.
- **Variant choice:** every game is treated as the first game of a session (pagat: in later games the non-loser leads). Reason: games are independent samples for learning and evaluation.
- **Variant choice:** no trump-6 exchange (pagat lists banning it as a common variant). Reason: simpler, and it only moves one known card.

## A bout

- The attacker leads any card. The defender either beats it or picks up.
- After a successful beat, the attacker may throw in another card whose rank matches any card on the table (attack or defence side), or stop.
- **Variant choice: one card at a time.** Pagat allows several cards to be laid at once and does not forbid throwing in before earlier cards are beaten. The engine alternates single cards: one uncovered attack card at a time. The attacker can still play any sequence of cards it could play in the full rules, but the defender sees and answers them one by one. Reason: a fixed 38-action space (36 cards + stop + pick up) and a defender action that is always "which card beats the open attack card".
- **Bout cap:** the total number of attack cards in a bout is at most min(6, the defender's hand size at the start of the bout). This follows pagat's wording "if the defender had fewer than six cards before the bout". The cap is fixed when the bout starts; it does not shrink as the defender plays cards.
- **Variant choice:** no special 5-card limit on the first bout. Pagat lists it only for individual games with more than three players. (The legacy engine and `plan.md` used 5.)

## Picking up

- The defender may pick up at any point when an attack card is open.
- After the defender says "pick up", the attacker may add more cards of ranks already on the table, one at a time, within the same bout cap (pagat: "any further cards which they could legally have played if the attack had continued"). The attacker then says stop and the defender takes every card on the table. In the engine this is phase `PICKUP`; actions are "add card" (card id) or "stop" (action 36). If the attacker has nothing to add, the bout ends at once.
- Cards picked up are visible to both players; the engine tracks them as "known" cards in the defender's hand until played.
- After a pick-up the attacker attacks again.

## End of a bout and drawing

- After a successful defence (attacker stops with every attack card beaten) the table is discarded and the defender becomes the attacker.
- Both players draw back to 6 cards from the talon: attacker first, then defender. Whoever draws the face-up trump is known to hold it.

## End of the game

- The game ends only at the end of a bout (pagat). With the talon empty, a player with no cards is out.
- If the attacker plays their last card, the defender still answers it. If the defender beats it with their own last card, both are out: **draw** (pagat: "If after the final attack has been beaten off, no one has any cards left, the game is a draw"). If the defender beats it and has cards left, or picks up, the defender loses.
- If the defender beats an attack card with their last card while the attacker still has cards, the bout ends (no more cards can be added because of the bout cap) and the defender wins.
- Results: `winner` is 0 or 1, or `DRAW` (= 2). For learning, win = +1, loss = -1, draw = 0.

## Differences from the legacy engine (`main:src/engine/game.py`, copy in `src/engine/legacy/`)

Checked by `src/engine/compare_legacy.py`, which plays both engines in lock-step from the same seed and compares legal action sets at every step. Result on 3000 random games: the deal, the first attacker and every legal action set agreed until one of these three known differences appeared, and no other difference was found.

1. **Bout cap.** Legacy: 5 before the first successful defence, then the defender's *current* hand size (which shrinks as they cover). New: min(6, defender's hand at bout start).
2. **Adding cards after a pick-up.** Legacy has none. Bridged in the comparison by having the attacker add nothing.
3. **Game end.** Legacy ends the game the moment any hand is empty with the talon empty, so the attacker wins on playing their last card and draws never happen. New: the bout is finished first, and draws exist.
