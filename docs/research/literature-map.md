# Literature map: reinforcement learning and AI for 2-player Durak

Compiled 2026-12-07. Search details are in `search-log.md`; entries below cite search numbers as [S#].
"Verified" means the full text (or the relevant chapter/README) was read. "Abstract" means only the abstract
or a search summary was read. Anything else is marked unverified.

Short version: the peer-reviewed literature on Durak itself has two items, Bonnet's complexity paper
(IJCAI 2016) and two short Russian papers by Lyakhov et al. (2007, 2013). Everything else is student theses,
course reports and GitHub projects. None of them uses modern deep RL (PPO, NFSP, DQN with masking and
public-information features) on full 2-player Podkidnoy Durak with an evaluation that would pass review:
many games, confidence intervals, seat swapping, draws counted. RLCard, OpenSpiel and PettingZoo do not
include Durak [S36-S39].

---

## (a) Durak-specific work

### A1. Bonnet 2016, "The Complexity of Playing Durak"
- Citation: Edouard Bonnet, IJCAI 2016, pp. 109-115. https://ijcai.org/proceedings/2016/23 ; PDF
  https://perso.ens-lyon.fr/edouard.bonnet/publi/durak.pdf ; poster .../talk/durak-poster.pdf [S19]. Verified.
- Game: generalised 2-player Durak with **perfect information and an empty talon**, no trumps, s suits,
  r ranks, threshold y (most attack cards per bout; y=6 in the real game). The draw case is defined (both
  hands empty at once).
- Method: computational complexity (reduction from 3-TQBF).
- Question: how hard is optimal play once the pile is empty and both hands are known?
- Results: (i) deciding whether a player can defend an attack until the end is NP-hard. (ii) deciding
  whether a player has a winning strategy is PSPACE-complete. Membership holds because game length is
  O(n^3) in the number of cards. Hardness needs the finite threshold y. It introduces "weaknesses",
  "well-covered weaknesses" and "strong suits" as notions possibly useful for artificial players.
- Open questions (paper and poster): is single-suit Durak polynomial? What about a bounded number of
  suits or ranks? Is defending an attack in NP? Can hardness be shown without the threshold? Is the
  multi-player game in PSPACE?
- Follow-up: Semantic Scholar lists 3 citing works, none about Durak (Hanabi complexity, trick-taking rank)
  [S26]. No follow-up complexity work on Durak was found [S48].
- Relevance: this is the formal basis for "endgame = perfect information" in our project. It is a
  worst-case result for *generalised* hands. It does **not** say how hard real 36-card endgames are in
  practice. With 12 or fewer cards in hand after the talon runs out, exhaustive search may be cheap. Nobody
  has measured this.

### A2. Nguyen & Tovmasyan, "Learning Game Playing Strategy for Durak" (Stanford CS229/CS221 project)
- Citation: Sammy Nguyen, Narek Tovmasyan, Stanford CS229 project report, undated. The companion code repo
  smnguyen/ml-durak was created 2013-10, so the report is about 2013 [S0, S40]. Local copy in docs/research/.
  Verified (PDF text is font-shifted and was decoded).
- Game: 2-player, 36 cards, 6-card hands. The trump is turned face up under the talon. The lowest trump
  leads. Attacks use matching ranks only. Defender picks up everything. Attacker draws first. Discard pile
  not inspectable. No transfer.
- Agents: HumanAgent, RandomAgent, **SimpleAgent** ("the policy of choosing the lowest valued card possible
  to play"; the introduction states it as "playing its lowest ranked non-trump card, or its lowest ranked
  trump card if no non-trump cards are available"), SimpleHandicappedAgent (SimpleAgent until the endgame,
  then random). Also a Reflex agent (TD-learned logistic value function on hand features), and Minimax v1/v2
  (SimpleAgent until the talon is empty, then 4-ply minimax with a TD-learned evaluation). There are separate
  attack and defence weight vectors. Training is self-play TD, as in TD-Gammon.
- Results: RandomAgent beats SimpleAgent about 1% of the time. SimpleHandicapped beats SimpleAgent about
  15%. Each agent is about 50% against itself. Trained agents beat their random counterparts but **none
  reaches SimpleAgent's strength**, and no learning trend is visible. Evaluation is 100 games every 50
  training games, for at least 500 training games. The result plots are images; numeric curves were not
  recoverable from the text.
- Relevance: this is the source of the "SimpleAgent" (lowest-card) baseline. It shows that the lowest-card
  heuristic is strong (99% vs random). It also notes that the endgame is fully observable by card counting.
  It is small-scale, has no confidence intervals and no seat analysis.

### A3. Ebert 2017, "Reinforcement Learning for Durak" (bachelor thesis)
- Citation: Jan Ebert, bachelor thesis, Cognitive Informatics, Faculty of Technology, 13 Nov 2017. The
  university is not named in the extracted text; Bielefeld is likely but unverified. Code and PDF:
  https://github.com/janEbert/rldurak [S30, S35]. Verified (PDF read).
- Game: Durak with variable deck size. Experiments use 12-card/3-card-hand, 36-card and 52-card decks,
  mostly 2 players. One card per action; multi-card throws are not implemented.
- Method: DDPG (actor-critic) with a continuous action output mapped to cards. Reward shaping: win/loss
  ±36, waiting -0.05, illegal action -100. Hand-designed features with card-location indices. Opponents are
  random bots with tuned wait/check probabilities.
- Results: on the 12-card game, total win rate vs random bots stays at about 43-45% and never reliably
  passes 60%. On full 36/52-card games, win rate vs random bots reaches about 70-80% late in training (exp 21:
  total 56.2%, about 80% at the end). DDPG self-play (exp 34): one seat won 2952 vs 2048 games of 5000. That
  agent was **never evaluated** afterwards. Conclusion: "whether durak can be classified as a game of skill
  cannot yet be answered".
- Relevance: this is the only earlier *deep RL* Durak thesis found. Its opponents were weak (random), it
  had no heuristic baseline, and the self-play result was left unevaluated. Learned agents vs the
  lowest-card heuristic remain open.

### A4. Zarlykov 2023, "Artificial Intelligence for the Card Game Durak" (bachelor thesis)
- Citation: Azamat Zarlykov, bachelor thesis, Charles University (MFF), Prague, 2023, supervisor Adam
  Dingle. Some catalogues wrongly list the opponent, Tobias Rittig, as the author.
  https://dspace.cuni.cz/handle/20.500.11956/179615 ; LaTeX and code: https://github.com/AzamatZarlykov/Durak-AI
  [S21, S22]. Verified (chapters 4-5 and tournament CSVs read).
- Game: Podkidnoy Durak, 2 players, 36 cards. Options: trumps on/off and "open world" (perfect information)
  vs "closed world" (hidden). Draws are scored 0.5.
- Agents: Random, Greedy (lowest card; this is the same as SimpleAgent), Smart (rule-based, uses Bonnet's
  "weaknesses"), Minimax with alpha-beta and caching (open: depth 9; closed: PIMC with samples), MCTS
  (open: 800 iterations; closed: determinised, 30 samples x 33 iterations). Moves take about 100 ms.
- Results (Wilson-interval tournaments, 500 games per pair, up to 10,000 for close pairs):
  - Closed world (imperfect information): MCTS-PIMC beats greedy 76-85%, smart 70-79% and minimax-PIMC
    80-88%. Smart vs greedy is statistically tied at 10,000 games (48.1-50.6%). Minimax-PIMC is about
    equal to greedy.
  - Open world (perfect information): MCTS beats greedy 95.6-98.9%, smart 92.8-97.2% and minimax 75-84%.
  - First-mover experiment: **100 games per agent type, open world only**. The first mover won 48 (random),
    44 (greedy), 53 (minimax) and 53 (MCTS). Conclusion: "no significant" first-move advantage. The sample
    is far too small to detect a few-point effect.
- Caveats: the closed-world sampler (ShuffleCopy) "combines" the opponent's hand and the deck and reshuffles
  them. As described, it appears to **ignore publicly known cards the opponent picked up** (unverified
  against the code). Open-world and closed-world agents were never played against each other, so the value
  of hidden information is not measured.
- Future work listed: RL agents, transfer variant, no-trump tournaments, adding played-card memory to the
  rule-based agent.
- Relevance: this is the strongest prior baseline set. It shows that search beats the lowest-card heuristic
  under imperfect information (about 80%). It leaves RL, public-information tracking, the seat-advantage
  measurement and the cheating-vs-fair gap open.

### A5. Lyakhov & Trishin 2013; Lyakhov & Fevralskikh 2007 (Russian journal papers)
- Citations: A. F. Lyakhov, I. M. Trishin, "Computer modelling of player behaviour in an intellectual card
  game with a neural network", Komp'yuternye Instrumenty v Obrazovanii (Computer Tools in Education), 2013.
  A. F. Lyakhov, S. V. Fevralskikh, "Self-learning card-game control program based on fuzzy-set theory",
  same journal, 2007. Both on CyberLeninka [S43]. Abstract-level: the article pages were summarised via
  WebFetch; PDFs not downloaded.
- Game: 2-player, 36-card Durak.
- Method: 2013 uses a perceptron that decides cover vs take within a bout, with 4x36 card inputs plus
  fuzzy estimates of unknown cards, trained by an "alpha-reinforcement" rule on about 1e5 bouts. 2007 uses
  fuzzy card values tuned by random hill-climbing until a 70% win rate is reached.
- Results (2013): vs a "weak computer" 57.19% wins, 41.49% losses, **1.32% draws** (16,984 games). vs a
  "strong computer" 43.20 / 46.47 / **10.33% draws** (12,509 games). After adding fuzzy inputs, 47.04 vs
  51.42 (16,802 games).
- Relevance: the only Russian academic Durak AI work found. It is notable as the only source reporting
  **draw rates** for 2-player Durak (1-10%, depending on opponent strength). Only the cover/take decision
  is learned.

### A6. GitHub projects and informal studies (not peer reviewed)
- **veniamin-ilmer/durak-analysis** (Rust) [S30]. Verified README. Transfer ("reversable") Durak. A
  rule-based "Expert" vs a lowest-card "Beginner" over "millions" of simulated games. Players have no card
  memory. Expert 71%, Beginner 25%, ties 4%. **First player +1%, second -1%**. The per-rule gains are
  reported; "don't attack with trumps until the end" is worth about +9.5 pp. The author asks which single
  remembered fact would help most. This is the closest thing to a seat-advantage and draw-rate measurement,
  but it is for the transfer variant, uses heuristic players, gives no CIs, and its rules are unverified.
- **jorisperrenet/durak** (Python/Rust) [S23]: DeterminizedMCTS, ISMCTS, ISMCTS-FPV; Durak with transfer;
  Elo plot; only anecdotal human results.
- **dmhacker/jester** (C++) [S30]: simplified 2-player Durak (one card at a time, no transfer); determinised
  MCTS, ISMCTS, and pure CFR that "can quickly be trained to play optimally" on an **8-card** reduced Durak.
  This is the only CFR/equilibrium attempt found, and only on a toy deck.
- **mildbyte/durak** (Haskell) [S30]: expected-defence-value heuristic that uses cards seen picked up by
  the opponent, plus exact minimax in the endgame with canonical-state caching.
- **renata-ramil/durak-ai** [S32]: transfer Durak, expectiminimax with determinisation and a belief tracker.
  Beats random in **84% of 100 games with card memory vs 62% without**. This is the only (tiny) ablation of
  card memory found.
- **Semion4ik/durak-ai-case-study** [S32]: PyTorch stage-models with minimax endgame labels and **paired
  evaluation with hand swapping** (+3.2 to +3.4 pp, 95% CI). The code is not public.
- **kartegnik/durak-ai-advisor** [S32]: recurrent PPO trained on player-visible information plus optional
  information-set search, as a screen-reading advisor. No results published.
- **ami12111/durak** [S32]: C++ open-card endgame alpha-beta solver with a transposition table, PIMC/MCTS
  midgame, and residual NN evaluation. No results.
- Others: Morgan-Griffiths/Durak (2018 env), MilyaushaShamsutdinova/durak_rl_agent (2024), Bretley/durakBot
  (NEAT), maxmarsakov/durak-project (HUJI 2022, DQN on an RLCard-style port), artume99/Durak-AI
  (expectimax/genetic), iindyk/DurakReinforcementLearning (2018, Java), KremlevLev/flydurak (fly connectome
  as policy, demo), ngoxuanphong/ENV (multi-game RL library with a Durak env) [S30-S41]. None report
  controlled results.
- Habr: trolley813 2019, heuristic hand evaluation for a Durak AI, no numbers [S47]. TU Berlin AlgoDat
  student wiki 2025: MCTS/minimax/greedy tournament shown only as an image [S22].

### A7. Infrastructure check
- RLCard: no Durak (envs: blackjack, bridge, doudizhu, gin_rummy, leduc/limit/no-limit hold'em, mahjong,
  uno). Issue #64 (2020) proposed Durak and is still open [S36, S39].
- OpenSpiel: no Durak among 90+ games; no issues or PRs mention it [S37].
- PettingZoo classic: no Durak [S38].
- Valet testbed (Goadrich, Morenville, Piette 2026, 21 traditional imperfect-information card games): no
  Durak. Skitgubbe is the nearest "beating" game [S10].

---

## (b) Closely related card-game RL and search

| Work | Game | Method | Question / result | Relevance to 2p Durak |
|---|---|---|---|---|
| Zha et al. 2021, DouZero, ICML, arXiv 2106.06135 [S9,S50] | Dou Dizhu (3p) | Deep Monte Carlo + action encoding + parallel actors, self-play | Beat all existing DouDizhu programs in days on 4 GPUs; ranked 1st on Botzone (abstract) | Shows that simple MC value learning with legal-action encoding works for shedding games with variable action sets; a plausible RL baseline for Durak |
| Yang et al. 2022, PerfectDou, arXiv 2203.16406 [S10,S50] | Dou Dizhu | PPO+GAE, perfect-information distillation (critic sees hidden cards) | Beats DouZero and others (abstract) | Directly relevant: Durak's critic can see the full deal during training; also offers a "cheating oracle" for measuring the value of hidden information |
| Li et al. 2020, Suphx, arXiv 2003.13590 [S50] | Riichi Mahjong (4p) | Deep RL with oracle guiding, global reward prediction, run-time adaptation | Above 99.99% of ranked Tenhou players (abstract) | Oracle guiding is another way to use the full deal in training |
| Charlesworth 2018, arXiv 1808.10442 [S9,S50] | Big 2 (4p shedding) | PPO self-play | Outperforms amateur humans after short training (abstract) | PPO self-play on a shedding game with no search |
| Patwa 2026, arXiv 2605.28863 [S10] | Big 2 | PPO vs MC-Q, SARSA, Q-learning | PPO wins; moderate entropy helps; current-policy self-play beats checkpoint pools (abstract) | Controlled RL comparison methodology that transfers to Durak |
| Lu et al. 2022 DanZero / Zhao et al. 2023 DanZero+, arXiv 2210.17087, 2312.02561 [S9] | GuanDan | DMC, then PPO | Strong GuanDan AI (titles/listing only) | Shedding-game RL |
| Kelidari et al. 2026, arXiv 2607.06854 [S13] | Gin Rummy (+ Leduc) | PPO-style recipe ablations, NFSP and ISMCTS baselines | A fixed rule-based expert beats all trained agents 70-99%; the best stack reaches about 36% vs the expert; extra network capacity does not help ("limit is information") (abstract) | Strong warning that RL may fail to beat a good heuristic in a hidden-information card game; same risk as Durak vs SimpleAgent |
| Klacan & Zhang 2026, arXiv 2605.17162 [S6] | Schnapsen (2p, talon then perfect info) | Shallow NN, imitation then RL, combined with lookahead | RL beats the strongest Rdeep (PIMC) baseline when combined with deeper lookahead; imitation does not (abstract) | Structurally the closest Western game: 2 players, a talon phase, then perfect information |
| Wisser 2015, IJCAI [S55] | Schnapsen | PIMC variant | Above human-expert level (listing) | PIMC works well in a 2p talon game |
| Ananda Kumar 2026, Alpha-Kitten, arXiv 2611.40291 [S10] | Exploding Kittens (2p) | League self-play | Over 1.33M evaluation games; win-count ranking vs opponents-beaten ranking disagree; non-transitive cycles in 15% of top-20 trios (abstract) | Evaluation pitfalls (non-transitivity) to watch in Durak agent tournaments |
| Buro et al. 2009 IJCAI; Rebstock et al. 2019 arXiv 1905.10907; Solinas et al. 2019 arXiv 1903.09604; Rebstock et al. 2024 GO-MCTS arXiv 2404.13150 [S8,S55,S56] | Skat (Hearts, The Crew) | PIMC + learned inference, imitation, observation-space MCTS with transformers | Inference of hidden cards improves PIMC; GO-MCTS promising (abstracts) | Card-location inference from public actions is exactly what Durak pick-ups reveal |
| Sievers & Helmert 2015, KI [S56] | Doppelkopf | UCT with consistent card-assignment sampling | UCT beats baselines (abstract) | Determinisation sampler consistent with history |
| Ginsberg 1999/2001 GIB [S55]; Frank & Basin 1998 [S52]; Cazenave & Ventos 2019 alpha-mu [S52] | Bridge | PIMC; vector minimax; alpha-mu | PIMC strong but suffers strategy fusion and non-locality | The theory behind PIMC weaknesses in Durak's midgame |
| Di Palma & Lanzi 2018, arXiv 1807.06813 [S16]; Malla 2025 Dhumbal arXiv 2510.11736 [S9]; Ebert et al. 2022 Hearts Gym [S9]; Baghal 2025 Pasur CFR arXiv 2508.06559 [S10] | Scopone, Dhumbal, Hearts, Pasur | ISMCTS vs rules; comparative agents; GPU CFR | Listing/abstract level only | Comparators for "rule-based vs search vs RL" studies |
| Valet, Goadrich et al. 2026, arXiv 2603.03252 [S10] | 21 card games | RECYCLE encodings, MCTS vs random | MCTS beats random in all but one game | Durak is absent, so a Durak env would add to it |

---

## (c) General imperfect-information methods

| Work | Method | Key result | Relevance |
|---|---|---|---|
| Heinrich & Silver 2016, NFSP, arXiv 1603.01121 [S50] | Fictitious self-play + DQN (best response) + supervised average policy | Approached Nash in Leduc where plain RL diverged; competitive in Limit Hold'em (abstract) | Standard baseline for "does plain self-play DQN cycle or get exploited?" in Durak |
| Moravcik et al. 2017, DeepStack, Science; arXiv 1701.01724 [S50] | Continual re-solving + learned counterfactual values | Beat pros over 44,000 HUNL hands (abstract) | Re-solving needs public-belief enumeration; tractability for Durak is open (see Solinas et al. 2023) |
| Brown & Sandholm 2018 Libratus; 2019 Pluribus, Science [S54] | Blueprint CFR + nested subgame solving / depth-limited search | 147 mbb/hand vs pros (Libratus); beat pros in 6-max (Pluribus) | Subgame solving is the principled version of "solve the endgame"; Durak's empty-talon endgame is perfect information, so plain minimax suffices there |
| Brown et al. 2020, ReBeL, arXiv 2007.13544 [S50] | RL + search on public belief states | Provably converges to Nash in 2p zero-sum; superhuman HUNL (abstract) | The principled RL+search route for 2p zero-sum Durak |
| Schmid et al. 2023, Student of Games, Sci. Adv.; arXiv 2112.03178 [S50] | Growing-tree CFR + learned values, sound | Strong in chess, Go, HUNL, Scotland Yard (abstract) | Same |
| Perolat et al. 2022, DeepNash/R-NaD, arXiv 2206.15378 [S50] | Regularised Nash dynamics, model-free | Human-expert Stratego (abstract) | Model-free equilibrium-seeking alternative to PPO self-play |
| Sokota et al. 2022, MMD, arXiv 2206.05825 [S50] | Magnetic mirror descent | Unifies RL and QRE/Nash in 2p zero-sum (title/abstract) | Simple PPO-like algorithm with equilibrium guarantees |
| Brown et al. 2019, Deep CFR, arXiv 1811.00164 [S50] | Neural CFR | ICML 2019 | Equilibrium approach; game size likely too large for Durak without abstraction |
| Cowling, Powley, Whitehouse 2012, ISMCTS, IEEE TCIAIG 4(2) [S53] | Information-set MCTS | Handles hidden information and partially observable moves; outperforms PIMC in the thesis work (Whitehouse) | Used in Durak repos (jester, jorisperrenet) but never benchmarked rigorously for Durak |
| Long et al. 2010, AAAI [S51] | Analysis of PIMC on synthetic trees | PIMC succeeds when disambiguation is high and leaf correlation is high (summary) | Durak has **very high disambiguation** (pick-ups reveal cards; the endgame is fully known), so PIMC should do well. This testable prediction has not been tested for Durak |
| Frank & Basin 1998, AIJ 100 [S52] | Strategy fusion / non-locality critique | PIMC is not sound | Explains possible PIMC failures in the Durak midgame |
| Solinas et al. 2023, history filtering, arXiv 2311.14651 [S10] | Complexity of generating consistent histories | Subgame decomposition can be intractable (abstract) | Durak's history consistency (who holds which picked-up card) is simple; possibly an easy domain for belief-based search |
| Lisy & Bowling 2017 LBR, arXiv 1612.07547; Timbers et al. 2020 ISMCTS-BR, arXiv 2004.09677 [S50] | Approximate exploitability (local best response; learned best response) | Poker bots were "remarkably poor" equilibria; ISMCTS-BR scales to large games (abstracts) | Exploitability of Durak agents has never been measured; ISMCTS-BR or a trained best response is feasible |
| Huang & Ontanon 2020/22, action masking, arXiv 2006.14171 [S50] | Invalid-action masking in policy gradient | Masking is theoretically justified and matters more as invalid actions grow (abstract) | Durak's legal set changes every step; masking is standard |
| Zha et al. 2019 RLCard; Lanctot et al. 2019 OpenSpiel [S50] | Toolkits | Neither includes Durak | A Durak env contributed to either would be new |

---

## What seems open for Durak

Each item lists the closest existing work and what it leaves open.

1. **Seat (first-mover) advantage and draw rate in 2-player Podkidnoy Durak under strong play.**
   Closest: Zarlykov 2023 (A4; 100 games per agent, open world only, "no significant advantage"); the
   veniamin-ilmer simulation (A6; +1% first player, 4% ties, but transfer variant, heuristic players, no
   CIs); Lyakhov & Trishin 2013 (A5; 1.3-10.3% draws, opponent-dependent, seats not separated).
   Open: a properly powered estimate (hundreds of thousands of games, CIs, seat-swapped deals) of the
   first-attacker win rate and the draw rate. We also need to know how both change with player strength
   (random -> lowest-card -> search/RL) and under rule variants. [S22, S30, S43, S49, S62]

2. **Value of public information (tracking picked-up and discarded cards).**
   Closest: renata-ramil (A6; 84% vs 62% against random, 100 games); mildbyte (uses picked-up cards
   heuristically); Zarlykov's sampler apparently ignores known picked-up cards (A4, unverified); the
   veniamin-ilmer author explicitly asks which remembered fact helps most; no card-game RL paper ablates
   card tracking (S58).
   Open: a controlled ablation in a learned agent of (a) no memory, (b) discard pile only, (c) discard
   plus opponent's known pick-ups, (d) full public history. Win-rate deltas with CIs are needed. [S32, S58]

3. **The cost of hidden information: perfect-information (cheating) play vs fair play.**
   Closest: Zarlykov ran separate open- and closed-world tournaments but never pitted them against each
   other (A4). PerfectDou and Suphx use oracle information only for training (b). Long et al. 2010 predict
   PIMC does well when disambiguation is high (c).
   Open: how much a cheating agent (sees the opponent's hand and talon order) beats the same agent playing
   fair. It is also unknown how much of that gap a fair agent can close with belief tracking. This gives a
   direct upper bound on the value of information in Durak. [S10, S22, S51]

4. **Can self-play deep RL beat the lowest-card heuristic and search baselines in full 2-player Durak?**
   Closest: CS229 (A2; TD agents never reach SimpleAgent), Ebert (A3; DDPG beats random only, self-play
   never evaluated), Zarlykov (A4; PIMC-MCTS beats greedy 76-85%), Gin Rummy study (b; RL never beats the
   rule expert).
   Open: a modern masked PPO/DQN/NFSP agent with public-information observations, evaluated head-to-head
   against SimpleAgent and PIMC-MCTS with seat-swapped paired deals and CIs. [S0, S35, S22, S13]

5. **Endgame solvability once the talon is empty (a perfect-information subgame).**
   Closest: Bonnet 2016 (PSPACE-complete in general, A1); CS229 and Zarlykov use depth-limited minimax;
   mildbyte and ami12111 have exact endgame solvers without published statistics.
   Open: empirical cost of solving real 36-card endgames exactly (node counts, time, distribution over
   hand sizes). We also need to know how often RL or heuristic agents make endgame blunders compared with
   the exact solver, and how much plugging an exact solver into a learned agent adds to the win rate.
   Bonnet's single-suit tractability question is also still open in theory. [S19, S26, S32]

6. **Effect of rule variants (bout cap, throw-ins after pick-up, transfer/perevodnoy, trumps) on balance.**
   Closest: Bonnet's hardness relies on the threshold y (bout cap); Zarlykov suggests no-trump tournaments
   and the transfer variant as future work; veniamin-ilmer studies transfer Durak only.
   Open: how the first-mover advantage, draw rate and skill gap change with the bout cap (6 vs "defender's
   hand size"), the first-bout limit (5 cards), throw-ins after a pick-up, and transfer. [S19, S22, S30]

7. **How much of Durak is skill vs luck?**
   Closest: Ebert ("cannot yet be answered"); veniamin-ilmer ("more chance than strategy": a beginner still
   wins 25%); Lyakhov's bot-vs-bot rates.
   Open: a variance decomposition, e.g. paired duplicate deals with seats and hands swapped and a deal-level
   win-probability spread, or the win rate of the strongest available agent vs the lowest-card rule over
   duplicate deals. [S35, S30, S43]

8. **Exploitability and non-transitivity of Durak agents.**
   Closest: none for Durak. General tools: LBR and ISMCTS-BR (c); the non-transitivity found in Exploding
   Kittens (b).
   Open: train a best response against each Durak agent (heuristic, PIMC, RL) and report exploitability and
   tournament cycles. [S50, S10]

9. **Does PIMC suffer from strategy fusion in Durak, and does ISMCTS help?**
   Closest: jester and jorisperrenet implement both with no controlled comparison; the TU Berlin wiki lists
   ISMCTS as open; Long et al. predict PIMC does well in high-disambiguation games.
   Open: a controlled PIMC vs ISMCTS vs RL comparison under equal compute, with Long et al.'s
   disambiguation and leaf-correlation measures computed for Durak. [S23, S30, S22, S51]

10. **A standard Durak environment and benchmark.**
    Closest: RLCard issue #64 (open since 2020), many incompatible hobby engines, and the Valet suite
    without Durak.
    Open: a documented, tested 2-player Podkidnoy environment (exact rules, draws, public observation)
    with reference baselines and evaluation protocol. This is infrastructure rather than a research
    question, but a reviewer would see that it is missing. [S36-S39, S10]

## Caveats
- Google Scholar and DuckDuckGo blocked automated queries (S28, S29). Semantic Scholar was mostly
  rate-limited (S17, S18, S27, S61). eLibrary.ru was not searched directly. Durak work indexed only there
  (e.g. Russian theses or conference abstracts) may be missing.
- Numbers marked "abstract" were not checked against full texts. GitHub README claims were not reproduced.

---

## Targeted search: endgame determination (H1/H2)

Question: when the talon runs out in 2-player Podkidnoy Durak the game becomes perfect information.
- (a) How often is the outcome already decided (game-theoretic value) at that moment?
- (b) How much does exact endgame play gain over a heuristic such as lowest-card-first?
- (c) Once both sides play the endgame exactly, does a learned midgame policy add anything?

Searches S66-S80 covered the arXiv API, Semantic Scholar (rate-limited), web search in English and
Russian, GitHub repo and code search, and the CyberLeninka API. They also included a re-read of all
earlier Durak sources.

Nearest works:
1. **Bonnet 2016** (A1; S19, S75, S76). Proves the empty-talon, perfect-information game is
   PSPACE-complete in general. It is worst-case theory for generalised hands. It gives no statistics on
   real 36-card endgames: nothing on how often they are won or lost at talon exhaustion, and nothing on how
   expensive they are to solve. Leaves (a), (b) and (c) open.
2. **CS229 report, Nguyen & Tovmasyan** (A2; S0, S80). The closest to (b), but in the opposite direction.
   Replacing the lowest-card endgame with *random* endgame play drops the win rate from 50% to about 15%
   against SimpleAgent, so endgame play matters a lot. Their endgame minimax was depth-limited (4 ply) with
   a learned evaluation, not exact, and it did *not* beat SimpleAgent (numbers only in plots). Leaves open
   exact endgame play vs lowest-card, (a) and (c).
3. **larsenbier/Durak-Endgame-MCTS** (GitHub, 2026; S71). The closest empirical evidence for (b):
   heuristic early game plus determinised MCTS from fewer than 4 talon cards beats the pure heuristic
   85-90%. But this is the transfer variant, uses 100 games per setting with no CIs, uses sampled MCTS
   rather than exact solving, and starts before perfect information. Leaves (a), (c) and the exact-solver
   version of (b) open.
4. **Zarlykov 2023** (A4; S22, S80). Has endgame-aware heuristics (Bonnet weaknesses) and depth-limited
   minimax, and shows search beating greedy overall. It runs no endgame-isolated experiment and reports no
   fraction-decided statistic. Leaves (a), (b) and (c) open.
5. **Exact endgame solvers without statistics**: mildbyte/durak, ami12111/durak and
   gerdaroot/durak-solver (S30, S32, S72). gerdaroot caps exhaustive search at 300,000 positions and 13
   cards in total. These show that exact endgame solving is feasible in practice for at least small
   endgames, but none publishes outcome distributions or win-rate gains. veniamin-ilmer gives small gains
   for heuristic endgame rules only (+0.5 to +4.5 pp, S80).

No source measures (a), the fraction of games already decided at talon exhaustion, under any policy
pair. No source compares an exact endgame solver with lowest-card endgame play on equal midgames, which is
(b) proper. No source tests (c), whether a learned midgame adds value when the endgame is solved exactly.
Search-based analogues exist for other games, e.g. Schnapsen (S60) and the Skat endgame tables in
Furtak's thesis (S60), but not for Durak.

**Verdict: gap confirmed for (a) and (c). (b) is partly covered, only by weak or indirect evidence:** the
CS229 random-endgame ablation and larsenbier's MCTS hybrid (100 games, transfer variant). There is no
exact-solver measurement for (b).
