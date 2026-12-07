# Literature search log (Durak RL project)

All searches run on 2026-12-07 by the literature-map stage. Each entry: source, exact query, top hits
(title, authors, year, URL) or "no relevant hits". "Verified" means the full text or abstract was actually
read; otherwise the hit is recorded from the search-result listing only.

## Local source

### S0 - local PDF, docs/research/
- Query: read `docs/research/Learning Game Playing Strategy for Durak_SN & NT.pdf` with pypdf (text is
  font-shifted by +29 code points; decoded).
- Hit: S. Nguyen, N. Tovmasyan, "Learning Game Playing Strategy for Durak", Stanford CS229 (and CS221)
  project report, year not stated in PDF (cites Ng 2013 lecture notes, so 2013 or later). Verified (full text).

## arXiv API (https://export.arxiv.org/api/query, HTTPS; the HTTP endpoint returns 301 with empty body)

### S1 - arXiv, `search_query=all:durak`, max_results=100
- 86 results, all are authors surnamed Durak (Kadir Durak quantum optics, Nurcan Durak graphs, Gorkem
  Durak medical imaging, F. Betul Durak cryptography). Grep of titles for game/card/play: none.
- No relevant hits.

### S2 - arXiv, `search_query=ti:durak`
- 0 results. No relevant hits.

### S3 - arXiv, `search_query=abs:podkidnoy`
- 0 results. No relevant hits.

### S4 - arXiv, `search_query=all:durak+AND+all:game`
- 1 result (Villa, Durak, Kohno 2026, cryptography). No relevant hits.

### S5 - arXiv, `search_query=all:"shedding game"`
- 1 result: Han, Li, An 2022 "Classifying Ambiguous Identities in Hidden-Role Stochastic Games with MARL"
  (http://arxiv.org/abs/2210.12896). Not a card-shedding game. No relevant hits.

### S6 - arXiv, `search_query=all:Schnapsen`
- Klacan, Zhang 2026, "From Imitation to Interaction: Mastering Game of Schnapsen with Shallow
  Reinforcement Learning", http://arxiv.org/abs/2605.17162 (2-player 20-card trick-taking game with a talon
  that closes, the nearest 2-player Western analogue of Durak's draw-then-perfect-information structure).

### S7 - arXiv, `search_query=all:Doppelkopf`
- 1 result, Wermuth 2017 (probability puzzles, German). No relevant hits.

### S8 - arXiv, `search_query=ti:Skat`
- Rebstock, Solinas, Buro 2019, "Learning Policies from Human Data for Skat", http://arxiv.org/abs/1905.10907
- Edelkamp 2021, "On the Power of Refined Skat Selection", http://arxiv.org/abs/2104.02997
- Edelkamp 2021, "ELO System for Skat and Other Games of Chance", http://arxiv.org/abs/2104.05422
- Armbruster, Edelkamp, Maresch 2024, "Imperfect-Information Games on Quantum Computers: A Case Study in Skat",
  http://arxiv.org/abs/2411.15294
- Edelkamp 2025, "Outer-Learning Framework for Playing Multi-Player Trick-Taking Card Games: A Case Study in
  Skat", http://arxiv.org/abs/2512.15435

### S9 - arXiv, `search_query=all:"card game" AND all:"reinforcement learning"`, max 25 of 51
- Zha et al. 2019, "RLCard: A Toolkit for Reinforcement Learning in Card Games", http://arxiv.org/abs/1910.04376
- Zha et al. 2021, "DouZero: Mastering DouDizhu with Self-Play Deep Reinforcement Learning",
  http://arxiv.org/abs/2106.06135
- Lu et al. 2022, "DanZero: Mastering GuanDan Game with RL", http://arxiv.org/abs/2210.17087 ; Zhao et al. 2023
  "DanZero+", http://arxiv.org/abs/2312.02561
- Charlesworth 2018, "Application of Self-Play RL to a Four-Player Game of Imperfect Information" (Big 2),
  http://arxiv.org/abs/1808.10442
- Ebert et al. 2022, "Hearts Gym", http://arxiv.org/abs/2209.05466
- Malla 2025, "AI Agents for the Dhumbal Card Game: A Comparative Study", http://arxiv.org/abs/2510.11736
- Klacan, Zhang 2026 Schnapsen (as S6)
- No Durak hits.

### S10 - arXiv, `search_query=all:"imperfect information" AND all:"card game"`, 28 results
- Goadrich, Morenville, Piette 2026, "Valet: A Standardized Testbed of Traditional Imperfect-Information Card
  Games", http://arxiv.org/abs/2603.03252 . Verified (HTML read): 21 games, Durak NOT included; nearest is
  Skitgubbe (Swedish "beating" game, Durak relative).
- Patwa 2026, "Self-Play RL under Imperfect Information in Big 2", http://arxiv.org/abs/2605.28863 (abstract read)
- Ananda Kumar 2026, "Alpha-Kitten: League Self-Play ... Exploding Kittens", http://arxiv.org/abs/2611.40291
  (abstract read)
- Yang et al. 2022, "PerfectDou: Dominating DouDizhu with Perfect Information Distillation",
  http://arxiv.org/abs/2203.16406
- Solinas, Rebstock, Sturtevant et al. 2023, "History Filtering in Imperfect Information Games: Algorithms and
  Complexity", http://arxiv.org/abs/2311.14651
- Rebstock et al. 2024, "Transformer Based Planning in the Observation Space with Applications to Trick Taking
  Card Games", http://arxiv.org/abs/2404.13150
- Baghal 2025, "Solving Pasur Using GPU-Accelerated CFR", http://arxiv.org/abs/2508.06559
- No Durak hits.

### S11 - arXiv, `search_query=ti:"Hearts" AND all:card`
- Hearts Gym (as S9). Others irrelevant.

### S12 - arXiv, `search_query=all:"Big Two"`
- Wu, Wu 2023 "Big Two and n-card poker probabilities", http://arxiv.org/abs/2309.00011. Rest irrelevant.

### S13 - arXiv, `search_query=all:"Gin Rummy"`
- Kelidari, Haghi, Salmani 2026, "A Gold-Standard Study of What Makes a Lightweight Game-Playing Agent Strong",
  http://arxiv.org/abs/2607.06854 (abstract read: rule-based Gin Rummy expert beats all trained agents 70-99%;
  best self-play stack reaches ~36% vs expert; NFSP and ISMCTS baselines).

### S14 - arXiv, `search_query=all:"Dou Dizhu"`
- Fan, Farina 2026, "GAE Falls Short in Imperfect-Information Self-Play RL", http://arxiv.org/abs/2605.19235
- Sokota et al. 2025, "Scalable Decision Making for Games of Imperfect Information", http://arxiv.org/abs/2511.07312
- Fan, Farina 2026, "Field-Time Transformers ...", http://arxiv.org/abs/2611.35759

### S15 - arXiv, `search_query=all:"determinization"`
- Dominated by automata theory. One relevant: Kowalski et al. 2026, "Dynamic Resource Allocation for Ensemble
  Determinization MCTS", http://arxiv.org/abs/2607.13007

### S16 - arXiv, `search_query=all:"Information Set Monte Carlo"`
- Goodman 2019, "Re-determinizing ISMCTS in Hanabi", http://arxiv.org/abs/1902.06075
- Di Palma, Lanzi 2018, "Traditional Wisdom and MCTS Face-to-Face in the Card Game Scopone",
  http://arxiv.org/abs/1807.06813
- Li, Guei, Wu 2026, "MAPLE: Multi-State Aggregated Policy Evaluation for AlphaZero in Imperfect-Information
  Games", http://arxiv.org/abs/2605.24139

## Semantic Scholar graph API

### S17 - Semantic Scholar, `paper/search?query=durak+card+game&fields=...&limit=40`
- FAILED: HTTP 429 on 5 attempts with 5-25 s backoff (unauthenticated rate limit). Retried later, see below.

### S18 - Semantic Scholar, `query=durak`
- FAILED: HTTP 429 on 5 attempts.

## Web search (WebSearch tool)

### S19 - Web, `Bonnet "The complexity of playing Durak" IJCAI 2016`
- E. Bonnet, "The Complexity of Playing Durak", IJCAI 2016, pp. 109-115, https://ijcai.org/proceedings/2016/23 ;
  author PDF https://perso.ens-lyon.fr/edouard.bonnet/publi/durak.pdf ; poster
  https://perso.ens-lyon.fr/edouard.bonnet/talk/durak-poster.pdf ; SZTAKI eprint https://eprints.sztaki.hu/9031/
  Verified: paper and poster PDFs downloaded and read with pypdf.

### S20 - Web, `Durak card game reinforcement learning`
- jorisperrenet/durak (MCTS in Python and Rust), https://github.com/jorisperrenet/durak
- aorliche/Durak ("Attempt to make a card-playing AI agent"), https://github.com/aorliche/Durak
- GitHub topic page https://github.com/topics/durak
- Reddit r/reinforcementlearning thread "AI for Durak" (mirror https://libreddit.winscloud.net/r/reinforcementlearning/comments/1fz3swl/ai_for_durak), not opened.
- No peer-reviewed RL-for-Durak paper.

### S21 - Web, `Durak card game artificial intelligence thesis`
- T. Rittig, "Artificial Intelligence for the Card Game Durak", bachelor thesis, Charles University, 2023,
  https://dspace.cuni.cz/handle/20.500.11956/179615
- I. Vahteristo, bachelor thesis on Moska (Finnish Durak relative), LUT 2023,
  https://lutpub.lut.fi/bitstream/10024/165592/1/Vahteristo_Ilmari_kandidaatintyo.pdf
- sersavn/durak-ai, https://github.com/sersavn/durak-ai

### S22 - Web, `Rittig "Artificial Intelligence for the Card Game Durak" Charles University abstract`
- Catalogue disagreement resolved: NUSL record (https://invenio.nusl.cz/record/521325) lists author Azamat
  Zarlykov, supervisor Adam Dingle, opponent Tobias Rittig. Confirmed from the thesis LaTeX source in
  github.com/AzamatZarlykov/Durak-AI (`\ThesisAuthor{Azamat Zarlykov}`, `\YearSubmitted{2023}`,
  `\Supervisor{Adam Dingle, M.Sc.}`). The dspace.cuni.cz landing page timed out twice (WebFetch and curl);
  NUSL returned 403. Thesis chapters 4-5 and tournament CSVs read from GitHub (verified).
- TU Berlin AlgoDat-SE student wiki page "Durak" (2025),
  https://wiki.neuro.tu-berlin.de/home/teaching/2025ss-AlgoDat-SE/WikiGames/Durak (read: MCTS+determinization,
  minimax, greedy, tournament results only in a figure; suggests ISMCTS as open).

### S23 - Web (WebFetch), https://github.com/jorisperrenet/durak
- Read: Durak with "reflecting" (transfer), DeterminizedMCTS, ISMCTS, ISMCTSFPV in Python/Rust, Elo plot vs
  random=1000, anecdotal human-vs-bot results; no controlled statistics in the README text.

### S24 - Web, `Zarlykov Durak artificial intelligence thesis Dingle ISMCTS results`
- No relevant hits (only general ISMCTS thesis: Whitehouse, York, https://etheses.whiterose.ac.uk/id/eprint/8117/).

### S25 - Semantic Scholar, `query=complexity+of+playing+durak` (succeeded after 4x 429)
- Bonnet 2016, IJCAI, citationCount 3, https://www.semanticscholar.org/paper/cd62f0911a8161a3b63aa749d8d839259d143e61
- Remaining hits irrelevant.

### S26 - Semantic Scholar, `paper/cd62f0911a8161a3b63aa749d8d839259d143e61/citations`
- Only 3 citing works, none about Durak: Baffier et al. 2016 "Hanabi is NP-hard, even for cheaters who look at
  their cards" (FUN 2016 / TCS 2017, doi 10.1016/j.tcs.2017.02.024); Bonnet, Saffidine "The Importance of Rank
  in Trick-Taking Card Games" (CorpusId 40781463). No follow-up complexity result on Durak found.

### S27 - Semantic Scholar, `query=durak+reinforcement+learning`
- FAILED: HTTP 429 on 5 attempts.

### S28 - Google Scholar via curl, `https://scholar.google.com/scholar?q=durak+card+game`
- FAILED: HTTP 200 but a "Verifying..." JavaScript bot-check page, no results.

### S29 - DuckDuckGo HTML via curl, `https://html.duckduckgo.com/html/?q=durak+card+game+reinforcement+learning`
- FAILED: HTTP 202 anomaly/captcha page (anomaly.js), no results.

## GitHub

### S30 - GitHub, `gh search repos durak --limit 50 --sort stars`
- Relevant AI repos (stars, last push): jorisperrenet/durak (11, MCTS); veniamin-ilmer/durak-analysis (9, Rust,
  heuristic strategy win rates); janEbert/rldurak (8, "Bachelor's thesis on RL for Durak"); sersavn/durak-ai (8,
  under construction); dmhacker/jester (7, C++, MCTS/ISMCTS/pure CFR); mildbyte/durak (5, Haskell, heuristic +
  endgame minimax); guiqiqi/DurakRobot (4, C++ weight-based bot, Chinese README); AzamatZarlykov/Durak-AI (4,
  thesis); KremlevLev/flydurak (6, fruit-fly connectome as recurrent Durak policy, demo); ngoxuanphong/ENV (20,
  multi-game RL env library that contains a Durak env, src/Agent/*/Durak). Many others are game implementations
  or Durak Online bots/cheat tools (Numenorean/DurakOnlineBot, es3n1n/durak-bot).

### S31 - GitHub, `gh search repos "durak reinforcement"`
- iindyk/DurakReinforcementLearning (Java, 2018, 0 stars, README one line, no results);
  LevRoz630/durak-reinforcement-learning (this project).

### S32 - GitHub, `gh search repos "durak ai"`
- artume99/Durak-AI (Hebrew Univ. course, minimax/expectimax/genetic); renata-ramil/durak-ai (transfer Durak,
  expectiminimax + belief tracker; README: beats random 84% of 100 games with card memory vs 62% without);
  NicholasOssine/durak-ai (Rust ISMCTS, README empty via API); Semion4ik/durak-ai-case-study (PyTorch agent,
  paired held-out evaluation, +3.2 to +3.4 pp gains between checkpoints, 95% CI given; source not public);
  ami12111/durak (C++ open-card endgame solver alpha-beta + PIMC/MCTS midgame + NN, Russian README);
  kartegnik/durak-ai-advisor (recurrent PPO trained on player-visible info, optional IS search, screen
  recognition advisor); trewqpoiuuy/DurakAI (2016); many empty repos.

### S33 - GitHub, `gh search repos "durak mcts"`
- 0 results (MCTS repos found under other queries).

### S34 - GitHub, `gh search repos дурак`
- Only game implementations / Telegram bots (e.g. Karamax/DurakTournamentServer "tournament server for Durak",
  2021). No AI research repos.

### S35 - GitHub API, README/tree reads of janEbert/rldurak (verified)
- Thesis PDF thesis/rldurak.pdf read with pypdf: Jan Ebert, "Reinforcement Learning for Durak", bachelor thesis,
  Cognitive Informatics, Faculty of Technology (university not named in text; Faculty of Technology + Cognitive
  Informatics suggests Bielefeld, unverified), 13 Nov 2017. DDPG adapted to Durak.
- Ebert thesis results (verified, read with pypdf): 2-player; reduced 12-card/3-card-hand Durak first (best
  total win rates vs random bots ~43-45%, 60% never reliably passed); then 36-card / 52-card full game: exp 21
  (52 cards) total 56.20%, ~80% at end vs random bots; exp 22 ~70% after episode 3000; exp 34 DDPG self-play
  (two learners) 5000 episodes, player 1 won 2952 vs 2048, never evaluated after self-play "due to time
  constraints". Conclusion: "whether durak can be classified as a game of skill cannot yet be answered".

## Libraries (GitHub API)

### S36 - GitHub API, RLCard `rlcard/envs` listing
- Envs: blackjack, bridge, doudizhu, gin_rummy, leducholdem, limitholdem, mahjong, nolimitholdem, uno.
  Durak NOT included (verified).

### S37 - GitHub API, OpenSpiel `open_spiel/games` and `open_spiel/python/games` listings
- 90+ games incl. bridge, crazy_eights, cribbage, dou_dizhu, euchre, gin_rummy, go_fish, hanabi, hearts,
  oh_hell, skat, spades, tarok, tiny_bridge. Durak NOT included (verified). `gh search issues/prs durak
  --repo google-deepmind/open_spiel`: no results.

### S38 - GitHub API, PettingZoo `pettingzoo/classic` listing
- chess, connect_four, go, hanabi, leduc_holdem, rps, texas_holdem(_no_limit), tictactoe, rlcard_envs.
  Durak NOT included (verified). Issue search "durak": none.

### S39 - GitHub, `gh search issues durak --repo datamllab/rlcard`
- Issue #64 "Expansion into other Shedding games" (2020-01-22, still open), lists Russian Durak among
  candidates; maintainers asked which are widely played; never added.
  https://github.com/datamllab/rlcard/issues/64

### S40 - GitHub code search, `gh search code durak --extension py`
- smnguyen/ml-durak (2013, code for the CS229 report, README empty) -> dates S0 to ~2013.
- Morgan-Griffiths/Durak (2018, "Game Env for training on Durak", attack/defend models).
- MilyaushaShamsutdinova/durak_rl_agent (2024, "RL agent for playing Durak", no results in README).
- Bretley/durakBot (2019, NEAT neuroevolution).
- maxmarsakov/durak-project (HUJI AI course 2022, DQN on an RLCard-style Durak port; report not in repo).

### S41 - GitHub code search, `durak dqn` / `durak ppo` / `durak "self-play"` / `durak cfr`
- Only maxmarsakov/durak-project notebooks/Train_Durak_DQN.ipynb. Others: 0 results.

## Russian-language sources

### S42 - CyberLeninka HTML search `https://cyberleninka.ru/search?q=` for "карточная игра дурак",
  "подкидной дурак", "дурак обучение с подкреплением"
- FAILED: HTTP 403 "Browser verification" for all three.

### S43 - CyberLeninka JSON API (POST /api/search), `карточная игра дурак искусственный интеллект`
- 8 results, 2 relevant (both verified via WebFetch of the article pages):
  - A. F. Lyakhov, I. M. Trishin, "Компьютерное моделирование поведения игрока в интеллектуальной карточной игре
    с помощью нейронной сети" (Computer modelling of player behaviour in an intellectual card game with a
    neural network), Komp'yuternye instrumenty v obrazovanii (Computer Tools in Education), 2013.
    https://cyberleninka.ru/article/n/kompyuternoe-modelirovanie-povedeniya-igroka-v-intellektualnoy-kartochnoy-igre-s-pomoschyu-neyronnoy-seti
  - A. F. Lyakhov, S. V. Fevralskikh, "Самообучающаяся программа управления компьютером в карточных играх,
    созданная на основе теории нечётких множеств" (Self-learning card-game program based on fuzzy sets),
    Computer Tools in Education, 2007.
    https://cyberleninka.ru/article/n/samoobuchayuschayasya-programma-upravleniya-kompyuterom-v-kartochnyh-igrah-sozdannaya-na-osnove-teorii-nechyotkih-mnozhestv

### S44 - CyberLeninka JSON API, `дурак нейросеть`
- 35 results, none about the card game (literature, folklore). No relevant hits.

### S45 - CyberLeninka JSON API, `игра в дурака обучение с подкреплением`
- 131 results; only Lyakhov & Trishin 2013 (as S43) relevant.

### S46 - Web, `дурак карточная игра искусственный интеллект обучение с подкреплением`
- Only GitHub repos already found (S20, S30), Rust crate `durak` on docs.rs (https://docs.rs/crate/durak/1.0.0,
  has src/game/ai.rs, not inspected), unrelated RL card-game papers. No Russian research article.

### S47 - Web, `habr подкидной дурак нейросеть бот`
- qna.habr.com threads (https://qna.habr.com/q/86850, https://qna.habr.com/q/1126738): rule-based bot
  questions, no results.
- trolley813, "Игра (не) для дураков. Пишем AI для «Дурака» (часть 1)", Habr, 24 Jan 2019,
  https://habr.com/ru/post/437346 (verified: heuristic hand-evaluation function, no win-rate numbers;
  same author as github trolley813/OpenFool).

### S48 - Web, `игра дурак сложность алгоритм PSPACE эндшпиль`
- Only Bonnet 2016 (S19) and its poster/talk. No Russian-language complexity work; no follow-up.

### S49 - Web, `"durak" card game "first player advantage" OR "first-move advantage" simulation`
- No study quantifying seat/first-mover advantage. Wikipedia "Durak" (https://en.wikipedia.org/wiki/Durak)
  asserts (no data) a strong first-attacker advantage with 6 players. Board Game Arena hosts Durak
  (https://en.boardgamearena.com/gamepanel?game=durak) - possible human game data source, not checked.

## Related card-game RL and general imperfect-information methods

### S50 - arXiv API, `id_list=` lookup of 19 known IDs (metadata + abstracts read, verified)
- Heinrich, Silver 2016, NFSP, http://arxiv.org/abs/1603.01121
- Moravcik et al. 2017, DeepStack, http://arxiv.org/abs/1701.01724 (Science 2017)
- Brown, Bakhtin, Lerer, Gong 2020, ReBeL, http://arxiv.org/abs/2007.13544 (NeurIPS 2020)
- Schmid et al. 2021/2023, Student of Games, http://arxiv.org/abs/2112.03178 (Science Advances 9, eadg3256)
- Zha et al. 2021, DouZero, http://arxiv.org/abs/2106.06135 (ICML 2021)
- Li et al. 2020, Suphx, http://arxiv.org/abs/2003.13590
- Perolat et al. 2022, DeepNash / R-NaD (Stratego), http://arxiv.org/abs/2206.15378 (Science 2022)
- Zha et al. 2019, RLCard, http://arxiv.org/abs/1910.04376 ; Lanctot et al. 2019, OpenSpiel, http://arxiv.org/abs/1908.09453
- Huang, Ontanon 2020, invalid action masking, http://arxiv.org/abs/2006.14171 (FLAIRS 35, 2022)
- Lisy, Bowling 2016/17, Local Best Response, http://arxiv.org/abs/1612.07547 ; Timbers et al. 2020 ISMCTS-BR
  approximate exploitability, http://arxiv.org/abs/2004.09677
- Yang et al. 2022, PerfectDou, http://arxiv.org/abs/2203.16406 ; Charlesworth 2018 Big 2 PPO,
  http://arxiv.org/abs/1808.10442 ; Sokota et al. 2022 MMD, http://arxiv.org/abs/2206.05825 ;
  Brown et al. 2019 Deep CFR, http://arxiv.org/abs/1811.00164 ; Niklaus et al. 2019 card-game AI survey (Jass),
  http://arxiv.org/abs/1906.04439 ; Cohensius et al. 2019 Bidding in Spades, http://arxiv.org/abs/1912.11323

### S51 - Web, `Long Sturtevant Buro Furtak "Understanding the success of perfect information Monte Carlo sampling in game tree search" AAAI 2010`
- Long, Sturtevant, Buro, Furtak, AAAI 2010, pp. 134-140, doi 10.1609/aaai.v24i1.7562,
  https://ojs.aaai.org/index.php/AAAI/article/view/7562 (summary from search result; full text not read).

### S52 - Web, `Frank Basin "Search in games with incomplete information" bridge strategy fusion non-locality 1998`
- Frank, Basin, "Search in games with incomplete information: a case study using Bridge card play",
  Artificial Intelligence 100(1-2):87-123, 1998 (DBLP https://dblp.org/rec/journals/ai/FrankB98.html).
- Cazenave, Ventos 2019, "The alpha-mu search algorithm for the game of Bridge", http://arxiv.org/abs/1911.07960
- Perfect Information Monte Carlo with Postponing Reasoning, 2024, https://arxiv.org/abs/2408.02380

### S53 - Web, `Cowling Powley Whitehouse "Information Set Monte Carlo Tree Search" 2012 IEEE TCIAIG ...`
- Cowling, Powley, Whitehouse, "Information Set Monte Carlo Tree Search", IEEE TCIAIG 4(2):120-143, 2012,
  https://eprints.whiterose.ac.uk/75048/ ; Whitehouse PhD thesis (York),
  https://etheses.whiterose.ac.uk/id/eprint/8117/

### S54 - Web, `Brown Sandholm Libratus Science 2018 ... Pluribus ... 2019`
- Brown, Sandholm, "Superhuman AI for heads-up no-limit poker: Libratus beats top professionals", Science 359,
  2018 (147 mbb/hand vs pros, per CMU news https://www.cmu.edu/news/stories/archives/2017/december/ai-inner-workings.html)
- Brown, Sandholm, "Superhuman AI for multiplayer poker", Science 365, 2019 (Meta blog
  https://ai.meta.com/blog/pluribus-first-ai-to-beat-pros-in-6-player-poker/)

### S55 - Web, `Wisser Schnapsen "perfect information Monte Carlo" expert-level card playing agent IJCAI 2015`
- F. Wisser, "An Expert-Level Card Playing Agent Based on a Variant of Perfect Information Monte Carlo Sampling",
  IJCAI 2015, pp. 125-130, https://ijcai.org/proceedings/2015/25 (author from prior knowledge + reference list;
  search result did not show author line)
- Buro, Long, Furtak, Sturtevant, "Improving State Evaluation, Inference, and Search in Trick-Based Card Games",
  IJCAI 2009, https://ijcai.org/proceedings/2009/236
- Ginsberg, "GIB: Steps Toward an Expert-Level Bridge-Playing Program", IJCAI 1999,
  https://ijcai.org/proceedings/1999/84 ; JAIR 2001 version http://arxiv.org/abs/1106.0669

### S56 - Web, `Sievers Helmert Doppelkopf UCT ... ; Buro ... Skat 2009`
- Sievers, Helmert, "A Doppelkopf Player Based on UCT", KI 2015, LNCS 9324:151-165,
  https://ai.dmi.unibas.ch/papers/sievers-helmert-ki2015.pdf
- Solinas, Rebstock, Buro, "Improving Search with Supervised Learning in Trick-Based Card Games", AAAI 2019,
  http://arxiv.org/abs/1903.09604

### S57 - Web, `Moska OR Skitgubbe card game AI agent reinforcement learning`
- Vahteristo 2023 LUT thesis (Moska, NN trained on simulated games) and code https://github.com/ilmari99/MoskaEngine
- No Skitgubbe AI work beyond Valet (S10).

### S58 - Web, `card game reinforcement learning ablation "card counting" OR "card tracking" observation value of memory imperfect information`
- No study ablating card tracking in a card-game RL agent. Nearest: OpenHoldem (http://arxiv.org/abs/2012.06168)
  action-history ablation hurts poker agent; Stanford AA228 blackjack report
  (https://web.stanford.edu/class/aa228/reports/2019/final69.pdf) history not significant (snippet only).

### S59 - Web, `"Durak" "imperfect information" game paper determinization OR "information set"`
- No Durak-specific determinization/ISMCTS paper. Only Bonnet 2016 and general PIMC/ISMCTS papers
  (Bitan, Kraus 2017 http://arxiv.org/abs/1709.09451).

### S60 - Web, `Schnapsen closing talon perfect information endgame solver; card game "deck is exhausted" exact endgame solving alpha-beta`
- markus7800 blog, open-card Schnapsen solved by alpha-beta in a fraction of a second,
  https://markus7800.github.io/blog/AI/schnapsen.html (not opened)
- Furtak PhD thesis (Alberta 2013), Skat endgame tables,
  https://era.library.ualberta.ca/items/df9f1055-df09-43ed-910b-38da4e9d0792
- Ganzfried, Sandholm, "Endgame Solving in Large Imperfect-Information Games", AAMAS 2015,
  https://aamas.csc.liv.ac.uk/Proceedings/aamas2015/aamas/p37.pdf
- Siefke 2026 TU Berlin BA thesis (opened with pypdf): it is about Konane, not Durak. Not relevant.

### S61 - Semantic Scholar retry, `durak+card+game`, `durak+reinforcement+learning`, `podkidnoy+durak`
- FAILED again (HTTP 429, background job still blocked at time of writing).

### S62 - Web, `дурак вероятность ничьи преимущество первого хода статистика партий`
- No Durak draw-rate or first-move statistics. Habr thread on fairness of a Durak mobile app's shuffle
  (https://habr.com/ru/post/887700, https://habr.com/en/articles/935382), chess first-move articles. No relevant hits.

### S63 - arXiv, `all:"first-player advantage" AND all:game`
- 3 results, none about card games. No relevant hits.

### S64 - arXiv, `all:"cheating" AND all:"card game" AND all:"perfect information"`
- Bitan, Kraus 2017 (as S59). No Durak hits.

### S65 - arXiv, `all:"oracle" AND all:"imperfect information" AND all:"card"`
- 0 results.

## Summary of source coverage
- arXiv API: S1-S16, S50, S63-S65 (works). Semantic Scholar: S17, S18, S25-S27, S61 (mostly HTTP 429; two
  calls succeeded). Google Scholar: S28 (bot check, failed). DuckDuckGo: S29 (captcha, failed). WebSearch tool:
  S19-S24, S46-S49, S51-S60, S62. GitHub: S30-S41. CyberLeninka: S42 (403), S43-S45 (JSON API works).
  eLibrary.ru: not attempted separately (CyberLeninka and web search covered Russian sources; eLibrary
  requires login for search) - gap.

## Targeted gap search: endgame determination (H1/H2), 2026-12-07

Question: in 2-player Podkidnoy Durak, (a) what fraction of games are already decided (game-theoretic value)
when the talon runs out, (b) how much does exact endgame play gain over a heuristic such as lowest-card-first,
(c) does a learned midgame policy add anything once both sides play the endgame exactly?

### S66 - arXiv API, `search_query=all:durak+AND+all:endgame`
- 0 results. No relevant hits.

### S67 - arXiv API, `search_query=all:"perfect information" AND all:endgame AND all:"card game"`
- 0 results. No relevant hits.

### S68 - arXiv API, `search_query=abs:"endgame" AND abs:"talon"`
- 0 results. No relevant hits.

### S69 - Semantic Scholar, `query=durak+endgame`
- FAILED: HTTP 429 on 5 attempts.

### S70 - Semantic Scholar, `query=card+game+endgame+perfect+information+solver`
- FAILED: HTTP 429 on 5 attempts.

### S71 - GitHub, `gh search repos "durak endgame"`
- mklopot/durak_solver (2016, "Solves the Transfer Durak endgame", files durak.py/tree.py, no README, no stats).
- larsenbier/Durak-Endgame-Monte-Carlo-Tree-Search (2026, README read, verified): 2-player transfer Durak;
  heuristic early game, determinised MCTS once the talon has fewer than 4 cards ("Hybrid"). Over 100 games per
  setting: heuristic beats random about 85%; pure MCTS beats heuristic about 70%; **Hybrid beats heuristic
  85-90%**. MCTS uses sampled determinisations, not exact solving, and starts before the talon is empty.

### S72 - GitHub, `gh search repos "durak solver"`
- gerdaroot/durak-solver (2026, iOS assistant for 2-player podkidnoy; README read): once no unknown cards
  remain, it does an exhaustive endgame search ("полный перебор концовки"), capped at 300,000 positions and
  13 cards in total, with a heuristic fallback otherwise. No statistics.
- matthewnhorowitz-bot/durak-solver (2026, 3-6 players, 52 cards, odds-based advisor; no endgame stats).
- eagledb14/durak-solver (2023, course report PDF read): multi-player simplified Durak, alpha-beta/naive agents;
  win tables vs random/naive only; no endgame analysis.

### S73 - GitHub, `gh search repos "durak minimax"`
- 0 results.

### S74 - GitHub code search: `durak endgame`, `durak "perfect information"`, `дурак эндшпиль`, `durak minimax endgame`
- Only AndrasMarro/Betly CHANGELOG.md (unrelated) for the first; 0 results for the others.

### S75 - Web, `durak endgame solver perfect information after deck empty minimax win rate`
- Only Bonnet 2016 (+ poster), Furtak Skat thesis, unrelated solved-game papers (Collapsi, Nine Men's Morris).
  No Durak endgame statistics.

### S76 - Web, `durak exact solver statistics "game-theoretic value" deck exhausted`
- Only Bonnet 2016 and general solved-game papers (Othello solved, arXiv 2310.19387). No relevant hits.

### S77 - Web (Russian), `дурак эндшпиль полная информация перебор минимакс конец колоды`
- Rules pages (ru.ruwiki, znanierussia, kp.ru), Habr comments on 437346 (claim: a good Durak AI is "90% card
  counting", opinion only). No relevant hits.

### S78 - Web (Russian), `подкидной дурак решатель концовки "колода закончилась" анализ`
- Yandex Games app with 30 Durak tactical endgame puzzles (https://yandex.ru/games/app/613711, not opened):
  evidence that "win the ending in N moves" positions exist, no statistics. pagat rules. No relevant hits.

### S79 - CyberLeninka JSON API: `дурак эндшпиль` (6, none relevant), `карточная игра дурак перебор вариантов`
  (5; one possibly relevant: "Алгоритмы и программы управления компьютером в азартных играх, созданные на основе
  теории нечётких множеств", 2006, https://cyberleninka.ru/article/n/algoritmy-i-programmy-upravleniya-kompyuterom-v-azartnyh-igrah-sozdannye-na-osnove-teorii-nechyotkih-mnozhestv
  - article page 403 to WebFetch, content unverified; title suggests the fuzzy-set line of Lyakhov et al.),
  `игра дурак минимакс` (0).

### S80 - Re-read of previously found works for endgame statistics (verified sources from S0, S19, S22, S30, S35, S43)
- CS229 (S0): SimpleHandicappedAgent (lowest-card until talon empty, then **random**) beats SimpleAgent only about
  15%, i.e. heuristic endgame vs random endgame is about 85:15. Minimax v1/v2 (SimpleAgent midgame + 4-ply
  minimax with TD-learned evaluation in the endgame) "still do not reach or exceed the performance of
  SimpleAgent"; exact numbers only in plots. No fraction-decided statistic. No exact solver.
- Zarlykov 2023 (S22): defines early game/end game at deck depletion; Smart agent uses Bonnet weaknesses only
  in the endgame; Minimax uses depth limit + heuristic (hand-size weight x15 in endgame). No endgame-specific
  experiment, no fraction-decided statistic, no exact-endgame ablation.
- Bonnet 2016 (S19): worst-case complexity only (PSPACE-complete, NP-hard defence); no empirical statistics.
- veniamin-ilmer/durak-analysis (S30): heuristic endgame rules only ("attack with doubles at the end" +4.5 pp,
  "give trump Ace first at the end" +0.5 pp); no search, no fraction-decided.
- mildbyte/durak (S30): exact endgame minimax with caching and canonical forms in code; README reports no
  statistics; code not run.
- ami12111/durak (S32): open-card endgame alpha-beta solver + NN; repo has only Elo state files (anchor 1500,
  anchor_v2 1893.42), no endgame statistics.
- Lyakhov et al. 2007/2013 (S43): learn bout-level cover/take decisions; no endgame analysis.
- Ebert 2017 (S35): no endgame component.
