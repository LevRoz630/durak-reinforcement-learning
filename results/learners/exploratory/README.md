# Exploratory analyses (not preregistered)

`nfsp_s<seed>_components_<games>.json`: scripts/nfsp_diagnostic.py on the NFSP checkpoints of each finished seed at
40,000, 200,000 and 400,000 games. Each file evaluates three policies from the same checkpoint
against SimpleAgent (seat-swapped, 1,000 deals from seed 2,000,000): the average policy sampled
(NFSP's output, the preregistered metric), the average policy greedy, and the best-response
Q-network greedy. Seed 1 run on 8 Dec 2026 after the seed 1 run finished, to see why NFSP's
preregistered score was low; seed 2 run at 13:25 UTC 8 Dec after its run finished, same settings.
