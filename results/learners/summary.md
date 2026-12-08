| Learner | Seed | Final score [95% CI] | Win / draw / loss | Games to 0.3 / 0.4 / 0.5 | AUC | Games/s |
|---|---|---|---|---|---|---|
| DQN control (vs SimpleAgent) | 1 | running (last checkpoint 40,000) | - | - / - / - | - | 19 |
| NFSP (average policy) | 1 | running (last checkpoint 140,032) | - | - / - / - | - | 55 |
| PPO | 1 | running (last checkpoint 12,032) | - | - / - / - | - | 175 |
| DMC | 1 | 0.605 [0.590, 0.620] | 0.583 / 0.045 / 0.372 | 20,032 / 180,032 / 280,000 | 0.440 | 271 |

- DQN control (vs SimpleAgent): no finished seed
- NFSP (average policy): no finished seed
- PPO: no finished seed
- DMC: beats SimpleAgent, mean final score over finished seeds 0.605
- Clone SimpleAgent, then PPO: no finished seed
