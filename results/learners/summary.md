| Learner | Seed | Final score [95% CI] | Win / draw / loss | Games to 0.3 / 0.4 / 0.5 | AUC | Games/s |
|---|---|---|---|---|---|---|
| DQN control (vs SimpleAgent) | 1 | running (last checkpoint 80,000) | - | 80,000 / - / - | - | 17 |
| NFSP (average policy) | 1 | running (last checkpoint 240,000) | - | - / - / - | - | 54 |
| PPO | 1 | 0.709 [0.696, 0.723] | 0.689 / 0.041 / 0.271 | 20,096 / 20,096 / 40,064 | 0.638 | 189 |
| DMC | 1 | 0.605 [0.590, 0.620] | 0.583 / 0.045 / 0.372 | 20,032 / 180,032 / 280,000 | 0.440 | 271 |

- DQN control (vs SimpleAgent): no finished seed
- NFSP (average policy): no finished seed
- PPO: beats SimpleAgent, mean final score over finished seeds 0.709
- DMC: beats SimpleAgent, mean final score over finished seeds 0.605
- Clone SimpleAgent, then PPO: no finished seed
