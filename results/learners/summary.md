| Learner | Seed | Final score [95% CI] | Win / draw / loss | Games to 0.3 / 0.4 / 0.5 | AUC | Games/s |
|---|---|---|---|---|---|---|
| DQN control (vs SimpleAgent) | 1 | running (last checkpoint 220,000) | - | 80,000 / 140,000 / 200,000 | - | 15 |
| DQN control (vs SimpleAgent) | 2 | running (last checkpoint 120,000) | - | 100,000 / - / - | - | 16 |
| NFSP (average policy) | 1 | 0.219 [0.207, 0.232] | 0.210 / 0.019 / 0.771 | - / - / - | 0.185 | 52 |
| NFSP (average policy) | 2 | 0.208 [0.195, 0.221] | 0.201 / 0.015 / 0.784 | - / - / - | 0.187 | 57 |
| PPO | 1 | 0.709 [0.696, 0.723] | 0.689 / 0.041 / 0.271 | 20,096 / 20,096 / 40,064 | 0.638 | 189 |
| PPO | 2 | running (last checkpoint 1,024) | - | - / - / - | - | 138 |
| DMC | 1 | 0.605 [0.590, 0.620] | 0.583 / 0.045 / 0.372 | 20,032 / 180,032 / 280,000 | 0.440 | 271 |
| Clone SimpleAgent, then PPO | 1 | 0.692 [0.678, 0.706] | 0.669 / 0.045 / 0.285 | 5,000 / 5,000 / 20,104 | 0.657 | 186 |

- DQN control (vs SimpleAgent): no finished seed
- NFSP (average policy): loses to SimpleAgent, mean final score over finished seeds 0.214
- PPO: beats SimpleAgent, mean final score over finished seeds 0.709
- DMC: beats SimpleAgent, mean final score over finished seeds 0.605
- Clone SimpleAgent, then PPO: beats SimpleAgent, mean final score over finished seeds 0.692
