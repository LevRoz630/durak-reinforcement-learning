| Learner | Seed | Final score [95% CI] | Win / draw / loss | Games to 0.3 / 0.4 / 0.5 | AUC | Games/s |
|---|---|---|---|---|---|---|
| DQN control (vs SimpleAgent) | 1 | 0.503 [0.488, 0.519] | 0.480 / 0.046 / 0.473 | 80,000 / 140,000 / 200,000 | 0.441 | 14 |
| DQN control (vs SimpleAgent) | 2 | 0.517 [0.502, 0.533] | 0.490 / 0.055 / 0.455 | 100,000 / 180,000 / 400,000 | 0.369 | 14 |
| DQN control (vs SimpleAgent) | 3 | 0.411 [0.396, 0.427] | 0.392 / 0.040 / 0.569 | 100,000 / 140,000 / - | 0.348 | 15 |
| NFSP (average policy) | 1 | 0.219 [0.207, 0.232] | 0.210 / 0.019 / 0.771 | - / - / - | 0.185 | 52 |
| NFSP (average policy) | 2 | 0.208 [0.195, 0.221] | 0.201 / 0.015 / 0.784 | - / - / - | 0.187 | 57 |
| NFSP (average policy) | 3 | 0.264 [0.250, 0.277] | 0.254 / 0.019 / 0.727 | - / - / - | 0.203 | 58 |
| PPO | 1 | 0.709 [0.696, 0.723] | 0.689 / 0.041 / 0.271 | 20,096 / 20,096 / 40,064 | 0.638 | 189 |
| PPO | 2 | 0.693 [0.679, 0.707] | 0.671 / 0.044 / 0.285 | 8,064 / 40,064 / 40,064 | 0.643 | 190 |
| PPO | 3 | 0.704 [0.689, 0.718] | 0.684 / 0.040 / 0.277 | 20,096 / 40,064 / 60,032 | 0.630 | 193 |
| DMC | 1 | 0.605 [0.590, 0.620] | 0.583 / 0.045 / 0.372 | 20,032 / 180,032 / 280,000 | 0.440 | 271 |
| DMC | 2 | 0.601 [0.586, 0.615] | 0.577 / 0.048 / 0.376 | 60,032 / 160,000 / 260,032 | 0.443 | 280 |
| DMC | 3 | 0.573 [0.558, 0.588] | 0.550 / 0.045 / 0.405 | 20,032 / 140,032 / 240,000 | 0.452 | 278 |
| Clone SimpleAgent, then PPO | 1 | 0.692 [0.678, 0.706] | 0.669 / 0.045 / 0.285 | 5,000 / 5,000 / 20,104 | 0.657 | 186 |
| Clone SimpleAgent, then PPO | 2 | 0.705 [0.691, 0.719] | 0.686 / 0.038 / 0.276 | 5,000 / 5,000 / 12,040 | 0.655 | 186 |
| Clone SimpleAgent, then PPO | 3 | 0.698 [0.684, 0.712] | 0.675 / 0.046 / 0.279 | 5,000 / 5,000 / 12,040 | 0.657 | 193 |

- DQN control (vs SimpleAgent): not decided, mean final score over finished seeds 0.477
- NFSP (average policy): loses to SimpleAgent, mean final score over finished seeds 0.230
- PPO: beats SimpleAgent, mean final score over finished seeds 0.702
- DMC: beats SimpleAgent, mean final score over finished seeds 0.593
- Clone SimpleAgent, then PPO: beats SimpleAgent, mean final score over finished seeds 0.699
