# AI-Driven Vehicle Path Planning Using Deep Reinforcement Learning in Smart Manufacturing

**A simulation-based comparison of A\*, Dijkstra, DQN and PPO for Automated Guided Vehicle (AGV) navigation**
Smart Manufacturing (IN317) — John 1133506, Alice 1133516, Aziz 1133566, Aki 1133571

This folder is the working implementation of the project proposal: a 10 × 10 smart-factory
grid, two classical planners (A\*, Dijkstra), two deep reinforcement learning agents
(DQN, PPO) trained with Stable-Baselines3, and the evaluation on 100 predefined test
episodes per test set — the four algorithms listed in the proposal's Related Work table.

---

## Results at a glance

| Test set (100 episodes each) | A\* | Dijkstra | DQN | PPO |
|---|---|---|---|---|
| **Success rate** — base layout, unseen start–goal pairs | 100% | 100% | 100% | 100% |
| **Success rate** — modified layouts, never seen in training | 100% | 100% | 66% | 67% |
| Path length vs optimal (successful episodes, base / modified) | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.01 | 1.00 / 1.01 |
| Energy proxy (tasks all four solved, base / modified) | 9.8 / 9.2 | 9.8 / 9.2 | 9.9 / 9.2 | 9.9 / 9.2 |
| Episodes with a collision attempt (base / modified) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 10 |
| Cells searched per task (base / modified) | 16.0 / 19.3 | 44.2 / 45.1 | – | – |
| Computation per task, base layout (CPU) | 0.05 ms | 0.09 ms | 1.4 ms | 2.9 ms |

**What the results show**

1. **O1 – Navigation success: achieved by both DRL agents.** On the factory layout they were
   trained on, DQN and PPO reach the destination in 100% of unseen tasks, along the shortest
   or almost the shortest path, without hitting anything.
2. **O2 – Algorithm comparison:**
   - **A\* vs Dijkstra:** always the same path length (verified on 2,000 extra random tasks),
     but A\* searches about 2.5× fewer cells (16 vs 44) thanks to its distance heuristic.
   - **DRL vs classical:** on the known layout, DQN and PPO match the classical planners in
     success, path length and energy proxy. They do not beat them, and each decision costs
     more computation (a neural-network pass of 0.17–0.35 ms vs one plan of 0.05–0.09 ms).
   - **DQN vs PPO:** same final quality, but PPO learned much faster
     (82% validation success after 150k steps vs 40% for DQN).
3. **O3 – Adaptability: limited for both DRL agents.** When machines or shelves are moved,
   DQN and PPO drop to 66–67% while A\* and Dijkstra stay at 100% because they simply re-plan
   on the new map. The drop depends on whether the change blocks the route the agent learned:

   | Modified layouts | A\* | Dijkstra | DQN | PPO |
   |---|---|---|---|---|
   | Change blocks the usual route (n = 41) | 100% | 100% | 24% | 27% |
   | Usual route still open (n = 59) | 100% | 100% | 95% | 95% |

4. **How the DRL agents fail:** DQN never crashes — all 34 failures are loops between two
   cells. PPO fails in two ways: 23 loops, and 10 episodes where it keeps pushing into a
   machine that was moved onto its learned route.
5. **Layout-randomised training (ablation)** did not improve adaptability: overall success on
   modified layouts was 58% (DQN) and 59% (PPO), slightly below the agents trained on the base
   layout only. It helped DQN a little when the route was blocked (32% vs 24%), but cost
   accuracy elsewhere. With 100 test episodes, differences under about 10 percentage points
   are not significant.

**Conclusion:** in a known, static factory layout, trained DQN and PPO agents perform as well
as A\* and Dijkstra. They do not automatically exceed the classical planners, they cost more
computation per decision, and they generalise poorly to layout changes that block their
learned routes. Among the classical planners, A\* reaches the same optimal path as Dijkstra
with far less search.

---

## Project structure

```
factory_env.py     Gymnasium environment: 10x10 factory grid, 4 actions, reward table, modified layouts
planners.py        A* and Dijkstra (shared best-first search; A* adds the Manhattan heuristic)
train_rl.py        DQN / PPO training with Stable-Baselines3 (+ validation curve, best checkpoint)
evaluate.py        100 predefined test episodes per test set, all metrics
visualize.py       Figures and the AGV demo GIF
make_notebook.py   Builds the Google Colab notebook
AGV_DRL_vs_Classical_Colab.ipynb   One-click Colab version of the whole pipeline
requirements.txt   Python packages

Created when you run the scripts:
models/            Trained agents: dqn_fixed, ppo_fixed (main), dqn_random, ppo_random (ablation)
                   <name>.zip = best validation checkpoint, <name>_final.zip = last step
results/           summary.json, per-episode episodes.csv / episodes.json, training logs
figures/           success_rate, efficiency, modified_breakdown, ablation, learning_curve, routes (.png),
                   agv_demo.gif
```

## How to run

```bash
pip install -r requirements.txt
python train_rl.py --algo dqn --mode fixed  --threads 1   # about 10 min on a laptop CPU
python train_rl.py --algo ppo --mode fixed  --threads 1   # about 14 min
python train_rl.py --algo dqn --mode random --threads 1   # ablation (optional)
python train_rl.py --algo ppo --mode random --threads 1   # ablation (optional)
python evaluate.py                                        # prints and saves all metrics
python visualize.py                                       # writes figures/ and the demo GIF
```

Or open `AGV_DRL_vs_Classical_Colab.ipynb` in Google Colab and choose *Runtime → Run all*.
This package contains the code only. Train the agents first; `evaluate.py` and `visualize.py` read the models and results they create.

---

## Design details

**Environment (matches the proposal)**
- One AGV, 10 × 10 grid, 26 obstacle cells (machines and storage shelves), all aisles connected.
- Actions: up, down, left, right. Trying to enter an obstacle or leave the map = the AGV
  stays in place and the attempt is counted as a collision.
- Episode ends at the destination or after 100 steps (= failure).
- **State:** current AGV position, destination position, full obstacle map, relative
  direction to the goal, and whether each neighbouring cell is blocked (306 values).

**Classical planners.** A\* and Dijkstra share one best-first search on the 4-connected grid
(unit step cost). Dijkstra orders cells by distance from the start; A\* adds the Manhattan
distance to the goal, which never overestimates on this grid, so both return a shortest path.
Each plans once at the start of an episode on the current map, then the AGV follows the plan.

**Reward (both DRL agents)**

| Behaviour | Reward |
|---|---|
| Reaches destination | +100 |
| Each movement step | −1 |
| Attempts to enter an obstacle | −10 |
| Shaping term (added in tuning) | `γ·φ(s') − φ(s)`, φ = −Manhattan distance to goal |

The proposal noted that reward values "may be adjusted during training." With the original
three rewards alone, DQN did **not** converge (0–6% validation success after 180k steps,
see `results/tuning_runs/`). Following the proposal's risk plan ("tune the reward
function"), a *potential-based* shaping term was added. This type of shaping is proven not to
change which policy is optimal (Ng, Harada & Russell, 1999); it only gives the agent a hint
on every step. It uses the straight-line (Manhattan) distance, not the planner's distance, so
the agents get no planner information through the reward.

**DRL settings** (same environment, reward, state, network and budget for both):

| | DQN | PPO |
|---|---|---|
| Network | MLP 256-256 | MLP 256-256 (separate policy and value heads) |
| Learning rate | 1e-4 | 3e-4 |
| Parallel environments | 4 | 8 |
| Other | replay buffer 200k, batch 128, target update every 2,000 steps, ε 1.0 → 0.05 over the first 30% | 256 steps per env per update, batch 256, 10 epochs, clip 0.2, entropy 0.01, GAE λ 0.95 |
| Training | 1.5M steps, γ = 0.99, seed 42 | 1.5M steps, γ = 0.99, seed 42 |
| Best checkpoint | step 1.35M (84% validation) | step 600k (89% validation) |

The checkpoint with the best validation score is kept. Validation uses 100 separate tasks
(50 base-layout training tasks + 50 modified layouts from a different random seed) and never
touches the test set.

**Tuning history (DQN)** (`results/tuning_runs/`): sparse reward only → did not converge;
shaping + local 7×7 view → 34–66%; shaping + full map → 74–86% at 150k steps;
learning rate 1e-4 and 500k steps → 90% (shaping coefficient 0.5 was worse). PPO used
standard Stable-Baselines3 settings with the same environment and was not tuned further.

**Test sets (identical for every method, fixed seed 2026)**
- *Base layout:* 100 start–goal pairs from a 20% hold-out that was never used in training
  (start and goal at least 4 cells apart).
- *Modified layouts:* 100 new layouts where 1–3 machines are removed and 2–5 obstacles are
  added (aisles still connected), each with a random task.

**Metrics:** success rate; path length (steps) and its ratio to the shortest path;
collision attempts; energy-consumption proxy = steps + 0.5 × turns (a simplified indicator,
**not** a measurement of electrical energy), compared only on tasks every method solved;
generalisation = performance on modified layouts vs the base layout; planner search effort
(cells expanded); computation time per task and per decision (measured on this CPU,
machine-dependent).

**Limitations**
- 2-D grid simulation only; no real AGV dynamics, sensors or other moving vehicles.
- Obstacles are static within an episode (layout changes between episodes, not during).
- One training seed per agent; with 100 test episodes, differences under about 10 percentage
  points are not significant.
- PPO used default-style hyperparameters; DQN was tuned more, so small DQN–PPO differences
  should not be over-interpreted.

---

## 中文摘要（繁體）

本資料夾是提案的實際實作：10×10 智慧工廠網格模擬，比較提案 Related Work 表格中的四種演算法：兩種傳統路徑規劃（A\*、Dijkstra）與兩種深度強化學習（DQN、PPO），每個測試情境各 100 個預先設定的測試回合。

**主要結果**
- **原始地圖（未見過的起點／終點組合）：** 四種方法成功率都是 100%，DQN 和 PPO 走的幾乎都是最短路徑 → O1 達成。
- **A\* vs Dijkstra：** 找到的路徑長度永遠相同，但 A\* 平均只需要搜尋 16 個格子，Dijkstra 要搜尋 44 個（約 2.5 倍），因為 A\* 有距離估計（heuristic）引導方向。
- **DRL vs 傳統方法：** 在已知地圖上，DQN、PPO 與 A\*／Dijkstra 表現相當，但沒有超越；而且每一步決策的計算量比較大（神經網路 0.17–0.35 ms，傳統規劃一次 0.05–0.09 ms）。
- **DQN vs PPO：** 最終表現差不多，但 PPO 學得快很多（訓練 15 萬步時驗證成功率 82%，DQN 只有 40%）。
- **修改過的工廠佈局（訓練時從未見過）：** A\*、Dijkstra 維持 100%（直接在新地圖上重新規劃），DQN 66%、PPO 67% → O3 的適應能力有限。若佈局變動擋住原本學到的路線，成功率只剩 24–27%；路線沒被擋住時為 95%。
- **失敗方式：** DQN 從不撞障礙物，失敗都是在兩格之間來回打轉；PPO 除了打轉之外，有 10 個回合會一直往被移到原路線上的機台撞。
- **獎勵調整：** 只用原本的 +100／−1／−10，DQN 無法收斂（成功率 0–6%）。依照提案的風險管理（調整 reward function），加入「以位能為基礎的獎勵塑形」（依與終點的曼哈頓距離），理論上不會改變最佳策略，只是加快學習。

**結論：** 在已知、靜態的工廠地圖中，訓練好的 DQN 和 PPO 可以達到與 A\*、Dijkstra 相同的表現；但它們不會自動超越傳統演算法，計算量較大，且當工廠佈局改變並擋住原本路線時，泛化能力明顯不足。傳統演算法中，A\* 能用遠少於 Dijkstra 的搜尋量找到同樣的最短路徑。

<!-- team-activity:start -->
## 自動組員更新紀錄

最近上傳者：ccalice07；時間：2026-12-12 01:44:14 +08:00。

[每次上傳的帳號、時間、提交與檔案差異](docs/team-activity/README.md)

| 時間（Asia/Taipei） | 上傳帳號 | 變更摘要 |
|---|---|---|
| 2026-12-12 01:44:14 +08:00 | ccalice07 | [docs: backfill the initial upload into team upload records](docs/team-activity/pushes/48839560174.md) |
| 2026-12-11 17:17:14 +08:00 | ccalice07 | [ci: add automatic team upload records；docs: record team upload 48484208453；Merge pull request #2: add automatic team upload records](docs/team-activity/pushes/48752645775.md) |
| 2026-12-10 14:02:57 +08:00 | ccalice07 | [ci: add automatic team upload records](docs/team-activity/pushes/48484208453.md) |
| 2026-12-10 00:25:31 +08:00（補登） | MING10891113 | [Add AGV path-planning simulation comparing A*, Dijkstra, DQN and PPO](docs/team-activity/pushes/backfill-4c61272.md) |
<!-- team-activity:end -->
