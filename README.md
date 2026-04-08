# DDQN Car Racing — Complete Guide

Arcade-style top-down car racing game where you train AI agents using
Deep Reinforcement Learning and then race against them.

---

## Project Files

### Entry Points (scripts you run directly)

| File | What it does |
|---|---|
| `main.py` | Arcade menu launcher — start here |
| `train.py` | Train a single AI agent solo |
| `self_play_train.py` | Train two AI agents that race each other |
| `multiplayer.py` | You vs one AI |
| `race.py` | 3-way race: You vs Agent A vs Agent B |

### Core Modules (imported by the scripts above)

| File | What it does |
|---|---|
| `GameEnv.py` | Car physics, sensor rays, RL environment, reward system |
| `ddqn_agent.py` | The AI brain — Dueling DDQN neural network + Prioritized Replay |
| `TrackManager.py` | Three track layouts (Oval, Chicane, Figure-8) |
| `Obstacles.py` | Traffic cones and barriers placed on tracks |
| `HUD.py` | Arcade-style heads-up display (speed, lap, position) |

### Config Files

| File | What it does |
|---|---|
| `pyproject.toml` | uv/Python project config and dependencies |
| `requirements.txt` | pip-compatible dependency list |

### Generated During Training (created automatically)

| File | What it does |
|---|---|
| `ddqn_model.weights.h5` | Latest solo training checkpoint (saves every 100 ep) |
| `ddqn_best.weights.h5` | Best solo training weights ever recorded |
| `ddqn_a.weights.h5` | Agent A latest (self-play) |
| `ddqn_b.weights.h5` | Agent B latest (self-play) |
| `ddqn_a_best.weights.h5` | Agent A best ever (self-play) |
| `ddqn_b_best.weights.h5` | Agent B best ever (self-play) |
| `train_state.txt` | Saves epsilon + episode count so training resumes exactly |
| `selfplay_state.txt` | Same but for self-play training |
| `training_log.csv` | Per-episode stats for solo training (reward, loss, epsilon) |
| `selfplay_log.csv` | Per-episode stats for self-play (both agents) |
| `snapshots/` | Folder of past AI versions used in pool play |

---

## Setup

### 1. Install uv (one time only)

**Windows PowerShell:**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Mac / Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Create environment and install dependencies

```powershell
cd "ai project"
uv sync --python 3.11
```

This creates `.venv/` and installs pygame, numpy, tensorflow automatically.

### 3. Activate the environment (optional — uv run handles this)

```powershell
# Windows
.venv\Scripts\Activate.ps1

# Mac / Linux
source .venv/bin/activate
```

---

## All Commands

### Launch the menu (recommended starting point)

```powershell
uv run python main.py
```

Opens an arcade-style menu. Use arrow keys to navigate, ENTER or the
shortcut key to select. Change track with ← →.

Menu options:
- **[T]** Train solo
- **[S]** Self-play train (two AIs vs each other)
- **[P]** You vs one AI
- **[3]** 3-way race (you vs both AIs)
- **[A]** Watch AI vs AI (spectator)
- **[Q]** Quit

---

### Solo Training

Train a single agent from scratch on the oval track:
```powershell
uv run python train.py
```

Train on a specific track:
```powershell
uv run python train.py --track 0    # Oval Circuit (easiest, start here)
uv run python train.py --track 1    # Chicane Hell (narrow, hard turns)
uv run python train.py --track 2    # Figure-8 Madness (crossover, hardest)
```

Watch the AI learn in real time (slower but visible):
```powershell
uv run python train.py --render
```

Set how many episodes to train for:
```powershell
uv run python train.py --episodes 2000
```

Wipe all saved weights and start completely fresh:
```powershell
uv run python train.py --fresh
```

**Resume training** — just run it again, it picks up automatically:
```powershell
uv run python train.py
```

**Best practice before resuming** — always copy best weights to latest
so you resume from the best version, not just the last saved:
```powershell
# Windows
Copy-Item ddqn_best.weights.h5 ddqn_model.weights.h5
uv run python train.py

# Mac / Linux
cp ddqn_best.weights.h5 ddqn_model.weights.h5
uv run python train.py
```

**Safe to interrupt anytime with Ctrl+C** — it saves both
`ddqn_model.weights.h5` and `ddqn_best.weights.h5` before exiting.

How to read the training output:
```
   Ep   Steps    Reward    Avg100       Loss       ε   Time  Progress
   100     234      99.3      32.0    0.03871  0.0690  11.8s  ██

Ep      = episode number (resets each run, but weights carry over)
Steps   = how many frames the car survived before crashing
Reward  = total reward this episode (higher = better)
Avg100  = average reward over last 100 episodes (the important number)
Loss    = neural network training loss (should slowly decrease)
ε       = epsilon, how much the AI explores vs exploits (1.0→0.05)
Progress= bar showing Avg100 visually
```

When is the AI good enough to race?

| Avg100 | AI skill level |
|---|---|
| below 0 | Crashing constantly, barely learning |
| 0 – 50 | Staying on track sometimes |
| 50 – 150 | Hitting checkpoints consistently |
| 150 – 300 | Completing laps |
| 300+ | Competitive, worth racing against |

---

### Self-Play Training (two AIs racing each other)

Start self-play from scratch:
```powershell
uv run python self_play_train.py
```

Watch them race while training:
```powershell
uv run python self_play_train.py --render
```

Resume self-play from last saved state:
```powershell
uv run python self_play_train.py --resume
```

Set episode count:
```powershell
uv run python self_play_train.py --episodes 5000
```

How self-play works: Agent A and Agent B race each episode. The winner
gets a +50 reward bonus, the loser gets -20. Every 50 episodes a
snapshot of each agent is saved to the `snapshots/` folder. 30% of
episodes an agent races a random old snapshot of itself instead — this
prevents them from only learning to beat the current opponent and
forgetting everything else. This is the same technique used in
AlphaGo and OpenAI Five.

---

### You vs One AI

Race against the best solo-trained model:
```powershell
uv run python multiplayer.py
```

Race against a specific model file:
```powershell
uv run python multiplayer.py --model ddqn_best.weights.h5
uv run python multiplayer.py --model ddqn_a_best.weights.h5
```

Choose track and number of laps:
```powershell
uv run python multiplayer.py --track 1 --laps 5
```

Controls:
```
W / ↑    Accelerate
S / ↓    Brake / reverse
A / ←    Steer left
D / →    Steer right
R        Restart race
Q / ESC  Quit
```

---

### 3-Way Race — You vs Agent A vs Agent B

```powershell
uv run python race.py
```

Choose track and laps:
```powershell
uv run python race.py --track 0 --laps 3
```

Specify which model files to use for each AI:
```powershell
uv run python race.py --model_a ddqn_a_best.weights.h5 --model_b ddqn_b_best.weights.h5
```

If `ddqn_a_best.weights.h5` or `ddqn_b_best.weights.h5` don't exist yet
(you haven't done self-play training), it automatically falls back to
`ddqn_model.weights.h5` for both AIs.

Same controls as multiplayer. The HUD shows 3 panels — one per car —
with live position (1ST/2ND/3RD), lap counter, checkpoint progress,
and speed bar.

---

### Watch AI vs AI (Spectator)

```powershell
# From the menu press [A], or run multiplayer directly:
uv run python main.py
```

Both AIs race fully autonomously, no player input needed.
R = restart, Q = quit.

---

## Tracks

| # | Name | Difficulty | Description |
|---|---|---|---|
| 0 | Oval Circuit | Easy | Simple rectangle loop, wide lanes, good for early training |
| 1 | Chicane Hell | Medium | Narrow S-bends, tight chicanes, punishes wide turns |
| 2 | Figure-8 Madness | Hard | Self-intersecting figure-8, cars can collide at the crossover |

The AI always trains on the Oval first until it reaches Avg100 > 50,
then automatically rotates through all three tracks.

---

## Recommended Training Workflow

### Session 1 — Get a basic working model
```powershell
uv run python train.py --track 0 --episodes 1000
```
Leave it running. Come back when it hits Avg100 > 50.

### Session 2 — Continue solo training
```powershell
Copy-Item ddqn_best.weights.h5 ddqn_model.weights.h5
uv run python train.py --track 0 --episodes 1000
```

### Session 3 — Start self-play once solo model is decent
```powershell
# Copy your best solo model as the starting point for both agents
Copy-Item ddqn_best.weights.h5 ddqn_a.weights.h5
Copy-Item ddqn_best.weights.h5 ddqn_b.weights.h5
uv run python self_play_train.py --episodes 3000
```

### Resume self-play any time
```powershell
uv run python self_play_train.py --resume
```

### Race when ready
```powershell
uv run python race.py --model_a ddqn_a_best.weights.h5 --model_b ddqn_b_best.weights.h5
```

---

## Troubleshooting

**Game window opens and immediately closes**
Run the script directly instead of through main.py:
```powershell
uv run python train.py --track 0
```

**`Display mode not set` error**
This happens when main.py's menu conflicts with the training window.
Run train.py directly to avoid it.

**`TypeError: Car.__init__() missing argument 'color'`**
Replace `GameEnv.py` with the latest version.

**`ValueError: A KerasTensor cannot be used as input to a TensorFlow function`**
Replace `ddqn_agent.py` with the latest version (uses `keras.ops` not `tf.*`).

**Optimizer warning: `Skipping variable loading for optimizer`**
Harmless — the optimizer momentum resets on load but the network
weights are fine. Training continues correctly.

**TensorFlow GPU warning on Windows**
Also harmless. TF >= 2.11 dropped native Windows GPU support.
Training runs on CPU which is fine for this project size.
If you want GPU, use WSL2.

**Rewards stuck very negative after many episodes**
The model may have converged to a bad strategy. Try:
```powershell
uv run python train.py --fresh
```

---

## How the AI Works (brief)

The AI uses a **Dueling Double DQN** with **Prioritized Experience Replay**.

Each frame the car gets 11 numbers as input:
- 8 distance sensor rays (how far to the wall in 8 directions)
- Current speed
- Angle error to next checkpoint
- Distance to next checkpoint

The neural network outputs a Q-value for each of 5 actions:
coast, steer left, steer right, accelerate, brake.

The AI picks the action with the highest Q-value (or a random action
during exploration). After each episode it trains on batches of past
experience, gradually learning which actions lead to better outcomes.

Self-play accelerates this by giving the AI a moving target — instead
of learning to beat a fixed environment, it learns to beat an opponent
that is also getting smarter.