"""
train.py  –  Train the DDQN agent
Run:  python train.py
      python train.py --track 1       (chicane)
      python train.py --render        (watch while training)
      python train.py --fresh         (ignore saved weights, start clean)
      python train.py --episodes 2000

Interrupt safely anytime with Ctrl+C or closing the window —
weights are saved automatically before exit.
"""

import argparse
import csv
import os
import signal
import sys
import time
import numpy as np
import pygame

from GameEnv    import GameEnvironment
from ddqn_agent import DDQNAgent

parser = argparse.ArgumentParser()
parser.add_argument("--track",    type=int,  default=0)
parser.add_argument("--episodes", type=int,  default=3000)
parser.add_argument("--render",   action="store_true")
parser.add_argument("--fresh",    action="store_true", help="Start from scratch")
parser.add_argument("--save",     type=str,  default="ddqn_model.weights.h5")
args = parser.parse_args()

LOG_PATH     = "training_log.csv"
SAVE_EVERY   = 100
RENDER_EVERY = 1 if args.render else 50

# ── Global refs so the signal handler can reach them ─────────────────────────
_agent    = None
_best_avg = -float("inf")
_ep       = 0


def _emergency_save(signum=None, frame=None):
    """Called on Ctrl+C or SIGTERM — saves both files then exits cleanly."""
    print(f"\n\n[Interrupted at episode {_ep}] Saving weights...")
    if _agent is not None:
        _agent.save(args.save)
        print(f"  ✓ Last weights  → {args.save}")
        # Also update best if current avg is better than what was saved
        if _agent.episode_rewards:
            current_avg = float(np.mean(_agent.episode_rewards[-100:]))
            if current_avg > _best_avg:
                _agent.save("ddqn_best.weights.h5")
                print(f"  ✓ Best weights  → ddqn_best.weights.h5  (avg={current_avg:.1f})")
            else:
                print(f"  ─ Best weights unchanged (best={_best_avg:.1f})")
        _save_state()
    print("  Done. Resume anytime with:  uv run python train.py --track 0")
    pygame.quit()
    sys.exit(0)


def _save_state():
    """Save epsilon + episode count so next run resumes accurately."""
    if _agent is None:
        return
    with open("train_state.txt", "w") as f:
        f.write(f"episode={_ep}\n")
        f.write(f"epsilon={_agent.epsilon:.6f}\n")
        f.write(f"best_avg={_best_avg:.4f}\n")


def _load_state():
    """Load saved epsilon and episode info from previous run."""
    path = "train_state.txt"
    state = {"episode": 0, "epsilon": 0.3, "best_avg": -float("inf")}
    if not os.path.exists(path):
        return state
    with open(path) as f:
        for line in f:
            k, v = line.strip().split("=")
            if k == "episode":   state["episode"]  = int(v)
            if k == "epsilon":   state["epsilon"]  = float(v)
            if k == "best_avg":  state["best_avg"] = float(v)
    return state


# Register signal handlers (Ctrl+C and kill)
signal.signal(signal.SIGINT,  _emergency_save)
signal.signal(signal.SIGTERM, _emergency_save)


def init_log():
    with open(LOG_PATH, "w", newline="") as f:
        csv.writer(f).writerow(["ep","steps","reward","avg100","loss","epsilon","time_s"])

def append_log(*row):
    with open(LOG_PATH, "a", newline="") as f:
        csv.writer(f).writerow(row)

def print_header():
    print(f"\n{'─'*80}")
    print(f"{'Ep':>6}  {'Steps':>6}  {'Reward':>8}  {'Avg100':>8}  "
          f"{'Loss':>9}  {'ε':>6}  {'Time':>5}  Progress")
    print(f"{'─'*80}")

def print_row(ep, steps, rwd, avg, loss, eps, t):
    bar = "█" * min(20, max(0, int(avg / 15)))
    print(f"{ep:>6}  {steps:>6}  {rwd:>8.1f}  {avg:>8.1f}  "
          f"{loss:>9.5f}  {eps:>6.4f}  {t:>4.1f}s  {bar}")


def train():
    global _agent, _best_avg, _ep

    pygame.quit()
    pygame.init()

    # Fresh start — wipe saved files
    if args.fresh:
        for f in [args.save, "ddqn_best.weights.h5", "train_state.txt"]:
            if os.path.exists(f):
                os.remove(f)
                print(f"[train] Deleted {f} — starting fresh")

    env = GameEnvironment(track_index=args.track, render_mode=args.render)

    # Load previous state (epsilon, best_avg) if resuming
    saved_state = _load_state()
    resuming    = os.path.exists(args.save) and not args.fresh

    _agent = DDQNAgent(
        state_size    = GameEnvironment.OBS_SIZE,
        action_size   = GameEnvironment.ACTION_SIZE,
        epsilon       = 1.0,
        epsilon_decay = 0.9995,
        epsilon_min   = 0.05,
        model_path    = args.save,
    )

    if resuming:
        _agent.epsilon = saved_state["epsilon"]
        _best_avg      = saved_state["best_avg"]
        prev_ep        = saved_state["episode"]
        print(f"[train] Resumed from ep {prev_ep}  "
              f"ε={_agent.epsilon:.3f}  best_avg={_best_avg:.1f}")
    else:
        _agent.epsilon = 1.0
        _best_avg      = -float("inf")

    init_log()
    print_header()

    no_improve = 0
    patience   = 400

    for ep in range(1, args.episodes + 1):
        _ep = ep

        # Stay on oval until model is decent, then rotate tracks
        track_idx = 0 if _best_avg < 50 else (ep // 200) % 3

        state  = env.reset(track_index=track_idx)
        total  = 0.0
        steps  = 0
        t0     = time.time()

        while True:
            if args.render or (ep % RENDER_EVERY == 0):
                env.render()
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        # Window closed — treat same as Ctrl+C
                        _emergency_save()

            action = _agent.act(state)
            next_state, reward, done, _ = env.step(action)
            _agent.remember(state, action, reward, next_state, done)
            _agent.replay()
            state  = next_state
            total += reward
            steps += 1
            if done:
                break

        _agent.record_episode(total)
        s       = _agent.stats()
        elapsed = time.time() - t0

        if ep % 10 == 0:
            print_row(ep, steps, total, s["avg100"], s["avg_loss"], s["eps"], elapsed)
            append_log(ep, steps, round(total,1), s["avg100"],
                       s["avg_loss"], s["eps"], round(elapsed,2))

        # Save best
        if s["avg100"] > _best_avg + 1.0:
            _best_avg  = s["avg100"]
            no_improve = 0
            _agent.save("ddqn_best.weights.h5")
        else:
            no_improve += 1

        # Regular checkpoint + state file
        if ep % SAVE_EVERY == 0:
            _agent.save(args.save)
            _save_state()
            print(f"  [saved] ep={ep}  ε={_agent.epsilon:.4f}  best_avg={_best_avg:.1f}")

        if no_improve >= patience:
            print(f"\n[Early stop] No improvement for {patience} episodes.")
            break

    # Natural finish
    _agent.save(args.save)
    _save_state()
    print(f"\nDone! Best avg reward: {_best_avg:.1f}")
    pygame.quit()


if __name__ == "__main__":
    train()