"""
self_play_train.py  –  Two DDQN agents that race each other and co-evolve

How it works:
  - Agent A (blue) and Agent B (red) race on the same track every episode
  - Both get shaped rewards (checkpoints, speed, wall penalties)
  - Winner (more checkpoints / laps) gets a competitive bonus
  - Loser gets a competitive penalty
  - Every SNAPSHOT_EVERY episodes, each agent's weights are saved to a pool
  - 30% of episodes, agents race a random past snapshot instead of each other
    (prevents forgetting how to beat older strategies)

Run:
  python self_play_train.py                   # fresh start
  python self_play_train.py --render          # watch them race
  python self_play_train.py --episodes 3000
  python self_play_train.py --resume          # continue from saved weights

Outputs:
  ddqn_a.weights.h5       Agent A latest
  ddqn_b.weights.h5       Agent B latest
  ddqn_a_best.weights.h5  Agent A best
  ddqn_b_best.weights.h5  Agent B best
  snapshots/              Past versions (for pool play)
  selfplay_log.csv        Training metrics
"""

import argparse
import csv
import math
import os
import random
import signal
import sys
import time

import numpy as np
import pygame

from GameEnv    import (GameEnvironment, Car, MAX_SPEED,
                         RAY_ANGLES, RAY_LENGTH, OBS_SIZE)
from TrackManager import TrackManager, SCREEN_W, SCREEN_H
from Obstacles  import ObstacleManager
from HUD        import HUD
from ddqn_agent import DDQNAgent

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--episodes",     type=int,  default=5000)
parser.add_argument("--render",       action="store_true")
parser.add_argument("--resume",       action="store_true")
parser.add_argument("--fresh",        action="store_true", help="Delete saved weights and start from scratch")
parser.add_argument("--render_every", type=int,  default=50)
args = parser.parse_args()

# ── Constants ─────────────────────────────────────────────────────────────────
SAVE_EVERY      = 100
SNAPSHOT_EVERY  = 50
SNAPSHOT_DIR    = "snapshots"
LOG_PATH        = "selfplay_log.csv"
STATE_FILE      = "selfplay_state.txt"

R_CHECKPOINT    =  50.0   # strong checkpoint signal
R_LAP           = 400.0   # strong lap signal so completing a lap is clearly the goal
R_WALL          = -8.0    # per-frame wall penalty (lower so spikes don't swamp learning)
R_CONE          =  -3.0
R_TIME          =  -0.02
R_SPEED         =   0.06
R_WIN_BONUS     =  80.0
R_LOSE_PENALTY  = -20.0

C_A   = (80,  200, 255)   # blue
C_B   = (255, 80,  80)    # red

MAX_STEPS = 600    # shorter = tighter feedback loop
FPS       = 60

os.makedirs(SNAPSHOT_DIR, exist_ok=True)

# ── Globals for signal handler ────────────────────────────────────────────────
_agent_a  = None
_agent_b  = None
_ep       = 0
_best_a   = -float("inf")
_best_b   = -float("inf")


def _save_all(reason="interrupt"):
    print(f"\n[{reason} at ep {_ep}] Saving...")
    if _agent_a:
        _agent_a.save("ddqn_a.weights.h5")
        print("  ✓ ddqn_a.weights.h5")
    if _agent_b:
        _agent_b.save("ddqn_b.weights.h5")
        print("  ✓ ddqn_b.weights.h5")
    _save_state()
    print("  Resume with:  python self_play_train.py --resume")


def _save_state():
    with open(STATE_FILE, "w") as f:
        f.write(f"episode={_ep}\n")
        f.write(f"epsilon_a={_agent_a.epsilon:.6f}\n")
        f.write(f"epsilon_b={_agent_b.epsilon:.6f}\n")
        f.write(f"best_a={_best_a:.4f}\n")
        f.write(f"best_b={_best_b:.4f}\n")


def _load_state():
    s = {"episode":0,"epsilon_a":0.3,"epsilon_b":0.3,
         "best_a":-1e9,"best_b":-1e9}
    if not os.path.exists(STATE_FILE):
        return s
    for line in open(STATE_FILE):
        k,v = line.strip().split("=")
        if   k=="episode":   s["episode"]   = int(v)
        elif k=="epsilon_a": s["epsilon_a"] = float(v)
        elif k=="epsilon_b": s["epsilon_b"] = float(v)
        elif k=="best_a":    s["best_a"]    = float(v)
        elif k=="best_b":    s["best_b"]    = float(v)
    return s


def _on_interrupt(sig, frame):
    _save_all("Interrupted")
    pygame.quit()
    sys.exit(0)


signal.signal(signal.SIGINT,  _on_interrupt)
signal.signal(signal.SIGTERM, _on_interrupt)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _on_road(x, y, track):
    if x<2 or x>SCREEN_W-2 or y<2 or y>SCREEN_H-2:
        return False
    pt = pygame.Rect(int(x)-1,int(y)-1,2,2)
    for wr in track.wall_rects:
        if wr.colliderect(pt): return False
    return track.car_on_road(x, y)


def build_obs(car, track):
    rays = []
    for rel in RAY_ANGLES:
        rad = math.radians(car.angle + rel)
        hit = RAY_LENGTH
        for d in range(5, RAY_LENGTH, 4):
            if not _on_road(car.x+math.cos(rad)*d, car.y+math.sin(rad)*d, track):
                hit = d; break
        rays.append(hit / RAY_LENGTH)
    cps = track.checkpoints
    if cps:
        cp_r,_ = cps[car.cp_index % len(cps)]
        target  = math.degrees(math.atan2(cp_r.centery-car.y, cp_r.centerx-car.x))
        angle_e = ((target-car.angle+180)%360-180)/180.0
        dist    = min(math.hypot(cp_r.centerx-car.x, cp_r.centery-car.y)/RAY_LENGTH,1.0)
    else:
        angle_e, dist = 0.0, 1.0
    return np.array([*rays, car.speed/MAX_SPEED, angle_e, dist], dtype=np.float32)


def check_cp(car, track):
    """
    Sequential checkpoint enforcement.
    Car MUST hit checkpoints in order 0→1→2→...→N→0.
    After collecting cp N, the NEXT required cp is N+1.
    There is no way to re-collect the same cp without completing the full loop.
    """
    cps = track.checkpoints
    if not cps: return False
    required = car.cp_index % len(cps)
    cp_r, _  = cps[required]
    if cp_r.colliderect(car.get_rect()) and car.speed > 0.3:
        car.cp_index += 1
        if car.cp_index >= len(cps):
            car.cp_index = 0
            car.laps    += 1
        return True
    return False


def wall_bounce(car, track):
    rect = car.get_rect()
    hit  = any(wr.colliderect(rect) for wr in track.wall_rects)
    if not hit and track.car_on_road(car.x, car.y):
        return False
    rad = math.radians(car.angle+180)
    car.x += math.cos(rad)*20; car.y += math.sin(rad)*20
    car.speed = 0.0   # full stop on wall hit
    return True


def bump(c1, c2):
    dx,dy = c1.x-c2.x, c1.y-c2.y
    dist  = math.hypot(dx,dy)
    if 0 < dist < 26:
        nx,ny    = dx/dist, dy/dist
        overlap  = 26-dist
        c1.x += nx*overlap*0.5; c1.y += ny*overlap*0.5
        c2.x -= nx*overlap*0.5; c2.y -= ny*overlap*0.5
        c1.speed, c2.speed = c2.speed*0.5, c1.speed*0.5


def progress(car, n_cps):
    return car.laps * n_cps + car.cp_index


def draw_rays(surf, car, color):
    for rel in RAY_ANGLES:
        rad = math.radians(car.angle+rel)
        hit = RAY_LENGTH
        for d in range(5, RAY_LENGTH, 4):
            if not _on_road(car.x+math.cos(rad)*d, car.y+math.sin(rad)*d,
                            _current_track):
                hit=d; break
        ex=int(car.x+math.cos(rad)*hit)
        ey=int(car.y+math.sin(rad)*hit)
        pygame.draw.line(surf, color,(int(car.x),int(car.y)),(ex,ey),1)


# ── Snapshot pool ─────────────────────────────────────────────────────────────

def save_snapshot(agent, name, ep):
    path = os.path.join(SNAPSHOT_DIR, f"{name}_ep{ep}.weights.h5")
    agent.save(path)
    return path


def load_random_snapshot(agent, name):
    """Load a random past snapshot into agent for pool play."""
    files = [f for f in os.listdir(SNAPSHOT_DIR)
             if f.startswith(name) and f.endswith(".weights.h5")]
    if not files:
        return False
    path = os.path.join(SNAPSHOT_DIR, random.choice(files))
    agent.load(path)
    return True


# ── Logging ───────────────────────────────────────────────────────────────────

def init_log():
    with open(LOG_PATH,"w",newline="") as f:
        csv.writer(f).writerow([
            "ep","steps","reward_a","reward_b",
            "avg100_a","avg100_b","winner","eps_a","eps_b"
        ])

def append_log(*row):
    with open(LOG_PATH,"a",newline="") as f:
        csv.writer(f).writerow(row)

def print_header():
    print(f"\n{'─'*90}")
    print(f"{'Ep':>6}  {'Steps':>6}  {'Rwd_A':>8}  {'Rwd_B':>8}  "
          f"{'Avg_A':>7}  {'Avg_B':>7}  {'Winner':>6}  {'εA':>6}  {'εB':>6}")
    print(f"{'─'*90}")

def print_row(ep, steps, ra, rb, avga, avgb, winner, ea, eb):
    w = "A" if winner=="a" else ("B" if winner=="b" else "-")
    print(f"{ep:>6}  {steps:>6}  {ra:>8.1f}  {rb:>8.1f}  "
          f"{avga:>7.1f}  {avgb:>7.1f}  {w:>6}  {ea:>6.4f}  {eb:>6.4f}")


# ── Main training loop ────────────────────────────────────────────────────────

_current_track = None   # for draw_rays helper

def train():
    global _agent_a, _agent_b, _ep, _best_a, _best_b, _current_track

    pygame.quit()
    pygame.init()

    track_mgr = TrackManager()
    screen    = None
    clock     = pygame.time.Clock()
    hud       = None

    if args.render:
        screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
        pygame.display.set_caption("Self-Play Training – A vs B")
        hud = HUD(SCREEN_W, SCREEN_H, multiplayer=True)

    # ── Fresh start: wipe all saved files ────────────────────────────────────
    if args.fresh:
        for f in ["ddqn_a.weights.h5", "ddqn_b.weights.h5",
                  "ddqn_a_best.weights.h5", "ddqn_b_best.weights.h5",
                  "selfplay_state.txt"]:
            if os.path.exists(f):
                os.remove(f)
                print(f"[self_play] Deleted {f}")
        import shutil
        if os.path.exists("snapshots"):
            shutil.rmtree("snapshots")
            print("[self_play] Cleared snapshots/")
        os.makedirs("snapshots", exist_ok=True)

    # ── Build agents ──────────────────────────────────────────────────────────
    _agent_a = DDQNAgent(
        state_size    = OBS_SIZE,
        action_size   = GameEnvironment.ACTION_SIZE,
        epsilon       = 1.0,
        epsilon_decay = 0.9998,   # slower decay = more exploration early on
        epsilon_min   = 0.08,
        train_start   = 500,      # start learning sooner
        batch_size    = 64,
        model_path    = "ddqn_a.weights.h5",
    )
    _agent_b = DDQNAgent(
        state_size    = OBS_SIZE,
        action_size   = GameEnvironment.ACTION_SIZE,
        epsilon       = 1.0,
        epsilon_decay = 0.9998,
        epsilon_min   = 0.08,
        train_start   = 500,
        batch_size    = 64,
        model_path    = "ddqn_b.weights.h5",
    )

    # ── Resume ────────────────────────────────────────────────────────────────
    if args.resume:
        st = _load_state()
        if os.path.exists("ddqn_a.weights.h5"):
            # Force faster decay on resume so they exploit sooner
            _agent_a.epsilon       = st["epsilon_a"]
            _agent_a.epsilon_decay = 0.9993
        if os.path.exists("ddqn_b.weights.h5"):
            _agent_b.epsilon       = st["epsilon_b"]
            _agent_b.epsilon_decay = 0.9993
        _best_a = st["best_a"]
        _best_b = st["best_b"]
        print(f"[self_play] Resumed  εA={_agent_a.epsilon:.3f}  εB={_agent_b.epsilon:.3f}")

    rewards_a, rewards_b = [], []
    init_log()
    print_header()

    for ep in range(1, args.episodes + 1):
        _ep = ep

        # Track selection: stay on oval until both agents are decent
        avg_a = float(np.mean(rewards_a[-100:])) if rewards_a else -999
        avg_b = float(np.mean(rewards_b[-100:])) if rewards_b else -999
        track_idx = 0 if min(avg_a, avg_b) < 50 else (ep // 300) % 3
        track     = track_mgr.get(track_idx)
        _current_track = track
        obstacles = ObstacleManager(track_idx)

        if hud:
            hud.track_name = track.name

        # ── Pool play (30% chance) ────────────────────────────────────────────
        # One agent plays its current policy, the other plays a random old snapshot
        pool_play = random.random() < 0.30 and ep > 200
        pool_agent_name = None
        pool_backup_w   = None

        if pool_play:
            # Randomly pick A or B to be the "frozen" old version
            if random.random() < 0.5 and os.listdir(SNAPSHOT_DIR):
                pool_agent_name = "agent_a"
                pool_backup_w   = _agent_a.online.get_weights()
                loaded = load_random_snapshot(_agent_a, "agent_a")
                if not loaded: pool_play = False
            else:
                pool_agent_name = "agent_b"
                pool_backup_w   = _agent_b.online.get_weights()
                loaded = load_random_snapshot(_agent_b, "agent_b")
                if not loaded: pool_play = False

        # ── Spawn cars ────────────────────────────────────────────────────────
        sx, sy = track.start_pos
        ang    = track.start_angle
        car_a  = Car(sx-14, sy, ang, color=C_A, name="A")
        car_b  = Car(sx+14, sy, ang, color=C_B, name="B")

        obs_a  = build_obs(car_a, track)
        obs_b  = build_obs(car_b, track)

        total_a, total_b = 0.0, 0.0
        steps            = 0
        render_this_ep   = args.render or (ep % args.render_every == 0 and screen)
        bg               = track.get_background()

        for step in range(MAX_STEPS):

            # ── Render ────────────────────────────────────────────────────────
            if render_this_ep and screen:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        _save_all("Window closed")
                        pygame.quit(); sys.exit(0)

                screen.blit(bg, (0,0))
                track.draw_checkpoints(screen, car_a.cp_index)
                obstacles.draw(screen)
                draw_rays(screen, car_a, (60,160,255))
                draw_rays(screen, car_b, (255,60,60))
                car_a.draw(screen)
                car_b.draw(screen)

                if hud:
                    elapsed = step / FPS
                    hud.draw(screen, 1/FPS,
                        dict(name="AGENT A", speed=max(0,car_a.speed/MAX_SPEED),
                             lap=car_a.laps, checkpoint=car_a.cp_index,
                             total_checkpoints=len(track.checkpoints),
                             score=total_a, elapsed=elapsed),
                        dict(name="AGENT B", speed=max(0,car_b.speed/MAX_SPEED),
                             lap=car_b.laps, checkpoint=car_b.cp_index,
                             total_checkpoints=len(track.checkpoints),
                             score=total_b, elapsed=elapsed))
                pygame.display.flip()
                clock.tick(FPS)

            # ── Actions ───────────────────────────────────────────────────────
            act_a = _agent_a.act(obs_a)
            act_b = _agent_b.act(obs_b)

            car_a.apply_action(act_a)
            car_b.apply_action(act_b)
            bump(car_a, car_b)

            # ── Step rewards ──────────────────────────────────────────────────
            ra = R_TIME + R_SPEED * max(0, car_a.speed)
            rb = R_TIME + R_SPEED * max(0, car_b.speed)

            # Checkpoints — later checkpoints worth progressively more
            n_cps_total = max(1, len(track.checkpoints))
            if check_cp(car_a, track):
                multiplier = 1.0 + (car_a.cp_index / n_cps_total)
                ra += R_CHECKPOINT * multiplier
            if check_cp(car_b, track):
                multiplier = 1.0 + (car_b.cp_index / n_cps_total)
                rb += R_CHECKPOINT * multiplier

            # Lap bonus handled at episode end only

            # Obstacles disabled during early training (too much noise)
            # ac, ab = obstacles.check_collisions(car_a.get_rect())
            # bc, bb = obstacles.check_collisions(car_b.get_rect())

            # Walls — one penalty, then END episode immediately
            a_wall = wall_bounce(car_a, track)
            b_wall = wall_bounce(car_b, track)
            if a_wall: ra += R_WALL
            if b_wall: rb += R_WALL

            total_a += ra
            total_b += rb

            # ── Next obs ──────────────────────────────────────────────────────
            next_obs_a = build_obs(car_a, track)
            next_obs_b = build_obs(car_b, track)

            done_a = bool(a_wall)
            done_b = bool(b_wall)
            done   = done_a or done_b or step == MAX_STEPS-1

            # Store transitions (only for the "live" agent in pool play)
            if not (pool_play and pool_agent_name == "agent_a"):
                _agent_a.remember(obs_a, act_a, ra, next_obs_a, done_a)
            if not (pool_play and pool_agent_name == "agent_b"):
                _agent_b.remember(obs_b, act_b, rb, next_obs_b, done_b)

            obs_a, obs_b = next_obs_a, next_obs_b
            steps += 1
            if done: break

        # ── Learn from episode ────────────────────────────────────────────────
        if not (pool_play and pool_agent_name == "agent_a"):
            _agent_a.replay()
        if not (pool_play and pool_agent_name == "agent_b"):
            _agent_b.replay()

        # ── Restore pool agent weights ────────────────────────────────────────
        if pool_play and pool_backup_w is not None:
            if pool_agent_name == "agent_a":
                _agent_a.online.set_weights(pool_backup_w)
                _agent_a._hard_sync()
            else:
                _agent_b.online.set_weights(pool_backup_w)
                _agent_b._hard_sync()

        # ── Competitive reward ────────────────────────────────────────────────
        n_cps   = len(track.checkpoints)
        prog_a  = progress(car_a, n_cps)
        prog_b  = progress(car_b, n_cps)

        # Lap bonus at episode end
        total_a += car_a.laps * R_LAP
        total_b += car_b.laps * R_LAP

        if prog_a > prog_b:
            winner = "a"
            total_a += R_WIN_BONUS
            total_b += R_LOSE_PENALTY
        elif prog_b > prog_a:
            winner = "b"
            total_b += R_WIN_BONUS
            total_a += R_LOSE_PENALTY
        else:
            winner = "tie"

        rewards_a.append(total_a)
        rewards_b.append(total_b)
        _agent_a.record_episode(total_a)
        _agent_b.record_episode(total_b)

        avg_a = float(np.mean(rewards_a[-100:]))
        avg_b = float(np.mean(rewards_b[-100:]))

        # ── Save best ─────────────────────────────────────────────────────────
        improved = False
        if avg_a > _best_a + 1.0:
            _best_a = avg_a
            _agent_a.save("ddqn_a_best.weights.h5")
            improved = True
        if avg_b > _best_b + 1.0:
            _best_b = avg_b
            _agent_b.save("ddqn_b_best.weights.h5")
            improved = True

        if improved:
            _no_improve = 0
        else:
            _no_improve = getattr(train, "_no_improve", 0) + 1
        train._no_improve = _no_improve

        # ── Early stopping ────────────────────────────────────────────────────
        # Stop when avg has dropped >40% from best for 200 episodes straight
        best_combined = (_best_a + _best_b) / 2
        avg_combined  = (avg_a  + avg_b)  / 2
        if best_combined > 200 and avg_combined < best_combined * 0.5 and _no_improve > 200:
            print(f"[Early stop] Peak was {best_combined:.0f}, now {avg_combined:.0f}. Loading best weights.")
            _agent_a.load("ddqn_a_best.weights.h5")
            _agent_b.load("ddqn_b_best.weights.h5")
            # Bump epsilon slightly to re-explore
            _agent_a.epsilon = max(_agent_a.epsilon, 0.15)
            _agent_b.epsilon = max(_agent_b.epsilon, 0.15)
            train._no_improve = 0
            print(f"[Auto-recover] Reset ε to 0.15 and loaded best weights")

        # ── Snapshots ─────────────────────────────────────────────────────────
        if ep % SNAPSHOT_EVERY == 0:
            save_snapshot(_agent_a, "agent_a", ep)
            save_snapshot(_agent_b, "agent_b", ep)

        # ── Regular checkpoint ────────────────────────────────────────────────
        if ep % SAVE_EVERY == 0:
            _agent_a.save("ddqn_a.weights.h5")
            _agent_b.save("ddqn_b.weights.h5")
            _save_state()
            print(f"  [saved] ep={ep}  bestA={_best_a:.1f}  bestB={_best_b:.1f}")

        # ── Log ───────────────────────────────────────────────────────────────
        if ep % 10 == 0:
            sa = _agent_a.stats()
            sb = _agent_b.stats()
            print_row(ep, steps, total_a, total_b,
                      avg_a, avg_b, winner, sa["eps"], sb["eps"])
            append_log(ep, steps, round(total_a,1), round(total_b,1),
                       round(avg_a,1), round(avg_b,1), winner,
                       sa["eps"], sb["eps"])

    # ── Done ──────────────────────────────────────────────────────────────────
    _agent_a.save("ddqn_a.weights.h5")
    _agent_b.save("ddqn_b.weights.h5")
    _save_state()
    print(f"\nDone!  Best A: {_best_a:.1f}  Best B: {_best_b:.1f}")
    pygame.quit()


if __name__ == "__main__":
    train()