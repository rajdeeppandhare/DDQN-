"""
race.py  –  3-WAY RACE: You vs Agent A vs Agent B

Same screen, all 3 cars visible.
First to complete TOTAL_LAPS wins.

Controls:
  W / ↑   accelerate
  S / ↓   brake
  A / ←   steer left
  D / →   steer right
  R       restart
  Q/ESC   quit

Run:
  python race.py                                           # oval, 3 laps
  python race.py --track 1 --laps 5                       # chicane, 5 laps
  python race.py --model_a ddqn_a_best.weights.h5 --model_b ddqn_b_best.weights.h5
"""

import argparse
import math
import time
import pygame
import numpy as np

from GameEnv      import (PlayerCar, Car, MAX_SPEED,
                           RAY_ANGLES, RAY_LENGTH, GameEnvironment, OBS_SIZE)
from TrackManager import TrackManager, SCREEN_W, SCREEN_H
from Obstacles    import ObstacleManager
from ddqn_agent   import DDQNAgent

parser = argparse.ArgumentParser()
parser.add_argument("--track",   type=int, default=0)
parser.add_argument("--laps",    type=int, default=3)
parser.add_argument("--model_a", type=str, default="ddqn_a_best.weights.h5",
                    help="Weights for Agent A (falls back to ddqn_model.weights.h5)")
parser.add_argument("--model_b", type=str, default="ddqn_b_best.weights.h5",
                    help="Weights for Agent B (falls back to ddqn_model.weights.h5)")
args = parser.parse_args()

import os
MODEL_A = args.model_a if os.path.exists(args.model_a) else "ddqn_model.weights.h5"
MODEL_B = args.model_b if os.path.exists(args.model_b) else "ddqn_model.weights.h5"

FPS        = 60
TOTAL_LAPS = args.laps

# ── Car colours ───────────────────────────────────────────────────────────────
C_PLAYER = (80,  210, 255)   # blue
C_A      = (255, 80,  80)    # red
C_B      = (80,  255, 130)   # green


# ── Helpers ───────────────────────────────────────────────────────────────────

def _on_road(x, y, track):
    if x < 2 or x > SCREEN_W-2 or y < 2 or y > SCREEN_H-2:
        return False
    pt = pygame.Rect(int(x)-1, int(y)-1, 2, 2)
    for wr in track.wall_rects:
        if wr.colliderect(pt):
            return False
    return track.car_on_road(x, y)


def build_obs(car, track):
    rays = []
    for rel in RAY_ANGLES:
        rad = math.radians(car.angle + rel)
        hit = RAY_LENGTH
        for d in range(5, RAY_LENGTH, 4):
            if not _on_road(car.x + math.cos(rad)*d,
                            car.y + math.sin(rad)*d, track):
                hit = d; break
        rays.append(hit / RAY_LENGTH)
    cps = track.checkpoints
    if cps:
        cp_r, _ = cps[car.cp_index % len(cps)]
        target  = math.degrees(math.atan2(
            cp_r.centery - car.y, cp_r.centerx - car.x))
        angle_e = ((target - car.angle + 180) % 360 - 180) / 180.0
        dist    = min(math.hypot(cp_r.centerx - car.x,
                                  cp_r.centery - car.y) / RAY_LENGTH, 1.0)
    else:
        angle_e, dist = 0.0, 1.0
    return np.array([*rays, car.speed / MAX_SPEED, angle_e, dist],
                    dtype=np.float32)


def check_cp(car, track):
    cps = track.checkpoints
    if not cps: return False
    cp_r, _ = cps[car.cp_index % len(cps)]
    if cp_r.colliderect(car.get_rect()):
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
    rad     = math.radians(car.angle + 180)
    car.x  += math.cos(rad) * 8
    car.y  += math.sin(rad) * 8
    car.speed = -car.speed * 0.3
    return True


def bump_all(cars):
    """Handle collisions between every pair of cars."""
    for i in range(len(cars)):
        for j in range(i+1, len(cars)):
            c1, c2 = cars[i], cars[j]
            dx, dy = c1.x - c2.x, c1.y - c2.y
            dist   = math.hypot(dx, dy)
            if 0 < dist < 26:
                nx, ny    = dx/dist, dy/dist
                overlap   = 26 - dist
                c1.x += nx * overlap * 0.5;  c1.y += ny * overlap * 0.5
                c2.x -= nx * overlap * 0.5;  c2.y -= ny * overlap * 0.5
                c1.speed, c2.speed = c2.speed * 0.5, c1.speed * 0.5


def progress(car, n_cps):
    return car.laps * n_cps + car.cp_index


def draw_rays(surf, car, col):
    track = _track
    for rel in RAY_ANGLES:
        rad = math.radians(car.angle + rel)
        hit = RAY_LENGTH
        for d in range(5, RAY_LENGTH, 4):
            if not _on_road(car.x + math.cos(rad)*d,
                            car.y + math.sin(rad)*d, track):
                hit = d; break
        ex = int(car.x + math.cos(rad)*hit)
        ey = int(car.y + math.sin(rad)*hit)
        pygame.draw.line(surf, col, (int(car.x), int(car.y)), (ex, ey), 1)


# ── HUD for 3 cars ────────────────────────────────────────────────────────────

class RaceHUD:
    def __init__(self, w, h):
        self.W, self.H = w, h
        pygame.font.init()
        self.font_big   = pygame.font.SysFont("consolas", 36, bold=True)
        self.font_med   = pygame.font.SysFont("consolas", 20, bold=True)
        self.font_small = pygame.font.SysFont("consolas", 14)
        self._cp_flash  = 0.0
        self._col_flash = 0.0
        self.result     = None
        self._scanlines = self._make_scanlines()

    def _make_scanlines(self):
        s = pygame.Surface((self.W, self.H), pygame.SRCALPHA)
        for y in range(0, self.H, 4):
            pygame.draw.line(s, (0,0,0,20), (0,y), (self.W,y))
        return s

    def trigger_checkpoint(self): self._cp_flash  = 1.0
    def trigger_collision(self):  self._col_flash = 0.6
    def set_result(self, r):      self.result = r

    def draw(self, surf, dt, cars_data, elapsed, total_laps):
        self._cp_flash  = max(0, self._cp_flash  - dt)
        self._col_flash = max(0, self._col_flash - dt)

        # ── Three side panels ─────────────────────────────────────────────────
        panel_w = 185
        colors  = [(80,210,255), (255,80,80), (80,255,130)]
        xs      = [8, self.W//2 - panel_w//2, self.W - panel_w - 8]

        # Sort by progress to show positions
        sorted_data = sorted(cars_data, key=lambda d: d["progress"], reverse=True)
        pos_map     = {d["name"]: i+1 for i, d in enumerate(sorted_data)}

        for i, d in enumerate(cars_data):
            x   = xs[i]
            col = colors[i]
            pos = pos_map[d["name"]]
            pos_str = {1:"1ST 🥇", 2:"2ND", 3:"3RD"}.get(pos, str(pos))

            panel = pygame.Surface((panel_w, 118), pygame.SRCALPHA)
            panel.fill((10, 10, 20, 190))

            # Name bar
            pygame.draw.rect(panel, (*col, 210),
                             pygame.Rect(0, 0, panel_w, 22))
            name_lbl = self.font_small.render(d["name"], True, (10,10,20))
            panel.blit(name_lbl, (panel_w//2 - name_lbl.get_width()//2, 3))

            # Position
            pos_lbl = self.font_med.render(pos_str, True, col)
            panel.blit(pos_lbl, (8, 28))

            # Lap
            lap_lbl = self.font_small.render(
                f"LAP {d['lap']+1}/{total_laps}", True, (200,200,200))
            panel.blit(lap_lbl, (8, 54))

            # Checkpoint
            cp_lbl = self.font_small.render(
                f"CP  {d['checkpoint']}/{d['total_cp']}", True, (160,160,160))
            panel.blit(cp_lbl, (8, 72))

            # Speed bar
            self._speed_bar(panel, d["speed"], 8, 92, panel_w-16, 12, col)

            surf.blit(panel, (x, 8))

        # ── Timer ─────────────────────────────────────────────────────────────
        mins = int(elapsed)//60; secs = int(elapsed)%60
        ms   = int((elapsed%1)*100)
        timer_lbl = self.font_med.render(
            f"{mins:02d}:{secs:02d}.{ms:02d}", True, (0,230,180))
        surf.blit(timer_lbl,
                  (self.W//2 - timer_lbl.get_width()//2, self.H - 34))

        # ── Flashes ───────────────────────────────────────────────────────────
        if self._cp_flash > 0:
            lbl = self.font_big.render("CHECKPOINT!", True, (60,255,100))
            surf.blit(lbl, (self.W//2 - lbl.get_width()//2, self.H//3))
        if self._col_flash > 0:
            lbl = self.font_big.render("COLLISION!", True, (255,80,40))
            surf.blit(lbl, (self.W//2 - lbl.get_width()//2, self.H//3 + 50))

        # ── Result banner ─────────────────────────────────────────────────────
        if self.result:
            palette = {"WIN":(60,230,100),"LOSE":(255,80,40),"DRAW":(255,210,0)}
            col     = palette.get(self.result,(220,220,220))
            box     = pygame.Surface((460,130), pygame.SRCALPHA)
            box.fill((0,0,0,185))
            surf.blit(box,(self.W//2-230, self.H//2-65))
            msgs = {"WIN":"YOU WIN! 🏆","LOSE":"YOU LOSE!","DRAW":"DRAW!"}
            lbl  = self.font_big.render(msgs.get(self.result,""),True,col)
            surf.blit(lbl,(self.W//2-lbl.get_width()//2, self.H//2-40))
            sub  = self.font_small.render("R = restart   Q = quit",True,(200,200,200))
            surf.blit(sub,(self.W//2-sub.get_width()//2, self.H//2+30))

        surf.blit(self._scanlines,(0,0))

    def _speed_bar(self, surf, speed, x, y, w, h, color):
        pygame.draw.rect(surf,(40,40,60),pygame.Rect(x,y,w,h),border_radius=3)
        fill = max(0, int(speed * w))
        if fill > 0:
            pygame.draw.rect(surf,color,pygame.Rect(x,y,fill,h),border_radius=3)
        pygame.draw.rect(surf,color,pygame.Rect(x,y,w,h),1,border_radius=3)


# ── Main ──────────────────────────────────────────────────────────────────────

_track = None   # global for draw_rays helper

def run():
    global _track

    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption(f"3-WAY RACE  –  You vs A vs B  ({TOTAL_LAPS} laps)")
    clock  = pygame.time.Clock()

    track_mgr = TrackManager()
    track     = track_mgr.get(args.track)
    _track    = track
    obstacles = ObstacleManager(args.track)
    bg        = track.get_background()

    # Load both AI agents
    agent_a = DDQNAgent(state_size=OBS_SIZE,
                        action_size=GameEnvironment.ACTION_SIZE,
                        epsilon=0.0, model_path=MODEL_A)
    agent_b = DDQNAgent(state_size=OBS_SIZE,
                        action_size=GameEnvironment.ACTION_SIZE,
                        epsilon=0.0, model_path=MODEL_B)

    hud = RaceHUD(SCREEN_W, SCREEN_H)
    font_small = pygame.font.SysFont("consolas", 14)
    font_big   = pygame.font.SysFont("consolas", 90, bold=True)

    def new_round():
        sx, sy = track.start_pos
        ang    = track.start_angle
        # Stagger starting positions slightly so they don't spawn on top
        p = PlayerCar(sx - 20, sy - 14, ang)
        a = Car(sx + 20, sy - 14, ang, color=C_A, name="AGENT A")
        b = Car(sx,      sy + 14, ang, color=C_B, name="AGENT B")
        obstacles.reset()
        return p, a, b

    player, ai_a, ai_b = new_round()
    start_time = time.time()
    winner     = None
    finish_order = []   # cars in finish order

    # ── Countdown ─────────────────────────────────────────────────────────────
    for count in ["3", "2", "1", "GO!"]:
        screen.blit(bg, (0,0))
        track.draw_checkpoints(screen, 0)
        obstacles.draw(screen)
        for car in [ai_b, ai_a, player]:
            car.draw(screen)
        lbl    = font_big.render(count, True, (255,210,0))
        shadow = font_big.render(count, True, (0,0,0))
        x = SCREEN_W//2 - lbl.get_width()//2
        y = SCREEN_H//2 - lbl.get_height()//2
        screen.blit(shadow, (x+3, y+3))
        screen.blit(lbl,    (x,   y))
        pygame.display.flip()
        pygame.time.wait(750)

    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                if event.key == pygame.K_r:
                    player, ai_a, ai_b = new_round()
                    start_time   = time.time()
                    winner       = None
                    finish_order = []
                    hud.result   = None

        if not winner:
            # ── Player input ──────────────────────────────────────────────────
            pressed = pygame.key.get_pressed()
            player.handle_keys(pressed)

            # ── AI actions ────────────────────────────────────────────────────
            ai_a.apply_action(agent_a.act(build_obs(ai_a, track), greedy=True))
            ai_b.apply_action(agent_b.act(build_obs(ai_b, track), greedy=True))

            # ── All-pairs bump ────────────────────────────────────────────────
            bump_all([player, ai_a, ai_b])

            # ── Checkpoints ───────────────────────────────────────────────────
            if check_cp(player, track): hud.trigger_checkpoint()
            check_cp(ai_a, track)
            check_cp(ai_b, track)

            # ── Obstacles ─────────────────────────────────────────────────────
            for car in [player, ai_a, ai_b]:
                cc, cb = obstacles.check_collisions(car.get_rect())
                if cc: car.speed *= 0.4
                if cb: car.speed  = 0
            # Extra flash for player
            pc, pb = obstacles.check_collisions(player.get_rect())
            if pc or pb: hud.trigger_collision()

            # ── Wall bounce ───────────────────────────────────────────────────
            if wall_bounce(player, track): hud.trigger_collision()
            wall_bounce(ai_a, track)
            wall_bounce(ai_b, track)

            # ── Finish check ──────────────────────────────────────────────────
            n_cps = len(track.checkpoints)
            for car, name in [(player,"YOU"),(ai_a,"AGENT A"),(ai_b,"AGENT B")]:
                if car.laps >= TOTAL_LAPS and name not in finish_order:
                    finish_order.append(name)

            if finish_order and not winner:
                first = finish_order[0]
                if first == "YOU":
                    winner = "YOU"; hud.set_result("WIN")
                else:
                    winner = first; hud.set_result("LOSE")

        # ── Draw ──────────────────────────────────────────────────────────────
        screen.blit(bg, (0,0))
        track.draw_checkpoints(screen, player.cp_index)
        obstacles.draw(screen)

        # Draw AI rays (subtle)
        draw_rays(screen, ai_a, (255,60,60))
        draw_rays(screen, ai_b, (60,255,100))

        # Draw cars (player on top)
        ai_b.draw(screen)
        ai_a.draw(screen)
        player.draw(screen)

        # Show finish order banner if someone already finished
        if finish_order and not winner:
            fo_font = pygame.font.SysFont("consolas",16)
            for i, name in enumerate(finish_order):
                lbl = fo_font.render(f"P{i+1}: {name} FINISHED!", True, (255,210,0))
                screen.blit(lbl, (SCREEN_W//2 - lbl.get_width()//2,
                                  SCREEN_H//2 - 60 + i*24))

        # HUD
        elapsed = time.time() - start_time
        n_cps   = len(track.checkpoints)
        cars_data = [
            dict(name="YOU",     speed=max(0,player.speed/MAX_SPEED),
                 lap=player.laps, checkpoint=player.cp_index,
                 total_cp=n_cps, progress=progress(player, n_cps)),
            dict(name="AGENT A", speed=max(0,ai_a.speed/MAX_SPEED),
                 lap=ai_a.laps,  checkpoint=ai_a.cp_index,
                 total_cp=n_cps, progress=progress(ai_a, n_cps)),
            dict(name="AGENT B", speed=max(0,ai_b.speed/MAX_SPEED),
                 lap=ai_b.laps,  checkpoint=ai_b.cp_index,
                 total_cp=n_cps, progress=progress(ai_b, n_cps)),
        ]
        hud.draw(screen, dt, cars_data, elapsed, TOTAL_LAPS)

        tip = font_small.render(
            f"WASD/Arrows = drive   R = restart   Q = quit   "
            f"Track: {track.name}",
            True, (80,80,110))
        screen.blit(tip, (SCREEN_W//2 - tip.get_width()//2, SCREEN_H - 18))

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    run()
