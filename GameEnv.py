"""
GameEnv.py  –  Car Racing Environment
Physics tuned for responsive, arcade feel:
  - Speed-dependent steering (tighter at speed, not wobbly)
  - Proper acceleration curve
  - Crisp braking
  - No sliding
"""

import pygame
import math
import numpy as np

from TrackManager import TrackManager, SCREEN_W, SCREEN_H
from Obstacles import ObstacleManager

# ── Car physics ──────────────────────────────────────────────────────────────
CAR_W         = 26
CAR_H         = 14
MAX_SPEED     = 6.0
MIN_SPEED     = -2.0      # max reverse speed
ACCEL         = 0.35      # throttle
BRAKE_FORCE   = 0.55      # braking decel
FRICTION      = 0.06      # natural slowdown per frame
STEER_BASE    = 4.5       # degrees/frame at low speed
STEER_HIGH    = 2.8       # degrees/frame at full speed (less twitchy at speed)

# ── Sensors ──────────────────────────────────────────────────────────────────
RAY_ANGLES    = [-90, -60, -30, -15, 15, 30, 60, 90]
RAY_LENGTH    = 220
NUM_RAYS      = len(RAY_ANGLES)

# ── Rewards ──────────────────────────────────────────────────────────────────
R_CHECKPOINT  =  25.0
R_LAP         = 150.0
R_WALL_HIT    = -25.0
R_CONE_HIT    =  -4.0
R_TIME_STEP   =  -0.03
R_SPEED_BONUS =   0.04
R_ALIGN_BONUS =   0.015

OBS_SIZE      = NUM_RAYS + 3   # 11 total


class Car:
    def __init__(self, x, y, angle, color, name="car"):
        self.x      = float(x)
        self.y      = float(y)
        self.angle  = float(angle)
        self.speed  = 0.0
        self.color  = color
        self.name   = name
        self.cp_index = 0
        self.laps     = 0
        self.score    = 0.0
        self.alive    = True
        self._surf    = self._make_surf()

    def _make_surf(self):
        s = pygame.Surface((CAR_W, CAR_H), pygame.SRCALPHA)
        # Body
        pygame.draw.rect(s, self.color,
                         pygame.Rect(0, 0, CAR_W, CAR_H), border_radius=4)
        # Windscreen tint
        pygame.draw.rect(s, (160, 220, 255, 160),
                         pygame.Rect(CAR_W-10, 2, 8, CAR_H-4), border_radius=2)
        # Wheels (dark corners)
        wc = (20, 20, 20)
        for wx, wy in [(1,0),(1,CAR_H-4),(CAR_W-7,0),(CAR_W-7,CAR_H-4)]:
            pygame.draw.rect(s, wc, pygame.Rect(wx, wy, 6, 4))
        return s

    def get_rect(self):
        return pygame.Rect(int(self.x)-CAR_W//2, int(self.y)-CAR_H//2, CAR_W, CAR_H)

    def apply_action(self, action: int):
        """
        0 = coast
        1 = steer left
        2 = steer right
        3 = accelerate
        4 = brake
        Combined inputs allowed by checking action bits isn't needed –
        player uses keys which are handled separately; AI uses discrete actions.
        """
        # Speed-dependent steering: less twitchy at high speed
        spd_ratio  = abs(self.speed) / MAX_SPEED
        steer      = STEER_BASE + (STEER_HIGH - STEER_BASE) * spd_ratio

        if action == 1:
            self.angle -= steer
        elif action == 2:
            self.angle += steer
        elif action == 3:
            self.speed = min(self.speed + ACCEL, MAX_SPEED)
        elif action == 4:
            if self.speed > 0:
                self.speed = max(self.speed - BRAKE_FORCE, 0)
            else:
                self.speed = max(self.speed - ACCEL * 0.5, MIN_SPEED)

        # Friction (always applied)
        if self.speed > 0:
            self.speed = max(0.0, self.speed - FRICTION)
        elif self.speed < 0:
            self.speed = min(0.0, self.speed + FRICTION)

        # Move
        rad     = math.radians(self.angle)
        self.x += self.speed * math.cos(rad)
        self.y += self.speed * math.sin(rad)

    def draw(self, surf):
        rot  = pygame.transform.rotate(self._surf, -self.angle)
        rect = rot.get_rect(center=(int(self.x), int(self.y)))
        surf.blit(rot, rect)

        # Speed trail dots
        if abs(self.speed) > 1.5:
            rad = math.radians(self.angle + 180)
            for i in range(1, 4):
                alpha = 80 - i * 20
                tx = int(self.x + math.cos(rad) * (8 + i*5))
                ty = int(self.y + math.sin(rad) * (8 + i*5))
                trail = pygame.Surface((5,3), pygame.SRCALPHA)
                trail.fill((*self.color[:3], alpha))
                surf.blit(trail, (tx-2, ty-1))


class PlayerCar(Car):
    """Human-controlled car – reads keyboard each frame."""

    def __init__(self, x, y, angle, color=(80, 200, 255), name="PLAYER"):
        super().__init__(x, y, angle, color, name)

    def handle_keys(self, pressed):
        accel  = pressed[pygame.K_UP]   or pressed[pygame.K_w]
        brake  = pressed[pygame.K_DOWN] or pressed[pygame.K_s]
        left   = pressed[pygame.K_LEFT] or pressed[pygame.K_a]
        right  = pressed[pygame.K_RIGHT]or pressed[pygame.K_d]

        spd_ratio = abs(self.speed) / MAX_SPEED
        steer     = STEER_BASE + (STEER_HIGH - STEER_BASE) * spd_ratio

        if left:   self.angle -= steer
        if right:  self.angle += steer
        if accel:  self.speed = min(self.speed + ACCEL, MAX_SPEED)
        if brake:
            if self.speed > 0:
                self.speed = max(self.speed - BRAKE_FORCE, 0)
            else:
                self.speed = max(self.speed - ACCEL*0.5, MIN_SPEED)

        # Friction
        if self.speed > 0:
            self.speed = max(0.0, self.speed - FRICTION)
        elif self.speed < 0:
            self.speed = min(0.0, self.speed + FRICTION)

        # Move
        rad     = math.radians(self.angle)
        self.x += self.speed * math.cos(rad)
        self.y += self.speed * math.sin(rad)


class GameEnvironment:
    ACTION_SIZE = 5
    OBS_SIZE    = OBS_SIZE

    def __init__(self, track_index=0, render_mode=True):
        self.track_mgr   = TrackManager()
        self.track_index = track_index % self.track_mgr.count()
        self.render_mode = render_mode
        self.track       = self.track_mgr.get(self.track_index)
        self.obstacles   = ObstacleManager(self.track_index)

        pygame.init()
        if render_mode:
            self.screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
            pygame.display.set_caption("DDQN Car Racing")
        else:
            self.screen = pygame.Surface((SCREEN_W, SCREEN_H))

        self._clock  = pygame.time.Clock()
        self._car    = None
        self._step_n = 0
        self.max_steps = 2000
        self.fps       = 60
        self._bg       = None

    def reset(self, track_index=None):
        if track_index is not None:
            self.track_index = track_index % self.track_mgr.count()
            self.track       = self.track_mgr.get(self.track_index)
            self.obstacles   = ObstacleManager(self.track_index)

        sx, sy = self.track.start_pos
        self._car    = Car(sx, sy, self.track.start_angle,
                           color=(80,180,255), name="agent")
        self._step_n = 0
        self.obstacles.reset()
        self._bg     = self.track.get_background()
        return self._get_obs()

    def step(self, action):
        car = self._car
        car.apply_action(action)
        self._step_n += 1

        reward = R_TIME_STEP
        done   = False
        info   = {}

        reward += R_SPEED_BONUS * max(0, car.speed)
        reward += R_ALIGN_BONUS * (1.0 - abs(self._angle_to_cp(car)) / 180.0)

        if self._wall_hit(car):
            reward += R_WALL_HIT
            done    = True
            info["reason"] = "wall"

        hit_cone, hit_barrier = self.obstacles.check_collisions(car.get_rect())
        if hit_cone:
            reward    += R_CONE_HIT
            car.speed *= 0.4
        if hit_barrier:
            reward += R_WALL_HIT
            done    = True
            info["reason"] = "barrier"

        if self._check_cp(car):
            reward += R_CHECKPOINT
            if car.laps > 0:
                reward += R_LAP

        if self._step_n >= self.max_steps:
            done = True
            info["reason"] = "timeout"

        car.score += reward
        return self._get_obs(), float(reward), done, info

    def render(self):
        if self._bg:
            self.screen.blit(self._bg, (0,0))
        else:
            self.screen.fill((30,80,30))
        self.track.draw_checkpoints(self.screen,
                                    self._car.cp_index if self._car else 0)
        self.obstacles.draw(self.screen)
        if self._car:
            self._draw_rays(self.screen, self._car)
            self._car.draw(self.screen)
        pygame.display.flip()
        self._clock.tick(self.fps)

    # ── Observation ───────────────────────────────────────────────────────────

    def _get_obs(self):
        car     = self._car
        rays    = self._cast_rays(car)
        speed   = car.speed / MAX_SPEED
        angle_e = self._angle_to_cp(car) / 180.0
        dist    = min(self._dist_to_cp(car) / RAY_LENGTH, 1.0)
        return np.array([*rays, speed, angle_e, dist], dtype=np.float32)

    def _cast_rays(self, car):
        out = []
        for rel in RAY_ANGLES:
            rad = math.radians(car.angle + rel)
            hit = RAY_LENGTH
            for d in range(5, RAY_LENGTH, 4):
                rx = car.x + math.cos(rad)*d
                ry = car.y + math.sin(rad)*d
                if not self._on_road(rx, ry):
                    hit = d; break
            out.append(hit / RAY_LENGTH)
        return out

    def _draw_rays(self, surf, car):
        for rel in RAY_ANGLES:
            rad = math.radians(car.angle + rel)
            hit = RAY_LENGTH
            for d in range(5, RAY_LENGTH, 4):
                rx = car.x + math.cos(rad)*d
                ry = car.y + math.sin(rad)*d
                if not self._on_road(rx, ry):
                    hit = d; break
            ex = int(car.x + math.cos(rad)*hit)
            ey = int(car.y + math.sin(rad)*hit)
            pygame.draw.line(surf,(0,255,180,80),(int(car.x),int(car.y)),(ex,ey),1)
            pygame.draw.circle(surf,(255,60,60),(ex,ey),3)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _on_road(self, x, y):
        if x < 2 or x > SCREEN_W-2 or y < 2 or y > SCREEN_H-2:
            return False
        pt = pygame.Rect(int(x)-1,int(y)-1,2,2)
        for wr in self.track.wall_rects:
            if wr.colliderect(pt):
                return False
        return self.track.car_on_road(x, y)

    def _wall_hit(self, car):
        rect = car.get_rect()
        for wr in self.track.wall_rects:
            if wr.colliderect(rect):
                return True
        return not self.track.car_on_road(car.x, car.y)

    def _check_cp(self, car):
        cps = self.track.checkpoints
        if not cps:
            return False
        cp_r, _ = cps[car.cp_index % len(cps)]
        if cp_r.colliderect(car.get_rect()):
            car.cp_index += 1
            if car.cp_index >= len(cps):
                car.cp_index = 0
                car.laps    += 1
            return True
        return False

    def _angle_to_cp(self, car):
        cps = self.track.checkpoints
        if not cps:
            return 0.0
        cp_r, _ = cps[car.cp_index % len(cps)]
        target  = math.degrees(math.atan2(
            cp_r.centery - car.y, cp_r.centerx - car.x))
        return (target - car.angle + 180) % 360 - 180

    def _dist_to_cp(self, car):
        cps = self.track.checkpoints
        if not cps:
            return RAY_LENGTH
        cp_r, _ = cps[car.cp_index % len(cps)]
        return math.hypot(cp_r.centerx - car.x, cp_r.centery - car.y)

    def get_hud_data(self):
        car = self._car
        if not car:
            return {}
        return {
            "name": "AI",
            "speed": max(0, car.speed / MAX_SPEED),
            "lap": car.laps,
            "checkpoint": car.cp_index,
            "total_checkpoints": len(self.track.checkpoints),
            "score": car.score,
            "elapsed": self._step_n / self.fps,
        }