"""
Obstacles.py
Cones and barrier segments placed on tracks.
Colliding with a cone spins the car and deducts reward.
Barriers act as hard walls.
"""

import pygame
import math
import random

C_CONE_ORANGE  = (255, 120, 20)
C_CONE_WHITE   = (230, 230, 230)
C_CONE_SHADOW  = (0,   0,   0,  60)
C_BARRIER_R    = (200, 30,  30)
C_BARRIER_W    = (230, 230, 230)

CONE_RADIUS    = 10
BARRIER_W      = 60
BARRIER_H      = 14


class Cone:
    def __init__(self, x, y):
        self.x, self.y   = float(x), float(y)
        self.radius       = CONE_RADIUS
        self.rect         = pygame.Rect(x - CONE_RADIUS, y - CONE_RADIUS,
                                        CONE_RADIUS*2, CONE_RADIUS*2)
        self.active       = True

    def draw(self, surf):
        if not self.active:
            return
        # Shadow
        shadow_surf = pygame.Surface((CONE_RADIUS*2+4, CONE_RADIUS+2), pygame.SRCALPHA)
        pygame.draw.ellipse(shadow_surf, (0,0,0,50),
                            shadow_surf.get_rect())
        surf.blit(shadow_surf, (int(self.x) - CONE_RADIUS - 2,
                                int(self.y) + CONE_RADIUS - 2))

        # Body (triangle with pygame polygon)
        tip    = (int(self.x), int(self.y) - CONE_RADIUS)
        bl     = (int(self.x) - CONE_RADIUS, int(self.y) + CONE_RADIUS)
        br     = (int(self.x) + CONE_RADIUS, int(self.y) + CONE_RADIUS)
        pygame.draw.polygon(surf, C_CONE_ORANGE, [tip, bl, br])
        # White stripe
        sl = (int(self.x) - CONE_RADIUS//2, int(self.y))
        sr = (int(self.x) + CONE_RADIUS//2, int(self.y))
        pygame.draw.line(surf, C_CONE_WHITE, sl, sr, 3)
        # Outline
        pygame.draw.polygon(surf, (0,0,0), [tip, bl, br], 1)

    def collides_with(self, car_rect: pygame.Rect) -> bool:
        return self.active and self.rect.colliderect(car_rect)

    def update_rect(self):
        self.rect = pygame.Rect(int(self.x) - CONE_RADIUS,
                                int(self.y) - CONE_RADIUS,
                                CONE_RADIUS*2, CONE_RADIUS*2)


class Barrier:
    """A red/white striped horizontal or vertical barrier segment."""

    def __init__(self, x, y, horizontal=True):
        self.x, self.y     = x, y
        self.horizontal    = horizontal
        if horizontal:
            self.rect = pygame.Rect(x, y, BARRIER_W, BARRIER_H)
        else:
            self.rect = pygame.Rect(x, y, BARRIER_H, BARRIER_W)

    def draw(self, surf):
        r = self.rect
        stripes = 4
        sw = r.width // stripes if self.horizontal else r.height // stripes
        for i in range(stripes):
            col = C_BARRIER_R if i % 2 == 0 else C_BARRIER_W
            if self.horizontal:
                pygame.draw.rect(surf, col,
                                 pygame.Rect(r.x + i*sw, r.y, sw, r.height))
            else:
                pygame.draw.rect(surf, col,
                                 pygame.Rect(r.x, r.y + i*sw, r.width, sw))
        pygame.draw.rect(surf, (0,0,0), r, 2)

    def collides_with(self, car_rect: pygame.Rect) -> bool:
        return self.rect.colliderect(car_rect)


# ── Predefined obstacle layouts per track index ───────────────────────────────

_OVAL_CONES = [
    (160, 120), (310, 120), (460, 120), (610, 120), (760, 120),
    (160, 580), (310, 580), (460, 580), (610, 580), (760, 580),
    (95,  260), (95,  380), (820, 260), (820, 380),
]

_CHICANE_CONES = [
    (245, 260), (380, 260), (245, 360), (380, 360),
    (555, 260), (680, 260), (555, 360), (680, 360),
    (300, 160), (420, 160), (300, 530), (420, 530),
]

_FIGURE8_CONES = [
    (300, 200), (370, 200), (300, 290), (370, 290),
    (490, 420), (560, 420), (490, 490), (560, 490),
    (420, 340), (440, 350), (420, 360),   # crossover zone
]

_OVAL_BARRIERS = [
    (350, 138, True), (350, 602, True),
]
_CHICANE_BARRIERS = [
    (315, 253, True), (315, 373, True),
    (545, 253, True), (545, 373, True),
]
_FIGURE8_BARRIERS = [
    (400, 320, False), (420, 320, False),
]

LAYOUT = {
    0: (_OVAL_CONES,    _OVAL_BARRIERS),
    1: (_CHICANE_CONES, _CHICANE_BARRIERS),
    2: (_FIGURE8_CONES, _FIGURE8_BARRIERS),
}


class ObstacleManager:
    def __init__(self, track_index: int):
        cone_pts, barrier_defs = LAYOUT.get(track_index % len(LAYOUT), ([], []))
        self.cones    = [Cone(x, y)      for x, y        in cone_pts]
        self.barriers = [Barrier(x, y, h) for x, y, h    in barrier_defs]

    def draw(self, surf):
        for b in self.barriers:
            b.draw(surf)
        for c in self.cones:
            c.draw(surf)

    def check_collisions(self, car_rect: pygame.Rect):
        """Returns (hit_cone, hit_barrier)."""
        hit_cone    = any(c.collides_with(car_rect) for c in self.cones)
        hit_barrier = any(b.collides_with(car_rect) for b in self.barriers)
        return hit_cone, hit_barrier

    def reset(self):
        for c in self.cones:
            c.active = True
