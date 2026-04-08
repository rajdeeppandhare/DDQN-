"""
TrackManager.py  –  Track layouts with correct road geometry
Road is the space BETWEEN outer walls and inner island.
Outer wall: x=60..840, y=60..640  (road starts at ~80)
Inner island: x=280..620, y=220..480
Road lane centre is roughly y=140 (top), y=560 (bottom),
x=170 (left), x=730 (right)
Checkpoints are placed ON the lane, spanning the full road width.
"""

import pygame
import math

# ── Palette ───────────────────────────────────────────────────────────────────
C_TARMAC    = (35,  35,  45)
C_ROAD      = (60,  60,  75)
C_KERB_R    = (200, 40,  40)
C_KERB_W    = (230, 230, 230)
C_GRASS     = (25,  90,  35)
C_GRID_LINE = (20,  75,  28)
C_WALL      = (220, 180, 30)

SCREEN_W, SCREEN_H = 900, 700

ROAD_W = 110   # lane width (outer wall edge to inner island edge)


def _kerb_stripe(surf, p1, p2, width=12, stripe_len=20):
    dx, dy = p2[0]-p1[0], p2[1]-p1[1]
    length = math.hypot(dx, dy)
    if length == 0:
        return
    ux, uy = dx/length, dy/length
    px, py = -uy, ux
    dist, toggle = 0, False
    while dist < length:
        seg = min(stripe_len, length-dist)
        x0 = p1[0]+ux*dist;     y0 = p1[1]+uy*dist
        x1 = p1[0]+ux*(dist+seg); y1 = p1[1]+uy*(dist+seg)
        col = C_KERB_R if toggle else C_KERB_W
        pts = [(x0+px*width, y0+py*width),(x1+px*width, y1+py*width),
               (x1-px*width, y1-py*width),(x0-px*width, y0-py*width)]
        pygame.draw.polygon(surf, col, pts)
        dist += seg; toggle = not toggle


class Track:
    def __init__(self):
        self.wall_rects  = []
        self.checkpoints = []
        self.start_pos   = (150, 350)
        self.start_angle = 0
        self.road_width  = ROAD_W
        self.name        = "Track"
        self._bg         = None

    def get_background(self):
        if self._bg is None:
            self._bg = pygame.Surface((SCREEN_W, SCREEN_H))
            self._bg.fill(C_GRASS)
            self._draw_background(self._bg)
        return self._bg

    def _draw_background(self, surf):
        raise NotImplementedError

    def car_on_road(self, x, y) -> bool:
        raise NotImplementedError

    def draw_checkpoints(self, surf, current_idx):
        for i, (rect, _) in enumerate(self.checkpoints):
            if i == current_idx:
                s = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
                s.fill((60, 255, 60, 150))
                surf.blit(s, (rect.x, rect.y))
                # bright border
                pygame.draw.rect(surf, (0, 255, 80), rect, 3)
            # don't draw other checkpoints so screen is clean


# ── Track 0: Oval ─────────────────────────────────────────────────────────────
#
#  Outer boundary walls (thick rects):
#    Top:    y=60  h=18  (road top edge = y=78)
#    Bottom: y=622 h=18  (road bot edge = y=622)
#    Left:   x=60  w=18  (road left edge = x=78)
#    Right:  x=822 w=18  (road right edge = x=822)
#
#  Inner island walls:
#    Top:    y=218 h=18  (island top, road above = y=78..218  → lane top half)
#    Bottom: y=464 h=18
#    Left:   x=278 w=18
#    Right:  x=604 w=18
#
#  So road lanes are:
#    TOP straight:    x=78..840,  y=78..218   (height=140, centre y=148)
#    BOTTOM straight: x=78..840,  y=464..622  (height=158, centre y=543)
#    LEFT straight:   x=78..278,  y=218..464  (width=200,  centre x=178)
#    RIGHT straight:  x=604..822, y=218..464  (width=218,  centre x=713)

class OvalTrack(Track):
    # geometry constants – single source of truth
    OX, OY, OW, OH = 60, 60, 762, 580          # outer rect
    IX, IY, IW, IH = 278, 218, 344, 264        # inner island rect
    WALL = 18                                   # wall thickness

    def __init__(self):
        super().__init__()
        self.name        = "OVAL CIRCUIT"
        self.road_width  = ROAD_W
        ox,oy,ow,oh      = self.OX,self.OY,self.OW,self.OH
        ix,iy,iw,ih      = self.IX,self.IY,self.IW,self.IH
        W                = self.WALL

        self.wall_rects = [
            # Outer walls
            pygame.Rect(ox,      oy,      ow, W),   # top
            pygame.Rect(ox,      oy+oh-W, ow, W),   # bottom
            pygame.Rect(ox,      oy,      W,  oh),  # left
            pygame.Rect(ox+ow-W, oy,      W,  oh),  # right
            # Inner island walls
            pygame.Rect(ix,      iy,      iw, W),   # island top
            pygame.Rect(ix,      iy+ih-W, iw, W),   # island bottom
            pygame.Rect(ix,      iy,      W,  ih),  # island left
            pygame.Rect(ix+iw-W, iy,      W,  ih),  # island right
        ]

        # Road edges (inside face of walls)
        road_top    = oy + W          # 78
        road_bot    = oy + oh - W     # 622
        road_left   = ox + W          # 78
        road_right  = ox + ow - W     # 804
        isl_top     = iy              # 218
        isl_bot     = iy + ih         # 482
        isl_left    = ix              # 278
        isl_right   = ix + iw         # 622

        # Lane centres
        cy_top    = (road_top + isl_top) // 2   # ~148
        cy_bot    = (isl_bot  + road_bot) // 2  # ~552
        cx_left   = (road_left + isl_left) // 2 # ~178
        cx_right  = (isl_right + road_right)//2 # ~713

        lane = ROAD_W - 10   # checkpoint span (slightly less than full lane)

        # Spawn on top straight heading RIGHT, first checkpoint just ahead
        self.start_pos   = (160, cy_top)
        self.start_angle = 0

        self.checkpoints = [
            (pygame.Rect(350, road_top, 20, isl_top-road_top), 0),   # top L
            (pygame.Rect(550, road_top, 20, isl_top-road_top), 0),   # top M
            (pygame.Rect(720, road_top, 20, isl_top-road_top), 0),   # top R
            (pygame.Rect(isl_right, iy+40,    road_right-isl_right, 20), 90),  # right top
            (pygame.Rect(isl_right, iy+ih-40, road_right-isl_right, 20), 90),  # right bot
            (pygame.Rect(620, isl_bot, 20, road_bot-isl_bot), 180),  # bot R
            (pygame.Rect(420, isl_bot, 20, road_bot-isl_bot), 180),  # bot M
            (pygame.Rect(200, isl_bot, 20, road_bot-isl_bot), 180),  # bot L
            (pygame.Rect(road_left, iy+ih-40, isl_left-road_left, 20), 270),   # left bot
            (pygame.Rect(road_left, iy+40,    isl_left-road_left, 20), 270),   # left top
        ]

    def _draw_background(self, surf):
        ox,oy,ow,oh = self.OX,self.OY,self.OW,self.OH
        ix,iy,iw,ih = self.IX,self.IY,self.IW,self.IH
        W           = self.WALL

        surf.fill(C_GRASS)

        # Subtle grid on grass
        for x in range(0, SCREEN_W, 50):
            pygame.draw.line(surf, C_GRID_LINE, (x,0),(x,SCREEN_H),1)
        for y in range(0, SCREEN_H, 50):
            pygame.draw.line(surf, C_GRID_LINE, (0,y),(SCREEN_W,y),1)

        # Road surface (outer rect, then punch island back to grass)
        pygame.draw.rect(surf, C_ROAD,  pygame.Rect(ox,oy,ow,oh), border_radius=32)
        pygame.draw.rect(surf, C_GRASS, pygame.Rect(ix,iy,iw,ih), border_radius=16)

        # Kerb stripes on outer edge
        margin = 6
        ko = [
            (ox+margin,       oy+margin),
            (ox+ow-margin,    oy+margin),
            (ox+ow-margin,    oy+oh-margin),
            (ox+margin,       oy+oh-margin),
            (ox+margin,       oy+margin),
        ]
        for i in range(len(ko)-1):
            _kerb_stripe(surf, ko[i], ko[i+1], width=8)

        # Kerb stripes on inner island
        ki = [
            (ix+margin,      iy+margin),
            (ix+iw-margin,   iy+margin),
            (ix+iw-margin,   iy+ih-margin),
            (ix+margin,      iy+ih-margin),
            (ix+margin,      iy+margin),
        ]
        for i in range(len(ki)-1):
            _kerb_stripe(surf, ki[i], ki[i+1], width=7)

        # Wall outlines
        for r in self.wall_rects:
            pygame.draw.rect(surf, C_WALL, r, 2)

        # Start/finish line (chequered)
        sx, sy = self.start_pos
        sy_top = oy + W
        sy_bot = self.IY
        for i in range(8):
            col = C_KERB_W if i%2==0 else C_TARMAC
            pygame.draw.rect(surf, col,
                             pygame.Rect(sx-10+i*5, sy_top, 5, sy_bot-sy_top))

        font = pygame.font.SysFont("consolas", 14)
        surf.blit(font.render(self.name, True, (80,80,100)),
                  (SCREEN_W//2-60, SCREEN_H//2-8))

    def car_on_road(self, x, y) -> bool:
        ox,oy,ow,oh = self.OX,self.OY,self.OW,self.OH
        ix,iy,iw,ih = self.IX,self.IY,self.IW,self.IH
        W           = self.WALL
        in_outer = (ox+W < x < ox+ow-W) and (oy+W < y < oy+oh-W)
        in_inner = (ix    < x < ix+iw)  and (iy    < y < iy+ih)
        return in_outer and not in_inner


# ── Track 1: Chicane ──────────────────────────────────────────────────────────

class ChicaneTrack(Track):
    RW = 80   # road width (narrower)

    def __init__(self):
        super().__init__()
        self.name       = "CHICANE HELL"
        self.road_width = self.RW
        rw = self.RW

        # Centre-line path (the car drives along this)
        self.centre = [
            (130, 350),
            (130, 160), (330, 160),
            (330, 350), (570, 350),
            (570, 540), (770, 540),
            (770, 350), (900, 350),
        ]

        # Build wall rects by expanding the path by rw/2 each side (simplified)
        self.wall_rects = [
            pygame.Rect(60,  100, 15, 560),   # left outer
            pygame.Rect(60,  100, 600, 15),   # top outer
            pygame.Rect(60,  645, 840, 15),   # bottom outer
            pygame.Rect(885, 290, 15, 130),   # right outer
            # Dividers that create the chicane
            pygame.Rect(245, 100, 15, 275),
            pygame.Rect(245, 375, 15, 285),
            pygame.Rect(485, 290, 15, 275),
            pygame.Rect(485, 100, 15, 175),
            pygame.Rect(685, 455, 15, 205),
            pygame.Rect(685, 100, 15, 270),
        ]

        self.start_pos   = (130, 350)
        self.start_angle = 270  # heading up

        rh = self.RW
        self.checkpoints = [
            (pygame.Rect(75,  200, rh, 20), 270),
            (pygame.Rect(130, 115, 115, 20), 0),
            (pygame.Rect(290, 200, 20, rh),  90),
            (pygame.Rect(370, 290, 200, 20), 90),
            (pygame.Rect(525, 375, 20, rh), 270),
            (pygame.Rect(570, 500, 200, 20), 180),
            (pygame.Rect(725, 455, 20, rh), 90),
            (pygame.Rect(770, 290, 115, 20), 0),
        ]

    def _draw_background(self, surf):
        surf.fill(C_GRASS)
        for x in range(0, SCREEN_W, 50):
            pygame.draw.line(surf, C_GRID_LINE,(x,0),(x,SCREEN_H),1)
        for y in range(0, SCREEN_H, 50):
            pygame.draw.line(surf, C_GRID_LINE,(0,y),(SCREEN_W,y),1)
        if len(self.centre) > 1:
            pygame.draw.lines(surf, C_ROAD,  False, self.centre, self.RW)
            pygame.draw.lines(surf, C_TARMAC,False, self.centre, self.RW-14)
        for r in self.wall_rects:
            pygame.draw.rect(surf, C_WALL, r, 2)
        font = pygame.font.SysFont("consolas",14)
        surf.blit(font.render(self.name,True,(80,80,100)),(380,330))

    def car_on_road(self, x, y) -> bool:
        for i in range(len(self.centre)-1):
            p1,p2 = self.centre[i],self.centre[i+1]
            dx,dy = p2[0]-p1[0],p2[1]-p1[1]
            t = max(0,min(1,((x-p1[0])*dx+(y-p1[1])*dy)/(dx*dx+dy*dy+1e-9)))
            cx,cy = p1[0]+t*dx,p1[1]+t*dy
            if math.hypot(x-cx,y-cy) < self.RW/2:
                return True
        return False


# ── Track 2: Figure-8 ────────────────────────────────────────────────────────

class Figure8Track(Track):
    RW = 90

    def __init__(self):
        super().__init__()
        self.name       = "FIGURE-8"
        self.road_width = self.RW

        self.centre = [
            (200,350),(200,150),(450,150),
            (450,550),(700,550),(700,150),
            (450,150),(450,550),(200,550),(200,350),
        ]

        self.wall_rects = [
            pygame.Rect(60,  60,  780,18),
            pygame.Rect(60,  622, 780,18),
            pygame.Rect(60,  60,  18, 580),
            pygame.Rect(822, 60,  18, 580),
            pygame.Rect(280, 230, 120,18),
            pygame.Rect(280, 460, 120,18),
            pygame.Rect(280, 230, 18, 248),
            pygame.Rect(382, 230, 18, 248),
            pygame.Rect(500, 230, 120,18),
            pygame.Rect(500, 460, 120,18),
            pygame.Rect(500, 230, 18, 248),
            pygame.Rect(602, 230, 18, 248),
        ]

        self.start_pos   = (200, 350)
        self.start_angle = 270

        rh = self.RW
        self.checkpoints = [
            (pygame.Rect(115,200, 20,rh),  270),
            (pygame.Rect(200,115, rh,20),  0),
            (pygame.Rect(390,200, 20,rh),  90),
            (pygame.Rect(390,460, 20,rh),  270),
            (pygame.Rect(450,560, rh,20),  180),
            (pygame.Rect(610,460, 20,rh),  270),
            (pygame.Rect(610,200, 20,rh),  90),
            (pygame.Rect(450,115, rh,20),  0),
        ]

    def _draw_background(self, surf):
        surf.fill(C_GRASS)
        for x in range(0,SCREEN_W,50):
            pygame.draw.line(surf,C_GRID_LINE,(x,0),(x,SCREEN_H),1)
        for y in range(0,SCREEN_H,50):
            pygame.draw.line(surf,C_GRID_LINE,(0,y),(SCREEN_W,y),1)
        if len(self.centre)>1:
            pygame.draw.lines(surf,C_ROAD, False,self.centre,self.RW)
            pygame.draw.lines(surf,C_TARMAC,False,self.centre,self.RW-14)
        for r in self.wall_rects:
            pygame.draw.rect(surf,C_WALL,r,2)
        font=pygame.font.SysFont("consolas",14)
        surf.blit(font.render(self.name,True,(80,80,100)),(390,330))

    def car_on_road(self,x,y)->bool:
        for i in range(len(self.centre)-1):
            p1,p2=self.centre[i],self.centre[i+1]
            dx,dy=p2[0]-p1[0],p2[1]-p1[1]
            t=max(0,min(1,((x-p1[0])*dx+(y-p1[1])*dy)/(dx*dx+dy*dy+1e-9)))
            cx,cy=p1[0]+t*dx,p1[1]+t*dy
            if math.hypot(x-cx,y-cy)<self.RW/2:
                return True
        return False


# ── Manager ───────────────────────────────────────────────────────────────────

class TrackManager:
    TRACKS = [OvalTrack, ChicaneTrack, Figure8Track]

    def __init__(self):
        self._cache = {}

    def get(self, index:int) -> Track:
        idx = index % len(self.TRACKS)
        if idx not in self._cache:
            self._cache[idx] = self.TRACKS[idx]()
        return self._cache[idx]

    def count(self):
        return len(self.TRACKS)