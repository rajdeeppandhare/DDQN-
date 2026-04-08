"""
HUD.py  –  Arcade Retro HUD
Renders:
  - Speed bar (player + AI)
  - Lap counter
  - Position (1st / 2nd)
  - Race timer
  - "CHECKPOINT" flash
  - "COLLISION!" flash
  - Win/Lose banner
  - Mini scoreboard
  - Pixelated scanline effect (optional)
"""

import pygame
import math
import time

# ── Arcade colour palette ─────────────────────────────────────────────────────
C_BG          = (10,  10,  20,  200)   # panel background (semi-transparent)
C_ACCENT      = (0,   230, 180)        # teal neon
C_PLAYER      = (80,  200, 255)        # blue
C_AI          = (255, 80,  80)         # red
C_GOLD        = (255, 210, 0)
C_WHITE       = (230, 230, 230)
C_DARK        = (20,  20,  30)
C_WARN        = (255, 80,  40)
C_GREEN       = (60,  230, 100)

FONT_PATH     = None   # uses system fonts; swap for a .ttf for better arcade look


def _load_fonts():
    candidates = ["consolas", "courier new", "monospace", "freemono"]
    for name in candidates:
        try:
            big   = pygame.font.SysFont(name, 32, bold=True)
            med   = pygame.font.SysFont(name, 20, bold=True)
            small = pygame.font.SysFont(name, 14)
            return big, med, small
        except Exception:
            continue
    return pygame.font.Font(None, 36), pygame.font.Font(None, 24), pygame.font.Font(None, 16)


class HUD:
    def __init__(self, screen_w, screen_h, multiplayer=False):
        self.W           = screen_w
        self.H           = screen_h
        self.multiplayer = multiplayer

        pygame.font.init()
        self.font_big, self.font_med, self.font_small = _load_fonts()

        # Flash state
        self._cp_flash   = 0.0    # seconds remaining for checkpoint flash
        self._col_flash  = 0.0
        self._msg_flash  = 0.0
        self._msg_text   = ""

        # Race result
        self.result      = None   # None | "WIN" | "LOSE" | "DRAW"
        self.track_name  = ""

        # Scanline surface (drawn once)
        self._scanlines  = self._make_scanlines(screen_w, screen_h)

    # ── Static surfaces ───────────────────────────────────────────────────────

    def _make_scanlines(self, w, h):
        s = pygame.Surface((w, h), pygame.SRCALPHA)
        for y in range(0, h, 4):
            pygame.draw.line(s, (0, 0, 0, 25), (0, y), (w, y))
        return s

    # ── Public triggers ───────────────────────────────────────────────────────

    def trigger_checkpoint(self):
        self._cp_flash = 1.2

    def trigger_collision(self):
        self._col_flash = 0.8

    def trigger_message(self, text, duration=2.0):
        self._msg_text  = text
        self._msg_flash = duration

    def set_result(self, result: str):
        self.result = result   # "WIN" | "LOSE" | "DRAW"

    # ── Main draw ─────────────────────────────────────────────────────────────

    def draw(self, surf, dt, player_data: dict, ai_data: dict = None):
        """
        player_data / ai_data keys:
          speed (float 0-1), lap (int), checkpoint (int), total_checkpoints (int),
          score (float), name (str)
        dt: seconds since last frame (for flash timers)
        """
        self._cp_flash  = max(0.0, self._cp_flash  - dt)
        self._col_flash = max(0.0, self._col_flash - dt)
        self._msg_flash = max(0.0, self._msg_flash - dt)

        if self.multiplayer and ai_data:
            self._draw_panel_player(surf, player_data, side="left")
            self._draw_panel_player(surf, ai_data,    side="right", accent=C_AI)
            self._draw_position_banner(surf, player_data, ai_data)
        else:
            self._draw_panel_solo(surf, player_data)

        self._draw_timer(surf, player_data.get("elapsed", 0))
        self._draw_track_name(surf)
        self._draw_flashes(surf)

        if self.result:
            self._draw_result_banner(surf)

        # Scanlines overlay
        surf.blit(self._scanlines, (0, 0))

    # ── Panel: solo ───────────────────────────────────────────────────────────

    def _draw_panel_solo(self, surf, d):
        panel = pygame.Surface((220, 110), pygame.SRCALPHA)
        panel.fill(C_BG)
        self._draw_speed_bar(panel, d.get("speed", 0), 10, 10, 200, 18, C_PLAYER)
        self._label(panel, "SPEED", 10, 10, self.font_small, C_ACCENT)
        self._label(panel, f"LAP  {d.get('lap',0):02d}", 10, 40, self.font_med, C_WHITE)
        self._label(panel, f"CP   {d.get('checkpoint',0)}/{d.get('total_checkpoints',8)}", 10, 62, self.font_small, C_WHITE)
        self._label(panel, f"SCORE {d.get('score',0):>7.0f}", 10, 82, self.font_small, C_GOLD)
        surf.blit(panel, (10, 10))

    # ── Panel: multiplayer side ───────────────────────────────────────────────

    def _draw_panel_player(self, surf, d, side="left", accent=C_PLAYER):
        w, h = 190, 130
        x = 10 if side == "left" else self.W - w - 10
        panel = pygame.Surface((w, h), pygame.SRCALPHA)
        panel.fill(C_BG)

        # Name bar
        pygame.draw.rect(panel, (*accent, 200), pygame.Rect(0, 0, w, 24))
        name = d.get("name", "PLAYER")
        self._label(panel, name, w//2, 4, self.font_small, C_DARK,
                    center_x=True)

        self._label(panel, "SPEED", 8, 28, self.font_small, accent)
        self._draw_speed_bar(panel, d.get("speed", 0), 8, 44, w-16, 14, accent)

        self._label(panel, f"LAP  {d.get('lap',0):02d}", 8, 64, self.font_med, C_WHITE)
        self._label(panel, f"CP  {d.get('checkpoint',0)}/{d.get('total_checkpoints',8)}", 8, 86, self.font_small, C_WHITE)
        self._label(panel, f"PTS {d.get('score',0):>6.0f}", 8, 106, self.font_small, C_GOLD)

        surf.blit(panel, (x, 10))

    # ── Position banner ───────────────────────────────────────────────────────

    def _draw_position_banner(self, surf, p, a):
        # Determine who is ahead by lap then checkpoint
        p_prog = p.get("lap", 0) * 100 + p.get("checkpoint", 0)
        a_prog = a.get("lap", 0) * 100 + a.get("checkpoint", 0)

        if p_prog > a_prog:
            text, col = "1ST", C_GREEN
        elif a_prog > p_prog:
            text, col = "2ND", C_WARN
        else:
            text, col = "TIED", C_GOLD

        banner = self.font_big.render(f"YOU: {text}", True, col)
        x = self.W // 2 - banner.get_width() // 2
        surf.blit(banner, (x, 10))

    # ── Timer ─────────────────────────────────────────────────────────────────

    def _draw_timer(self, surf, elapsed):
        mins  = int(elapsed) // 60
        secs  = int(elapsed) % 60
        millis= int((elapsed % 1) * 100)
        txt   = f"{mins:02d}:{secs:02d}.{millis:02d}"
        label = self.font_med.render(txt, True, C_ACCENT)
        surf.blit(label, (self.W//2 - label.get_width()//2, self.H - 36))

    # ── Track name ────────────────────────────────────────────────────────────

    def _draw_track_name(self, surf):
        if not self.track_name:
            return
        lbl = self.font_small.render(self.track_name, True, (100, 100, 130))
        surf.blit(lbl, (self.W//2 - lbl.get_width()//2, self.H - 16))

    # ── Flashes ───────────────────────────────────────────────────────────────

    def _draw_flashes(self, surf):
        if self._cp_flash > 0:
            alpha = int(min(self._cp_flash, 1.0) * 255)
            overlay = self.font_big.render("CHECKPOINT!", True, C_GREEN)
            self._blit_centered(surf, overlay, self.H // 3)

        if self._col_flash > 0:
            alpha = int(min(self._col_flash, 1.0) * 255)
            overlay = self.font_big.render("COLLISION!", True, C_WARN)
            self._blit_centered(surf, overlay, self.H // 3 + 50)

        if self._msg_flash > 0:
            overlay = self.font_med.render(self._msg_text, True, C_GOLD)
            self._blit_centered(surf, overlay, self.H // 3 + 100)

    # ── Result banner ─────────────────────────────────────────────────────────

    def _draw_result_banner(self, surf):
        palette = {"WIN": C_GREEN, "LOSE": C_WARN, "DRAW": C_GOLD}
        col     = palette.get(self.result, C_WHITE)

        # Semi-transparent dark box
        box = pygame.Surface((420, 140), pygame.SRCALPHA)
        box.fill((0, 0, 0, 180))
        surf.blit(box, (self.W//2 - 210, self.H//2 - 70))

        line1 = self.font_big.render(
            {"WIN":"YOU WIN!","LOSE":"YOU LOSE!","DRAW":"DRAW!"}.get(self.result, ""),
            True, col)
        line2 = self.font_small.render("Press R to restart | Q to quit", True, C_WHITE)
        self._blit_centered(surf, line1, self.H//2 - 40)
        self._blit_centered(surf, line2, self.H//2 + 30)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _draw_speed_bar(self, surf, speed, x, y, w, h, color):
        pygame.draw.rect(surf, (40, 40, 60), pygame.Rect(x, y, w, h), border_radius=3)
        fill = int(speed * w)
        if fill > 0:
            # Gradient effect: brighter at high speed
            r, g, b = color
            bright  = min(255, int(r + (255-r)*speed*0.5))
            pygame.draw.rect(surf, (bright, g, b),
                             pygame.Rect(x, y, fill, h), border_radius=3)
        pygame.draw.rect(surf, color, pygame.Rect(x, y, w, h), 1, border_radius=3)

    def _label(self, surf, text, x, y, font, color, center_x=False):
        img = font.render(text, True, color)
        if center_x:
            x = surf.get_width() // 2 - img.get_width() // 2
        surf.blit(img, (x, y))

    def _blit_centered(self, surf, img, y):
        surf.blit(img, (surf.get_width()//2 - img.get_width()//2, y))
