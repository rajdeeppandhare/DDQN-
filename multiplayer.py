"""
multiplayer.py  –  YOU vs AI  (same screen)
Controls: WASD or Arrow keys
R = restart   Q/ESC = quit
"""

import argparse, math, time
import pygame
import numpy as np

from GameEnv     import GameEnvironment, PlayerCar, Car, MAX_SPEED, RAY_ANGLES, RAY_LENGTH
from TrackManager import TrackManager, SCREEN_W, SCREEN_H
from Obstacles   import ObstacleManager
from HUD         import HUD
from ddqn_agent  import DDQNAgent

parser = argparse.ArgumentParser()
parser.add_argument("--track", type=int, default=0)
parser.add_argument("--laps",  type=int, default=3)
parser.add_argument("--model", type=str, default="ddqn_model.weights.h5")
args = parser.parse_args()

FPS        = 60
TOTAL_LAPS = args.laps
C_PLAYER   = (80,  200, 255)
C_AI       = (255, 80,  80)


def _on_road(x, y, track):
    if x<2 or x>SCREEN_W-2 or y<2 or y>SCREEN_H-2:
        return False
    pt = pygame.Rect(int(x)-1,int(y)-1,2,2)
    for wr in track.wall_rects:
        if wr.colliderect(pt):
            return False
    return track.car_on_road(x, y)


def build_obs(car, track, obstacles):
    rays = []
    for rel in RAY_ANGLES:
        rad = math.radians(car.angle + rel)
        hit = RAY_LENGTH
        for d in range(5, RAY_LENGTH, 4):
            rx = car.x + math.cos(rad)*d
            ry = car.y + math.sin(rad)*d
            if not _on_road(rx, ry, track):
                hit = d; break
        rays.append(hit / RAY_LENGTH)
    cps = track.checkpoints
    if cps:
        cp_r,_ = cps[car.cp_index % len(cps)]
        target = math.degrees(math.atan2(cp_r.centery-car.y, cp_r.centerx-car.x))
        angle_e = ((target - car.angle + 180) % 360 - 180) / 180.0
        dist    = min(math.hypot(cp_r.centerx-car.x, cp_r.centery-car.y)/RAY_LENGTH, 1.0)
    else:
        angle_e, dist = 0.0, 1.0
    return np.array([*rays, car.speed/MAX_SPEED, angle_e, dist], dtype=np.float32)


def check_cp(car, track):
    cps = track.checkpoints
    if not cps: return False
    cp_r,_ = cps[car.cp_index % len(cps)]
    if cp_r.colliderect(car.get_rect()):
        car.cp_index += 1
        if car.cp_index >= len(cps):
            car.cp_index = 0
            car.laps    += 1
        return True
    return False


def wall_bounce(car, track):
    """Push car back and reverse speed on wall contact."""
    rect = car.get_rect()
    hit  = False
    for wr in track.wall_rects:
        if wr.colliderect(rect):
            hit = True; break
    if not hit and track.car_on_road(car.x, car.y):
        return False
    # Push back along reverse heading
    rad     = math.radians(car.angle + 180)
    car.x  += math.cos(rad) * 8
    car.y  += math.sin(rad) * 8
    car.speed = -car.speed * 0.3
    return True


def bump(c1, c2):
    dx = c1.x-c2.x; dy = c1.y-c2.y
    dist = math.hypot(dx, dy)
    if 0 < dist < 26:
        nx,ny    = dx/dist, dy/dist
        overlap  = 26-dist
        c1.x += nx*overlap*0.5;  c1.y += ny*overlap*0.5
        c2.x -= nx*overlap*0.5;  c2.y -= ny*overlap*0.5
        c1.speed, c2.speed = c2.speed*0.5, c1.speed*0.5


def run():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption("DDQN Car Racing – You vs AI")
    clock  = pygame.time.Clock()

    track_mgr = TrackManager()
    track     = track_mgr.get(args.track)
    obstacles = ObstacleManager(args.track)
    bg        = track.get_background()

    agent = DDQNAgent(
        state_size  = GameEnvironment.OBS_SIZE,
        action_size = GameEnvironment.ACTION_SIZE,
        epsilon     = 0.0,
        model_path  = args.model,
    )

    hud = HUD(SCREEN_W, SCREEN_H, multiplayer=True)
    hud.track_name = track.name

    def new_round():
        sx, sy = track.start_pos
        ang    = track.start_angle
        p = PlayerCar(sx - 16, sy, ang)
        p.color = C_PLAYER
        p._surf = p._make_surf()
        a = Car(sx + 16, sy, ang, color=C_AI, name="AI")
        obstacles.reset()
        return p, a

    player, ai_car = new_round()
    start_time = time.time()
    winner     = None

    # Countdown
    font_big = pygame.font.SysFont("consolas", 90, bold=True)
    for count in ["3","2","1","GO!"]:
        screen.blit(bg,(0,0))
        track.draw_checkpoints(screen, 0)
        obstacles.draw(screen)
        player.draw(screen)
        ai_car.draw(screen)
        lbl = font_big.render(count, True, (255,210,0))
        x   = SCREEN_W//2 - lbl.get_width()//2
        y   = SCREEN_H//2 - lbl.get_height()//2
        # Drop shadow
        shadow = font_big.render(count, True, (0,0,0))
        screen.blit(shadow,(x+3,y+3))
        screen.blit(lbl,(x,y))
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
                    player, ai_car = new_round()
                    start_time = time.time()
                    winner     = None
                    hud.result = None

        if not winner:
            # ── Player ────────────────────────────────────────────────────
            pressed = pygame.key.get_pressed()
            player.handle_keys(pressed)

            # ── AI ────────────────────────────────────────────────────────
            obs       = build_obs(ai_car, track, obstacles)
            ai_action = agent.act(obs, greedy=True)
            ai_car.apply_action(ai_action)

            # ── Car bump ──────────────────────────────────────────────────
            bump(player, ai_car)

            # ── Checkpoints ───────────────────────────────────────────────
            if check_cp(player, track):
                hud.trigger_checkpoint()
            check_cp(ai_car, track)

            # ── Obstacles ─────────────────────────────────────────────────
            pc, pb = obstacles.check_collisions(player.get_rect())
            ac, ab = obstacles.check_collisions(ai_car.get_rect())
            if pc: player.speed *= 0.4;  hud.trigger_collision()
            if pb: player.speed  = 0;    hud.trigger_collision()
            if ac: ai_car.speed *= 0.4
            if ab: ai_car.speed  = 0

            # ── Walls ─────────────────────────────────────────────────────
            if wall_bounce(player, track):
                hud.trigger_collision()
                hud.trigger_message("WALL!", 0.8)
            wall_bounce(ai_car, track)

            # ── Win check ─────────────────────────────────────────────────
            if player.laps >= TOTAL_LAPS:
                winner = "player"; hud.set_result("WIN")
            elif ai_car.laps >= TOTAL_LAPS:
                winner = "ai";     hud.set_result("LOSE")

        # ── Draw ──────────────────────────────────────────────────────────
        screen.blit(bg,(0,0))
        track.draw_checkpoints(screen, player.cp_index)
        obstacles.draw(screen)

        # AI rays (subtle)
        for rel in RAY_ANGLES:
            rad = math.radians(ai_car.angle+rel)
            hit = RAY_LENGTH
            for d in range(5,RAY_LENGTH,4):
                rx=ai_car.x+math.cos(rad)*d
                ry=ai_car.y+math.sin(rad)*d
                if not _on_road(rx,ry,track): hit=d; break
            ex=int(ai_car.x+math.cos(rad)*hit)
            ey=int(ai_car.y+math.sin(rad)*hit)
            pygame.draw.line(screen,(255,60,60),(int(ai_car.x),int(ai_car.y)),(ex,ey),1)

        ai_car.draw(screen)
        player.draw(screen)

        elapsed = time.time() - start_time
        p_data = dict(name="PLAYER", speed=max(0,player.speed/MAX_SPEED),
                      lap=player.laps, checkpoint=player.cp_index,
                      total_checkpoints=len(track.checkpoints),
                      score=player.score, elapsed=elapsed)
        a_data = dict(name="AI",     speed=max(0,ai_car.speed/MAX_SPEED),
                      lap=ai_car.laps, checkpoint=ai_car.cp_index,
                      total_checkpoints=len(track.checkpoints),
                      score=ai_car.score, elapsed=elapsed)
        hud.draw(screen, dt, p_data, a_data)

        font_s = pygame.font.SysFont("consolas",14)
        txt = font_s.render(f"RACE: {TOTAL_LAPS} LAPS  |  R=restart  Q=quit",
                            True, (100,100,140))
        screen.blit(txt,(SCREEN_W//2-txt.get_width()//2, SCREEN_H-22))

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    run()


# ── AI vs AI spectator mode ───────────────────────────────────────────────────

def run_ai_vs_ai(model_a="ddqn_a_best.weights.h5",
                 model_b="ddqn_b_best.weights.h5",
                 track_idx=0, laps=3):
    """Watch Agent A race Agent B. No player input needed."""
    from GameEnv import OBS_SIZE, GameEnvironment

    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption("A vs B — Spectator Mode")
    clock  = pygame.time.Clock()

    track_mgr = TrackManager()
    track     = track_mgr.get(track_idx)
    obstacles = ObstacleManager(track_idx)
    bg        = track.get_background()

    agent_a = DDQNAgent(state_size=OBS_SIZE,
                        action_size=GameEnvironment.ACTION_SIZE,
                        epsilon=0.0, model_path=model_a)
    agent_b = DDQNAgent(state_size=OBS_SIZE,
                        action_size=GameEnvironment.ACTION_SIZE,
                        epsilon=0.0, model_path=model_b)

    hud = HUD(SCREEN_W, SCREEN_H, multiplayer=True)
    hud.track_name = track.name

    def new_round():
        sx, sy = track.start_pos
        ang    = track.start_angle
        a = Car(sx-14, sy, ang, color=C_AI,     name="AGENT A")
        b = Car(sx+14, sy, ang, color=(80,200,255), name="AGENT B")
        obstacles.reset()
        return a, b

    car_a, car_b = new_round()
    start_time   = time.time()
    winner       = None
    font         = pygame.font.SysFont("consolas", 14)

    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT: running = False
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE): running = False
                if event.key == pygame.K_r:
                    car_a, car_b = new_round()
                    start_time   = time.time()
                    winner       = None
                    hud.result   = None

        if not winner:
            obs_a = build_obs(car_a, track, obstacles)
            obs_b = build_obs(car_b, track, obstacles)
            car_a.apply_action(agent_a.act(obs_a, greedy=True))
            car_b.apply_action(agent_b.act(obs_b, greedy=True))
            bump(car_a, car_b)
            if check_cp(car_a, track): hud.trigger_checkpoint()
            check_cp(car_b, track)
            wall_bounce(car_a, track)
            wall_bounce(car_b, track)
            if car_a.laps >= laps: winner="a"; hud.set_result("WIN")
            if car_b.laps >= laps: winner="b"; hud.set_result("LOSE")

        screen.blit(bg,(0,0))
        track.draw_checkpoints(screen, car_a.cp_index)
        obstacles.draw(screen)
        car_a.draw(screen); car_b.draw(screen)
        elapsed = time.time()-start_time
        hud.draw(screen, dt,
            dict(name="AGENT A",speed=max(0,car_a.speed/MAX_SPEED),
                 lap=car_a.laps,checkpoint=car_a.cp_index,
                 total_checkpoints=len(track.checkpoints),
                 score=car_a.score,elapsed=elapsed),
            dict(name="AGENT B",speed=max(0,car_b.speed/MAX_SPEED),
                 lap=car_b.laps,checkpoint=car_b.cp_index,
                 total_checkpoints=len(track.checkpoints),
                 score=car_b.score,elapsed=elapsed))
        tip = font.render("R=restart  Q=quit", True, (100,100,140))
        screen.blit(tip,(SCREEN_W//2-tip.get_width()//2, SCREEN_H-22))
        pygame.display.flip()

    pygame.quit()