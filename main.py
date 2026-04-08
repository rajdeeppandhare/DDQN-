"""
main.py  –  Game Launcher
"""

import subprocess, sys, os
import pygame

SCREEN_W, SCREEN_H = 900, 700
C_BG    = (10,  10,  20)
C_GRID  = (20,  20,  40)
C_TITLE = (0,   230, 180)
C_ACCENT= (80,  180, 255)
C_DIM   = (80,  80,  100)
C_HOVER = (255, 210, 0)
C_WHITE = (220, 220, 220)


def draw_grid(surf):
    for x in range(0,SCREEN_W,40):
        pygame.draw.line(surf,C_GRID,(x,0),(x,SCREEN_H))
    for y in range(0,SCREEN_H,40):
        pygame.draw.line(surf,C_GRID,(0,y),(SCREEN_W,y))


def draw_scanlines(surf):
    sl = pygame.Surface((SCREEN_W,SCREEN_H),pygame.SRCALPHA)
    for y in range(0,SCREEN_H,3):
        pygame.draw.line(sl,(0,0,0,30),(0,y),(SCREEN_W,y))
    surf.blit(sl,(0,0))


def run_menu():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W,SCREEN_H))
    pygame.display.set_caption("DDQN Car Racing")
    clock  = pygame.time.Clock()

    font_title = pygame.font.SysFont("consolas",52,bold=True)
    font_sub   = pygame.font.SysFont("consolas",20,bold=True)
    font_small = pygame.font.SysFont("consolas",14)

    track_names = ["OVAL CIRCUIT","CHICANE HELL","FIGURE-8 MADNESS"]
    sel_track   = 0

    menu_items = [
        ("[T]", "TRAIN  (solo)",      "Train a single agent from scratch"),
        ("[S]", "SELF-PLAY TRAIN",    "Train two agents that race each other"),
        ("[P]", "YOU  vs  AI",        "Race against the trained AI"),
        ("[3]", "YOU vs A vs B",      "3-way race: you against both AIs at once"),
        ("[A]", "AI  vs  AI",         "Watch Agent A vs Agent B (spectator)"),
        ("[Q]", "QUIT",               ""),
    ]

    hover_idx = 0
    blink     = 0

    while True:
        blink = (blink+1)%60
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q,pygame.K_ESCAPE):
                    pygame.quit(); sys.exit()
                if event.key == pygame.K_UP:
                    hover_idx=(hover_idx-1)%len(menu_items)
                if event.key == pygame.K_DOWN:
                    hover_idx=(hover_idx+1)%len(menu_items)
                if event.key == pygame.K_LEFT:
                    sel_track=(sel_track-1)%len(track_names)
                if event.key == pygame.K_RIGHT:
                    sel_track=(sel_track+1)%len(track_names)

                if event.key == pygame.K_t:
                    pygame.quit()
                    subprocess.run([sys.executable,"train.py",
                                    "--track",str(sel_track)])
                    return
                if event.key == pygame.K_s:
                    pygame.quit()
                    subprocess.run([sys.executable,"self_play_train.py",
                                    "--resume" if os.path.exists("ddqn_a.weights.h5") else ""])
                    return
                if event.key == pygame.K_p:
                    pygame.quit()
                    subprocess.run([sys.executable,"multiplayer.py",
                                    "--track",str(sel_track)])
                    return
                if event.key == pygame.K_3:
                    pygame.quit()
                    subprocess.run([sys.executable, "race.py",
                                    "--track", str(sel_track)])
                    return
                if event.key == pygame.K_a:
                    pygame.quit()
                    import multiplayer as mp
                    mp.run_ai_vs_ai(track_idx=sel_track)
                    return
                if event.key == pygame.K_RETURN:
                    km={0:pygame.K_t,1:pygame.K_s,2:pygame.K_p,
                        3:pygame.K_3,4:pygame.K_a,5:pygame.K_q}
                    pygame.event.post(pygame.event.Event(
                        pygame.KEYDOWN,key=km[hover_idx]))

        screen.fill(C_BG)
        draw_grid(screen)

        title = font_title.render("DDQN CAR RACING",True,C_TITLE)
        screen.blit(title,(SCREEN_W//2-title.get_width()//2,50))

        sub = font_small.render("DEEP REINFORCEMENT LEARNING  |  SELF-PLAY",
                                True,C_DIM)
        screen.blit(sub,(SCREEN_W//2-sub.get_width()//2,115))
        pygame.draw.line(screen,C_DIM,(60,140),(SCREEN_W-60,140),1)

        # Track selector
        tl = font_sub.render("TRACK:",True,C_DIM)
        screen.blit(tl,(SCREEN_W//2-200,162))
        tn = font_sub.render(f"< {track_names[sel_track]} >",True,C_ACCENT)
        screen.blit(tn,(SCREEN_W//2-100,162))
        hint = font_small.render("◄ ► to change",True,C_DIM)
        screen.blit(hint,(SCREEN_W//2-hint.get_width()//2,190))

        # Menu items
        for i,(key,label,desc) in enumerate(menu_items):
            y      = 230+i*74
            is_hov = i==hover_idx
            col_k  = C_HOVER if is_hov else C_DIM
            col_l  = C_WHITE if is_hov else C_DIM

            if is_hov:
                box = pygame.Surface((480,60),pygame.SRCALPHA)
                box.fill((255,210,0,18))
                screen.blit(box,(SCREEN_W//2-240,y-6))
                pygame.draw.rect(screen,C_HOVER,
                    pygame.Rect(SCREEN_W//2-240,y-6,480,60),1,border_radius=4)

            screen.blit(font_sub.render(key,True,col_k),(SCREEN_W//2-210,y+8))
            screen.blit(font_sub.render(label,True,col_l),(SCREEN_W//2-150,y+8))
            if desc:
                screen.blit(font_small.render(desc,True,C_DIM),(SCREEN_W//2-150,y+32))

        if blink<30:
            cur=font_sub.render("▶",True,C_HOVER)
            screen.blit(cur,(SCREEN_W//2-228,230+hover_idx*74+8))

        pygame.draw.line(screen,C_DIM,(60,SCREEN_H-46),(SCREEN_W-60,SCREEN_H-46),1)
        tip=font_small.render(
            "↑↓ navigate   ENTER select   T/S/P/A shortcuts   ←→ track",
            True,C_DIM)
        screen.blit(tip,(SCREEN_W//2-tip.get_width()//2,SCREEN_H-32))

        draw_scanlines(screen)
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    run_menu()