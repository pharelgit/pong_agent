"""
Entraîne un agent Pong par SELF-PLAY : un seul réseau de neurones
contrôle les deux raquettes (chacune voit un état "miroir" où elle
se croit toujours à gauche).

Contrôles pendant l'entraînement :
    FLECHE HAUT   -> accélérer (plus de pas de jeu simulés par frame affichée)
    FLECHE BAS    -> ralentir
    R             -> activer/désactiver l'affichage
    S             -> sauvegarder le modèle actuel
    ECHAP         -> quitter (sauvegarde automatique avant de fermer)
"""

import os
import sys

import numpy as np
import pygame

from game import PongGame, SCREEN_WIDTH, SCREEN_HEIGHT, PADDLE_HEIGHT
from agent import DQNAgent
import render as rd

MODEL_PATH = "pong_dqn.pth"
AUTOSAVE_EVERY = 200  # sauvegarde automatique tous les N points joues


def main():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("Pong - Entrainement DQN (self-play)")
    clock = pygame.time.Clock()

    font_big = pygame.font.SysFont("arialrounded,arial", 40, bold=True)
    font_small = pygame.font.SysFont("arial", 16)

    game = PongGame()
    stars = rd.Starfield()
    trail = rd.BallTrail()
    # state_dim=6 (voir game.get_state), action_dim=3 (rien / haut / bas)
    agent = DQNAgent(state_dim=6, action_dim=3)

    state_left = game.get_state("left")
    state_right = game.get_state("right")

    point_count = 0
    total_score_left = 0
    total_score_right = 0

    if os.path.exists(MODEL_PATH):
        point_count, _ = agent.load_checkpoint(MODEL_PATH)
        print(f"Checkpoint charge -> reprise au point {point_count}, epsilon={agent.epsilon:.3f}")
    else:
        print("Aucun checkpoint trouve -> nouvel entrainement depuis zero")

    speed = 1
    render_on = True
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_UP:
                    speed = min(speed * 2, 128)
                elif event.key == pygame.K_DOWN:
                    speed = max(speed // 2, 1)
                elif event.key == pygame.K_r:
                    render_on = not render_on
                elif event.key == pygame.K_s:
                    agent.save_checkpoint(MODEL_PATH, point_count, 0)
                    print(f"Checkpoint sauvegarde -> {MODEL_PATH} (point {point_count})")

        last_losses = []
        for _ in range(speed):
            # le MEME agent choisit une action pour chaque raquette,
            # chacune a partir de son propre etat "miroir"
            action_left = agent.select_action(state_left)
            action_right = agent.select_action(state_right)

            next_left, next_right, reward_left, reward_right, done, score_l, score_r = game.step(
                action_left, action_right
            )

            # les deux points de vue sont stockes dans la MEME memoire :
            # le reseau apprend deux fois plus vite car il voit le jeu
            # simultanement depuis les deux cotes
            agent.store(state_left, action_left, reward_left, next_left, float(done))
            agent.store(state_right, action_right, reward_right, next_right, float(done))

            loss = agent.train_step()
            if loss is not None:
                last_losses.append(loss)

            state_left, state_right = next_left, next_right

            if done:
                point_count += 1
                total_score_left, total_score_right = score_l, score_r
                agent.decay_epsilon()

                if point_count % AUTOSAVE_EVERY == 0:
                    agent.save_checkpoint(MODEL_PATH, point_count, 0)
                    print(f"Autosave -> point {point_count}, score {score_l}-{score_r}")

        if render_on:
            stars.update()
            trail.update(game.ball_x, game.ball_y)

            rd.draw_background(screen)
            stars.draw(screen)
            trail.draw(screen)

            rd.draw_paddle_glow(screen, game.left_x, game.left_y, rd.PADDLE_LEFT_COLOR, rd.PADDLE_LEFT_GLOW)
            rd.draw_paddle_glow(screen, game.right_x, game.right_y, rd.PADDLE_RIGHT_COLOR, rd.PADDLE_RIGHT_GLOW)
            rd.draw_ball(screen, game.ball_x, game.ball_y)

            rd.draw_score_bar(screen)
            rd.draw_text_with_shadow(
                screen, font_big, str(total_score_left), rd.PADDLE_LEFT_COLOR,
                (SCREEN_WIDTH // 2 - 60, 28),
            )
            rd.draw_text_with_shadow(
                screen, font_big, str(total_score_right), rd.PADDLE_RIGHT_COLOR,
                (SCREEN_WIDTH // 2 + 60, 28),
            )

            panel_rect = (10, SCREEN_HEIGHT - 100, 220, 90)
            rd.draw_panel(screen, panel_rect, radius=10)
            avg_loss = sum(last_losses) / len(last_losses) if last_losses else 0.0
            info_lines = [
                f"Points joues : {point_count}",
                f"Epsilon : {agent.epsilon:.3f}",
                f"Loss (moy.) : {avg_loss:.4f}",
                f"Vitesse : x{speed}",
            ]
            for i, line in enumerate(info_lines):
                surf = font_small.render(line, True, rd.DARK_TEXT)
                screen.blit(surf, (panel_rect[0] + 10, panel_rect[1] + 8 + i * 20))

            pygame.display.flip()
            clock.tick(60)

    agent.save_checkpoint(MODEL_PATH, point_count, 0)
    print(f"Checkpoint sauvegarde -> {MODEL_PATH}")
    print(f"Points joues : {point_count} | Score final : {total_score_left}-{total_score_right}")

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()