"""
Pong avec Agent DQN - Jouez contre l'IA !

Joueur humain (gauche) : touches W (haut) / S (bas)
Agent IA (droite) : controlé automatiquement par le réseau de neurones entraîné
ECHAP pour quitter.
"""

import os
import sys

import pygame

from game import PongGame, SCREEN_WIDTH, SCREEN_HEIGHT, ACTION_STAY, ACTION_UP, ACTION_DOWN
from agent import DQNAgent
import render as rd

MODEL_PATH = "pong_dqn.pth"


def main():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("Pong - Joueur vs Agent IA")
    clock = pygame.time.Clock()
    font_big = pygame.font.SysFont("arialrounded,arial", 40, bold=True)

    game = PongGame()
    stars = rd.Starfield()
    trail = rd.BallTrail()
    
    # Créer et charger l'agent entraîné
    agent = DQNAgent(state_dim=6, action_dim=3)
    if os.path.exists(MODEL_PATH):
        agent.load_checkpoint(MODEL_PATH)
        print(f"✓ Agent chargé depuis {MODEL_PATH}")
    else:
        print(f"⚠ Modèle {MODEL_PATH} non trouvé - l'agent utilisera des actions aléatoires")
    
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        keys = pygame.key.get_pressed()

        # Joueur humain contrôle la raquette gauche
        action_left = ACTION_STAY
        if keys[pygame.K_w]:
            action_left = ACTION_UP
        elif keys[pygame.K_s]:
            action_left = ACTION_DOWN

        # Agent IA contrôle la raquette droite
        state_right = game.get_state("right")
        action_right = agent.select_action(state_right, greedy=True)  # greedy=True pour utiliser le meilleur

        game.step(action_left, action_right)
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
            screen, font_big, str(game.score_left), rd.PADDLE_LEFT_COLOR,
            (SCREEN_WIDTH // 2 - 60, 28),
        )
        rd.draw_text_with_shadow(
            screen, font_big, str(game.score_right), rd.PADDLE_RIGHT_COLOR,
            (SCREEN_WIDTH // 2 + 60, 28),
        )

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
    main()