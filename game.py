"""
Logique du jeu Pong, pensée pour l'entraînement par self-play :
UN SEUL réseau de neurones va contrôler les deux raquettes.

Astuce clé : get_state(side) renvoie toujours l'état du point de vue
d'un agent qui se croit "à gauche" (le miroir est fait automatiquement
pour le joueur de droite). Comme ça, le même cerveau peut jouer des
deux côtés sans jamais savoir de quel côté il se trouve vraiment.
"""

import math
import random

# ----------------------------
# Paramètres du jeu
# ----------------------------
SCREEN_WIDTH = 1200
SCREEN_HEIGHT = 720

PADDLE_WIDTH = 14
PADDLE_HEIGHT = 84
PADDLE_SPEED = 8
PADDLE_MARGIN = 32  # distance entre le bord de l'écran et la raquette

BALL_RADIUS = 8
BALL_SPEED_INIT = 8.5
BALL_SPEED_MAX = 20.0
BALL_SPEEDUP = 1.1  # multiplicateur de vitesse à chaque impact sur une raquette

# actions possibles pour chaque raquette
ACTION_STAY = 0
ACTION_UP = 1
ACTION_DOWN = 2


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


class PongGame:
    def __init__(self):
        self.left_x = PADDLE_MARGIN
        self.right_x = SCREEN_WIDTH - PADDLE_MARGIN - PADDLE_WIDTH
        self.score_left = 0
        self.score_right = 0
        self.reset_point(serve_to_left=random.choice([True, False]))

    def reset_point(self, serve_to_left=True):
        """Remet la balle au centre et les raquettes au milieu, après un point marqué."""
        self.left_y = SCREEN_HEIGHT / 2
        self.right_y = SCREEN_HEIGHT / 2
        self.ball_x = SCREEN_WIDTH / 2
        self.ball_y = SCREEN_HEIGHT / 2

        angle = random.uniform(-0.35, 0.35)  # léger angle aléatoire au service
        direction = -1 if serve_to_left else 1
        self.ball_vx = direction * BALL_SPEED_INIT * (1 - abs(angle))
        self.ball_vy = BALL_SPEED_INIT * angle

    def reset_match(self):
        self.score_left = 0
        self.score_right = 0
        self.reset_point(serve_to_left=random.choice([True, False]))

    def _move_paddle(self, y, action):
        if action == ACTION_UP:
            y -= PADDLE_SPEED
        elif action == ACTION_DOWN:
            y += PADDLE_SPEED
        half = PADDLE_HEIGHT / 2
        return clamp(y, half, SCREEN_HEIGHT - half)

    def step(self, action_left, action_right):
        """
        Fait avancer le jeu d'une frame pour les deux joueurs à la fois.
        Renvoie : state_left, state_right, reward_left, reward_right, done, score_left, score_right
        'done' = True seulement sur la frame où un point vient d'être marqué
        (la balle est alors déjà remise au centre dans l'état renvoyé).
        """
        self.left_y = self._move_paddle(self.left_y, action_left)
        self.right_y = self._move_paddle(self.right_y, action_right)

        self.ball_x += self.ball_vx
        self.ball_y += self.ball_vy

        reward_left = 0.0
        reward_right = 0.0

        # rebond sur les murs haut/bas
        if self.ball_y - BALL_RADIUS < 0:
            self.ball_y = BALL_RADIUS
            self.ball_vy *= -1
        elif self.ball_y + BALL_RADIUS > SCREEN_HEIGHT:
            self.ball_y = SCREEN_HEIGHT - BALL_RADIUS
            self.ball_vy *= -1

        # collision avec la raquette gauche
        if (
            self.ball_vx < 0
            and self.ball_x - BALL_RADIUS <= self.left_x + PADDLE_WIDTH
            and self.ball_x - BALL_RADIUS >= self.left_x
            and self.left_y - PADDLE_HEIGHT / 2 <= self.ball_y <= self.left_y + PADDLE_HEIGHT / 2
        ):
            self._bounce_off_paddle(self.left_y, from_left=True)
            reward_left = 0.1  # petite récompense pour avoir touché la balle

        # collision avec la raquette droite
        elif (
            self.ball_vx > 0
            and self.ball_x + BALL_RADIUS >= self.right_x
            and self.ball_x + BALL_RADIUS <= self.right_x + PADDLE_WIDTH
            and self.right_y - PADDLE_HEIGHT / 2 <= self.ball_y <= self.right_y + PADDLE_HEIGHT / 2
        ):
            self._bounce_off_paddle(self.right_y, from_left=False)
            reward_right = 0.1

        done = False

        # point marqué : la balle sort à gauche ou à droite
        if self.ball_x < 0:
            self.score_right += 1
            reward_left = -1.0
            reward_right = 1.0
            done = True
            self.reset_point(serve_to_left=True)
        elif self.ball_x > SCREEN_WIDTH:
            self.score_left += 1
            reward_left = 1.0
            reward_right = -1.0
            done = True
            self.reset_point(serve_to_left=False)

        return (
            self.get_state("left"),
            self.get_state("right"),
            reward_left,
            reward_right,
            done,
            self.score_left,
            self.score_right,
        )

    def _bounce_off_paddle(self, paddle_y, from_left):
        # angle de rebond selon l'endroit où la balle touche la raquette
        offset = (self.ball_y - paddle_y) / (PADDLE_HEIGHT / 2)  # entre -1 et 1
        speed = min(math.hypot(self.ball_vx, self.ball_vy) * BALL_SPEEDUP, BALL_SPEED_MAX)

        direction = 1 if from_left else -1
        self.ball_vx = direction * speed * (1 - 0.4 * abs(offset))
        self.ball_vy = speed * offset * 0.8

    def get_state(self, side):
        """
        Etat toujours du point de vue d'un agent qui se croit "a gauche".
        Pour le joueur de droite, tout est mirroir horizontalement.
        """
        if side == "left":
            paddle_y = self.left_y
            opponent_y = self.right_y
            ball_x = self.ball_x
            ball_vx = self.ball_vx
        else:
            paddle_y = self.right_y
            opponent_y = self.left_y
            ball_x = SCREEN_WIDTH - self.ball_x
            ball_vx = -self.ball_vx

        return [
            paddle_y / SCREEN_HEIGHT,
            ball_x / SCREEN_WIDTH,
            self.ball_y / SCREEN_HEIGHT,
            ball_vx / BALL_SPEED_MAX,
            self.ball_vy / BALL_SPEED_MAX,
            opponent_y / SCREEN_HEIGHT,
        ]