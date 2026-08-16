"""
Rendu visuel pour Pong : style arcade néon sur fond étoilé,
avec traînée lumineuse sur la balle.
"""

import random

import pygame

from game import (
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    PADDLE_WIDTH,
    PADDLE_HEIGHT,
    BALL_RADIUS,
)

# ----------------------------
# Palette (arcade néon)
# ----------------------------
BG_TOP = (10, 12, 28)
BG_BOTTOM = (32, 16, 54)
CENTER_LINE = (110, 100, 150)

PADDLE_LEFT_COLOR = (80, 220, 255)     # cyan néon
PADDLE_LEFT_GLOW = (140, 235, 255)
PADDLE_RIGHT_COLOR = (255, 90, 200)    # magenta néon
PADDLE_RIGHT_GLOW = (255, 150, 225)

BALL_COLOR = (255, 255, 255)
BALL_GLOW = (255, 240, 180)

WHITE = (255, 255, 255)
DARK_TEXT = (25, 20, 40)
PANEL_BG = (245, 245, 255)
SCOREBAR_BG = (18, 16, 36)


def lerp_color(c1, c2, t):
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))


def draw_vertical_gradient(surface, top_color, bottom_color, rect):
    x, y, w, h = rect
    for i in range(h):
        t = i / max(h - 1, 1)
        color = lerp_color(top_color, bottom_color, t)
        pygame.draw.line(surface, color, (x, y + i), (x + w, y + i))


class Starfield:
    """Petites étoiles statiques en fond, avec un léger scintillement."""

    def __init__(self, count=70):
        self.stars = [
            (
                random.randint(0, SCREEN_WIDTH),
                random.randint(60, SCREEN_HEIGHT - 20),
                random.uniform(0.6, 2.2),
                random.uniform(0, 6.28),
            )
            for _ in range(count)
        ]
        self.t = 0.0

    def update(self):
        self.t += 0.05

    def draw(self, screen):
        for x, y, r, phase in self.stars:
            twinkle = 0.5 + 0.5 * pygame.math.Vector2(1, 0).rotate(
                (self.t + phase) * 40
            ).x
            alpha = int(90 + 120 * twinkle)
            color = (255, 255, 255)
            s = pygame.Surface((int(r * 2) + 2, int(r * 2) + 2), pygame.SRCALPHA)
            pygame.draw.circle(s, (*color, alpha), (int(r) + 1, int(r) + 1), r)
            screen.blit(s, (x - r, y - r))


class BallTrail:
    """Garde en mémoire les dernières positions de la balle pour dessiner une traînée lumineuse."""

    def __init__(self, length=10):
        self.length = length
        self.positions = []

    def update(self, x, y):
        self.positions.append((x, y))
        if len(self.positions) > self.length:
            self.positions.pop(0)

    def draw(self, screen):
        n = len(self.positions)
        for i, (x, y) in enumerate(self.positions):
            t = (i + 1) / n
            radius = BALL_RADIUS * t * 0.8
            alpha = int(120 * t)
            if radius < 1:
                continue
            s = pygame.Surface((int(radius * 2) + 2, int(radius * 2) + 2), pygame.SRCALPHA)
            pygame.draw.circle(
                s, (*BALL_GLOW, alpha), (int(radius) + 1, int(radius) + 1), radius
            )
            screen.blit(s, (x - radius, y - radius))


def draw_background(screen):
    draw_vertical_gradient(screen, BG_TOP, BG_BOTTOM, (0, 0, SCREEN_WIDTH, SCREEN_HEIGHT))

    # ligne centrale en pointillés
    dash_h = 14
    gap = 12
    y = 60
    while y < SCREEN_HEIGHT:
        pygame.draw.rect(
            screen, CENTER_LINE, (SCREEN_WIDTH // 2 - 2, y, 4, dash_h), border_radius=2
        )
        y += dash_h + gap

    # bordures haut/bas du terrain
    pygame.draw.rect(screen, CENTER_LINE, (0, 56, SCREEN_WIDTH, 3))
    pygame.draw.rect(screen, CENTER_LINE, (0, SCREEN_HEIGHT - 3, SCREEN_WIDTH, 3))


def draw_score_bar(screen):
    bar = pygame.Surface((SCREEN_WIDTH, 56), pygame.SRCALPHA)
    pygame.draw.rect(bar, (*SCOREBAR_BG, 230), bar.get_rect())
    screen.blit(bar, (0, 0))
    pygame.draw.rect(screen, CENTER_LINE, (0, 54, SCREEN_WIDTH, 2))


def draw_paddle_glow(screen, x, y, color, glow_color):
    # halo lumineux
    glow_w, glow_h = PADDLE_WIDTH + 26, PADDLE_HEIGHT + 26
    glow_surf = pygame.Surface((glow_w, glow_h), pygame.SRCALPHA)
    pygame.draw.rect(
        glow_surf, (*glow_color, 55), glow_surf.get_rect(), border_radius=14
    )
    rect = glow_surf.get_rect(center=(x + PADDLE_WIDTH / 2, y))
    screen.blit(glow_surf, rect.topleft)

    # corps de la raquette avec un léger dégradé vertical
    body_rect = pygame.Rect(x, y - PADDLE_HEIGHT / 2, PADDLE_WIDTH, PADDLE_HEIGHT)
    body_surf = pygame.Surface((PADDLE_WIDTH, PADDLE_HEIGHT), pygame.SRCALPHA)
    draw_vertical_gradient(body_surf, glow_color, color, (0, 0, PADDLE_WIDTH, PADDLE_HEIGHT))
    mask = pygame.Surface((PADDLE_WIDTH, PADDLE_HEIGHT), pygame.SRCALPHA)
    pygame.draw.rect(mask, (255, 255, 255, 255), mask.get_rect(), border_radius=6)
    body_surf.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
    screen.blit(body_surf, body_rect.topleft)


def draw_ball(screen, x, y):
    glow_surf = pygame.Surface((BALL_RADIUS * 8, BALL_RADIUS * 8), pygame.SRCALPHA)
    center = (BALL_RADIUS * 4, BALL_RADIUS * 4)
    pygame.draw.circle(glow_surf, (*BALL_GLOW, 50), center, BALL_RADIUS * 4)
    pygame.draw.circle(glow_surf, (*BALL_GLOW, 90), center, BALL_RADIUS * 2.5)
    screen.blit(glow_surf, (x - BALL_RADIUS * 4, y - BALL_RADIUS * 4))
    pygame.draw.circle(screen, BALL_COLOR, (int(x), int(y)), BALL_RADIUS)


def draw_text_with_shadow(screen, font, text, color, center, shadow_color=(0, 0, 0)):
    shadow = font.render(text, True, shadow_color)
    shadow_rect = shadow.get_rect(center=(center[0] + 2, center[1] + 2))
    screen.blit(shadow, shadow_rect)

    main_surf = font.render(text, True, color)
    main_rect = main_surf.get_rect(center=center)
    screen.blit(main_surf, main_rect)


def draw_panel(screen, rect, radius=14):
    panel = pygame.Surface((rect[2], rect[3]), pygame.SRCALPHA)
    pygame.draw.rect(panel, (*PANEL_BG, 225), panel.get_rect(), border_radius=radius)
    pygame.draw.rect(panel, DARK_TEXT, panel.get_rect(), 2, border_radius=radius)
    screen.blit(panel, (rect[0], rect[1]))