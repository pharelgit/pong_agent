"""
Agent DQN (Deep Q-Network) pour Flappy Bird.

Principe :
- L'agent observe un état (4 valeurs), choisit une action (0 = rien, 1 = flap)
- Il stocke ses expériences (état, action, récompense, état suivant, fin ou non)
  dans une mémoire (replay buffer)
- Il pioche régulièrement des lots d'expériences passées au hasard pour
  entraîner son réseau de neurones (ça casse la corrélation entre événements
  consécutifs et stabilise l'apprentissage)
- Un "réseau cible" (target network), mis à jour moins souvent que le réseau
  principal, sert à calculer des valeurs cibles stables (évite que l'agent
  "coure après sa propre queue" pendant l'entraînement)
- epsilon-greedy : au début l'agent explore beaucoup (actions aléatoires),
  puis explore de moins en moins au fil de l'entraînement
"""

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from model import QNet


class ReplayBuffer:
    def __init__(self, capacity=50_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    def __init__(
        self,
        state_dim=4,
        action_dim=2,
        lr=1e-3,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        buffer_capacity=50_000,
        batch_size=64,
        target_update_freq=500,
    ):
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.train_steps = 0

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.policy_net = QNet(state_dim, 128, action_dim).to(self.device)
        self.target_net = QNet(state_dim, 128, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.memory = ReplayBuffer(buffer_capacity)

    def select_action(self, state, greedy=False):
        """epsilon-greedy : action aléatoire avec proba epsilon, sinon la meilleure connue"""
        if not greedy and random.random() < self.epsilon:
            return random.randrange(self.action_dim)

        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_net(state_t)
        return int(torch.argmax(q_values, dim=1).item())

    def store(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)

    def train_step(self):
        """Un pas d'entraînement sur un mini-lot pioché dans la mémoire. Renvoie la loss (ou None)."""
        if len(self.memory) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        states = torch.as_tensor(states, device=self.device)
        actions = torch.as_tensor(actions, device=self.device).unsqueeze(1)
        rewards = torch.as_tensor(rewards, device=self.device).unsqueeze(1)
        next_states = torch.as_tensor(next_states, device=self.device)
        dones = torch.as_tensor(dones, device=self.device).unsqueeze(1)

        # Q(s, a) prédit par le réseau principal
        q_values = self.policy_net(states).gather(1, actions)

        # valeur cible : r + gamma * max_a' Q_target(s', a'), sauf si s' est terminal
        with torch.no_grad():
            next_q = self.target_net(next_states).max(dim=1, keepdim=True)[0]
            target = rewards + self.gamma * next_q * (1 - dones)

        loss = nn.functional.mse_loss(q_values, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.train_steps += 1
        if self.train_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return loss.item()

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save(self, path):
        """Sauvegarde uniquement les poids du réseau (pour une utilisation en pur inférence)."""
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path):
        state_dict = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(state_dict)
        self.target_net.load_state_dict(state_dict)

    def save_checkpoint(self, path, episode=0, best_score=0):
        """
        Sauvegarde complète pour reprendre l'entraînement plus tard :
        poids du réseau + epsilon actuel + numéro d'épisode + meilleur score.
        """
        torch.save(
            {
                "policy_state": self.policy_net.state_dict(),
                "epsilon": self.epsilon,
                "episode": episode,
                "best_score": best_score,
            },
            path,
        )

    def load_checkpoint(self, path):
        """
        Recharge un checkpoint. Renvoie (episode, best_score) pour que train.py reprenne au bon endroit.
        Compatible avec l'ancien format (juste les poids) et le nouveau format (dict complet).
        """
        checkpoint = torch.load(path, map_location=self.device)

        if isinstance(checkpoint, dict) and "policy_state" in checkpoint:
            # nouveau format : dict avec poids + epsilon + episode + best_score
            self.policy_net.load_state_dict(checkpoint["policy_state"])
            self.target_net.load_state_dict(checkpoint["policy_state"])
            self.epsilon = checkpoint.get("epsilon", self.epsilon)
            return checkpoint.get("episode", 0), checkpoint.get("best_score", 0)
        else:
            # ancien format : juste les poids du reseau (state_dict brut)
            self.policy_net.load_state_dict(checkpoint)
            self.target_net.load_state_dict(checkpoint)
            # l'ancien format ne stockait pas epsilon ; comme le reseau est deja entraine,
            # on repart a epsilon minimal plutot qu'a 1.0 (sinon on perd l'avantage acquis)
            self.epsilon = self.epsilon_end
            print("Ancien format de checkpoint detecte (poids seuls) -> "
                  "reprise avec epsilon minimal (l'agent garde ce qu'il a deja appris)")
            return 0, 0
