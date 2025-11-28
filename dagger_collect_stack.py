import os
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
import flappy_bird_env  # noqa: F401
import pygame
from gymnasium.wrappers import GrayScaleObservation, ResizeObservation

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)


class BCFlappyNetStack(nn.Module):
    def __init__(self, in_channels: int = 4, n_actions: int = 2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, 84, 84)
            n_flatten = self.conv(dummy).view(1, -1).shape[1]

        self.fc = nn.Sequential(
            nn.Linear(n_flatten, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


def make_env():
    env = gym.make("FlappyBird-v0", render_mode="human")
    env = GrayScaleObservation(env, keep_dim=True)  # (H, W, 1)
    env = ResizeObservation(env, (84, 84))          # (84, 84, 1)
    return env


def preprocess_obs_stack(obs_stack: np.ndarray) -> torch.Tensor:
    """
    Convertit un stack (H, W, 4) en tenseur PyTorch (1, 4, H, W) normalisé.
    """
    obs = np.transpose(obs_stack, (2, 0, 1)).astype(np.float32) / 255.0  # (4, H, W)
    obs_t = torch.tensor(obs).unsqueeze(0).to(DEVICE)                    # (1, 4, H, W)
    return obs_t


def main():
    if not os.path.exists("bc_flappy_stack.pt"):
        print("bc_flappy_stack.pt introuvable. Il faut lancer train_bc_stack.py d'abord.")
        return

    pygame.init()
    clock = pygame.time.Clock()

    env = make_env()
    obs, info = env.reset()
    print(f"Env reset, shape observation initiale: {obs.shape}")

    frame_buffer = deque(maxlen=4)
    for _ in range(4):
        frame_buffer.append(obs)

    model = BCFlappyNetStack(in_channels=4).to(DEVICE)
    model.load_state_dict(torch.load("bc_flappy_stack.pt", map_location=DEVICE))
    model.eval()

    print("\nModèle BC (stack) chargé.")
    print("Collecte DAgger :")
    print("   - Par défaut : l'agent contrôle Flappy Bird.")
    print("   - Il est possible de CORRIGER l'agent :")
    print("       ESPACE  = forcer SAUTER (action = 1)")
    print("       LSHIFT  = forcer NE PAS SAUTER (action = 0)")
    print("   - Si aucune touche n'est pressée, l'action de l'agent est utilisée comme expert.")
    print("   ESC ou fermeture de la fenêtre = arrêt et sauvegarde\n")

    all_obs = []
    all_expert_actions = []
    all_agent_actions = []

    running = True
    episode = 1

    while running:
        obs_stack = np.concatenate(list(frame_buffer), axis=2)  # (84, 84, 4)
        obs_t = preprocess_obs_stack(obs_stack)                 # (1, 4, 84, 84)

        with torch.no_grad():
            logits = model(obs_t)
            probs = torch.softmax(logits, dim=1)[0]
            agent_action = torch.argmax(probs).item()

        expert_action = agent_action

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        keys = pygame.key.get_pressed()
        force_up = keys[pygame.K_SPACE]
        force_down = keys[pygame.K_LSHIFT]

        if force_up and not force_down:
            expert_action = 1
        elif force_down and not force_up:
            expert_action = 0

        all_obs.append(obs_stack.copy())
        all_expert_actions.append(expert_action)
        all_agent_actions.append(agent_action)

        obs, reward, terminated, truncated, info = env.step(expert_action)
        frame_buffer.append(obs)

        clock.tick(25)

        if terminated or truncated:
            print(f"Fin épisode {episode}, nombre total d'étapes collectées: {len(all_obs)}")
            episode += 1
            obs, info = env.reset()
            frame_buffer.clear()
            for _ in range(4):
                frame_buffer.append(obs)

    env.close()
    pygame.quit()

    observations = np.array(all_obs, dtype=np.uint8)               # (N, 84, 84, 4)
    actions = np.array(all_expert_actions, dtype=np.int64)        # (N,)
    agent_actions = np.array(all_agent_actions, dtype=np.int64)   # (N,)

    np.savez_compressed(
        "demos_flappy_stack_dagger_full.npz",
        observations=observations,
        actions=actions,
        agent_actions=agent_actions,
    )

    print("\nCollecte DAgger terminée.")
    print(f"Nombre d'étapes enregistrées : {len(observations)}")
    print("Dataset DAgger complet sauvegardé dans demos_flappy_stack_dagger_full.npz")
    print("('actions' = expert, 'agent_actions' = action du modèle)")


if __name__ == "__main__":
    main()
