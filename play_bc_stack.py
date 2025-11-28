import gymnasium as gym
import flappy_bird_env
import numpy as np
import torch
import torch.nn as nn
import pygame
import cv2
from collections import deque
import os

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)


class BCFlappyNetStack(nn.Module):
    def __init__(self, in_channels=4, n_actions=2):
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

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


def preprocess_frame(obs):
    """RGB -> grayscale 84x84"""
    gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
    return gray.astype(np.uint8)


def main():
    os.makedirs("debug_frames", exist_ok=True)

    env = gym.make("FlappyBird-v0", render_mode="human")
    obs, _ = env.reset()

    # Sauvegarde debug de la frame brute et préprocessée
    cv2.imwrite("debug_frames/debug_play_raw.png", obs)
    first_preproc = preprocess_frame(obs)
    cv2.imwrite("debug_frames/debug_play_preproc.png", first_preproc)
    print("✅ Sauvé debug_frames/debug_play_raw.png et debug_frames/debug_play_preproc.png")

    model = BCFlappyNetStack(in_channels=4, n_actions=2).to(DEVICE)
    model.load_state_dict(torch.load("bc_flappy_stack.pt", map_location=DEVICE))
    model.eval()
    print("🤖 Modèle BC stack chargé : bc_flappy_stack.pt")

    frame_stack = deque(maxlen=4)
    for _ in range(4):
        frame_stack.append(first_preproc)

    running = True
    clock = pygame.time.Clock()
    episode = 1
    score = 0.0

    total_steps = 0
    total_flaps = 0

    print("L'IA joue seule. Ferme la fenêtre pour quitter.")

    while running:
        clock.tick(60)

        # événements Pygame (pour pouvoir fermer la fenêtre)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # construire stack (4,84,84)
        stack = np.stack(list(frame_stack), axis=0)  # (4,84,84)
        inp = torch.tensor(stack, dtype=torch.float32, device=DEVICE).unsqueeze(0) / 255.0  # (1,4,84,84)

        with torch.no_grad():
            logits = model(inp)
            probs = torch.softmax(logits, dim=1)
            action = torch.argmax(probs, dim=1).item()

        total_steps += 1
        if action == 1:
            total_flaps += 1

        obs, reward, terminated, truncated, info = env.step(action)
        env.render()

        frame_stack.append(preprocess_frame(obs))
        score += reward

        if terminated or truncated:
            print(
                f"Épisode {episode} terminé | "
                f"Score cumulé: {score:.2f} | "
                f"Flaps: {total_flaps}/{total_steps}"
            )
            episode += 1
            score = 0.0
            total_steps = 0
            total_flaps = 0

            obs, _ = env.reset()
            first_preproc = preprocess_frame(obs)
            frame_stack.clear()
            for _ in range(4):
                frame_stack.append(first_preproc)

    env.close()
    pygame.quit()


if __name__ == "__main__":
    main()
