import gymnasium as gym
import flappy_bird_env  
import torch
import torch.nn as nn
import numpy as np
import time

from gymnasium.wrappers import GrayScaleObservation, ResizeObservation

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BCFlappyNet(nn.Module):
    def __init__(self, in_channels: int, n_actions: int = 2):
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


def make_env():
    env = gym.make("FlappyBird-v0", render_mode="human")
    env = GrayScaleObservation(env, keep_dim=True)
    env = ResizeObservation(env, (84, 84))
    return env


def preprocess_obs(obs: np.ndarray) -> torch.Tensor:
    """
    obs : (H, W, C)
    -> tensor (1, C, H, W) normalisé [0,1]
    """
    obs = np.transpose(obs, (2, 0, 1)).astype(np.float32) / 255.0
    obs_t = torch.tensor(obs).unsqueeze(0).to(DEVICE)
    return obs_t


def main():
    # On a besoin de connaître nb de channels (C) pour recréer le modèle
    env = make_env()
    obs, info = env.reset()
    H, W, C = obs.shape

    model = BCFlappyNet(in_channels=C).to(DEVICE)
    model.load_state_dict(torch.load("bc_flappy.pt", map_location=DEVICE))
    model.eval()

    print("🤖 Modèle BC chargé (bc_flappy.pt).")
    print("   L'IA joue toute seule. Ferme la fenêtre pour quitter.\n")

    episode_reward = 0.0
    episode_num = 1
    step_index = 0
    last_jump_step = -999
    JUMP_COOLDOWN = 6  # nombre minimum de frames entre deux sauts


    while True:
        step_index += 1
        obs_t = preprocess_obs(obs)

        with torch.no_grad():
            logits = model(obs_t)
            probs = torch.softmax(logits, dim=1)[0]
            p0 = probs[0].item()
            p1 = probs[1].item()

            # le réseau "voudrait" sauter si p1 est assez grand
            wants_jump = p1 > 0.6 and p1 > p0 + 0.05

            # on impose un cooldown pour ne pas spammer
            if wants_jump and (step_index - last_jump_step) >= JUMP_COOLDOWN:
                action = 1
                last_jump_step = step_index
            else:
                action = 0

            # debug optionnel pour voir ce qu'il fait :
            # print(f"step={step_index}, p0={p0:.2f}, p1={p1:.2f}, action={action}")

        obs, reward, terminated, truncated, info = env.step(action)
        episode_reward += float(reward)

        time.sleep(0.03)

        if terminated or truncated:
            print(f"🕹️ Épisode {episode_num} terminé | Score cumulé: {episode_reward:.2f}")
            episode_reward = 0.0
            episode_num += 1
            step_index = 0
            last_jump_step = -999
            obs, info = env.reset()



        obs, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward

        
        try:
            env.render()
        except Exception:
            pass

        # Ralentir un peu le jeu pour bien voir
        time.sleep(0.02)  # 20 ms ≈ 50 fps

        if terminated or truncated:
            print(f"Épisode {episode_num} terminé | Score cumulé: {episode_reward:.2f}")
            episode_reward = 0.0
            episode_num += 1
            obs, info = env.reset()


if __name__ == "__main__":
    main()
