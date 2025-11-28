import gymnasium as gym
import flappy_bird_env  # noqa: F401 important pour enregistrer l'env
import numpy as np
import pygame

from gymnasium.wrappers import GrayScaleObservation, ResizeObservation


def make_human_env():
    """
    Environnement Flappy Bird pour enregistrement de démos humaines.
    - render_mode="human" pour voir le jeu
    - grayscale + resize pour avoir les mêmes obs que pour l'IA
    """
    env = gym.make("FlappyBird-v0", render_mode="human")
    env = GrayScaleObservation(env, keep_dim=True)
    env = ResizeObservation(env, (84, 84))
    return env


def main():
    env = make_human_env()
    obs, info = env.reset()

    observations = []
    actions = []

    running = True
    clock = pygame.time.Clock()

    print("🎮 Enregistrement de démos humaines")
    print("   SPACE = saut (action=1), rien = action=0")
    print("   ESC ou fermer la fenêtre = stop et sauvegarde")
    print("   Les données seront sauvegardées dans demos_flappy.npz\n")

    while running:
        clock.tick(50)  # limiter à 60 fps

        # --- gérer les events pygame ---
        action = 0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    action = 1

        keys = pygame.key.get_pressed()
        if keys[pygame.K_SPACE]:
            action = 1

        # --- enregistrer (obs_t, action_t) ---
        observations.append(obs.copy())
        actions.append(action)

        # --- step dans l'env ---
        obs, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            obs, info = env.reset()

    env.close()

    observations = np.array(observations)
    actions = np.array(actions)

    print(f"\n✅ Enregistrement terminé.")
    print(f"   Nombre d'étapes enregistrées : {len(actions)}")

    np.savez_compressed(
        "demos_flappy.npz",
        observations=observations,
        actions=actions,
    )

    print("   Dataset sauvegardé dans demos_flappy.npz")


if __name__ == "__main__":
    main()
