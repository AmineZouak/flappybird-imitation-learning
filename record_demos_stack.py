import gymnasium as gym
import flappy_bird_env
import numpy as np
import pygame
import cv2
from collections import deque

def preprocess_frame(obs):
    """RGB -> grayscale 84x84"""
    gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
    return gray.astype(np.uint8)

def main():
    env = gym.make("FlappyBird-v0", render_mode="human")
    obs, _ = env.reset()

    print("\n🎮 Record Demos Stack CORRECT (84x84, 4 frames)\n")

    frame_stack = deque(maxlen=4)

    # initialiser stack = 4x même frame
    f = preprocess_frame(obs)
    for _ in range(4):
        frame_stack.append(f)

    observations = []
    actions = []

    running = True
    clock = pygame.time.Clock()

    while running:
        clock.tick(60)

        # capture action humain
        action = 0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    action = 1

        # construire frame stack (84,84,4)
        stacked = np.stack(list(frame_stack), axis=-1)

        observations.append(stacked)
        actions.append(action)

        obs, reward, terminated, truncated, info = env.step(action)
        frame_stack.append(preprocess_frame(obs))
        env.render()

        if terminated or truncated:
            obs, _ = env.reset()
            f = preprocess_frame(obs)
            frame_stack = deque([f,f,f,f], maxlen=4)

    np.savez_compressed(
        "demos_flappy_stack.npz",
        observations=np.array(observations),
        actions=np.array(actions)
    )

    print("\n✅ Dataset sauvegardé avec preprocessing correct !")
    print(f"   Nombre d’étapes : {len(observations)}")

    env.close()
    pygame.quit()

if __name__ == "__main__":
    main()
