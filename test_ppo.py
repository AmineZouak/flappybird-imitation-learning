import gymnasium as gym
import flappy_bird_env
import time
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from gymnasium.wrappers import GrayScaleObservation, ResizeObservation


# --------- ENV WRAPPER ----------
def make_env():
    env = gym.make("FlappyBird-v0", render_mode="human")
    env = GrayScaleObservation(env, keep_dim=True)
    env = ResizeObservation(env, (84, 84))
    return env


# --------- LOAD MODEL ----------
model = PPO.load("ppo_flappy_final")  # ou best_model.zip

env = DummyVecEnv([make_env])
env = VecFrameStack(env, n_stack=4)

obs = env.reset()
episode_reward = 0
episode_num = 1
best_score = 0

print("🚀 Test agent en cours...")

while True:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)

    episode_reward += reward[0]

    if terminated or truncated:
        print(f"Épisode {episode_num} terminé | Score: {episode_reward:.2f}")

        if episode_reward > best_score:
            best_score = episode_reward
            print(f"🔥 Nouveau meilleur score: {best_score:.2f}")

        episode_num += 1
        episode_reward = 0
        obs = env.reset()

    time.sleep(0.01)  # stabilise FPS
