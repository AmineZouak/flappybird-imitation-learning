import gymnasium as gym
import flappy_bird_env

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from gymnasium.wrappers import GrayScaleObservation, ResizeObservation
import os


# ----------- ENV WRAPPER -----------
def make_env():
    env = gym.make("FlappyBird-v0", render_mode=None)

    # monitoring (saves episode rewards)
    env = Monitor(env)

    # preprocess the observation
    env = GrayScaleObservation(env, keep_dim=True)
    env = ResizeObservation(env, (84, 84))

    return env


# ----------- CREATE VEC ENV -----------
train_env = DummyVecEnv([make_env])
train_env = VecFrameStack(train_env, n_stack=4)


# ----------- LOGGING + CALLBACK -----------
log_dir = "logs_ppo/"
os.makedirs(log_dir, exist_ok=True)

eval_env = DummyVecEnv([make_env])
eval_env = VecFrameStack(eval_env, n_stack=4)

eval_callback = EvalCallback(
    eval_env,
    log_path=log_dir,
    eval_freq=5000,       # evaluate every 5k steps
    deterministic=True,
    render=False,
)


# ----------- PPO MODEL -----------
model = PPO(
    policy="CnnPolicy",
    env=train_env,
    verbose=1,
    learning_rate=2.5e-4,
    n_steps=2048,
    batch_size=256,
    gae_lambda=0.9,
    ent_coef=0.001,
    vf_coef=0.5,
    clip_range=0.1,
    tensorboard_log=log_dir,
)

# ----------- TRAIN -----------
model.learn(
    total_timesteps=200_000,
    callback=eval_callback
)

model.save("ppo_flappy")
print("Model saved as ppo_flappy.zip")
