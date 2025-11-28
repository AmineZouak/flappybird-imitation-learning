import gymnasium as gym
import flappy_bird_env
import os

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from gymnasium.wrappers import GrayScaleObservation, ResizeObservation


# --------- ENV WRAPPER ----------
def make_env():
    env = gym.make("FlappyBird-v0", render_mode=None)
    env = Monitor(env)
    env = GrayScaleObservation(env, keep_dim=True)
    env = ResizeObservation(env, (84, 84))
    return env


# --------- VECTOR ENV ----------
train_env = DummyVecEnv([make_env])
train_env = VecFrameStack(train_env, n_stack=4)

eval_env = DummyVecEnv([make_env])
eval_env = VecFrameStack(eval_env, n_stack=4)

# --------- LOGGING ----------
log_dir = "logs_ppo_long/"
os.makedirs(log_dir, exist_ok=True)

# Autosave best agent
eval_callback = EvalCallback(
    eval_env,
    best_model_save_path=log_dir,
    log_path=log_dir,
    eval_freq=10000,
    deterministic=True,
    render=False
)

# Checkpoint every 50k steps
checkpoint_callback = CheckpointCallback(
    save_freq=50000,
    save_path=log_dir,
    name_prefix="checkpoint"
)

# --------- PPO OPTIMIZED ----------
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

# --------- TRAIN LONG ----------
model.learn(
    total_timesteps=2_000_000,
    callback=[eval_callback, checkpoint_callback]
)

model.save("ppo_flappy_final")
print("Training terminé. Modèle final sauvegardé.")
