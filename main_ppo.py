from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
import os
import numpy as np
from env import SchedulingEnvironment

class CustomCallback(BaseCallback):
    def __init__(self, exploration_fraction=0.1, exploration_final_eps=0.01, total_timesteps=50000, verbose=0):
        super(CustomCallback, self).__init__(verbose)
        self.initial_eps = 1.0
        self.final_eps = exploration_final_eps
        self.exploration_fraction = exploration_fraction
        self.total_timesteps = total_timesteps
        self.current_eps = self.initial_eps
        self.buffer = {
            "max_completion_time": [],
            "reward": [],
        }

    def _on_step(self) -> bool:
        training_step = self.num_timesteps
        fraction = min(training_step / (self.total_timesteps * self.exploration_fraction), 1.0)
        self.current_eps = self.initial_eps + fraction * (self.final_eps - self.initial_eps)
        self.logger.record("metrics/epsilon", self.current_eps)
        info = self.locals.get("infos", [{}])[0]

        if info:
            self.buffer["max_completion_time"].append(info.get("max_completion_time", 0))
            self.buffer["reward"].append(info.get("reward", 0))

        self.done = self.locals["dones"][0]
        if self.done:
            avg_delay = np.mean(self.buffer["max_completion_time"])
            avg_reward = np.mean(self.buffer["reward"])
            self.logger.record("metrics/max_complete_time", avg_delay)
            self.logger.record("metrics/avg_reward", avg_reward)
            print(f"Reward :{avg_reward}, Delay :{avg_delay}")
            self.buffer = {key: [] for key in self.buffer}

        return True


log_dir = "E:/results/ppo"
os.makedirs(log_dir, exist_ok=True)
tasks_file_path = "../data/Data/inputnode_0_1101.txt"
path_file_path = "../data/Data/inputdistancetime_0_1101.txt"

env = SchedulingEnvironment(tasks_file_path, path_file_path, num_agents=3)
logger = configure(log_dir, ["tensorboard"])


model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    tensorboard_log=log_dir,
    learning_rate=1e-4,
    n_steps=100,
    batch_size=64,
    gamma=0.99,
    gae_lambda=0.95,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
)

callback = CustomCallback(
    exploration_fraction=0.1,
    exploration_final_eps=0.01,
    total_timesteps=60000
)
model.set_logger(logger)
model.learn(total_timesteps=60000, callback=callback)
