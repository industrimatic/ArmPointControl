from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from robot_env import RobotEnv
from callbacks import BestSuccessCallback

import torch.nn as nn

# ideal goal = [18.43492754 18.30666392 29.86523436  0.        ]
if __name__ == "__main__":

    experiment_name = "resized_lr1e4"

    env = RobotEnv()
    eval_env = Monitor(RobotEnv())

    policy_kwargs = dict(
        net_arch=dict(
            pi=[128, 128, 128],
            vf=[128, 128, 128],
        ),
        activation_fn=nn.Tanh,
    )

    success_callback = BestSuccessCallback(
        save_path=f"./weights/{experiment_name}/",
        verbose=1,
    )

    eval_callback = EvalCallback(
        eval_env=eval_env,
        best_model_save_path=f"./weights/{experiment_name}/",
        log_path=f"./eval_logs/{experiment_name}/",
        eval_freq=10240,
        n_eval_episodes=50,
        deterministic=True,
        verbose=1,
        callback_after_eval=success_callback,
    )

    model = PPO(
        "MlpPolicy",
        env,
        tensorboard_log="./logs/",
        verbose=1,
        device="cuda",
        policy_kwargs=policy_kwargs,
        learning_rate=1e-4,
    )

    model.learn(
        1_000_000,
        callback=eval_callback,
        tb_log_name=experiment_name,
    )

    model.save(f"./weights/{experiment_name}/final_model")
    env.close()
    eval_env.close()
