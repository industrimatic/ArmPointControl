from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from robot_env import RobotEnv
from blocked_robot_env import BlockedRobotEnv
from callbacks import BestSuccessCallback

if __name__ == "__main__":

    # env = RobotEnv(terminate_on_success=False)
    # eval_env = Monitor(RobotEnv(terminate_on_success=False))
    env = BlockedRobotEnv(terminate_on_success=False)
    eval_env = Monitor(BlockedRobotEnv(terminate_on_success=False))

    experiment_name = "blocked_v1"
    load_weight_path = "./weights/reach_hold_v1/best_success_model.zip"

    success_callback = BestSuccessCallback(
        save_path=f"./weights/{experiment_name}/",
        verbose=1,
    )
    eval_callback = EvalCallback(
        eval_env=eval_env,
        best_model_save_path=f"./weights/{experiment_name}/",
        log_path=f"./eval_logs/{experiment_name}/",
        eval_freq=10_240,
        n_eval_episodes=50,
        deterministic=True,
        verbose=1,
        callback_after_eval=success_callback,
    )

    model = PPO.load(
        load_weight_path,
        env=env,
        device="cuda",
        learning_rate=3e-5,
    )

    model.learn(
        total_timesteps=2_000_000,
        reset_num_timesteps=False,
        callback=eval_callback,
        tb_log_name=experiment_name,
    )

    model.save(f"./weights/{experiment_name}/final_model")

    env.close()
    eval_env.close()
