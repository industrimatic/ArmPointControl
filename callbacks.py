import os
import numpy as np

from stable_baselines3.common.callbacks import BaseCallback


class BestSuccessCallback(BaseCallback):

    def __init__(self, save_path, verbose=1):

        super().__init__(verbose)

        self.save_path = save_path

        self.best_success_rate = -1.0
        self.best_mean_reward = -np.inf

        os.makedirs(self.save_path, exist_ok=True)

    def _on_step(self) -> bool:

        # 获取本轮评估结果
        successes = self.parent._is_success_buffer

        if len(successes) == 0:
            return True

        success_rate = float(np.mean(successes))
        mean_reward = self.parent.last_mean_reward

        # 判断是否为最优模型
        better_success = success_rate > self.best_success_rate

        same_success = success_rate == self.best_success_rate

        better_reward = mean_reward > self.best_mean_reward

        is_best = better_success or (same_success and better_reward)

        # 保存最优模型
        if is_best:

            self.best_success_rate = success_rate
            self.best_mean_reward = mean_reward

            model_path = os.path.join(self.save_path, "best_success_model")

            self.model.save(model_path)

            if self.verbose > 0:

                print("New best success model!")
                print(f"Steps: {self.num_timesteps}")
                print(f"Success rate: {success_rate:.2%}")
                print(f"Mean reward: {mean_reward:.4f}")

        return True
