import gymnasium as gym
from gymnasium import spaces
import numpy as np


# 假设你已经有了计算10个指标的函数 calculate_metrics_for_window

class PortfolioFusionEnv(gym.Env):
    def __init__(self, df_18_strategies, df_index, df_equal_weight, rf_returns):
        super().__init__()
        self.lookback = 52  # 过去1年
        self.lookforward = 156  # 未来3年
        self.step_size = 4  # 每次滚动4周(约1个月)，增加样本量

        # 数据准备 (假设都已经对齐时间轴，且属于 2011-2019 in-sample)
        self.returns_18 = df_18_strategies.values  # shape (T, 18)
        self.returns_idx = df_index.values  # shape (T, 1)
        self.returns_ew = df_equal_weight.values  # shape (T, 1)
        self.rf = rf_returns.values  # shape (T, 1)
        self.T = len(self.returns_18)

        # 动作空间：18维连续向量 (PPO输出通常无界，我们在step里做softmax)
        self.action_space = spaces.Box(low=-np.inf, high=np.inf, shape=(18,), dtype=np.float32)
        # 状态空间：18种策略过去52周的收益率
        self.observation_space = spaces.Box(low=-1, high=1, shape=(18, self.lookback), dtype=np.float32)

        self.current_t = self.lookback

    def reset(self, seed=None):
        self.current_t = self.lookback
        obs = self.returns_18[self.current_t - self.lookback: self.current_t].T
        return obs.astype(np.float32), {}

    def step(self, action):
        # 1. 动作转权重 (Softmax)
        weights = np.exp(action) / np.sum(np.exp(action))

        # 2. 提取未来 3 年的数据
        end_t = self.current_t + self.lookforward
        if end_t > self.T:
            # 如果越界，提前结束
            return np.zeros(self.observation_space.shape), 0, True, False, {}

        future_18 = self.returns_18[self.current_t: end_t]
        future_idx = self.returns_idx[self.current_t: end_t]
        future_ew = self.returns_ew[self.current_t: end_t]
        future_rf = self.rf[self.current_t: end_t]

        # 3. 计算新融合组合的未来收益率
        # 注意：这里简化了权重漂移，严格来说需要逐周计算漂移
        future_fused = np.dot(future_18, weights)

        # 4. 计算 21 种组合的 10 个指标
        metrics_matrix = np.zeros((21, 10))
        # 循环计算 18种基础 + Index(18) + EW(19) + Fused(20) 的指标
        # ... 调用你的 evaluation.py ...
        # metrics_matrix[20, :] = calculate_metrics(future_fused, future_idx, future_rf)

        # 5. 熵权法计算得分
        scores = calculate_ewm_scores(metrics_matrix)

        # 6. Reward 是新组合在 21 个组合中的得分
        reward = scores[20]

        # 7. 步进
        self.current_t += self.step_size
        terminated = (self.current_t + self.lookforward) >= self.T

        # 8. 下一个状态
        next_obs = self.returns_18[self.current_t - self.lookback: self.current_t].T

        return next_obs.astype(np.float32), reward, terminated, False, {"weights": weights}