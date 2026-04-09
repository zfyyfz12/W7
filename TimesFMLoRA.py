import torch as th
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from peft import LoraConfig, get_peft_model


# 假设你从 transformers 或 google 官方库加载 timesfm
# from transformers import AutoModel

class TimesFMLoRAExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)

        # 1. 加载预训练的 TimesFM 模型 (伪代码，需根据实际库调整)
        # base_model = AutoModel.from_pretrained("google/timesfm-1.0-200m")

        # 2. 配置 LoRA
        # config = LoraConfig(
        #     r=8,
        #     lora_alpha=16,
        #     target_modules=["q_proj", "v_proj"], # 针对注意力层的线性映射微调
        #     lora_dropout=0.05,
        #     bias="none",
        # )
        # self.timesfm = get_peft_model(base_model, config)

        # 假设 TimesFM 输出的隐层维度是 hidden_dim
        hidden_dim = 512

        # 将 18 个序列的特征展平后映射到 PPO 需要的 features_dim
        self.linear = nn.Linear(18 * hidden_dim, features_dim)

    def forward(self, observations):
        # observations shape: (batch_size, 18, 52)
        batch_size = observations.shape[0]

        # TimesFM 通常处理单变量，我们可以把 18 个特征看作独立的 batch 处理
        # Reshape to (batch_size * 18, 52)
        obs_reshaped = observations.view(-1, 52)

        # 传入 TimesFM 提取特征
        # outputs = self.timesfm(obs_reshaped)
        # 假设提取最后一层的池化特征 shape: (batch_size * 18, hidden_dim)
        # timesfm_features = outputs.last_hidden_state.mean(dim=1)

        # 重新 reshape 回来 (batch_size, 18 * hidden_dim)
        # features = timesfm_features.view(batch_size, -1)

        # return th.relu(self.linear(features))

        # 这里仅作占位，实际运行时替换为上述逻辑
        return th.zeros((batch_size, self.features_dim)).to(observations.device)

# 训练启动代码
# from stable_baselines3 import PPO
# policy_kwargs = dict(
#     features_extractor_class=TimesFMLoRAExtractor,
#     features_extractor_kwargs=dict(features_dim=256),
# )
# model = PPO("MlpPolicy", env, policy_kwargs=policy_kwargs, verbose=1)
# model.learn(total_timesteps=50000)