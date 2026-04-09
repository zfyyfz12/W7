# ==========================================
# paras.py - 全局参数配置文件
# ==========================================
import os



# ==========================================
# 定义要测试的数据集（指数）列表
TARGET_INDEXES = ['DAX', 'DJIA', 'FTSE100', 'HSI', 'Nasdaq100', 'SP100']  # 替换为你实际的指数名称
# TARGET_INDEXES = ['Nasdaq100']  # 替换为你实际的指数名称, 'FTSE100', 'Nasdaq100', 'SP100'
# 定义要测试的优化方法列表
METHODS = [
    'index', 'equal_weight',
    'max_sharpe', 'max_sor', 'max_or', 'max_csr', 'max_esr','max_cr', 'max_mr', 'max_pr', 'max_cpr',
    'max_sharpe_rssd', 'max_sor_rssd', 'max_or_rssd', 'max_csr_rssd','max_esr_rssd','max_cr_rssd', 'max_mr_rssd', 'max_pr_rssd', 'max_cpr_rssd',
    'strategy_fusion'
] # 替换为你实际支持的方法
# ==========================================


# 1. 数据路径设置
DATA_DIR = 'data_txt'  # 存放 txt 数据文件的文件夹名称

# 3. 基础模型/算法参数
RISK_AVERSION = 3.0          # 风险厌恶系数
TRANSACTION_COST = 0.001     # 假设的交易成本费率 (千分之一)
MAX_WEIGHT = 1             # 单个资产的最大权重限制 (20%)

# 4. 回测框架参数 (新增)
WEEKS_PER_YEAR = 52          # 一年的周数 (用于年化计算)
IN_SAMPLE_YEARS = 5          # In-sample 窗口长度 (年)
IN_SAMPLE_WEEKS = IN_SAMPLE_YEARS * WEEKS_PER_YEAR # In-sample 窗口长度 (周)

REBALANCE_STEP_1 = 1          # 调仓步长 (周)，即你提到的 n，这里设为4周(约1个月)调仓一次
REBALANCE_STEP_2 = 12

# 5. 结果保存设置 (新增)
SAVE_WEIGHTS = True          # 是否保存每周的投资组合权重
WEIGHTS_DIR = 'results_weights' # 保存权重的文件夹名称

# 自动创建结果文件夹
if SAVE_WEIGHTS and not os.path.exists(WEIGHTS_DIR):
    os.makedirs(WEIGHTS_DIR)




