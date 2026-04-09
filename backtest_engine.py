import numpy as np
import paras
from portfolio_models import (optimize_equal_weight,
                              optimize_max_sharpe,optimize_max_sor,optimize_max_or,
                              optimize_max_csr,optimize_max_esr,optimize_max_cr,
                              optimize_max_mr,optimize_max_pr,optimize_max_cpr)

from portfolio_models_rssd import (
    optimize_max_sharpe_rssd, optimize_max_sor_rssd, optimize_max_or_rssd,
    optimize_max_csr_rssd, optimize_max_esr_rssd, optimize_max_cr_rssd,
    optimize_max_mr_rssd, optimize_max_pr_rssd, optimize_max_cpr_rssd,
    load_rssd_parameters)


def run_rolling_backtest(matrix_const_ret, vector_rf, vector_idx_ret, dataset_name, method):
    """
    执行滚动窗口回测
    :return: 权重矩阵 (T x N), 组合收益率向量 (T,)
    """
    T, N = matrix_const_ret.shape

    # 初始化权重矩阵和收益率向量，全填入 NaN
    weights_matrix = np.full((T, N), np.nan)
    portfolio_returns = np.full(T, np.nan)

    in_sample_len = paras.IN_SAMPLE_WEEKS
    # step = paras.REBALANCE_STEP
    step = paras.REBALANCE_STEP_2 if 'rssd' in method else paras.REBALANCE_STEP_1

    print(f"开始回测: 总周数 {T}, In-sample 窗口 {in_sample_len} 周, 调仓步长 {step} 周")

    params_dict = load_rssd_parameters("rssd_paras.xlsx")
    # 滚动窗口循环
    for t in range(in_sample_len, T, step):
        # 1. 提取 In-sample 数据
        insample_ret = matrix_const_ret[t - in_sample_len: t]
        insample_rf_vec = vector_rf[t - in_sample_len: t]  # 提取完整的无风险收益率向量
        rf_end = insample_rf_vec[-1]  # 提取期末最新的无风险收益率

        # 提取基准指数的 In-sample 数据 (RSSD 方法专用)
        insample_idx = vector_idx_ret[t - in_sample_len: t]

        # 2. 投资组合优化，得到调仓日的期初目标权重
        if method == 'equal_weight':
            target_w = optimize_equal_weight(insample_ret)
        elif method == 'max_sharpe':
            target_w = optimize_max_sharpe(insample_ret, rf_end)
        elif method == 'max_sor':
            # SoR 需要期末值算预期收益，需要向量算历史下行风险
            target_w = optimize_max_sor(insample_ret, rf_end, insample_rf_vec)
        elif method == 'max_or':
            # OR 同样需要期末值和向量
            target_w = optimize_max_or(insample_ret, rf_end, insample_rf_vec)
        elif method == 'max_csr':
            target_w = optimize_max_csr(insample_ret, rf_end)
        elif method == 'max_esr':
            target_w = optimize_max_esr(insample_ret, rf_end)
        elif method == 'max_cr':
            target_w = optimize_max_cr(insample_ret, rf_end)
        elif method == 'max_mr':
            target_w = optimize_max_mr(insample_ret, rf_end)
        elif method == 'max_pr':
            target_w = optimize_max_pr(insample_ret, rf_end)
        elif method == 'max_cpr':
            target_w = optimize_max_cpr(insample_ret, rf_end)

        # ==========================================
        # 以下为新增的 RSSD 优化方法分支
        # ==========================================
        elif method == 'max_sharpe_rssd':
            target_w = optimize_max_sharpe_rssd(insample_ret, insample_idx, rf_end, dataset_name, params_dict)
        elif method == 'max_sor_rssd':
            # 保持与原方法一致的参数列表结构，并在末尾加上 RSSD 所需参数
            target_w = optimize_max_sor_rssd(insample_ret, insample_idx, rf_end, insample_rf_vec, dataset_name, params_dict)
        elif method == 'max_or_rssd':
            target_w = optimize_max_or_rssd(insample_ret, insample_idx, rf_end, insample_rf_vec, dataset_name, params_dict)
        elif method == 'max_csr_rssd':
            target_w = optimize_max_csr_rssd(insample_ret, insample_idx, rf_end, dataset_name, params_dict)
        elif method == 'max_esr_rssd':
            target_w = optimize_max_esr_rssd(insample_ret, insample_idx, rf_end, dataset_name, params_dict)
        elif method == 'max_cr_rssd':
            target_w = optimize_max_cr_rssd(insample_ret, insample_idx, rf_end, dataset_name, params_dict)
        elif method == 'max_mr_rssd':
            target_w = optimize_max_mr_rssd(insample_ret, insample_idx, rf_end, dataset_name, params_dict)
        elif method == 'max_pr_rssd':
            target_w = optimize_max_pr_rssd(insample_ret, insample_idx, rf_end, dataset_name, params_dict)
        elif method == 'max_cpr_rssd':
            target_w = optimize_max_cpr_rssd(insample_ret, insample_idx, rf_end, dataset_name, params_dict)
        else:
            raise ValueError(f"未知的优化方法: {method}")

        # 3. 确定 Out-of-sample 的应用区间
        end_idx = min(t + step, T)

        # 4. 记录权重并计算 Out-of-sample 收益率 (考虑权重漂移)
        current_w = target_w.copy()  # 当前实际权重

        for i in range(t, end_idx):
            # 记录本期期初的实际权重
            weights_matrix[i, :] = current_w

            # 计算本期的组合收益率
            # 注意：这里假设 matrix_const_ret 是简单收益率 (Simple Returns)
            port_ret = np.dot(current_w, matrix_const_ret[i])
            portfolio_returns[i] = port_ret

            # 如果还没到回测结束，计算下一期期初的漂移权重
            if i + 1 < T:
                # 权重漂移公式: w_next = w_current * (1 + R) / (1 + R_port)
                current_w = current_w * (1 + matrix_const_ret[i]) / (1 + port_ret)

            # --- 交易成本预留位置 ---
            # 如果要算交易成本，可以在 i == t 时，比较 current_w (即 target_w)
            # 和上一个周期结束时(t-1)漂移后的权重，计算换手率并扣除成本。

    return weights_matrix, portfolio_returns