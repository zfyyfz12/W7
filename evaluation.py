# ==========================================
# evaluation.py - 策略评估指标计算
# ==========================================
import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar
import paras


def calculate_metrics(port_returns, bench_returns, rf_returns, theta=0.95):
    """
    计算评估指标 (仅针对 out-of-sample 期间，即非 NaN 的部分)
    全指标统一年化口径，符合学术论文与对冲基金行业标准
    """
    # 过滤掉 NaN 的部分 (In-sample 期间)
    valid_idx = ~np.isnan(port_returns)

    # 提取有效数据，并强制展平为 1D 数组
    pr = port_returns[valid_idx].flatten()
    br = bench_returns[valid_idx].flatten()
    rf = rf_returns[valid_idx].flatten()

    weeks = paras.WEEKS_PER_YEAR
    m = len(pr)

    # 1. 年化收益率 (复利年化，行业标准)
    mean_weekly_ret = np.mean(pr)
    annual_return = (1 + mean_weekly_ret) ** weeks - 1

    # 基础超额收益：周度+年化
    excess_ret = pr - rf
    mean_excess_ret = np.mean(excess_ret)
    annual_excess_ret = mean_excess_ret * weeks  # 算术年化，行业通用

    # 2. 年化夏普比率 (Sharpe Ratio) ✅ 原写法完全正确
    weekly_volatility = np.std(pr, ddof=1)
    annual_volatility = weekly_volatility * np.sqrt(weeks)
    sharpe_ratio = (annual_excess_ret / annual_volatility) if annual_volatility != 0 else 0

    # 3. 年化Sortino Ratio (SoR) ✅ 原写法完全正确
    downside_diff = np.maximum(rf - pr, 0)
    downside_dev = np.sqrt(np.mean(downside_diff ** 2))
    annual_downside_dev = downside_dev * np.sqrt(weeks)
    sortino_ratio = (annual_excess_ret / annual_downside_dev) if annual_downside_dev != 0 else 0

    # 4. Omega Ratio (OR) ✅ 原写法完全正确（无量纲比率，无需年化）
    lpm1 = np.mean(downside_diff)
    omega_ratio = (mean_excess_ret / lpm1) + 1 if lpm1 != 0 else np.inf

    # 5. 年化Conditional Sharpe Ratio (CSR) 【修正年化口径】
    var_threshold = np.percentile(pr, (1 - theta) * 100)
    cvar = -np.mean(pr[pr <= var_threshold])  # 周度CVaR
    annual_cvar = cvar * np.sqrt(weeks)  # 年化CVaR
    csr = (annual_excess_ret / annual_cvar) if annual_cvar != 0 else 0

    # 6. 年化Entropic Sharpe Ratio (ESR) 【修正年化口径】
    def evar_obj(rho):
        if rho <= 0: return np.inf
        max_val = np.max(-pr / rho)
        sum_exp = np.sum(np.exp(-pr / rho - max_val))
        return rho * (np.log(sum_exp / (m * (1 - theta))) + max_val)

    res = minimize_scalar(evar_obj, bounds=(1e-5, 5), method='bounded')
    evar = res.fun  # 周度EVaR
    annual_evar = evar * np.sqrt(weeks)  # 年化EVaR
    esr = (annual_excess_ret / annual_evar) if annual_evar != 0 else 0

    # 回撤序列计算 ✅ 原写法完全正确
    cumulative_returns = np.cumprod(1 + pr)
    running_max = np.maximum.accumulate(cumulative_returns)
    drawdowns = (running_max - cumulative_returns) / running_max  # 全期回撤序列，正数为回撤

    # 7. Calmar Ratio (CR) 【修正为标准定义：年化总收益/最大回撤】
    max_drawdown = np.max(drawdowns)
    calmar_ratio = (annual_return / max_drawdown) if max_drawdown != 0 else 0

    # 8. 年化Martin Ratio (MR) 【修正为标准定义：年化超额收益/Ulcer Index】
    ulcer_index = np.sqrt(np.mean(drawdowns ** 2))  # 全期Ulcer Index，无需年化
    martin_ratio = (annual_excess_ret / ulcer_index) if ulcer_index != 0 else 0

    # 9. 年化Pain Ratio (PR) 【修正为标准定义：年化超额收益/平均回撤】
    avg_drawdown = np.mean(drawdowns)  # 全期Pain Index，无需年化
    pain_ratio = (annual_excess_ret / avg_drawdown) if avg_drawdown != 0 else 0

    # 10. 年化Conditional Pain Ratio (CPR) 【修正为标准定义：年化超额收益/尾部CDD】
    cdd_threshold = np.percentile(drawdowns, theta * 100)
    cdd = np.mean(drawdowns[drawdowns >= cdd_threshold])  # 全期尾部CDD，无需年化
    cpr = (annual_excess_ret / cdd) if cdd != 0 else 0

    # 11. 年化Alpha & Beta (CAPM) ✅ 原写法完全正确
    bench_excess = br - rf
    slope, intercept, r_value, p_value, std_err = stats.linregress(bench_excess, excess_ret)
    annual_alpha = intercept * weeks

    return {
        "Annualized Return": annual_return,
        "Annualized Volatility": annual_volatility,
        "Sharpe Ratio": sharpe_ratio,
        "Sortino Ratio": sortino_ratio,
        "Omega Ratio": omega_ratio,
        "Conditional Sharpe Ratio (CSR)": csr,
        "Entropic Sharpe Ratio (ESR)": esr,
        "Max Drawdown": max_drawdown,
        "Calmar Ratio": calmar_ratio,
        "Martin Ratio": martin_ratio,
        "Pain Ratio": pain_ratio,
        "Conditional Pain Ratio (CPR)": cpr,
        "Annualized Alpha": annual_alpha,
        "Beta": slope
    }


def calculate_ewm_scores(metrics_matrix):
    """
    计算熵权法综合得分
    :param metrics_matrix: numpy array, shape (21, 10), 21个组合，10个正向指标
    :return: numpy array, shape (21,), 综合得分
    """
    # 1. 数据标准化 (Min-Max 归一化，正向指标)
    # 为了避免除以0，分母加上极小值 epsilon
    eps = 1e-8
    min_vals = np.min(metrics_matrix, axis=0)
    max_vals = np.max(metrics_matrix, axis=0)

    # 归一化后的矩阵 P，shape (21, 10)
    P = (metrics_matrix - min_vals) / (max_vals - min_vals + eps)

    # 2. 计算特征比重
    # 避免 log(0)，对 P 加上极小值
    P_sum = np.sum(P, axis=0)
    P_prob = P / (P_sum + eps)

    # 3. 计算信息熵 (Entropy)
    n = P.shape[0]  # 21
    k = 1.0 / np.log(n)
    E = -k * np.sum(P_prob * np.log(P_prob + eps), axis=0)

    # 4. 计算差异系数和权重
    D = 1 - E
    W = D / np.sum(D)  # 10个指标的权重，shape (10,)

    # 5. 计算综合得分 (Score)
    scores = np.dot(P, W)  # shape (21,)

    return scores