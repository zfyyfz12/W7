import numpy as np
import cvxpy as cp
import paras
from scipy.optimize import minimize, minimize_scalar


def optimize_equal_weight(returns):
    """等权重策略 (Equal Weight)"""
    # 获取资产数量 (假设 returns 是一个二维数组，列代表资产)
    num_assets = returns.shape[1] if returns.ndim > 1 else len(returns)

    # 生成等权重数组：每个资产的权重为 1 / N
    weights = np.ones(num_assets) / num_assets

    return weights

def _resolve_weights(prob, y, eta, num_assets):
    """辅助函数：求解并还原权重"""
    prob.solve()
    if prob.status not in ["optimal", "optimal_inaccurate"]:
        return np.ones(num_assets) / num_assets
    opt_x = y.value / eta.value
    return opt_x / np.sum(opt_x)


def optimize_max_sharpe(returns, rf_rate):
    """最大化 Sharpe Ratio (SR)"""
    mu = np.mean(returns, axis=0)
    cov = np.cov(returns, rowvar=False)
    num_assets = len(mu)

    y = cp.Variable(num_assets)
    eta = cp.Variable()

    objective = cp.Maximize(mu @ y - rf_rate * eta)
    constraints = [
        cp.sum(y) == eta,
        cp.quad_form(y, cov) <= 1,
        y >= 0,
        eta >= 1e-8,
        y <= paras.MAX_WEIGHT * eta
    ]
    prob = cp.Problem(objective, constraints)
    return _resolve_weights(prob, y, eta, num_assets)


def optimize_max_sor(returns, rf_end, rf_vec):
    """最大化 Sortino Ratio (SoR)"""
    # 1. 强制转换为纯 NumPy 数组，避免 Pandas 格式引发 C++ 后端解析失败
    returns = np.asarray(returns)
    rf_vec = np.asarray(rf_vec).flatten()  # 确保是一维向量

    m, num_assets = returns.shape
    mu = np.mean(returns, axis=0)

    y = cp.Variable(num_assets)
    eta = cp.Variable()

    objective = cp.Maximize(mu @ y - rf_end * eta)

    constraints = [
        cp.sum(y) == eta,
        y >= 0,
        eta >= 1e-8,
        y <= paras.MAX_WEIGHT * eta,
        # 2. 向量乘标量，严格对齐形状
        cp.norm(cp.pos(rf_vec * eta - returns @ y), 2) / np.sqrt(m) <= 1
    ]

    prob = cp.Problem(objective, constraints)
    return _resolve_weights(prob, y, eta, num_assets)


def optimize_max_or(returns, rf_end, rf_vec):
    """最大化 Omega Ratio (OR)"""
    # 1. 强制转换为纯 NumPy 数组
    returns = np.asarray(returns)
    rf_vec = np.asarray(rf_vec).flatten()

    m, num_assets = returns.shape
    mu = np.mean(returns, axis=0)

    y = cp.Variable(num_assets)
    eta = cp.Variable()

    objective = cp.Maximize(mu @ y - rf_end * eta)

    constraints = [
        cp.sum(y) == eta,
        y >= 0,
        eta >= 1e-8,
        y <= paras.MAX_WEIGHT * eta,
        # 2. 向量乘标量，严格对齐形状
        cp.sum(cp.pos(rf_vec * eta - returns @ y)) / m <= 1
    ]

    prob = cp.Problem(objective, constraints)
    return _resolve_weights(prob, y, eta, num_assets)


def optimize_max_csr(returns, rf_rate, theta=0.95):
    """最大化 Conditional Sharpe Ratio (CSR)"""
    mu = np.mean(returns, axis=0)
    m, num_assets = returns.shape

    y = cp.Variable(num_assets)
    eta = cp.Variable()
    rho = cp.Variable()

    objective = cp.Maximize(mu @ y - rf_rate * eta)
    # 约束条件: rho + (1/(m*(1-theta))) * sum( max(-r_j^T y - rho, 0) ) <= 1
    constraints = [
        cp.sum(y) == eta,
        rho + cp.sum(cp.pos(-returns @ y - rho)) / (m * (1 - theta)) <= 1,
        y >= 0,
        eta >= 1e-8,
        y <= paras.MAX_WEIGHT * eta
    ]
    prob = cp.Problem(objective, constraints)
    return _resolve_weights(prob, y, eta, num_assets)


def optimize_max_esr(insample_ret, insample_rf, theta=0.95):
    """
    最大化 Entropic Sharpe Ratio (ESR)
    ESR = 预期超额收益 / EVaR
    """
    # 确保输入为 numpy 数组
    ret_array = np.asarray(insample_ret)
    rf_array = np.asarray(insample_rf).flatten()

    m, n_assets = ret_array.shape
    rf_mean = np.mean(rf_array)

    # 内部函数：计算给定收益序列的 EVaR
    def calculate_evar(port_returns):
        def evar_obj(rho):
            if rho <= 0: return np.inf
            # 减去最大值防止 exp 计算溢出
            max_val = np.max(-port_returns / rho)
            sum_exp = np.sum(np.exp(-port_returns / rho - max_val))
            return rho * (np.log(sum_exp / (m * (1 - theta))) + max_val)

        # 求解 EVaR 标量极小化问题
        res = minimize_scalar(evar_obj, bounds=(1e-5, 5), method='bounded')
        return res.fun

    # 优化目标函数：最小化 -ESR
    def objective(weights):
        port_returns = ret_array @ weights
        mean_ret = np.mean(port_returns)
        excess_ret = mean_ret - rf_mean

        # 如果超额收益为负，直接返回极大惩罚值
        if excess_ret <= 0:
            return 1e6

        evar = calculate_evar(port_returns)

        # 防止分母为0或负数
        if evar <= 0:
            return 1e6

        return -(excess_ret / evar)

    # 初始猜测：等权重
    init_guess = np.ones(n_assets) / n_assets

    # 约束：权重和为1 (全额投资)
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})

    # 边界：0 <= w_i <= 1 (不允许做空)
    bounds = tuple((0.0, 1.0) for _ in range(n_assets))

    # 使用 SLSQP 求解器
    result = minimize(
        objective,
        init_guess,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'ftol': 1e-6, 'disp': False}
    )

    # 如果优化失败，退回等权重
    if not result.success:
        return init_guess

    return result.x

def _get_drawdown_vars(returns, y, m):
    """辅助函数：获取 Drawdown 相关的变量和基础约束"""
    xi = cp.Variable(m)
    # 累计收益
    c = cp.cumsum(returns @ y)

    constraints = [
        xi >= c,
        xi >= 0
    ]
    if m > 1:
        constraints.append(xi[1:] >= xi[:-1])

    # Drawdown = xi - c
    dd = xi - c
    return xi, dd, constraints


def optimize_max_cr(returns, rf_rate):
    """最大化 Calmar Ratio (CR)"""
    mu = np.mean(returns, axis=0)
    m, num_assets = returns.shape

    y = cp.Variable(num_assets)
    eta = cp.Variable()

    xi, dd, dd_constraints = _get_drawdown_vars(returns, y, m)

    objective = cp.Maximize(mu @ y - rf_rate * eta)
    # 约束条件: max drawdown <= 1
    constraints = [
                      cp.sum(y) == eta,
                      y >= 0,
                      eta >= 1e-8,
                      y <= paras.MAX_WEIGHT * eta,
                      dd <= 1
                  ] + dd_constraints

    prob = cp.Problem(objective, constraints)
    return _resolve_weights(prob, y, eta, num_assets)


def optimize_max_mr(returns, rf_rate):
    """最大化 Martin Ratio (MR)"""
    mu = np.mean(returns, axis=0)
    m, num_assets = returns.shape

    y = cp.Variable(num_assets)
    eta = cp.Variable()

    xi, dd, dd_constraints = _get_drawdown_vars(returns, y, m)

    objective = cp.Maximize(mu @ y - rf_rate * eta)
    # 约束条件: (1/m) * sum(dd^2) <= 1
    constraints = [
                      cp.sum(y) == eta,
                      y >= 0,
                      eta >= 1e-8,
                      y <= paras.MAX_WEIGHT * eta,
                      cp.sum_squares(dd) / m <= 1
                  ] + dd_constraints

    prob = cp.Problem(objective, constraints)
    return _resolve_weights(prob, y, eta, num_assets)


def optimize_max_pr(returns, rf_rate):
    """最大化 Pain Ratio (PR)"""
    mu = np.mean(returns, axis=0)
    m, num_assets = returns.shape

    y = cp.Variable(num_assets)
    eta = cp.Variable()

    xi, dd, dd_constraints = _get_drawdown_vars(returns, y, m)

    objective = cp.Maximize(mu @ y - rf_rate * eta)
    # 约束条件: (1/m) * sum(dd) <= 1
    constraints = [
                      cp.sum(y) == eta,
                      y >= 0,
                      eta >= 1e-8,
                      y <= paras.MAX_WEIGHT * eta,
                      cp.sum(dd) / m <= 1
                  ] + dd_constraints

    prob = cp.Problem(objective, constraints)
    return _resolve_weights(prob, y, eta, num_assets)


def optimize_max_cpr(returns, rf_rate, theta=0.95):
    """最大化 Conditional Pain Ratio (CPR)"""
    mu = np.mean(returns, axis=0)
    m, num_assets = returns.shape

    y = cp.Variable(num_assets)
    eta = cp.Variable()
    rho = cp.Variable()

    xi, dd, dd_constraints = _get_drawdown_vars(returns, y, m)

    objective = cp.Maximize(mu @ y - rf_rate * eta)
    # 约束条件: rho + (1/(m*(1-theta))) * sum( max(dd - rho, 0) ) <= 1
    constraints = [
                      cp.sum(y) == eta,
                      y >= 0,
                      eta >= 1e-8,
                      y <= paras.MAX_WEIGHT * eta,
                      rho + cp.sum(cp.pos(dd - rho)) / (m * (1 - theta)) <= 1
                  ] + dd_constraints

    prob = cp.Problem(objective, constraints)
    return _resolve_weights(prob, y, eta, num_assets)