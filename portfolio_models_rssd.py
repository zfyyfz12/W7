import numpy as np
import pandas as pd
import cvxpy as cp
import warnings
import paras
from scipy.optimize import minimize, minimize_scalar


# ==========================================
# 工具函数：读取 Excel 参数表
# ==========================================
def load_rssd_parameters(excel_path):
    """
    从 Excel 文件读取参数，构建一个嵌套字典:
    params_dict[dataset_name][method_name] = {'c': c_val, 'tau': tau_val, 't': t_val}
    """
    df = pd.read_excel(excel_path)
    params_dict = {}

    for _, row in df.iterrows():
        dataset = str(row['Dataset']).strip()
        method = str(row['Method']).strip()

        if dataset not in params_dict:
            params_dict[dataset] = {}

        params_dict[dataset][method] = {
            'c': float(row['c']),
            'tau': int(row['tau']),
            't': int(row['t'])
        }

    return params_dict


def _get_rssd_params(params_dict, dataset_name, method_name):
    """内部辅助函数：安全地获取参数，如果找不到则使用默认值"""
    if params_dict and dataset_name in params_dict and method_name in params_dict[dataset_name]:
        p = params_dict[dataset_name][method_name]
        return p['c'], p['tau'], p['t']
    else:
        warnings.warn(f"未在参数字典中找到 {dataset_name} - {method_name} 的参数，使用默认值 c=0.5, tau=26, t=52")
        return 0.5, 26, 52


# ==========================================
# 核心底层函数：生成约束与迭代求解
# ==========================================
def _generate_rssd_data(ret_data, idx_data, x0, old_sum_phi, old_sum_y, t, tau):
    """生成 RSSD 约束，使用动态的 t 和 tau"""
    ret_t = ret_data[-t:]
    idx_t = idx_data[-t:]

    y_sorted = np.sort(idx_t)

    port_ret = ret_t @ x0
    sort_indices = np.argsort(port_ret)
    phi_sorted = ret_t[sort_indices]

    new_sum_phi_list = []
    new_sum_y_list = []

    for k in range(0, t, tau):
        if t - k <= 0:
            continue
        sum_phi_k = np.sum(phi_sorted[:t - k], axis=0)
        sum_y_k = np.sum(y_sorted[:t - k])

        new_sum_phi_list.append(sum_phi_k)
        new_sum_y_list.append(sum_y_k)

    combined_phi = old_sum_phi + new_sum_phi_list
    combined_y = old_sum_y + new_sum_y_list

    unique_phi, unique_y = [], []
    terminate = True

    for p, y_val in zip(combined_phi, combined_y):
        is_duplicate = False
        for up in unique_phi:
            if np.allclose(p, up, atol=1e-6):
                is_duplicate = True
                break
        if not is_duplicate:
            unique_phi.append(p)
            unique_y.append(y_val)
            terminate = False

    return unique_phi, unique_y, terminate


def _solve_cvxpy_rssd(prob_builder, ret_data, idx_data, initial_c, t, tau, max_iter=20):
    """CVXPY 迭代求解框架"""
    n_assets = ret_data.shape[1]
    c = initial_c

    while True:
        try:
            sum_phi, sum_y = [], []
            x0 = None  # 初始不设定权重，等第一轮无约束优化跑完再赋值

            for i in range(max_iter):
                # 第 0 轮不生成额外约束，直接使用空的 sum_phi 和 sum_y 求解基础模型
                if i > 0:
                    sum_phi, sum_y, terminate = _generate_rssd_data(
                        ret_data, idx_data, x0, sum_phi, sum_y, t, tau
                    )

                    # 如果没有产生新的有效约束，说明已经收敛，跳出循环
                    if terminate:
                        break

                prob, x_var, eta_var = prob_builder(sum_phi, sum_y, c)
                prob.solve(warm_start=True)

                if prob.status not in ["optimal", "optimal_inaccurate"]:
                    raise ValueError("Optimization failed")

                x1 = x_var.value / eta_var.value

                # 判断是否收敛
                if i > 0 and np.allclose(x0, x1, atol=1e-4):
                    x0 = x1
                    break

                # 更新 x0，供下一轮生成约束使用
                x0 = x1

            return x0 / np.sum(x0)

        except Exception as e:
            c -= 0.1
            # if c < 0:
            #     warnings.warn("c 降至 0 以下仍未求解成功，返回等权重")
            #     return np.ones(n_assets) / n_assets


def _get_drawdown_vars(returns, y, m):
    """辅助函数：获取 Drawdown 相关的变量和基础约束 (完全保留原有逻辑)"""
    xi = cp.Variable(m)
    c = cp.cumsum(returns @ y)

    constraints = [
        xi >= c,
        xi >= 0
    ]
    if m > 1:
        constraints.append(xi[1:] >= xi[:-1])

    dd = xi - c
    return xi, dd, constraints


# ==========================================
# 导出的投资组合优化模型 (加入 RSSD 约束，完全保留原有目标与约束)
# ==========================================

def optimize_max_sharpe_rssd(returns, idx_data, rf_rate, dataset_name, params_dict):
    c, tau, t = _get_rssd_params(params_dict, dataset_name, 'max_sharpe_rssd')
    returns = np.asarray(returns)
    idx_data = np.asarray(idx_data).flatten()

    mu = np.mean(returns, axis=0)
    cov = np.cov(returns, rowvar=False)
    num_assets = len(mu)

    def prob_builder(sum_phi, sum_y, current_c):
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

        if len(sum_phi) > 0:
            sum_phi_mat = np.array(sum_phi)
            sum_y_arr = np.array(sum_y)
            rhs = sum_y_arr + current_c * np.abs(sum_y_arr)
            constraints.append(sum_phi_mat @ y >= rhs * eta)

        return cp.Problem(objective, constraints), y, eta

    return _solve_cvxpy_rssd(prob_builder, returns, idx_data, c, t, tau)


def optimize_max_sor_rssd(returns, idx_data, rf_end, rf_vec, dataset_name, params_dict):
    c, tau, t = _get_rssd_params(params_dict, dataset_name, 'max_sor_rssd')
    returns = np.asarray(returns)
    rf_vec = np.asarray(rf_vec).flatten()
    idx_data = np.asarray(idx_data).flatten()

    m, num_assets = returns.shape
    mu = np.mean(returns, axis=0)

    def prob_builder(sum_phi, sum_y, current_c):
        y = cp.Variable(num_assets)
        eta = cp.Variable()

        objective = cp.Maximize(mu @ y - rf_end * eta)
        constraints = [
            cp.sum(y) == eta,
            y >= 0,
            eta >= 1e-8,
            y <= paras.MAX_WEIGHT * eta,
            cp.norm(cp.pos(rf_vec * eta - returns @ y), 2) / np.sqrt(m) <= 1
        ]

        if len(sum_phi) > 0:
            sum_phi_mat = np.array(sum_phi)
            sum_y_arr = np.array(sum_y)
            rhs = sum_y_arr + current_c * np.abs(sum_y_arr)
            constraints.append(sum_phi_mat @ y >= rhs * eta)

        return cp.Problem(objective, constraints), y, eta

    return _solve_cvxpy_rssd(prob_builder, returns, idx_data, c, t, tau)


def optimize_max_or_rssd(returns, idx_data, rf_end, rf_vec, dataset_name, params_dict):
    c, tau, t = _get_rssd_params(params_dict, dataset_name, 'max_or_rssd')
    returns = np.asarray(returns)
    rf_vec = np.asarray(rf_vec).flatten()
    idx_data = np.asarray(idx_data).flatten()

    m, num_assets = returns.shape
    mu = np.mean(returns, axis=0)

    def prob_builder(sum_phi, sum_y, current_c):
        y = cp.Variable(num_assets)
        eta = cp.Variable()

        objective = cp.Maximize(mu @ y - rf_end * eta)
        constraints = [
            cp.sum(y) == eta,
            y >= 0,
            eta >= 1e-8,
            y <= paras.MAX_WEIGHT * eta,
            cp.sum(cp.pos(rf_vec * eta - returns @ y)) / m <= 1
        ]

        if len(sum_phi) > 0:
            sum_phi_mat = np.array(sum_phi)
            sum_y_arr = np.array(sum_y)
            rhs = sum_y_arr + current_c * np.abs(sum_y_arr)
            constraints.append(sum_phi_mat @ y >= rhs * eta)

        return cp.Problem(objective, constraints), y, eta

    return _solve_cvxpy_rssd(prob_builder, returns, idx_data, c, t, tau)


def optimize_max_csr_rssd(returns, idx_data, rf_rate, dataset_name, params_dict, theta=0.95):
    c, tau, t = _get_rssd_params(params_dict, dataset_name, 'max_csr_rssd')
    returns = np.asarray(returns)
    idx_data = np.asarray(idx_data).flatten()

    mu = np.mean(returns, axis=0)
    m, num_assets = returns.shape

    def prob_builder(sum_phi, sum_y, current_c):
        y = cp.Variable(num_assets)
        eta = cp.Variable()
        rho = cp.Variable()

        objective = cp.Maximize(mu @ y - rf_rate * eta)
        constraints = [
            cp.sum(y) == eta,
            rho + cp.sum(cp.pos(-returns @ y - rho)) / (m * (1 - theta)) <= 1,
            y >= 0,
            eta >= 1e-8,
            y <= paras.MAX_WEIGHT * eta
        ]

        if len(sum_phi) > 0:
            sum_phi_mat = np.array(sum_phi)
            sum_y_arr = np.array(sum_y)
            rhs = sum_y_arr + current_c * np.abs(sum_y_arr)
            constraints.append(sum_phi_mat @ y >= rhs * eta)

        return cp.Problem(objective, constraints), y, eta

    return _solve_cvxpy_rssd(prob_builder, returns, idx_data, c, t, tau)


def optimize_max_esr_rssd(insample_ret, idx_data, insample_rf, dataset_name, params_dict, theta=0.95):
    """ESR 使用 SciPy 求解，完全保留原有的 EVaR 计算和目标函数"""
    c, tau, t = _get_rssd_params(params_dict, dataset_name, 'max_esr_rssd')
    ret_array = np.asarray(insample_ret)
    rf_array = np.asarray(insample_rf).flatten()
    idx_data = np.asarray(idx_data).flatten()

    m, n_assets = ret_array.shape
    rf_mean = np.mean(rf_array)

    def calculate_evar(port_returns):
        def evar_obj(rho):
            if rho <= 0: return np.inf
            max_val = np.max(-port_returns / rho)
            sum_exp = np.sum(np.exp(-port_returns / rho - max_val))
            return rho * (np.log(sum_exp / (m * (1 - theta))) + max_val)

        res = minimize_scalar(evar_obj, bounds=(1e-5, 5), method='bounded')
        return res.fun

    def objective(weights):
        port_returns = ret_array @ weights
        mean_ret = np.mean(port_returns)
        excess_ret = mean_ret - rf_mean
        if excess_ret <= 0:
            return 1e6
        evar = calculate_evar(port_returns)
        if evar <= 0:
            return 1e6
        return -(excess_ret / evar)

    bounds = tuple((0.0, 1.0) for _ in range(n_assets))
    current_c = c

    while True:
        try:
            sum_phi, sum_y = [], []
            w0 = None  # 同样，初始不设定权重

            for i in range(20):
                if i > 0:
                    sum_phi, sum_y, terminate = _generate_rssd_data(
                        ret_array, idx_data, w0, sum_phi, sum_y, t, tau
                    )
                    if terminate:
                        break

                constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]

                if len(sum_phi) > 0:
                    for phi_k, y_k in zip(sum_phi, sum_y):
                        rhs = y_k + current_c * np.abs(y_k)
                        constraints.append({
                            'type': 'ineq',
                            'fun': lambda w, pk=phi_k, r=rhs: pk @ w - r
                        })

                # SciPy 需要一个初始猜测值，第一轮用等权重，之后用上一轮的解
                initial_guess = w0 if w0 is not None else np.ones(n_assets) / n_assets

                res = minimize(
                    objective, initial_guess, method='SLSQP', bounds=bounds,
                    constraints=constraints, options={'ftol': 1e-6, 'disp': False}
                )

                if not res.success:
                    raise ValueError("SciPy Optimization failed")

                w1 = res.x
                if i > 0 and np.allclose(w0, w1, atol=1e-4):
                    w0 = w1
                    break
                w0 = w1

            return w0 / np.sum(w0)

        except Exception as e:
            current_c -= 0.1
            if current_c < 0:
                warnings.warn("ESR c 降至 0 以下仍未求解成功，返回等权重")
                return np.ones(n_assets) / n_assets


def optimize_max_cr_rssd(returns, idx_data, rf_rate, dataset_name, params_dict):
    c, tau, t = _get_rssd_params(params_dict, dataset_name, 'max_cr_rssd')
    returns = np.asarray(returns)
    idx_data = np.asarray(idx_data).flatten()

    mu = np.mean(returns, axis=0)
    m, num_assets = returns.shape

    def prob_builder(sum_phi, sum_y, current_c):
        y = cp.Variable(num_assets)
        eta = cp.Variable()

        xi, dd, dd_constraints = _get_drawdown_vars(returns, y, m)

        objective = cp.Maximize(mu @ y - rf_rate * eta)
        constraints = [
                          cp.sum(y) == eta,
                          y >= 0,
                          eta >= 1e-8,
                          y <= paras.MAX_WEIGHT * eta,
                          dd <= 1
                      ] + dd_constraints

        if len(sum_phi) > 0:
            sum_phi_mat = np.array(sum_phi)
            sum_y_arr = np.array(sum_y)
            rhs = sum_y_arr + current_c * np.abs(sum_y_arr)
            constraints.append(sum_phi_mat @ y >= rhs * eta)

        return cp.Problem(objective, constraints), y, eta

    return _solve_cvxpy_rssd(prob_builder, returns, idx_data, c, t, tau)


def optimize_max_mr_rssd(returns, idx_data, rf_rate, dataset_name, params_dict):
    c, tau, t = _get_rssd_params(params_dict, dataset_name, 'max_mr_rssd')
    returns = np.asarray(returns)
    idx_data = np.asarray(idx_data).flatten()

    mu = np.mean(returns, axis=0)
    m, num_assets = returns.shape

    def prob_builder(sum_phi, sum_y, current_c):
        y = cp.Variable(num_assets)
        eta = cp.Variable()

        xi, dd, dd_constraints = _get_drawdown_vars(returns, y, m)

        objective = cp.Maximize(mu @ y - rf_rate * eta)
        constraints = [
                          cp.sum(y) == eta,
                          y >= 0,
                          eta >= 1e-8,
                          y <= paras.MAX_WEIGHT * eta,
                          cp.sum_squares(dd) / m <= 1
                      ] + dd_constraints

        if len(sum_phi) > 0:
            sum_phi_mat = np.array(sum_phi)
            sum_y_arr = np.array(sum_y)
            rhs = sum_y_arr + current_c * np.abs(sum_y_arr)
            constraints.append(sum_phi_mat @ y >= rhs * eta)

        return cp.Problem(objective, constraints), y, eta

    return _solve_cvxpy_rssd(prob_builder, returns, idx_data, c, t, tau)


def optimize_max_pr_rssd(returns, idx_data, rf_rate, dataset_name, params_dict):
    c, tau, t = _get_rssd_params(params_dict, dataset_name, 'max_pr_rssd')
    returns = np.asarray(returns)
    idx_data = np.asarray(idx_data).flatten()

    mu = np.mean(returns, axis=0)
    m, num_assets = returns.shape

    def prob_builder(sum_phi, sum_y, current_c):
        y = cp.Variable(num_assets)
        eta = cp.Variable()

        xi, dd, dd_constraints = _get_drawdown_vars(returns, y, m)

        objective = cp.Maximize(mu @ y - rf_rate * eta)
        constraints = [
                          cp.sum(y) == eta,
                          y >= 0,
                          eta >= 1e-8,
                          y <= paras.MAX_WEIGHT * eta,
                          cp.sum(dd) / m <= 1
                      ] + dd_constraints

        if len(sum_phi) > 0:
            sum_phi_mat = np.array(sum_phi)
            sum_y_arr = np.array(sum_y)
            rhs = sum_y_arr + current_c * np.abs(sum_y_arr)
            constraints.append(sum_phi_mat @ y >= rhs * eta)

        return cp.Problem(objective, constraints), y, eta

    return _solve_cvxpy_rssd(prob_builder, returns, idx_data, c, t, tau)


def optimize_max_cpr_rssd(returns, idx_data, rf_rate, dataset_name, params_dict, theta=0.95):
    c, tau, t = _get_rssd_params(params_dict, dataset_name, 'max_cpr_rssd')
    returns = np.asarray(returns)
    idx_data = np.asarray(idx_data).flatten()

    mu = np.mean(returns, axis=0)
    m, num_assets = returns.shape

    def prob_builder(sum_phi, sum_y, current_c):
        y = cp.Variable(num_assets)
        eta = cp.Variable()
        rho = cp.Variable()

        xi, dd, dd_constraints = _get_drawdown_vars(returns, y, m)

        objective = cp.Maximize(mu @ y - rf_rate * eta)
        constraints = [
                          cp.sum(y) == eta,
                          y >= 0,
                          eta >= 1e-8,
                          y <= paras.MAX_WEIGHT * eta,
                          rho + cp.sum(cp.pos(dd - rho)) / (m * (1 - theta)) <= 1
                      ] + dd_constraints

        if len(sum_phi) > 0:
            sum_phi_mat = np.array(sum_phi)
            sum_y_arr = np.array(sum_y)
            rhs = sum_y_arr + current_c * np.abs(sum_y_arr)
            constraints.append(sum_phi_mat @ y >= rhs * eta)

        return cp.Problem(objective, constraints), y, eta

    return _solve_cvxpy_rssd(prob_builder, returns, idx_data, c, t, tau)