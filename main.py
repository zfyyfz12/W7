# ==========================================
# main.py - 主执行程序
# ==========================================
import os
import time
import numpy as np
import pandas as pd
import paras
from data_loader import load_index_variables
from backtest_engine import run_rolling_backtest
from evaluation import calculate_metrics


def run_single_backtest(target_index, method_name):
    """
    运行单个数据集和单一方法的组合优化与回测，并记录耗时
    """
    print(f"\n{'=' * 50}")
    print(f"=== 开始处理 | 数据集: {target_index} | 方法: {method_name} ===")
    print(f"{'=' * 50}")

    # 记录开始时间
    start_time = time.time()

    try:
        # 1. 加载数据 (使用传入的 target_index)
        (dates, tickers, vector_rf, vector_idx_ret,
         matrix_const_ret, matrix_const_vol) = load_index_variables(
            index_name=target_index,
            data_dir=paras.DATA_DIR
        )
        print("=== 数据加载成功 ===")

        # 提前构建权重文件的路径 (使用传入的 target_index 和 method_name)
        filename = f"weights_{target_index}_{method_name}.csv"

        # 确保权重保存目录存在
        if not os.path.exists(paras.WEIGHTS_DIR):
            os.makedirs(paras.WEIGHTS_DIR)
        filepath = os.path.join(paras.WEIGHTS_DIR, filename)

        # 2. 获取组合收益率
        T = len(dates)
        port_returns = np.full(T, np.nan)

        # 新增逻辑：如果方法名为 "index"，直接使用指数收益率
        if method_name.lower() == "index":
            print("\n=== 方法为 index，直接使用指数收益率作为组合收益率，跳过权重计算 ===")
            port_returns = vector_idx_ret
        else:
            # 检查是否已存在保存的投资组合，决定是读取还是重新优化
            if os.path.exists(filepath):
                print(f"\n=== 发现已保存的投资组合，直接读取: {filepath} ===")
                # 读取 CSV，第一列为 index (dates)
                df_weights = pd.read_csv(filepath, index_col=0)
                weights_matrix = df_weights.values

                # 使用读取的权重计算 Out-of-sample 期间的组合收益率
                for t in range(T):
                    # 如果当前行的权重不全为 NaN (即属于 out-of-sample 期间)
                    if not np.isnan(weights_matrix[t]).all():
                        port_returns[t] = np.dot(weights_matrix[t], matrix_const_ret[t])
            else:
                print("\n=== 未找到已保存的权重，开始投资组合优化与回测 ===")
                # 传入当前的 method_name
                weights_matrix, port_returns = run_rolling_backtest(
                    matrix_const_ret=matrix_const_ret,
                    vector_rf=vector_rf,
                    vector_idx_ret=vector_idx_ret,
                    dataset_name = target_index,
                    method=method_name
                )

                # 保存权重到文件
                if paras.SAVE_WEIGHTS:
                    print("\n=== 保存投资组合权重 ===")
                    # 构建 DataFrame，行索引为日期，列名为股票代码
                    df_weights = pd.DataFrame(weights_matrix, index=dates, columns=tickers)
                    df_weights.to_csv(filepath)
                    print(f"权重已保存至: {filepath}")
                    print("说明: In-sample 期间的权重显示为 NaN。")

        # 3. 计算评估指标
        print("\n=== 计算评估指标 ===")
        metrics = calculate_metrics(
            port_returns=port_returns,
            bench_returns=vector_idx_ret,
            rf_returns=vector_rf
        )

        # 记录结束时间并计算耗时
        end_time = time.time()
        elapsed_time = end_time - start_time

        # 4. 格式化单行输出并保存到 TXT (新增 Time 字段)
        # 假设 target_index 和 method_name 的最大长度分别为 10 和 15
        # 数值部分统一向右对齐，预留足够的宽度（例如 7 位字符宽度）

        result_line = (
            f"{target_index:<12} | "
            f"{method_name:<15} | "
            f"Ann_Ret: {metrics.get('Annualized Return', 0):>7.4f} | "
            f"Ann_Vol: {metrics.get('Annualized Volatility', 0):>7.4f} | "
            f"MaxDD: {metrics.get('Max Drawdown', 0):>7.4f} | "
            f"Alpha: {metrics.get('Annualized Alpha', 0):>7.4f} | "
            f"Beta: {metrics.get('Beta', 0):>7.4f} | "
            f"Sharpe: {metrics.get('Sharpe Ratio', 0):>7.4f} | "
            f"Sortino: {metrics.get('Sortino Ratio', 0):>7.4f} | "
            f"Omega: {metrics.get('Omega Ratio', 0):>7.4f} | "
            f"CSR: {metrics.get('Conditional Sharpe Ratio (CSR)', 0):>7.4f} | "
            f"ESR: {metrics.get('Entropic Sharpe Ratio (ESR)', 0):>7.4f} | "
            f"Calmar: {metrics.get('Calmar Ratio', 0):>7.4f} | "
            f"Martin: {metrics.get('Martin Ratio', 0):>7.4f} | "
            f"Pain: {metrics.get('Pain Ratio', 0):>7.4f} | "
            f"CPR: {metrics.get('Conditional Pain Ratio (CPR)', 0):>7.4f} | "
            f"Time: {elapsed_time:>6.2f}s"
        )

        print(f"\n--- {target_index} - {method_name} 策略最终表现 ---")
        print(result_line)

        # 追加保存到 txt 文件中
        results_txt_path = "evaluation_results.txt"
        with open(results_txt_path, "a", encoding="utf-8") as f:
            f.write(result_line + "\n")
        print(f"\n=== 评估结果已追加保存至: {results_txt_path} ===")

    except Exception as e:
        # 捕获异常但不要让整个程序崩溃，这样可以继续跑下一个组合
        end_time = time.time()
        elapsed_time = end_time - start_time
        error_msg = f"[错误] {target_index} - {method_name} 运行出错: {e} (耗时: {elapsed_time:.2f}s)"
        print(f"\n{error_msg}")

        # 将错误信息也记录到日志文件中，方便排查
        with open("evaluation_results.txt", "a", encoding="utf-8") as f:
            f.write(f"{target_index}, {method_name}, ERROR: {e}, Time: {elapsed_time:.2f}s\n")


if __name__ == "__main__":
    print("=== 批量回测程序启动 ===")

    # 记录整个批量任务的总开始时间
    total_start_time = time.time()

    # 从 paras.py 中获取定义好的列表
    indexes_to_run = getattr(paras, 'TARGET_INDEXES', [])
    methods_to_run = getattr(paras, 'METHODS', [])

    # 检查列表是否为空
    if not indexes_to_run or not methods_to_run:
        print("警告: 在 paras.py 中未找到 TARGET_INDEXES 或 METHODS 列表，或列表为空。")
    else:
        # 双重循环遍历所有组合
        for idx in indexes_to_run:
            for mtd in methods_to_run:
                run_single_backtest(target_index=idx, method_name=mtd)

    total_end_time = time.time()
    total_elapsed = total_end_time - total_start_time
    print(f"\n=== 所有组合批量回测执行完毕 | 总耗时: {total_elapsed:.2f} 秒 ===")