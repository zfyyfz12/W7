import pandas as pd
import os

# 定义输入和输出文件夹
input_dir = 'data_parquet'
output_dir = 'data_txt'

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 指数名称与对应的基准代码映射
indices_dict = {
    'DJIA': '^DJI',
    'Nasdaq100': '^NDX',
    'SP100': '^OEX',
    'FTSE100': '^FTSE',
    'DAX': '^GDAXI',
    'HSI': '^HSI'
}

# ==========================================
# 1. 处理无风险收益率 (Risk-Free Rate)
# ==========================================
print("正在处理无风险收益率...")
rf_file = os.path.join(input_dir, "risk_free_rate.parquet")
if os.path.exists(rf_file):
    rf_df = pd.read_parquet(rf_file)
    rf_df.set_index('Date', inplace=True)

    # 重采样为周数据（取每周五的最后一个可用值）
    rf_weekly = rf_df.resample('W-FRI').last()

    # 雅虎财经的 ^IRX 是年化百分比（如 4.5 表示 4.5%）
    # 转换为每周的简单收益率（小数形式）： (年化值 / 100) / 52周
    rf_weekly_return = rf_weekly['RiskFreeRate_Pct'] / 100 / 52
    rf_weekly_return.dropna(inplace=True)

    # 保存为 TXT 向量 (带日期索引)
    rf_out_path = os.path.join(output_dir, "risk_free_weekly_return.txt")
    rf_weekly_return.to_csv(rf_out_path, sep='\t', header=['RF_Return'])
    print(f"  -> 已保存: {rf_out_path}")
else:
    print("未找到无风险收益率文件。")

# ==========================================
# 2. 处理各大指数及成分股
# ==========================================
for name, index_ticker in indices_dict.items():
    file_path = os.path.join(input_dir, f"{name}_data.parquet")
    if not os.path.exists(file_path):
        print(f"未找到 {name} 的数据文件，跳过。")
        continue

    print(f"\n正在处理 {name} ...")
    df = pd.read_parquet(file_path)

    # 将长表转换为宽表 (行是日期，列是股票代码)
    df_close = df.pivot(index='Date', columns='Ticker', values='Close')
    df_volume = df.pivot(index='Date', columns='Ticker', values='Volume')

    # 重采样为周数据
    # 收盘价：取每周最后一个交易日的值
    # 成交量：取每周的总和
    weekly_close = df_close.resample('W-FRI').last()
    weekly_volume = df_volume.resample('W-FRI').sum()

    # 计算周简单收益率： (P_t - P_{t-1}) / P_{t-1}
    weekly_returns = weekly_close.pct_change()

    # 剔除第一行（因为计算收益率后第一周是 NaN）
    weekly_returns.dropna(how='all', inplace=True)

    # 对齐成交量的日期（与收益率保持一致）
    weekly_volume = weekly_volume.loc[weekly_returns.index]

    # 分离指数自身和成分股
    if index_ticker in weekly_returns.columns:
        # 提取指数自身的收益率向量
        index_return_vector = weekly_returns[[index_ticker]].copy()

        # 提取成分股的收益率矩阵和成交量矩阵
        constituents_cols = [col for col in weekly_returns.columns if col != index_ticker]
        constituents_return_matrix = weekly_returns[constituents_cols]
        constituents_volume_matrix = weekly_volume[constituents_cols]

        # 保存指数收益率向量
        idx_ret_path = os.path.join(output_dir, f"{name}_index_return.txt")
        index_return_vector.to_csv(idx_ret_path, sep='\t')

        # 保存成分股收益率矩阵
        const_ret_path = os.path.join(output_dir, f"{name}_constituents_return.txt")
        constituents_return_matrix.to_csv(const_ret_path, sep='\t')

        # 保存成分股成交量矩阵
        const_vol_path = os.path.join(output_dir, f"{name}_constituents_volume.txt")
        constituents_volume_matrix.to_csv(const_vol_path, sep='\t')

        print(f"  -> 已保存 {name} 的指数收益率向量: {idx_ret_path}")
        print(f"  -> 已保存 {name} 的成分股收益率矩阵: {const_ret_path}")
        print(f"  -> 已保存 {name} 的成分股成交量矩阵: {const_vol_path}")
    else:
        print(f"  -> 警告: {name} 数据中未找到基准指数 {index_ticker}。")

print("\n所有数据处理并保存完毕！")