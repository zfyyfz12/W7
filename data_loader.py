import pandas as pd
import os


def load_index_variables(index_name, data_dir='data_txt'):
    """
    读取指定指数的 txt 数据文件，并返回对齐后的向量和矩阵。

    参数:
        index_name (str): 指数名称，例如 'DJIA', 'Nasdaq100', 'SP100', 'FTSE100', 'DAX', 'HSI'
        data_dir (str): txt 数据文件所在的文件夹路径，默认为 'data_txt'

    返回:
        tuple: 包含以下 6 个元素的元组:
            - dates (DatetimeIndex): 对齐后的日期序列
            - tickers (list): 成分股代码列表
            - vector_rf (numpy.ndarray): 每周无风险收益率向量，形状 (N, 1)
            - vector_idx_ret (numpy.ndarray): 指数每周收益率向量，形状 (N, 1)
            - matrix_const_ret (numpy.ndarray): 成分股每周收益率矩阵，形状 (N, M)
            - matrix_const_vol (numpy.ndarray): 成分股每周成交量矩阵，形状 (N, M)
    """
    # 定义文件路径
    rf_file = os.path.join(data_dir, "risk_free_weekly_return.txt")
    idx_ret_file = os.path.join(data_dir, f"{index_name}_index_return.txt")
    const_ret_file = os.path.join(data_dir, f"{index_name}_constituents_return.txt")
    const_vol_file = os.path.join(data_dir, f"{index_name}_constituents_volume.txt")

    # 检查文件是否存在
    for file_path in [rf_file, idx_ret_file, const_ret_file, const_vol_file]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"找不到文件: {file_path}。请检查路径或确认数据已生成。")

    # 读取 txt 文件 (制表符分隔，第一列为日期索引)
    df_rf = pd.read_csv(rf_file, sep='\t', index_col=0, parse_dates=True)
    df_idx_ret = pd.read_csv(idx_ret_file, sep='\t', index_col=0, parse_dates=True)
    df_const_ret = pd.read_csv(const_ret_file, sep='\t', index_col=0, parse_dates=True)
    df_const_vol = pd.read_csv(const_vol_file, sep='\t', index_col=0, parse_dates=True)

    # 获取共同的日期索引，确保所有向量和矩阵在时间维度上严格对齐
    common_dates = df_rf.index.intersection(df_idx_ret.index).intersection(df_const_ret.index)

    # 按照共同日期截取数据
    df_rf = df_rf.loc[common_dates]
    df_idx_ret = df_idx_ret.loc[common_dates]
    df_const_ret = df_const_ret.loc[common_dates]
    df_const_vol = df_const_vol.loc[common_dates]

    # 提取底层变量
    dates = common_dates
    tickers = df_const_ret.columns.tolist()

    # 使用 .values 将 DataFrame 转换为纯 NumPy 数组 (矩阵/向量)
    vector_rf = df_rf.values
    vector_idx_ret = df_idx_ret.values
    matrix_const_ret = df_const_ret.values
    matrix_const_vol = df_const_vol.values

    return dates, tickers, vector_rf, vector_idx_ret, matrix_const_ret, matrix_const_vol