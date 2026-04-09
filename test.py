import yfinance as yf
import pandas as pd
import os


def download_and_save_data():
    # 1. 定义时间周期
    start_date = "2006-01-01"
    end_date = "2026-01-01"

    # 2. 定义标的：道琼斯工业平均指数(DJIA)目前的30只成分股 (可根据你的实际列表调整)
    djia_tickers = [
        'AAPL', 'AMGN', 'AXP', 'BA', 'CAT', 'CRM', 'CSCO', 'CVX', 'DIS', 'DOW',
        'GS', 'HD', 'HON', 'IBM', 'INTC', 'JNJ', 'JPM', 'KO', 'MCD', 'MMM',
        'MRK', 'MSFT', 'NKE', 'PG', 'TRV', 'UNH', 'V', 'VZ', 'WMT', 'AMZN'
    ]

    # 无风险利率：美国3个月期国债收益率 (13 Week Treasury Bill)
    rf_ticker = "^IRX"

    # 合并所有需要下载的标的
    all_tickers = djia_tickers + [rf_ticker]

    print(f"开始下载 {len(all_tickers)} 个标的的数据 (包含无风险利率 ^IRX)...")

    # 3. 批量下载数据 (threads=False 规避多线程底层报错)
    # auto_adjust=False 保证我们能拿到原始的 Close 和 Adj Close
    data = yf.download(all_tickers, start=start_date, end=end_date, threads=False)

    # 4. 提取我们需要的价格数据（通常金融建模使用复权收盘价 Adj Close）
    # 如果 yf 返回的是 MultiIndex 列，我们只取 'Adj Close'
    if 'Adj Close' in data.columns:
        price_df = data['Adj Close']
    else:
        price_df = data['Close']

    # 5. 数据清洗与处理
    # 将无风险利率的数据除以 100，将其从百分比转换为小数 (例如 5.0 变成 0.05)
    if rf_ticker in price_df.columns:
        price_df[rf_ticker] = price_df[rf_ticker] / 100.0
        # 重命名列名，让它更直观
        price_df.rename(columns={rf_ticker: 'Risk_Free_Rate'}, inplace=True)

    # 剔除全为空的行（周末或节假日）
    price_df.dropna(how='all', inplace=True)

    # 6. 保存到本地 CSV 文件
    output_file = "DJIA_with_RF_data.csv"
    price_df.to_csv(output_file)

    print(f"\n数据下载完成！已成功保存至本地文件: {os.path.abspath(output_file)}")
    print(price_df.head())


if __name__ == "__main__":
    download_and_save_data()