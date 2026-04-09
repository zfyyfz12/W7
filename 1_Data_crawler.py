'''
当前爬取的是日数据
如果有成分股无法覆盖整个时间周期，就去掉这只股票
'''

import yfinance as yf
import pandas as pd
import os
import re

# 创建数据文件夹
data_dir = 'data_parquet'
if not os.path.exists(data_dir):
    os.makedirs(data_dir)

# 定义时间范围
start_date = '2006-01-01'
end_date = '2025-12-31'

# ==========================================
# 1. 整理成分股列表 (硬编码)
# ==========================================

djia_raw = ['AAPL', 'AMGN', 'AMZN', 'AXP', 'BA', 'CAT', 'CRM', 'CSCO', 'CVX', 'DIS', 'GS', 'HD', 'HON', 'IBM', 'JNJ',
            'JPM', 'KO', 'MCD', 'MMM', 'MRK', 'MSFT', 'NKE', 'NVDA', 'PG', 'SHW', 'TRV', 'UNH', 'V', 'VZ', 'WMT']

ndx_raw = """ADBE AMD ABNB ALNY GOOGL GOOG AMZN AEP AMGN ADI AAPL AMAT APP ARM ASML TEAM ADSK ADP AXON BKR BKNG AVGO CDNS CHTR CTAS CSCO CCEP CTSH CMCSA CEG CPRT CSGP COST CRWD CSX DDOG DXCM FANG DASH EA EXC FAST FER FTNT GEHC GILD HON IDXX INSM INTC INTU ISRG KDP KLAC KHC LRCX LIN MAR MRVL MELI META MCHP MU MSFT MSTR MDLZ MPWR MNST NFLX NVDA NXPI ORLY ODFL PCAR PLTR PANW PAYX PYPL PDD PEP QCOM REGN ROP ROST STX SHOP SBUX SNPS TMUS TTWO TSLA TXN TRI VRSK VRTX WMT WBD WDC WDAY XEL ZS"""

sp100_raw = """CMCSA DIS GOOG GOOGL META NFLX T TMUS VZ AMZN BKNG GM HD LOW MCD NKE SBUX TSLA CL COST KO MDLZ MO PEP PG PM WMT COP CVX XOM AXP BAC BK BLK BRK.B C COF GS JPM MA MS SCHW USB V WFC ABBV ABT AMGN BMY CVS DHR GILD ISRG JNJ LLY MDT MRK PFE TMO UNH BA CAT DE EMR FDX GD GE GEV HON LMT MMM RTX UBER UNP UPS AAPL ACN ADBE AMAT AMD AVGO CRM CSCO IBM INTC INTU LRCX MSFT MU NOW NVDA ORCL PLTR QCOM TXN LIN AMT SPG DUK NEE SO"""

ftse_raw = """NXT MKS EXPN SHEL BP. BT.A SBRY IMB REL CCEP CCH GAW PSON DGE TSCO VOD RKT IHG HLN MNDI RKT CRDA ABF SDR DCC BNZL LSEG INF CTEC TSCO SVT GSK AUTO IGG BBOX REL ALW LMP UU. SMT DPLM SPX LAND SMT HWDN ADM LGEN NG. AAF BLND FCIT IMI LLOY ITRK HSX KGF SMIN PCT SDLF SGE HSBA PSN IAG MNG WTB BKG NWG BATS HLMA RMV BARC SSE STAN RTO SN. BRBY AZN MRO WEIR JD. ICG BTRW BA. GLEN BAB PRU MTLN PSH RR. RIO ENT III BGEO STJ EDV AAL FRES SGRO ANTO AV."""

dax_raw = """ADS AIR ALV BAS BAYN BEI BMW BNR CBK CON 1COV DTG DTE DHL DBK DB1 EOAN FRE FME HNR1 HEI HEN3 IFX MRK MTX MBG MUV2 PAH3 PUM QIA RHM RWE SAP SRT3 ENR SHL SY1 VOW3 VNA ZAL"""

hsi_raw = """SEHK: 1 SEHK: 27 SEHK: 66 SEHK: 175 SEHK: 241 SEHK: 267 SEHK: 285 SEHK: 288 SEHK: 291 SEHK: 300 SEHK: 316 SEHK: 322 SEHK: 386 SEHK: 669 SEHK: 700 SEHK: 762 SEHK: 857 SEHK: 868 SEHK: 881 SEHK: 883 SEHK: 941 SEHK: 968 SEHK: 981 SEHK: 992 SEHK: 1024 SEHK: 1044 SEHK: 1088 SEHK: 1093 SEHK: 1099 SEHK: 1177 SEHK: 1211 SEHK: 1378 SEHK: 1810 SEHK: 1876 SEHK: 1928 SEHK: 1929 SEHK: 2015 SEHK: 2020 SEHK: 2057 SEHK: 2269 SEHK: 2313 SEHK: 2319 SEHK: 2331 SEHK: 2359 SEHK: 2382 SEHK: 2618 SEHK: 2899 SEHK: 3690 SEHK: 3692 SEHK: 6618 SEHK: 6690 SEHK: 6862 SEHK: 9618 SEHK: 9633 SEHK: 9888 SEHK: 9961 SEHK: 9988 SEHK: 9992 SEHK: 9999 SEHK: 5 SEHK: 388 SEHK: 939 SEHK: 1299 SEHK: 1398 SEHK: 2318 SEHK: 2388 SEHK: 2628 SEHK: 3968 SEHK: 3988 SEHK: 12 SEHK: 16 SEHK: 101 SEHK: 688 SEHK: 823 SEHK: 960 SEHK: 1109 SEHK: 1113 SEHK: 1209 SEHK: 1997 SEHK: 2 SEHK: 3 SEHK: 6 SEHK: 836 SEHK: 1038 SEHK: 2688"""

# ==========================================
# 2. 数据清洗与格式转换
# ==========================================

sp100_tickers = [t.replace('.', '-') for t in sp100_raw.split()]
ndx_tickers = [t.replace('.', '-') for t in ndx_raw.split()]
ftse_tickers = [t.rstrip('.').replace('.', '-') + '.L' for t in ftse_raw.split()]
dax_tickers = [t + '.DE' for t in dax_raw.split()]
hsi_tickers = [re.sub(r'\D', '', t).zfill(4) + '.HK' for t in hsi_raw.split('SEHK:') if t.strip()]

indices_dict = {
    'DJIA': {'index_ticker': '^DJI', 'constituents': djia_raw},
    'Nasdaq100': {'index_ticker': '^NDX', 'constituents': ndx_tickers},
    'SP100': {'index_ticker': '^OEX', 'constituents': sp100_tickers},
    'FTSE100': {'index_ticker': '^FTSE', 'constituents': ftse_tickers},
    'DAX': {'index_ticker': '^GDAXI', 'constituents': dax_tickers},
    'HSI': {'index_ticker': '^HSI', 'constituents': hsi_tickers}
}


# ==========================================
# 3. 下载无风险收益率
# ==========================================

def download_risk_free_rate():
    print("\n开始下载无风险收益率 (美国3个月期国债收益率 ^IRX) ...")
    rf_data = yf.download('^IRX', start=start_date, end=end_date, auto_adjust=False, progress=False)

    if not rf_data.empty:
        if isinstance(rf_data.columns, pd.MultiIndex):
            rf_data.columns = rf_data.columns.get_level_values(0)

        rf_data.index.name = 'Date'
        rf_data.reset_index(inplace=True)

        rf_df = rf_data[['Date', 'Close']].copy()
        rf_df.rename(columns={'Close': 'RiskFreeRate_Pct'}, inplace=True)

        rf_df.dropna(subset=['RiskFreeRate_Pct'], inplace=True)
        rf_df['Date'] = pd.to_datetime(rf_df['Date'])
        rf_df['RiskFreeRate_Pct'] = rf_df['RiskFreeRate_Pct'].astype('float32')

        file_path = os.path.join(data_dir, "risk_free_rate.parquet")
        rf_df.to_parquet(file_path, engine='pyarrow', index=False)
        print(f"无风险收益率数据已成功保存至 {file_path} (Parquet格式)")


# ==========================================
# 4. 下载并保存指数及成分股数据为 Parquet (含严格周期过滤)
# ==========================================

def download_and_save_parquet(name, index_ticker, constituents):
    print(f"\n开始处理 {name} ...")
    all_tickers = list(set([index_ticker] + constituents))
    print(f"正在批量下载 {len(all_tickers)} 个标的的数据 ({start_date} 至 {end_date})...")

    data = yf.download(all_tickers, start=start_date, end=end_date, group_by='ticker', auto_adjust=False, threads=True)

    df_list = []

    # 获取基准指数的起止时间，作为衡量其他股票是否完整的标准
    if index_ticker in data and not data[index_ticker]['Close'].isna().all():
        idx_data = data[index_ticker]['Close'].dropna()
        benchmark_start = idx_data.index.min()
        benchmark_end = idx_data.index.max()
    else:
        # 如果指数本身没下下来，就用设定的绝对时间
        benchmark_start = pd.to_datetime(start_date)
        benchmark_end = pd.to_datetime(end_date)

    print(f"[{name}] 基准周期: {benchmark_start.date()} 至 {benchmark_end.date()}")

    # 允许的误差天数（例如允许晚上市或早退市 15 天，以防节假日或短暂停牌）
    tolerance = pd.Timedelta(days=15)

    # 遍历解析数据
    for ticker in all_tickers:
        if ticker in data and not data[ticker].empty and not data[ticker]['Close'].isna().all():
            df_ticker = data[ticker].copy()
            valid_data = df_ticker['Close'].dropna()

            if valid_data.empty:
                continue

            ticker_start = valid_data.index.min()
            ticker_end = valid_data.index.max()

            # 核心过滤逻辑：检查是否覆盖整个周期
            if ticker_start > benchmark_start + tolerance or ticker_end < benchmark_end - tolerance:
                print(f"  -> 剔除 {ticker}: 数据周期不完整 ({ticker_start.date()} 至 {ticker_end.date()})")
                continue  # 跳过，不加入最终数据

            df_ticker['Ticker'] = ticker
            df_list.append(df_ticker[['Ticker', 'Open', 'High', 'Low', 'Close', 'Volume']])
        else:
            # yfinance 没下到数据的（通常也是因为早期没上市），直接忽略
            print(f"  -> 剔除 {ticker}: 无法获取该时间段数据")

    if not df_list:
        print(f"{name} 数据下载失败或所有股票均被剔除。")
        return

    # 合并并保存
    final_df = pd.concat(df_list)
    final_df.index.name = 'Date'
    final_df.reset_index(inplace=True)

    final_df.dropna(subset=['Open', 'High', 'Low', 'Close'], inplace=True)
    final_df['Date'] = pd.to_datetime(final_df['Date'])
    final_df['Ticker'] = final_df['Ticker'].astype('category')

    for col in ['Open', 'High', 'Low', 'Close']:
        final_df[col] = final_df[col].astype('float32')
    final_df['Volume'] = final_df['Volume'].astype('float64')

    file_path = os.path.join(data_dir, f"{name}_data.parquet")
    final_df.to_parquet(file_path, engine='pyarrow', index=False)

    # 统计最终保留了多少只股票
    retained_count = final_df['Ticker'].nunique()
    print(f"{name} 数据已成功保存至 {file_path} (保留 {retained_count} 个完整覆盖周期的标的)")


# 执行
download_risk_free_rate()
for name, info in indices_dict.items():
    download_and_save_parquet(name, info['index_ticker'], info['constituents'])

print("\n所有数据抓取和保存工作完成！")