Data_crawler.py
从yahoo finance 上 爬从06年到26年的每日日HLOCV数据
start_date = '2006-01-01'
end_date = '2025-12-31'

DJIA 指数及成分股 （https://en.wikipedia.org/wiki/Dow_Jones_Industrial_Average）
Nasdaq 100及成分股（成分股在wiki里面能找到，这里也有https://www.nasdaq.com/market-activity/quotes/nasdaq-ndx-index）
SP100及成分股 （https://en.wikipedia.org/wiki/S%26P_100）
HSI及成分股 （https://en.wikipedia.org/wiki/Hang_Seng_Index）
FTSE100及成分股（wiki 或 https://www.londonstockexchange.com/indices/ftse-100/constituents/table）
DAX及成分股 （wiki 或 https://live.deutsche-boerse.com/indices/dax?mic=XETR）

存在data_parquet文件夹里， 每个指数和对应的成分股存在一个文件里 每个文件存储如下信息：指数和股票编号及HLOCV数据
如果有成分股无法覆盖整个时间周期，就去掉这只股票

data_preprocess.py
读取刚刚下载的数据，处理成这样的形式：每个指数分别一个向量，保存每周的简单收益率，对应每周的无风险收益率保存在一个向量中，对应6个指数的成分股的周简单收益率分别存在6个矩阵中，对应6个指数的成分股的周成交量分别存在6个矩阵中， 把这些向量和矩阵保存在本地txt文件

3.运行main 进行投资组合优化方法回测
