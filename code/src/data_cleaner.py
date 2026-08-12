"""
数据清洗与预处理模块
"""
import numpy as np
import pandas as pd


def clean_nav_data(df):
    """
    清洗基金净值数据
    
    - 处理缺失值
    - 计算日收益率
    - 统一日期格式
    """
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    
    # 去除净值为0或负的异常值
    df = df[df['nav'] > 0].reset_index(drop=True)
    
    # 计算日收益率
    df['daily_return'] = df['nav'].pct_change()
    
    # 计算累计收益率（以第一天为基准）
    df['cum_return'] = (1 + df['daily_return']).cumprod() - 1
    
    return df


def align_dates(*dfs, date_col='date'):
    """
    对齐多个序列的日期，取交集
    
    Parameters
    ----------
    dfs : pd.DataFrame
        每个DataFrame需包含date列和value列
    """
    if len(dfs) < 2:
        return dfs
    
    # 取日期交集
    common_dates = set(dfs[0][date_col])
    for df in dfs[1:]:
        common_dates = common_dates & set(df[date_col])
    
    common_dates = sorted(common_dates)
    
    aligned = []
    for df in dfs:
        aligned.append(df[df[date_col].isin(common_dates)].sort_values(date_col).reset_index(drop=True))
    
    return aligned


def calculate_returns(nav_series):
    """根据净值序列计算收益率序列"""
    return nav_series.pct_change().dropna()


def resample_returns(returns, freq='M'):
    """
    将日收益率转换为其他频率
    
    freq: 'W'周, 'M'月, 'Q'季, 'Y'年
    """
    return (1 + returns).resample(freq).prod() - 1


def remove_outliers(returns, method='iqr', threshold=3):
    """
    去除收益率异常值
    
    method: 'iqr' 或 'sigma'
    """
    if method == 'sigma':
        mean = returns.mean()
        std = returns.std()
        lower = mean - threshold * std
        upper = mean + threshold * std
    else:  # iqr
        q1 = returns.quantile(0.25)
        q3 = returns.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - threshold * iqr
        upper = q3 + threshold * iqr
    
    return returns[(returns >= lower) & (returns <= upper)]


def prepare_analysis_data(fund_nav, benchmark_nav):
    """
    准备绩效分析所需的数据
    
    Returns
    -------
    dict
        包含对齐后的基金收益率、基准收益率等
    """
    fund = clean_nav_data(fund_nav)
    benchmark = benchmark_nav.copy()
    benchmark.columns = ['date', 'nav']
    benchmark = clean_nav_data(benchmark)
    
    # 对齐日期
    fund_aligned, bench_aligned = align_dates(fund, benchmark)
    
    result = {
        'fund_returns': fund_aligned['daily_return'].dropna(),
        'benchmark_returns': bench_aligned['daily_return'].dropna(),
        'fund_nav': fund_aligned['nav'],
        'benchmark_nav': bench_aligned['nav'],
        'dates': fund_aligned['date'],
    }
    
    return result
