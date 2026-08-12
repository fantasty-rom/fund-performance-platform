"""
基金绩效指标计算模块
包含年化收益、夏普、索提诺、卡玛、最大回撤、胜率等经典指标
"""
import numpy as np
import pandas as pd
from scipy import stats
import config


def annualized_return(returns, periods=config.TRADING_DAYS_PER_YEAR):
    """年化收益率"""
    if len(returns) == 0:
        return np.nan
    cum_return = (1 + returns).prod()
    years = len(returns) / periods
    return cum_return ** (1 / years) - 1


def annualized_volatility(returns, periods=config.TRADING_DAYS_PER_YEAR):
    """年化波动率"""
    return returns.std() * np.sqrt(periods)


def sharpe_ratio(returns, risk_free=config.RISK_FREE_RATE, periods=config.TRADING_DAYS_PER_YEAR):
    """
    夏普比率
    (年化收益率 - 无风险利率) / 年化波动率
    """
    ann_ret = annualized_return(returns, periods)
    ann_vol = annualized_volatility(returns, periods)
    if ann_vol == 0:
        return np.nan
    return (ann_ret - risk_free) / ann_vol


def sortino_ratio(returns, risk_free=config.RISK_FREE_RATE, periods=config.TRADING_DAYS_PER_YEAR):
    """
    索提诺比率
    只考虑下行波动率
    """
    ann_ret = annualized_return(returns, periods)
    downside = returns[returns < 0]
    if len(downside) == 0:
        return np.nan
    downside_vol = downside.std() * np.sqrt(periods)
    if downside_vol == 0:
        return np.nan
    return (ann_ret - risk_free) / downside_vol


def calmar_ratio(returns, periods=config.TRADING_DAYS_PER_YEAR):
    """
    卡玛比率
    年化收益率 / 最大回撤
    """
    ann_ret = annualized_return(returns, periods)
    max_dd = max_drawdown(returns)
    if max_dd == 0:
        return np.nan
    return ann_ret / abs(max_dd)


def max_drawdown(returns):
    """
    最大回撤
    返回最大回撤值（负数）
    """
    cum = (1 + returns).cumprod()
    peak = cum.expanding().max()
    drawdown = (cum - peak) / peak
    return drawdown.min()


def drawdown_series(returns):
    """回撤序列"""
    cum = (1 + returns).cumprod()
    peak = cum.expanding().max()
    return (cum - peak) / peak


def win_rate(returns):
    """胜率（正收益天数占比）"""
    if len(returns) == 0:
        return np.nan
    return (returns > 0).sum() / len(returns)


def profit_loss_ratio(returns):
    """盈亏比"""
    gains = returns[returns > 0]
    losses = returns[returns < 0]
    if len(losses) == 0 or losses.mean() == 0:
        return np.nan
    return gains.mean() / abs(losses.mean())


def tracking_error(fund_returns, benchmark_returns, periods=config.TRADING_DAYS_PER_YEAR):
    """跟踪误差"""
    diff = fund_returns - benchmark_returns
    return diff.std() * np.sqrt(periods)


def information_ratio(fund_returns, benchmark_returns, periods=config.TRADING_DAYS_PER_YEAR):
    """
    信息比率
    超额收益 / 跟踪误差
    """
    excess = fund_returns - benchmark_returns
    te = tracking_error(fund_returns, benchmark_returns, periods)
    if te == 0:
        return np.nan
    return excess.mean() * periods / te


def alpha_beta(fund_returns, benchmark_returns, risk_free=config.RISK_FREE_RATE, periods=config.TRADING_DAYS_PER_YEAR):
    """
    Jensen's Alpha 和 Beta
    使用CAPM模型回归
    """
    # 超额收益
    fund_excess = fund_returns - risk_free / periods
    bench_excess = benchmark_returns - risk_free / periods
    
    # 线性回归
    slope, intercept, r_value, p_value, std_err = stats.linregress(bench_excess, fund_excess)
    
    alpha = intercept * periods  # 年化alpha
    beta = slope
    
    return {
        'alpha': alpha,
        'beta': beta,
        'r_squared': r_value ** 2,
        'alpha_pvalue': p_value,
    }


def treynor_ratio(fund_returns, benchmark_returns, risk_free=config.RISK_FREE_RATE, periods=config.TRADING_DAYS_PER_YEAR):
    """
    特雷诺比率
    (年化收益 - 无风险) / Beta
    """
    ab = alpha_beta(fund_returns, benchmark_returns, risk_free, periods)
    beta = ab['beta']
    if beta == 0:
        return np.nan
    ann_ret = annualized_return(fund_returns, periods)
    return (ann_ret - risk_free) / beta


def all_metrics(fund_returns, benchmark_returns=None, risk_free=config.RISK_FREE_RATE):
    """
    计算所有绩效指标
    
    Returns
    -------
    pd.Series
    """
    metrics = {}
    
    # 收益类
    metrics['年化收益率'] = annualized_return(fund_returns)
    metrics['累计收益率'] = (1 + fund_returns).prod() - 1
    
    # 风险类
    metrics['年化波动率'] = annualized_volatility(fund_returns)
    metrics['最大回撤'] = max_drawdown(fund_returns)
    
    # 风险调整收益
    metrics['夏普比率'] = sharpe_ratio(fund_returns, risk_free)
    metrics['索提诺比率'] = sortino_ratio(fund_returns, risk_free)
    metrics['卡玛比率'] = calmar_ratio(fund_returns)
    
    # 胜率
    metrics['胜率'] = win_rate(fund_returns)
    metrics['盈亏比'] = profit_loss_ratio(fund_returns)
    
    # 基准相关
    if benchmark_returns is not None:
        # 对齐
        common_idx = fund_returns.index.intersection(benchmark_returns.index)
        fund_aligned = fund_returns.loc[common_idx]
        bench_aligned = benchmark_returns.loc[common_idx]
        
        metrics['跟踪误差'] = tracking_error(fund_aligned, bench_aligned)
        metrics['信息比率'] = information_ratio(fund_aligned, bench_aligned)
        metrics['特雷诺比率'] = treynor_ratio(fund_aligned, bench_aligned, risk_free)
        
        ab = alpha_beta(fund_aligned, bench_aligned, risk_free)
        metrics['Alpha'] = ab['alpha']
        metrics['Beta'] = ab['beta']
        metrics['R²'] = ab['r_squared']
    
    return pd.Series(metrics)


def compare_funds(returns_dict, benchmark_returns=None):
    """
    多只基金绩效对比
    
    Parameters
    ----------
    returns_dict : dict
        {基金名称: 收益率Series}
    """
    results = {}
    for name, returns in returns_dict.items():
        results[name] = all_metrics(returns, benchmark_returns)
    return pd.DataFrame(results).T
