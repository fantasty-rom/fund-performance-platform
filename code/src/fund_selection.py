"""
基金筛选与组合构建模块
基于FOF思路，通过多指标打分筛选基金并构建组合
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import config


def fund_scoring(metrics_df, weights=None):
    """
    多指标基金打分
    
    Parameters
    ----------
    metrics_df : pd.DataFrame
        基金绩效指标，index为基金名称
    weights : dict
        各指标权重，如 {'夏普比率': 0.3, '最大回撤': 0.2, ...}
        若为None则使用默认权重
    
    Returns
    -------
    pd.DataFrame
        包含各基金得分和排名
    """
    if weights is None:
        # 默认权重：收益类40%，风险调整收益30%，风险类20%，胜率10%
        weights = {
            '年化收益率': 0.15,
            '夏普比率': 0.20,
            '索提诺比率': 0.10,
            '卡玛比率': 0.10,
            '最大回撤': 0.15,  # 负向指标
            '年化波动率': 0.10,  # 负向指标
            '胜率': 0.10,
            'Alpha': 0.10,
        }
    
    # 只保留存在的指标
    available_weights = {k: v for k, v in weights.items() if k in metrics_df.columns}
    total_weight = sum(available_weights.values())
    available_weights = {k: v/total_weight for k, v in available_weights.items()}
    
    # 标准化（z-score）
    scores = pd.DataFrame(index=metrics_df.index)
    
    for metric, weight in available_weights.items():
        values = metrics_df[metric].copy()
        
        # 负向指标（越大越差）
        if metric in ['最大回撤', '年化波动率']:
            values = -values
        
        # z-score标准化
        mean = values.mean()
        std = values.std()
        if std > 0:
            normalized = (values - mean) / std
        else:
            normalized = values * 0
        
        scores[metric] = normalized * weight
    
    # 综合得分
    scores['综合得分'] = scores.sum(axis=1)
    scores['排名'] = scores['综合得分'].rank(ascending=False)
    
    return scores.sort_values('综合得分', ascending=False)


def select_top_funds(metrics_df, n=5, weights=None):
    """
    筛选得分最高的前n只基金
    """
    scores = fund_scoring(metrics_df, weights)
    return scores.head(n)


def equal_weight_portfolio(fund_returns_dict):
    """
    等权组合
    
    Parameters
    ----------
    fund_returns_dict : dict
        {基金名称: 收益率Series}
    """
    df = pd.DataFrame(fund_returns_dict)
    df = df.dropna()
    n = len(df.columns)
    portfolio = df.sum(axis=1) / n
    return portfolio


def risk_parity_portfolio(fund_returns_dict):
    """
    风险平价组合（Risk Parity）
    
    使每个资产对组合风险的贡献相等
    """
    df = pd.DataFrame(fund_returns_dict).dropna()
    n = len(df.columns)
    
    cov = df.cov().values
    
    def risk_contribution(weights):
        portfolio_var = weights @ cov @ weights
        marginal_contrib = cov @ weights
        risk_contrib = weights * marginal_contrib / np.sqrt(portfolio_var)
        return risk_contrib
    
    def objective(weights):
        rc = risk_contribution(weights)
        target = np.mean(rc)
        return np.sum((rc - target) ** 2)
    
    # 约束：权重和为1，权重非负
    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    bounds = [(0, 1)] * n
    x0 = np.ones(n) / n
    
    result = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=constraints)
    
    weights = pd.Series(result.x, index=df.columns, name='风险平价权重')
    portfolio = (df * weights).sum(axis=1)
    
    return portfolio, weights


def minimum_variance_portfolio(fund_returns_dict):
    """
    最小方差组合
    """
    df = pd.DataFrame(fund_returns_dict).dropna()
    n = len(df.columns)
    cov = df.cov().values
    
    def objective(weights):
        return weights @ cov @ weights
    
    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    bounds = [(0, 1)] * n
    x0 = np.ones(n) / n
    
    result = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=constraints)
    
    weights = pd.Series(result.x, index=df.columns, name='最小方差权重')
    portfolio = (df * weights).sum(axis=1)
    
    return portfolio, weights


def max_sharpe_portfolio(fund_returns_dict, risk_free=config.RISK_FREE_RATE):
    """
    最大夏普比率组合
    """
    df = pd.DataFrame(fund_returns_dict).dropna()
    n = len(df.columns)
    periods = config.TRADING_DAYS_PER_YEAR
    
    mean_returns = df.mean().values * periods
    cov = df.cov().values * periods
    
    def neg_sharpe(weights):
        port_return = weights @ mean_returns
        port_vol = np.sqrt(weights @ cov @ weights)
        return -(port_return - risk_free) / port_vol
    
    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    bounds = [(0, 1)] * n
    x0 = np.ones(n) / n
    
    result = minimize(neg_sharpe, x0, method='SLSQP', bounds=bounds, constraints=constraints)
    
    weights = pd.Series(result.x, index=df.columns, name='最大夏普权重')
    portfolio = (df * weights).sum(axis=1)
    
    return portfolio, weights


def build_fof_portfolio(fund_returns_dict, method='equal_weight'):
    """
    构建FOF组合
    
    Parameters
    ----------
    method : str
        'equal_weight' 等权
        'risk_parity' 风险平价
        'min_variance' 最小方差
        'max_sharpe' 最大夏普
    """
    if method == 'equal_weight':
        return equal_weight_portfolio(fund_returns_dict), None
    elif method == 'risk_parity':
        return risk_parity_portfolio(fund_returns_dict)
    elif method == 'min_variance':
        return minimum_variance_portfolio(fund_returns_dict)
    elif method == 'max_sharpe':
        return max_sharpe_portfolio(fund_returns_dict)
    else:
        raise ValueError(f"未知的组合构建方法: {method}")


def portfolio_performance(portfolio_returns, benchmark_returns=None):
    """
    组合绩效评价
    """
    from src.performance import all_metrics
    return all_metrics(portfolio_returns, benchmark_returns)
