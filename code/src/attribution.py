"""
业绩归因模块
- Brinson模型：行业配置效应 + 选股效应 + 交互效应
- Campisi模型：债券归因（收入效应 + 价格效应）
"""
import numpy as np
import pandas as pd


def brinson_attribution(portfolio_weights, benchmark_weights, portfolio_returns, benchmark_returns):
    """
    Brinson-Fachler 业绩归因
    
    将超额收益分解为：
    - 配置效应（Allocation Effect）：行业配置偏离带来的收益
    - 选股效应（Selection Effect）：行业内选股能力
    - 交互效应（Interaction Effect）
    
    Parameters
    ----------
    portfolio_weights : pd.Series
        组合在各行业的权重，index为行业名
    benchmark_weights : pd.Series
        基准在各行业的权重
    portfolio_returns : pd.Series
        组合在各行业的收益率
    benchmark_returns : pd.Series
        基准在各行业的收益率
    
    Returns
    -------
    pd.DataFrame
        各行业的配置、选股、交互效应
    """
    # 对齐行业
    industries = portfolio_weights.index.union(benchmark_weights.index)
    
    pw = portfolio_weights.reindex(industries, fill_value=0)
    bw = benchmark_weights.reindex(industries, fill_value=0)
    pr = portfolio_returns.reindex(industries, fill_value=0)
    br = benchmark_returns.reindex(industries, fill_value=0)
    
    # 基准总收益
    bench_total_return = (bw * br).sum()
    
    # 配置效应 = (组合权重 - 基准权重) * (基准行业收益 - 基准总收益)
    allocation_effect = (pw - bw) * (br - bench_total_return)
    
    # 选股效应 = 基准权重 * (组合行业收益 - 基准行业收益)
    selection_effect = bw * (pr - br)
    
    # 交互效应 = (组合权重 - 基准权重) * (组合行业收益 - 基准行业收益)
    interaction_effect = (pw - bw) * (pr - br)
    
    # 超额收益
    excess_return = (pw * pr).sum() - (bw * br).sum()
    
    result = pd.DataFrame({
        '组合权重': pw,
        '基准权重': bw,
        '组合收益': pr,
        '基准收益': br,
        '配置效应': allocation_effect,
        '选股效应': selection_effect,
        '交互效应': interaction_effect,
    })
    
    # 添加汇总行
    total = pd.Series({
        '组合权重': pw.sum(),
        '基准权重': bw.sum(),
        '组合收益': (pw * pr).sum(),
        '基准收益': (bw * br).sum(),
        '配置效应': allocation_effect.sum(),
        '选股效应': selection_effect.sum(),
        '交互效应': interaction_effect.sum(),
    }, name='合计')
    
    result = pd.concat([result, total.to_frame().T])
    result.loc['合计', '超额收益'] = excess_return
    
    return result


def brinson_summary(portfolio_weights, benchmark_weights, portfolio_returns, benchmark_returns):
    """
    Brinson归因汇总（只返回三大效应合计）
    """
    result = brinson_attribution(
        portfolio_weights, benchmark_weights, 
        portfolio_returns, benchmark_returns
    )
    total = result.loc['合计']
    return {
        '配置效应': total['配置效应'],
        '选股效应': total['选股效应'],
        '交互效应': total['交互效应'],
        '超额收益': total['超额收益'],
    }


def campisi_attribution(portfolio_return, benchmark_return, 
                        portfolio_yield, benchmark_yield,
                        portfolio_duration, benchmark_duration,
                        treasury_change, spread_change):
    """
    Campisi 债券业绩归因模型
    
    将超额收益分解为：
    - 收入效应（Income Effect）：票息收入
    - 价格效应（Price Effect）：
      - 国债效应（Treasury Effect）：利率变动
      - 利差效应（Spread Effect）：信用利差变动
      - 选择效应（Selection Effect）：个券选择
    
    Parameters
    ----------
    portfolio_return : float
        组合收益率
    benchmark_return : float
        基准收益率
    portfolio_yield : float
        组合期初收益率
    benchmark_yield : float
        基准期初收益率
    portfolio_duration : float
        组合久期
    benchmark_duration : float
        基准久期
    treasury_change : float
        国债收益率变动（bp）
    spread_change : float
        信用利差变动（bp）
    
    Returns
    -------
    dict
    """
    # 收入效应
    income_effect = portfolio_yield - benchmark_yield
    
    # 价格效应
    # 国债效应 = -久期差 * 国债收益率变动
    treasury_effect = -(portfolio_duration - benchmark_duration) * treasury_change / 10000
    
    # 利差效应 = -基准久期 * 利差变动（假设组合与基准利差变动相同）
    spread_effect = -benchmark_duration * spread_change / 10000
    
    # 选择效应 = 总超额收益 - 收入效应 - 国债效应 - 利差效应
    total_excess = portfolio_return - benchmark_return
    selection_effect = total_excess - income_effect - treasury_effect - spread_effect
    
    return {
        '收入效应': income_effect,
        '国债效应': treasury_effect,
        '利差效应': spread_effect,
        '选择效应': selection_effect,
        '总超额收益': total_excess,
    }


def time_series_attribution(fund_returns, factor_returns):
    """
    基于时间序列的收益归因（因子模型）
    
    Parameters
    ----------
    fund_returns : pd.Series
        基金收益率
    factor_returns : pd.DataFrame
        因子收益率，每列一个因子
    
    Returns
    -------
    dict
        各因子贡献度
    """
    import statsmodels.api as sm
    
    # 对齐
    common_idx = fund_returns.index.intersection(factor_returns.index)
    y = fund_returns.loc[common_idx]
    X = factor_returns.loc[common_idx]
    X = sm.add_constant(X)
    
    model = sm.OLS(y, X).fit()
    
    # 因子贡献 = 因子暴露 * 因子收益均值
    contributions = {}
    for factor in factor_returns.columns:
        contributions[factor] = model.params[factor] * factor_returns[factor].mean() * 252
    
    contributions['Alpha'] = model.params['const'] * 252
    
    return {
        'contributions': contributions,
        'params': model.params,
        'r_squared': model.rsquared,
        'model': model,
    }
