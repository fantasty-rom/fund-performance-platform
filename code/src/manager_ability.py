"""
基金经理能力分析模块
- 选股能力（Selectivity）
- 择时能力（Market Timing）
  - Treynor-Mazuy (TM) 模型
  - Henriksson-Merton (HM) 模型
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import config


def treynor_mazuy(fund_returns, benchmark_returns, risk_free=config.RISK_FREE_RATE):
    """
    Treynor-Mazuy (TM) 择时模型
    
    Ri - Rf = α + β*(Rm - Rf) + γ*(Rm - Rf)² + ε
    
    若γ显著为正，说明基金经理具有择时能力
    α代表选股能力
    
    Parameters
    ----------
    fund_returns : pd.Series
        基金收益率
    benchmark_returns : pd.Series
        基准收益率
    
    Returns
    -------
    dict
    """
    periods = config.TRADING_DAYS_PER_YEAR
    rf_daily = risk_free / periods
    
    fund_excess = fund_returns - rf_daily
    bench_excess = benchmark_returns - rf_daily
    
    # 对齐
    df = pd.concat([fund_excess, bench_excess], axis=1).dropna()
    df.columns = ['fund', 'bench']
    df['bench_sq'] = df['bench'] ** 2
    
    y = df['fund']
    X = sm.add_constant(df[['bench', 'bench_sq']])
    
    model = sm.OLS(y, X).fit()
    
    return {
        'alpha': model.params['const'] * periods,  # 选股能力
        'alpha_pvalue': model.pvalues['const'],
        'beta': model.params['bench'],
        'gamma': model.params['bench_sq'] * periods,  # 择时能力
        'gamma_pvalue': model.pvalues['bench_sq'],
        'r_squared': model.rsquared,
        'timing_ability': model.params['bench_sq'] > 0 and model.pvalues['bench_sq'] < 0.1,
        'model': model,
    }


def henriksson_merton(fund_returns, benchmark_returns, risk_free=config.RISK_FREE_RATE):
    """
    Henriksson-Merton (HM) 择时模型
    
    Ri - Rf = α + β*(Rm - Rf) + γ*max(Rm - Rf, 0) + ε
    
    若γ显著为正，说明基金经理具有择时能力
    """
    periods = config.TRADING_DAYS_PER_YEAR
    rf_daily = risk_free / periods
    
    fund_excess = fund_returns - rf_daily
    bench_excess = benchmark_returns - rf_daily
    
    df = pd.concat([fund_excess, bench_excess], axis=1).dropna()
    df.columns = ['fund', 'bench']
    df['bench_pos'] = np.maximum(df['bench'], 0)
    
    y = df['fund']
    X = sm.add_constant(df[['bench', 'bench_pos']])
    
    model = sm.OLS(y, X).fit()
    
    return {
        'alpha': model.params['const'] * periods,
        'alpha_pvalue': model.pvalues['const'],
        'beta': model.params['bench'],
        'gamma': model.params['bench_pos'] * periods,
        'gamma_pvalue': model.pvalues['bench_pos'],
        'r_squared': model.rsquared,
        'timing_ability': model.params['bench_pos'] > 0 and model.pvalues['bench_pos'] < 0.1,
        'model': model,
    }


def selectivity_ability(fund_returns, benchmark_returns, risk_free=config.RISK_FREE_RATE):
    """
    选股能力（基于CAPM的Jensen's Alpha）
    """
    periods = config.TRADING_DAYS_PER_YEAR
    rf_daily = risk_free / periods
    
    fund_excess = fund_returns - rf_daily
    bench_excess = benchmark_returns - rf_daily
    
    df = pd.concat([fund_excess, bench_excess], axis=1).dropna()
    df.columns = ['fund', 'bench']
    
    y = df['fund']
    X = sm.add_constant(df['bench'])
    
    model = sm.OLS(y, X).fit()
    
    return {
        'alpha': model.params['const'] * periods,
        'alpha_pvalue': model.pvalues['const'],
        'beta': model.params['bench'],
        'r_squared': model.rsquared,
        'model': model,
    }


def manager_ability_summary(fund_returns, benchmark_returns):
    """
    基金经理能力综合评价
    
    Returns
    -------
    pd.Series
    """
    # 选股能力
    sel = selectivity_ability(fund_returns, benchmark_returns)
    
    # TM择时
    tm = treynor_mazuy(fund_returns, benchmark_returns)
    
    # HM择时
    hm = henriksson_merton(fund_returns, benchmark_returns)
    
    return pd.Series({
        '选股Alpha(年化)': sel['alpha'],
        '选股Alpha p值': sel['alpha_pvalue'],
        'TM择时系数γ': tm['gamma'],
        'TM择时p值': tm['gamma_pvalue'],
        'TM是否有择时能力': tm['timing_ability'],
        'HM择时系数γ': hm['gamma'],
        'HM择时p值': hm['gamma_pvalue'],
        'HM是否有择时能力': hm['timing_ability'],
    })


def rolling_timing_ability(fund_returns, benchmark_returns, window=252):
    """
    滚动窗口择时能力分析
    
    Parameters
    ----------
    window : int
        滚动窗口大小（交易日）
    """
    results = []
    
    for i in range(window, len(fund_returns)):
        fund_window = fund_returns.iloc[i-window:i]
        bench_window = benchmark_returns.iloc[i-window:i]
        
        try:
            tm = treynor_mazuy(fund_window, bench_window)
            results.append({
                'date': fund_returns.index[i],
                'alpha': tm['alpha'],
                'gamma': tm['gamma'],
                'gamma_pvalue': tm['gamma_pvalue'],
            })
        except:
            continue
    
    return pd.DataFrame(results).set_index('date')
