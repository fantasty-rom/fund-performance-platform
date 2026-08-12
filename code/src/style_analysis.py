"""
风格归因模块
- Fama-French 三因子模型
- Fama-French 五因子模型
- Carhart 四因子模型（加入动量）
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import config


def fama_french_3factor(fund_returns, mkt_returns, smb_returns, hml_returns, 
                        risk_free=config.RISK_FREE_RATE):
    """
    Fama-French 三因子模型
    
    Ri - Rf = α + β1*(Rm - Rf) + β2*SMB + β3*HML + ε
    
    Parameters
    ----------
    fund_returns : pd.Series
        基金日收益率
    mkt_returns : pd.Series
        市场收益率
    smb_returns : pd.Series
        规模因子（小市值 - 大市值）
    hml_returns : pd.Series
        价值因子（高账面市值比 - 低账面市值比）
    
    Returns
    -------
    dict
    """
    periods = config.TRADING_DAYS_PER_YEAR
    rf_daily = risk_free / periods
    
    # 超额收益
    fund_excess = fund_returns - rf_daily
    mkt_excess = mkt_returns - rf_daily
    
    # 对齐
    df = pd.concat([fund_excess, mkt_excess, smb_returns, hml_returns], axis=1).dropna()
    df.columns = ['fund', 'MKT', 'SMB', 'HML']
    
    y = df['fund']
    X = sm.add_constant(df[['MKT', 'SMB', 'HML']])
    
    model = sm.OLS(y, X).fit()
    
    return {
        'alpha': model.params['const'] * periods,
        'alpha_pvalue': model.pvalues['const'],
        'beta_mkt': model.params['MKT'],
        'beta_smb': model.params['SMB'],
        'beta_hml': model.params['HML'],
        'r_squared': model.rsquared,
        'adj_r_squared': model.rsquared_adj,
        'model': model,
    }


def fama_french_5factor(fund_returns, mkt_returns, smb_returns, hml_returns,
                        rmw_returns, cma_returns, risk_free=config.RISK_FREE_RATE):
    """
    Fama-French 五因子模型
    
    Ri - Rf = α + β1*MKT + β2*SMB + β3*HML + β4*RMW + β5*CMA + ε
    
    RMW: 盈利能力因子（高盈利 - 低盈利）
    CMA: 投资风格因子（保守投资 - 激进投资）
    """
    periods = config.TRADING_DAYS_PER_YEAR
    rf_daily = risk_free / periods
    
    fund_excess = fund_returns - rf_daily
    mkt_excess = mkt_returns - rf_daily
    
    df = pd.concat([fund_excess, mkt_excess, smb_returns, hml_returns, 
                    rmw_returns, cma_returns], axis=1).dropna()
    df.columns = ['fund', 'MKT', 'SMB', 'HML', 'RMW', 'CMA']
    
    y = df['fund']
    X = sm.add_constant(df[['MKT', 'SMB', 'HML', 'RMW', 'CMA']])
    
    model = sm.OLS(y, X).fit()
    
    return {
        'alpha': model.params['const'] * periods,
        'alpha_pvalue': model.pvalues['const'],
        'beta_mkt': model.params['MKT'],
        'beta_smb': model.params['SMB'],
        'beta_hml': model.params['HML'],
        'beta_rmw': model.params['RMW'],
        'beta_cma': model.params['CMA'],
        'r_squared': model.rsquared,
        'adj_r_squared': model.rsquared_adj,
        'model': model,
    }


def carhart_4factor(fund_returns, mkt_returns, smb_returns, hml_returns, 
                    mom_returns, risk_free=config.RISK_FREE_RATE):
    """
    Carhart 四因子模型 = FF三因子 + 动量因子
    
    MOM: 动量因子（过去赢家 - 过去输家）
    """
    periods = config.TRADING_DAYS_PER_YEAR
    rf_daily = risk_free / periods
    
    fund_excess = fund_returns - rf_daily
    mkt_excess = mkt_returns - rf_daily
    
    df = pd.concat([fund_excess, mkt_excess, smb_returns, hml_returns, 
                    mom_returns], axis=1).dropna()
    df.columns = ['fund', 'MKT', 'SMB', 'HML', 'MOM']
    
    y = df['fund']
    X = sm.add_constant(df[['MKT', 'SMB', 'HML', 'MOM']])
    
    model = sm.OLS(y, X).fit()
    
    return {
        'alpha': model.params['const'] * periods,
        'alpha_pvalue': model.pvalues['const'],
        'beta_mkt': model.params['MKT'],
        'beta_smb': model.params['SMB'],
        'beta_hml': model.params['HML'],
        'beta_mom': model.params['MOM'],
        'r_squared': model.rsquared,
        'adj_r_squared': model.rsquared_adj,
        'model': model,
    }


def style_analysis_summary(fund_returns, factor_data, model='3factor'):
    """
    风格归因汇总
    
    Parameters
    ----------
    fund_returns : pd.Series
    factor_data : dict
        包含各因子收益率的字典
    model : str
        '3factor', '5factor', 'carhart'
    
    Returns
    -------
    pd.Series
    """
    if model == '3factor':
        result = fama_french_3factor(
            fund_returns, factor_data['MKT'], 
            factor_data['SMB'], factor_data['HML']
        )
        return pd.Series({
            'Alpha(年化)': result['alpha'],
            'Alpha p值': result['alpha_pvalue'],
            '市场β': result['beta_mkt'],
            '规模β(SMB)': result['beta_smb'],
            '价值β(HML)': result['beta_hml'],
            'R²': result['r_squared'],
        })
    
    elif model == '5factor':
        result = fama_french_5factor(
            fund_returns, factor_data['MKT'], factor_data['SMB'], 
            factor_data['HML'], factor_data['RMW'], factor_data['CMA']
        )
        return pd.Series({
            'Alpha(年化)': result['alpha'],
            'Alpha p值': result['alpha_pvalue'],
            '市场β': result['beta_mkt'],
            '规模β(SMB)': result['beta_smb'],
            '价值β(HML)': result['beta_hml'],
            '盈利β(RMW)': result['beta_rmw'],
            '投资β(CMA)': result['beta_cma'],
            'R²': result['r_squared'],
        })
    
    elif model == 'carhart':
        result = carhart_4factor(
            fund_returns, factor_data['MKT'], factor_data['SMB'], 
            factor_data['HML'], factor_data['MOM']
        )
        return pd.Series({
            'Alpha(年化)': result['alpha'],
            'Alpha p值': result['alpha_pvalue'],
            '市场β': result['beta_mkt'],
            '规模β(SMB)': result['beta_smb'],
            '价值β(HML)': result['beta_hml'],
            '动量β(MOM)': result['beta_mom'],
            'R²': result['r_squared'],
        })


def construct_ff_factors(stock_returns, market_cap, book_to_market=None, 
                         profitability=None, investment=None, momentum=None):
    """
    构建Fama-French因子（简化版）
    
    实际使用中建议直接获取现成的因子数据（如RESSET、CSMAR），
    这里提供构建逻辑供参考。
    """
    factors = {}
    
    # 市场因子
    factors['MKT'] = stock_returns.mean(axis=1)
    
    # SMB: 按市值分组，小市值组合收益 - 大市值组合收益
    median_mc = market_cap.median(axis=1)
    small = (market_cap <= median_mc)
    big = (market_cap > median_mc)
    factors['SMB'] = (
        stock_returns[small].mean(axis=1) - 
        stock_returns[big].mean(axis=1)
    )
    
    # HML: 按账面市值比分组
    if book_to_market is not None:
        median_btm = book_to_market.median(axis=1)
        high = (book_to_market >= median_btm)
        low = (book_to_market < median_btm)
        factors['HML'] = (
            stock_returns[high].mean(axis=1) - 
            stock_returns[low].mean(axis=1)
        )
    
    return pd.DataFrame(factors)
