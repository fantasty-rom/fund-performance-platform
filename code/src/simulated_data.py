"""
模拟数据生成器
当无法获取真实数据时，生成模拟基金数据用于演示
"""
import numpy as np
import pandas as pd
import config


def generate_simulated_fund_data(n_funds=6, n_days=1260, start_date='2019-01-01', seed=42):
    """
    生成模拟基金净值数据
    
    Parameters
    ----------
    n_funds : int
        基金数量
    n_days : int
        交易日数量（默认5年约1260天）
    """
    np.random.seed(seed)
    
    # 生成日期
    dates = pd.bdate_range(start=start_date, periods=n_days)
    
    # 基金参数（不同风险收益特征）
    fund_params = [
        {'name': '成长先锋', 'mu': 0.0008, 'sigma': 0.018, 'type': '股票型'},
        {'name': '价值精选', 'mu': 0.0005, 'sigma': 0.012, 'type': '混合型'},
        {'name': '稳健配置', 'mu': 0.0004, 'sigma': 0.010, 'type': '混合型'},
        {'name': '量化对冲', 'mu': 0.0003, 'sigma': 0.006, 'type': '混合型'},
        {'name': '纯债增强', 'mu': 0.0002, 'sigma': 0.003, 'type': '债券型'},
        {'name': '可转债基', 'mu': 0.0005, 'sigma': 0.008, 'type': '债券型'},
    ]
    
    if n_funds > len(fund_params):
        # 扩展
        for i in range(n_funds - len(fund_params)):
            fund_params.append({
                'name': f'基金{i+7}',
                'mu': np.random.uniform(0.0002, 0.0008),
                'sigma': np.random.uniform(0.005, 0.02),
                'type': '混合型',
            })
    
    # 生成市场基准（沪深300模拟）
    market_returns = np.random.normal(0.0003, 0.015, n_days)
    market_nav = (1 + pd.Series(market_returns, index=dates)).cumprod()
    
    funds = {}
    all_data = []
    
    for i, params in enumerate(fund_params[:n_funds]):
        # 加入市场因子，使基金与基准有一定相关性
        beta = np.random.uniform(0.3, 0.9)
        idio_returns = np.random.normal(params['mu'], params['sigma'], n_days)
        fund_returns = beta * market_returns + (1 - beta) * idio_returns
        
        # 加入一些极端行情
        crash_days = np.random.choice(n_days, size=5, replace=False)
        fund_returns[crash_days] -= np.random.uniform(0.03, 0.08, 5)
        
        nav = (1 + pd.Series(fund_returns, index=dates)).cumprod()
        
        funds[params['name']] = {
            'nav': nav,
            'returns': pd.Series(fund_returns, index=dates),
            'type': params['type'],
        }
        
        # 构建长格式数据
        df_temp = pd.DataFrame({
            'date': dates,
            'nav': nav.values,
            'daily_return': fund_returns,
            'fund_code': f'{i+1:06d}',
            'fund_name': params['name'],
            'fund_type': params['type'],
        })
        all_data.append(df_temp)
    
    all_df = pd.concat(all_data, ignore_index=True)
    
    return {
        'funds': funds,
        'market_nav': market_nav,
        'market_returns': pd.Series(market_returns, index=dates),
        'all_data': all_df,
        'dates': dates,
    }


def generate_simulated_holdings(fund_name, n_stocks=20, date=None):
    """
    生成模拟基金持仓数据（用于Brinson归因）
    """
    np.random.seed(hash(fund_name) % 2**31)
    
    industries = config.HOT_INDUSTRIES
    
    holdings = []
    for _ in range(n_stocks):
        industry = np.random.choice(industries)
        weight = np.random.uniform(0.01, 0.08)
        stock_return = np.random.uniform(-0.1, 0.2)
        holdings.append({
            'stock_code': f'{np.random.randint(600000, 604000)}',
            'stock_name': f'股票{np.random.randint(100, 999)}',
            'industry': industry,
            'weight': weight,
            'return': stock_return,
        })
    
    df = pd.DataFrame(holdings)
    df['weight'] = df['weight'] / df['weight'].sum()  # 归一化
    return df


def generate_simulated_benchmark_holdings():
    """生成模拟基准持仓（行业权重和收益）"""
    np.random.seed(123)
    
    industries = config.HOT_INDUSTRIES
    weights = np.random.dirichlet(np.ones(len(industries)))
    returns = np.random.uniform(-0.05, 0.15, len(industries))
    
    return pd.DataFrame({
        'industry': industries,
        'weight': weights,
        'return': returns,
    }).set_index('industry')


def generate_ff_factors(dates, seed=42):
    """
    生成模拟Fama-French因子数据
    """
    np.random.seed(seed)
    n = len(dates)
    
    factors = pd.DataFrame({
        'MKT': np.random.normal(0.0003, 0.012, n),
        'SMB': np.random.normal(0.0001, 0.008, n),
        'HML': np.random.normal(0.0001, 0.007, n),
        'RMW': np.random.normal(0.0002, 0.005, n),
        'CMA': np.random.normal(0.0001, 0.004, n),
        'MOM': np.random.normal(0.0002, 0.009, n),
    }, index=dates)
    
    return factors


if __name__ == '__main__':
    data = generate_simulated_fund_data()
    print(f"生成 {len(data['funds'])} 只基金，{len(data['dates'])} 个交易日")
    print(f"数据形状: {data['all_data'].shape}")
    print(data['all_data'].head())
