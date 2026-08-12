"""
基金数据获取模块
通过akshare获取基金净值、持仓、基准指数等数据
"""
import os
import time
import pandas as pd
import akshare as ak
from tqdm import tqdm
import config


def get_fund_nav(fund_code, start_date=None, end_date=None):
    """
    获取基金单位净值数据
    
    Parameters
    ----------
    fund_code : str
        基金代码，如 '000001'
    start_date : str
        开始日期 'YYYYMMDD'
    end_date : str
        结束日期 'YYYYMMDD'
    
    Returns
    -------
    pd.DataFrame
        包含日期、单位净值、累计净值
    """
    if start_date is None:
        start_date = config.START_DATE.replace('-', '')
    if end_date is None:
        end_date = config.END_DATE.replace('-', '')
    
    try:
        df = ak.fund_open_fund_info_em(
            symbol=fund_code, 
            indicator="单位净值走势"
        )
        df.columns = ['date', 'nav', 'change_pct']
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        df = df[(df['date'] >= start_date) & (df['date'] <= end_date)]
        return df
    except Exception as e:
        print(f"获取基金 {fund_code} 净值失败: {e}")
        return None


def get_fund_info(fund_code):
    """获取基金基本信息"""
    try:
        df = ak.fund_name_em()
        info = df[df['基金代码'] == fund_code]
        if len(info) > 0:
            return info.iloc[0].to_dict()
        return None
    except Exception as e:
        print(f"获取基金 {fund_code} 信息失败: {e}")
        return None


def get_index_data(index_code, start_date=None, end_date=None):
    """
    获取指数行情数据
    
    Parameters
    ----------
    index_code : str
        指数代码，如 '000300'（沪深300）
    """
    if start_date is None:
        start_date = config.START_DATE.replace('-', '')
    if end_date is None:
        end_date = config.END_DATE.replace('-', '')
    
    try:
        df = ak.index_zh_a_hist(
            symbol=index_code,
            period="daily",
            start_date=start_date,
            end_date=end_date
        )
        df = df[['日期', '收盘']].copy()
        df.columns = ['date', 'close']
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        return df
    except Exception as e:
        print(f"获取指数 {index_code} 数据失败: {e}")
        return None


def get_fund_portfolio(fund_code, year=None):
    """
    获取基金持仓数据（季度）
    
    Parameters
    ----------
    fund_code : str
        基金代码
    year : str
        年份，如 '2023'
    """
    try:
        if year:
            df = ak.fund_portfolio_hold_em(symbol=fund_code, date=year)
        else:
            df = ak.fund_portfolio_hold_em(symbol=fund_code)
        return df
    except Exception as e:
        print(f"获取基金 {fund_code} 持仓失败: {e}")
        return None


def get_stock_industry(symbol):
    """获取股票所属行业（申万一级）"""
    try:
        df = ak.stock_individual_info_em(symbol=symbol)
        industry_row = df[df['item'] == '行业']
        if len(industry_row) > 0:
            return industry_row.iloc[0]['value']
        return None
    except:
        return None


def batch_fetch_funds(fund_list, save_path=None):
    """
    批量获取基金净值数据
    
    Parameters
    ----------
    fund_list : list
        [(code, name), ...]
    save_path : str
        保存路径
    """
    all_data = {}
    
    for code, name in tqdm(fund_list, desc="获取基金数据"):
        df = get_fund_nav(code)
        if df is not None and len(df) > 0:
            df['fund_code'] = code
            df['fund_name'] = name
            all_data[code] = df
        time.sleep(0.5)  # 避免请求过快
    
    if all_data:
        result = pd.concat(all_data.values(), ignore_index=True)
        if save_path:
            result.to_csv(save_path, index=False, encoding='utf-8-sig')
            print(f"数据已保存至: {save_path}")
        return result
    
    return None


def fetch_benchmarks(save_path=None):
    """获取基准指数数据"""
    benchmarks = {}
    
    for name, code in config.BENCHMARKS.items():
        print(f"获取 {name} ({code})...")
        df = get_index_data(code)
        if df is not None:
            df['index_name'] = name
            df['index_code'] = code
            benchmarks[name] = df
        time.sleep(0.5)
    
    if benchmarks:
        result = pd.concat(benchmarks.values(), ignore_index=True)
        if save_path:
            result.to_csv(save_path, index=False, encoding='utf-8-sig')
        return result
    
    return None


if __name__ == '__main__':
    # 测试获取单只基金数据
    df = get_fund_nav('000001')
    if df is not None:
        print(df.head())
        print(f"共 {len(df)} 条记录")
