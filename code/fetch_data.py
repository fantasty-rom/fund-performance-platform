"""
获取真实基金数据并保存到data/raw目录
"""
import os
import sys
import time
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import akshare as ak


# 选取的基金池（各类型代表性基金）
FUND_POOL = {
    '股票型': [
        ('110022', '易方达消费行业'),
        ('161725', '招商中证白酒'),
        ('000001', '华夏成长'),
    ],
    '混合型': [
        ('005827', '易方达蓝筹精选'),
        ('519066', '汇添富蓝筹稳健'),
        ('163406', '兴全合润'),
    ],
    '债券型': [
        ('110007', '易方达稳健收益A'),
        ('000914', '中加纯债'),
        ('000216', '华安纯债'),
    ],
}

# 基准指数
BENCHMARK = ('000300', '沪深300')


def fetch_fund_nav(fund_code, fund_name, start_date='2019-01-01'):
    """获取单只基金历史净值"""
    try:
        df = ak.fund_open_fund_info_em(symbol=fund_code, indicator="单位净值走势")
        df.columns = ['date', 'nav', 'change_pct']
        df['date'] = pd.to_datetime(df['date'])
        df = df[df['date'] >= start_date].sort_values('date').reset_index(drop=True)
        df['fund_code'] = fund_code
        df['fund_name'] = fund_name
        print(f"  {fund_name}({fund_code}): {len(df)} 条记录, {df['date'].min().strftime('%Y-%m-%d')} ~ {df['date'].max().strftime('%Y-%m-%d')}")
        return df
    except Exception as e:
        print(f"  {fund_name}({fund_code}) 获取失败: {e}")
        return None


def fetch_index_data(index_code, index_name, start_date='2019-01-01'):
    """获取指数历史数据"""
    try:
        df = ak.index_zh_a_hist(symbol=index_code, period="daily", start_date=start_date.replace('-', ''))
        df = df[['日期', '收盘']].copy()
        df.columns = ['date', 'nav']
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        df['index_code'] = index_code
        df['index_name'] = index_name
        print(f"  {index_name}({index_code}): {len(df)} 条记录")
        return df
    except Exception as e:
        print(f"  {index_name}({index_code}) 获取失败: {e}")
        return None


def main():
    print("=" * 50)
    print("开始获取基金数据...")
    print("=" * 50)
    
    all_funds = []
    
    for fund_type, funds in FUND_POOL.items():
        print(f"\n[{fund_type}]")
        for code, name in funds:
            df = fetch_fund_nav(code, name, config.START_DATE)
            if df is not None:
                df['fund_type'] = fund_type
                all_funds.append(df)
            time.sleep(1)  # 避免请求过快
    
    if all_funds:
        all_data = pd.concat(all_funds, ignore_index=True)
        save_path = os.path.join(config.RAW_DATA_DIR, 'fund_nav_data.csv')
        all_data.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f"\n基金净值数据已保存: {save_path}")
        print(f"共 {len(all_data)} 条记录, {all_data['fund_name'].nunique()} 只基金")
    
    # 获取基准指数
    print(f"\n[基准指数]")
    index_df = fetch_index_data(BENCHMARK[0], BENCHMARK[1], config.START_DATE)
    if index_df is not None:
        save_path = os.path.join(config.RAW_DATA_DIR, 'benchmark_300.csv')
        index_df.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f"基准指数数据已保存: {save_path}")
    
    print("\n" + "=" * 50)
    print("数据获取完成！")
    print("=" * 50)


if __name__ == '__main__':
    main()
