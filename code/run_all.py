"""
一键运行脚本
执行完整的基金绩效评价与归因分析流程，导出Excel报告和图表
"""
import os
import sys
import pandas as pd

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src.simulated_data import (
    generate_simulated_fund_data,
    generate_simulated_benchmark_holdings,
    generate_ff_factors,
)
from src.performance import all_metrics, compare_funds, drawdown_series
from src.attribution import brinson_attribution, brinson_summary
from src.style_analysis import style_analysis_summary
from src.manager_ability import manager_ability_summary, rolling_timing_ability
from src.fund_selection import fund_scoring, build_fof_portfolio, portfolio_performance
from src.visualization import (
    plot_nav_curve, plot_drawdown, plot_metrics_radar,
    plot_brinson_attribution, plot_factor_exposure,
    plot_correlation_heatmap, plot_portfolio_weights,
    save_figure,
)


def load_real_data(end_date='2026-04-30'):
    """从本地CSV加载真实基金数据，截止到指定日期"""
    fund_path = os.path.join(config.RAW_DATA_DIR, 'fund_nav_data.csv')
    bench_path = os.path.join(config.RAW_DATA_DIR, 'benchmark_300.csv')
    
    if not os.path.exists(fund_path):
        print(f"  错误: 找不到基金数据文件 {fund_path}")
        print("  请先运行 python fetch_data.py 获取数据")
        return None
    
    # 加载基金数据
    fund_df = pd.read_csv(fund_path)
    fund_df['date'] = pd.to_datetime(fund_df['date'])
    fund_df = fund_df[fund_df['date'] <= end_date]
    
    funds = {}
    for name, group in fund_df.groupby('fund_name'):
        group = group.sort_values('date').reset_index(drop=True)
        nav = group.set_index('date')['nav']
        returns = nav.pct_change().dropna()
        funds[name] = {
            'nav': nav,
            'returns': returns,
            'type': group['fund_type'].iloc[0] if 'fund_type' in group.columns else '未知',
        }
    
    # 加载基准
    if os.path.exists(bench_path):
        bench_df = pd.read_csv(bench_path)
        bench_df['date'] = pd.to_datetime(bench_df['date'])
        bench_df = bench_df[bench_df['date'] <= end_date]
        bench_nav = bench_df.set_index('date')['nav']
        market_returns = bench_nav.pct_change().dropna()
    else:
        print("  警告: 未找到基准数据，使用第一只基金作为参考")
        first_name = list(funds.keys())[0]
        market_returns = funds[first_name]['returns']
    
    # 对齐日期
    common_dates = market_returns.index
    for name in funds:
        common_dates = common_dates.intersection(funds[name]['returns'].index)
    
    market_returns = market_returns.loc[common_dates]
    for name in funds:
        funds[name]['returns'] = funds[name]['returns'].loc[common_dates]
        funds[name]['nav'] = funds[name]['nav'].loc[common_dates]
    
    dates = common_dates
    
    # 生成FF因子（模拟，实际可从CSMAR获取）
    from src.simulated_data import generate_ff_factors
    ff_factors = generate_ff_factors(dates)
    
    return {
        'funds': funds,
        'market_returns': market_returns,
        'dates': dates,
        'ff_factors': ff_factors,
    }


def run_analysis(use_simulated=False):
    """
    执行完整分析流程
    
    Parameters
    ----------
    use_simulated : bool
        是否使用模拟数据（True时不依赖网络和本地数据）
    """
    print("=" * 60)
    print("公募基金绩效评价与归因分析平台")
    print("=" * 60)
    
    # ============================================================
    # 1. 数据准备
    # ============================================================
    print("\n[1/7] 数据准备...")
    
    if use_simulated:
        print("  使用模拟数据")
        data = generate_simulated_fund_data(n_funds=6)
    else:
        print("  从本地CSV加载真实数据...")
        data = load_real_data()
        if data is None:
            print("  切换为模拟数据...")
            data = generate_simulated_fund_data(n_funds=6)
    
    funds = data['funds']
    market_returns = data['market_returns']
    dates = data['dates']
    ff_factors = data['ff_factors']
    
    # 整理收益率数据
    fund_returns_dict = {name: f['returns'] for name, f in funds.items()}
    fund_nav_dict = {name: f['nav'] for name, f in funds.items()}
    
    print(f"  基金数量: {len(funds)}")
    print(f"  时间区间: {dates[0].strftime('%Y-%m-%d')} ~ {dates[-1].strftime('%Y-%m-%d')}")
    
    # ============================================================
    # 2. 绩效指标计算
    # ============================================================
    print("\n[2/7] 计算绩效指标...")
    
    metrics_df = compare_funds(fund_returns_dict, market_returns)
    print("  绩效指标计算完成")
    print(metrics_df.round(4).to_string())
    
    # ============================================================
    # 3. 业绩归因（Brinson）
    # ============================================================
    print("\n[3/7] 业绩归因分析（Brinson）...")
    
    # 生成模拟持仓数据
    benchmark_holdings = generate_simulated_benchmark_holdings()
    
    brinson_results = {}
    for fund_name in funds.keys():
        from src.simulated_data import generate_simulated_holdings
        holdings = generate_simulated_holdings(fund_name)
        
        # 按行业汇总
        port_by_industry = holdings.groupby('industry').agg({
            'weight': 'sum',
            'return': lambda x: (x * holdings.loc[x.index, 'weight']).sum() / holdings.loc[x.index, 'weight'].sum()
        })
        
        # 对齐
        all_industries = port_by_industry.index.union(benchmark_holdings.index)
        port_weights = port_by_industry['weight'].reindex(all_industries, fill_value=0)
        port_returns = port_by_industry['return'].reindex(all_industries, fill_value=0)
        bench_weights = benchmark_holdings['weight'].reindex(all_industries, fill_value=0)
        bench_returns = benchmark_holdings['return'].reindex(all_industries, fill_value=0)
        
        brinson = brinson_attribution(port_weights, bench_weights, port_returns, bench_returns)
        brinson_results[fund_name] = brinson
    
    print("  Brinson归因完成")
    
    # ============================================================
    # 4. 风格归因（Fama-French）
    # ============================================================
    print("\n[4/7] 风格归因分析（Fama-French）...")
    
    style_results = {}
    for fund_name, returns in fund_returns_dict.items():
        factor_data = {
            'MKT': ff_factors['MKT'],
            'SMB': ff_factors['SMB'],
            'HML': ff_factors['HML'],
            'RMW': ff_factors['RMW'],
            'CMA': ff_factors['CMA'],
            'MOM': ff_factors['MOM'],
        }
        style_3f = style_analysis_summary(returns, factor_data, model='3factor')
        style_carhart = style_analysis_summary(returns, factor_data, model='carhart')
        style_results[fund_name] = {
            '三因子': style_3f,
            'Carhart四因子': style_carhart,
        }
    
    print("  风格归因完成")
    
    # ============================================================
    # 5. 基金经理能力分析
    # ============================================================
    print("\n[5/7] 基金经理能力分析...")
    
    manager_results = {}
    for fund_name, returns in fund_returns_dict.items():
        manager_results[fund_name] = manager_ability_summary(returns, market_returns)
    
    manager_df = pd.DataFrame(manager_results).T
    print("  基金经理能力分析完成")
    print(manager_df.round(4).to_string())
    
    # ============================================================
    # 6. 基金筛选与FOF组合构建
    # ============================================================
    print("\n[6/7] 基金筛选与FOF组合构建...")
    
    # 打分筛选
    scores = fund_scoring(metrics_df)
    top_funds = scores.head(3).index.tolist()
    print(f"  筛选出Top3基金: {top_funds}")
    
    # 构建FOF组合
    selected_returns = {name: fund_returns_dict[name] for name in top_funds}
    
    fof_results = {}
    for method in ['equal_weight', 'risk_parity', 'min_variance', 'max_sharpe']:
        portfolio, weights = build_fof_portfolio(selected_returns, method=method)
        perf = portfolio_performance(portfolio, market_returns)
        fof_results[method] = {
            'returns': portfolio,
            'weights': weights,
            'performance': perf,
        }
        print(f"  {method}组合 - 年化收益: {perf['年化收益率']:.2%}, 夏普: {perf['夏普比率']:.2f}")
    
    # ============================================================
    # 7. 可视化与结果导出
    # ============================================================
    print("\n[7/7] 生成图表与导出报告...")
    
    # 净值曲线
    nav_with_bench = fund_nav_dict.copy()
    nav_with_bench['沪深300(基准)'] = (1 + market_returns).cumprod()
    fig1 = plot_nav_curve(nav_with_bench, title="基金净值走势对比")
    save_figure(fig1, "nav_curve.png")
    
    # 回撤图
    fig2 = plot_drawdown(fund_returns_dict, title="基金回撤对比")
    save_figure(fig2, "drawdown.png")
    
    # 雷达图
    fig3 = plot_metrics_radar(metrics_df, title="基金绩效雷达图")
    save_figure(fig3, "radar.png")
    
    # Brinson归因（取第一只基金）
    first_fund = list(brinson_results.keys())[0]
    fig4 = plot_brinson_attribution(brinson_results[first_fund], 
                                     title=f"Brinson业绩归因 - {first_fund}")
    save_figure(fig4, "brinson_attribution.png")
    
    # 因子暴露
    factor_exposure = {}
    for fund_name in funds.keys():
        s = style_results[fund_name]['三因子']
        factor_exposure[fund_name] = {
            '市场β': s['市场β'],
            '规模β(SMB)': s['规模β(SMB)'],
            '价值β(HML)': s['价值β(HML)'],
        }
    fig5 = plot_factor_exposure(factor_exposure, title="Fama-French三因子暴露")
    save_figure(fig5, "factor_exposure.png")
    
    # 相关性热力图
    fig6 = plot_correlation_heatmap(fund_returns_dict, title="基金收益率相关性")
    save_figure(fig6, "correlation.png")
    
    # FOF组合权重
    if fof_results['max_sharpe']['weights'] is not None:
        weights_dict = fof_results['max_sharpe']['weights'].to_dict()
        fig7 = plot_portfolio_weights(weights_dict, title="最大夏普FOF组合权重")
        save_figure(fig7, "fof_weights.png")
    
    # 导出Excel报告
    excel_path = os.path.join(config.REPORTS_DIR, "基金绩效分析报告.xlsx")
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        metrics_df.to_excel(writer, sheet_name='绩效指标')
        scores.to_excel(writer, sheet_name='基金打分排名')
        manager_df.to_excel(writer, sheet_name='基金经理能力')
        
        # Brinson归因
        for fund_name, brinson in brinson_results.items():
            sheet_name = f'Brinson_{fund_name[:15]}'
            brinson.to_excel(writer, sheet_name=sheet_name)
        
        # 风格归因
        for fund_name in funds.keys():
            style_3f = style_results[fund_name]['三因子']
            style_carhart = style_results[fund_name]['Carhart四因子']
            sheet_name = f'风格_{fund_name[:15]}'
            pd.concat([style_3f, style_carhart], axis=1, keys=['三因子', 'Carhart']).to_excel(
                writer, sheet_name=sheet_name
            )
        
        # FOF组合绩效
        fof_perf = pd.DataFrame({
            method: res['performance'] for method, res in fof_results.items()
        })
        fof_perf.to_excel(writer, sheet_name='FOF组合绩效')
    
    print(f"  Excel报告已导出: {excel_path}")
    
    print("\n" + "=" * 60)
    print("分析完成！")
    print(f"图表保存在: {config.FIGURES_DIR}")
    print(f"报告保存在: {config.REPORTS_DIR}")
    print("=" * 60)
    
    return {
        'metrics': metrics_df,
        'scores': scores,
        'brinson': brinson_results,
        'style': style_results,
        'manager': manager_df,
        'fof': fof_results,
    }


if __name__ == '__main__':
    results = run_analysis(use_simulated=False)
