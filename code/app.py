"""
Streamlit 交互应用
基金绩效评价与归因分析平台
"""
import os
import sys
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src.simulated_data import generate_simulated_fund_data, generate_ff_factors
from src.performance import compare_funds, all_metrics, drawdown_series
from src.attribution import brinson_attribution
from src.style_analysis import style_analysis_summary
from src.manager_ability import manager_ability_summary
from src.fund_selection import fund_scoring, build_fof_portfolio
from src.visualization import (
    plot_nav_curve, plot_drawdown, plot_metrics_radar,
    plot_brinson_attribution, plot_factor_exposure,
    plot_correlation_heatmap, plot_portfolio_weights,
)


st.set_page_config(
    page_title="公募基金绩效评价与归因分析平台",
    page_icon="📊",
    layout="wide",
)

st.title("📊 公募基金绩效评价与归因分析平台")
st.markdown("---")

# 侧边栏
with st.sidebar:
    st.header("参数设置")
    n_funds = st.slider("基金数量", 3, 10, 6)
    use_simulated = st.checkbox("使用模拟数据", value=True)
    risk_free = st.number_input("无风险利率", 0.0, 0.1, 0.025, 0.005)
    st.markdown("---")
    st.caption("数据来源：akshare / 模拟数据")
    st.caption("技术栈：Python + statsmodels + plotly + Streamlit")


# 数据加载
@st.cache_data
def load_data(n_funds):
    data = generate_simulated_fund_data(n_funds=n_funds)
    ff_factors = generate_ff_factors(data['dates'])
    return data, ff_factors


data, ff_factors = load_data(n_funds)
funds = data['funds']
market_returns = data['market_returns']
fund_returns_dict = {name: f['returns'] for name, f in funds.items()}
fund_nav_dict = {name: f['nav'] for name, f in funds.items()}

# Tab导航
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 绩效概览", "📊 业绩归因", "🎯 风格归因", 
    "👤 基金经理能力", "🏆 基金筛选", "💼 FOF组合"
])

# ==================== Tab 1: 绩效概览 ====================
with tab1:
    st.subheader("基金绩效指标")
    
    metrics_df = compare_funds(fund_returns_dict, market_returns)
    
    # 格式化显示
    display_df = metrics_df.copy()
    for col in ['年化收益率', '累计收益率', '最大回撤', '年化波动率', 'Alpha']:
        if col in display_df.columns:
            display_df[col] = display_df[col].apply(lambda x: f"{x:.2%}" if pd.notna(x) else "-")
    for col in ['夏普比率', '索提诺比率', '卡玛比率', '信息比率', '特雷诺比率', 'Beta', 'R²', '胜率', '盈亏比', '跟踪误差']:
        if col in display_df.columns:
            display_df[col] = display_df[col].apply(lambda x: f"{x:.3f}" if pd.notna(x) else "-")
    
    st.dataframe(display_df, use_container_width=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_nav_curve(
            {**fund_nav_dict, '沪深300(基准)': (1 + market_returns).cumprod()},
            title="净值走势对比"
        ), use_container_width=True)
    with col2:
        st.plotly_chart(plot_drawdown(fund_returns_dict, title="回撤对比"), use_container_width=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_metrics_radar(metrics_df, title="绩效雷达图"), use_container_width=True)
    with col2:
        st.plotly_chart(plot_correlation_heatmap(fund_returns_dict, title="收益率相关性"), use_container_width=True)

# ==================== Tab 2: 业绩归因 ====================
with tab2:
    st.subheader("Brinson 业绩归因")
    
    selected_fund = st.selectbox("选择基金", list(funds.keys()), key="brinson_fund")
    
    from src.simulated_data import generate_simulated_holdings, generate_simulated_benchmark_holdings
    
    holdings = generate_simulated_holdings(selected_fund)
    benchmark_holdings = generate_simulated_benchmark_holdings()
    
    port_by_industry = holdings.groupby('industry').agg({
        'weight': 'sum',
        'return': lambda x: (x * holdings.loc[x.index, 'weight']).sum() / holdings.loc[x.index, 'weight'].sum()
    })
    
    all_industries = port_by_industry.index.union(benchmark_holdings.index)
    port_weights = port_by_industry['weight'].reindex(all_industries, fill_value=0)
    port_returns = port_by_industry['return'].reindex(all_industries, fill_value=0)
    bench_weights = benchmark_holdings['weight'].reindex(all_industries, fill_value=0)
    bench_returns = benchmark_holdings['return'].reindex(all_industries, fill_value=0)
    
    brinson = brinson_attribution(port_weights, bench_weights, port_returns, bench_returns)
    
    col1, col2 = st.columns([1, 1])
    with col1:
        st.plotly_chart(plot_brinson_attribution(brinson, title=f"Brinson归因 - {selected_fund}"), use_container_width=True)
    with col2:
        total = brinson.loc['合计']
        st.metric("配置效应", f"{total['配置效应']:.2%}")
        st.metric("选股效应", f"{total['选股效应']:.2%}")
        st.metric("交互效应", f"{total['交互效应']:.2%}")
        st.metric("超额收益", f"{total['超额收益']:.2%}")
    
    st.dataframe(brinson.style.format("{:.2%}", subset=['配置效应', '选股效应', '交互效应', '组合收益', '基准收益']), use_container_width=True)

# ==================== Tab 3: 风格归因 ====================
with tab3:
    st.subheader("Fama-French 风格归因")
    
    model_type = st.radio("选择模型", ["三因子", "Carhart四因子", "五因子"], horizontal=True)
    
    factor_data = {
        'MKT': ff_factors['MKT'],
        'SMB': ff_factors['SMB'],
        'HML': ff_factors['HML'],
        'RMW': ff_factors['RMW'],
        'CMA': ff_factors['CMA'],
        'MOM': ff_factors['MOM'],
    }
    
    style_results = {}
    for fund_name, returns in fund_returns_dict.items():
        if model_type == "三因子":
            style_results[fund_name] = style_analysis_summary(returns, factor_data, model='3factor')
        elif model_type == "Carhart四因子":
            style_results[fund_name] = style_analysis_summary(returns, factor_data, model='carhart')
        else:
            style_results[fund_name] = style_analysis_summary(returns, factor_data, model='5factor')
    
    style_df = pd.DataFrame(style_results).T
    
    # 因子暴露图
    factor_cols = [c for c in style_df.columns if 'β' in c]
    factor_exposure = style_df[factor_cols].to_dict('index')
    st.plotly_chart(plot_factor_exposure(factor_exposure, title=f"{model_type}因子暴露"), use_container_width=True)
    
    st.dataframe(style_df.style.format("{:.4f}", subset=style_df.columns), use_container_width=True)

# ==================== Tab 4: 基金经理能力 ====================
with tab4:
    st.subheader("基金经理选股与择时能力")
    
    manager_results = {}
    for fund_name, returns in fund_returns_dict.items():
        manager_results[fund_name] = manager_ability_summary(returns, market_returns)
    
    manager_df = pd.DataFrame(manager_results).T
    st.dataframe(manager_df, use_container_width=True)
    
    # 解读
    st.markdown("### 结果解读")
    st.markdown("""
    - **选股Alpha**：CAPM模型中的截距项，衡量基金经理超越基准的选股能力，显著为正说明有选股能力
    - **TM模型γ**：Treynor-Mazuy模型的二次项系数，显著为正说明有择时能力
    - **HM模型γ**：Henriksson-Merton模型的择时项系数，显著为正说明有择时能力
    - p值 < 0.1 表示在10%显著性水平下显著
    """)

# ==================== Tab 5: 基金筛选 ====================
with tab5:
    st.subheader("多指标基金打分筛选")
    
    n_select = st.slider("筛选基金数量", 2, 5, 3)
    
    scores = fund_scoring(metrics_df)
    top_funds = scores.head(n_select).index.tolist()
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.dataframe(scores, use_container_width=True)
    with col2:
        st.markdown("### 筛选结果")
        for i, fund in enumerate(top_funds, 1):
            st.success(f"{i}. {fund}")
    
    st.markdown("### 打分说明")
    st.markdown("""
    综合得分基于以下指标加权（z-score标准化后）：
    - 收益类：年化收益率（15%）
    - 风险调整收益：夏普比率（20%）、索提诺比率（10%）、卡玛比率（10%）、Alpha（10%）
    - 风险类：最大回撤（15%）、年化波动率（10%）
    - 胜率（10%）
    """)

# ==================== Tab 6: FOF组合 ====================
with tab6:
    st.subheader("FOF组合构建与回测")
    
    method = st.selectbox("组合构建方法", [
        "equal_weight（等权）",
        "risk_parity（风险平价）",
        "min_variance（最小方差）",
        "max_sharpe（最大夏普）",
    ])
    
    method_key = method.split("（")[0]
    
    selected_returns = {name: fund_returns_dict[name] for name in top_funds}
    portfolio, weights = build_fof_portfolio(selected_returns, method=method_key)
    perf = all_metrics(portfolio, market_returns)
    
    col1, col2 = st.columns(2)
    with col1:
        if weights is not None:
            st.plotly_chart(plot_portfolio_weights(weights.to_dict(), title=f"{method}组合权重"), use_container_width=True)
        else:
            st.info("等权组合无需权重图")
    with col2:
        st.metric("年化收益率", f"{perf['年化收益率']:.2%}")
        st.metric("年化波动率", f"{perf['年化波动率']:.2%}")
        st.metric("夏普比率", f"{perf['夏普比率']:.3f}")
        st.metric("最大回撤", f"{perf['最大回撤']:.2%}")
    
    # 组合净值对比
    portfolio_nav = (1 + portfolio).cumprod()
    comparison = {'FOF组合': portfolio_nav, '沪深300': (1 + market_returns).cumprod()}
    for fund in top_funds:
        comparison[fund] = fund_nav_dict[fund]
    st.plotly_chart(plot_nav_curve(comparison, title="FOF组合净值对比"), use_container_width=True)


st.markdown("---")
st.caption("公募基金绩效评价与归因分析平台 | 仅供学习研究使用，不构成投资建议")
