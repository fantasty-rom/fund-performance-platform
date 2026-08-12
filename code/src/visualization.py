"""
可视化模块
基于plotly生成交互式图表，同时支持导出静态图
"""
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import config


def plot_nav_curve(nav_dict, title="基金净值走势", save_path=None):
    """
    绘制净值曲线对比图
    
    Parameters
    ----------
    nav_dict : dict
        {基金名称: 净值Series}
    """
    fig = go.Figure()
    
    for name, nav in nav_dict.items():
        fig.add_trace(go.Scatter(
            x=nav.index,
            y=nav.values,
            mode='lines',
            name=name,
            line=dict(width=1.5)
        ))
    
    fig.update_layout(
        title=title,
        xaxis_title='日期',
        yaxis_title='净值',
        hovermode='x unified',
        template='plotly_white',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
    )
    
    if save_path:
        fig.write_image(save_path, scale=2)
    
    return fig


def plot_drawdown(returns_dict, title="基金回撤对比", save_path=None):
    """
    绘制回撤图
    """
    from src.performance import drawdown_series
    
    fig = go.Figure()
    
    for name, returns in returns_dict.items():
        dd = drawdown_series(returns)
        fig.add_trace(go.Scatter(
            x=dd.index,
            y=dd.values * 100,
            mode='lines',
            name=name,
            fill='tozeroy',
            line=dict(width=1),
            opacity=0.7,
        ))
    
    fig.update_layout(
        title=title,
        xaxis_title='日期',
        yaxis_title='回撤 (%)',
        hovermode='x unified',
        template='plotly_white',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
    )
    
    if save_path:
        fig.write_image(save_path, scale=2)
    
    return fig


def plot_metrics_radar(metrics_df, title="基金绩效雷达图", save_path=None):
    """
    绘制绩效指标雷达图
    
    Parameters
    ----------
    metrics_df : pd.DataFrame
        基金绩效指标，index为基金名称
    """
    # 选择用于雷达图的指标
    radar_metrics = ['年化收益率', '夏普比率', '索提诺比率', '卡玛比率', '胜率']
    available = [m for m in radar_metrics if m in metrics_df.columns]
    
    # 标准化到0-1
    normalized = pd.DataFrame(index=metrics_df.index)
    for m in available:
        vals = metrics_df[m]
        min_val = vals.min()
        max_val = vals.max()
        if max_val > min_val:
            normalized[m] = (vals - min_val) / (max_val - min_val)
        else:
            normalized[m] = 0.5
    
    fig = go.Figure()
    
    for fund in normalized.index:
        fig.add_trace(go.Scatterpolar(
            r=normalized.loc[fund].values,
            theta=normalized.columns,
            fill='toself',
            name=fund,
            opacity=0.6,
        ))
    
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=True,
        title=title,
        template='plotly_white',
    )
    
    if save_path:
        fig.write_image(save_path, scale=2)
    
    return fig


def plot_brinson_attribution(brinson_result, title="Brinson业绩归因", save_path=None):
    """
    绘制Brinson归因柱状图
    """
    # 排除合计行
    data = brinson_result.drop('合计', errors='ignore')
    
    fig = go.Figure()
    
    effects = ['配置效应', '选股效应', '交互效应']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    for effect, color in zip(effects, colors):
        if effect in data.columns:
            fig.add_trace(go.Bar(
                x=data.index,
                y=data[effect] * 100,
                name=effect,
                marker_color=color,
            ))
    
    fig.update_layout(
        title=title,
        xaxis_title='行业',
        yaxis_title='贡献度 (%)',
        barmode='stack',
        template='plotly_white',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
    )
    
    if save_path:
        fig.write_image(save_path, scale=2)
    
    return fig


def plot_factor_exposure(factor_results, title="因子暴露分析", save_path=None):
    """
    绘制因子暴露（回归系数）柱状图
    
    Parameters
    ----------
    factor_results : dict
        {基金名称: {因子: 系数}}
    """
    df = pd.DataFrame(factor_results).T
    
    fig = go.Figure()
    
    for factor in df.columns:
        fig.add_trace(go.Bar(
            x=df.index,
            y=df[factor],
            name=factor,
        ))
    
    fig.update_layout(
        title=title,
        xaxis_title='基金',
        yaxis_title='因子暴露（β）',
        barmode='group',
        template='plotly_white',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
    )
    
    if save_path:
        fig.write_image(save_path, scale=2)
    
    return fig


def plot_correlation_heatmap(returns_dict, title="基金收益率相关性", save_path=None):
    """
    绘制相关性热力图
    """
    df = pd.DataFrame(returns_dict).dropna()
    corr = df.corr()
    
    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.index,
        colorscale='RdBu',
        zmid=0,
        text=np.round(corr.values, 2),
        texttemplate='%{text}',
        textfont={"size": 10},
    ))
    
    fig.update_layout(
        title=title,
        template='plotly_white',
        xaxis_tickangle=-45,
    )
    
    if save_path:
        fig.write_image(save_path, scale=2)
    
    return fig


def plot_rolling_alpha(rolling_results, title="滚动Alpha走势", save_path=None):
    """
    绘制滚动Alpha走势图
    """
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=rolling_results.index,
        y=rolling_results['alpha'] * 100,
        mode='lines',
        name='Alpha',
        line=dict(color='#1f77b4', width=1.5),
    ))
    
    # 添加0参考线
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    
    fig.update_layout(
        title=title,
        xaxis_title='日期',
        yaxis_title='Alpha (%)',
        template='plotly_white',
    )
    
    if save_path:
        fig.write_image(save_path, scale=2)
    
    return fig


def plot_portfolio_weights(weights_dict, title="FOF组合权重配置", save_path=None):
    """
    绘制组合权重饼图
    """
    fig = go.Figure(data=[go.Pie(
        labels=list(weights_dict.keys()),
        values=list(weights_dict.values()),
        hole=0.3,
        textinfo='label+percent',
    )])
    
    fig.update_layout(
        title=title,
        template='plotly_white',
    )
    
    if save_path:
        fig.write_image(save_path, scale=2)
    
    return fig


def save_figure(fig, filename):
    """保存图表到results/figures目录"""
    path = os.path.join(config.FIGURES_DIR, filename)
    try:
        fig.write_image(path, scale=2)
        print(f"图表已保存: {path}")
    except Exception as e:
        print(f"  警告: 静态图导出失败（{e}），可安装kaleido后重试")
        # 保存为html作为备选
        html_path = path.replace('.png', '.html')
        fig.write_html(html_path)
        print(f"  已保存交互式HTML: {html_path}")
    return path
