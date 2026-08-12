# 公募基金绩效评价与归因分析平台

做这个项目主要是为了找基金研究、FOF、券商基金评价相关的岗位，把基金分析里常用的一套方法从头到尾实现了一遍。从净值数据获取、清洗，到绩效指标计算、业绩归因、风格归因、基金经理能力评价，最后做了个基金筛选和FOF组合构建的模块，还搭了个Streamlit的交互页面。

数据用akshare拉的真实基金净值，选了9只各类型代表性基金（股票型3只、混合型3只、债券型3只），时间区间2019-2026年4月，基准用沪深300ETF。

## 目录结构

```
.
├── README.md
├── code/                   # 所有代码
│   ├── config.py           # 全局配置（路径、参数、行业列表）
│   ├── fetch_data.py       # akshare数据获取并保存到data/raw
│   ├── run_all.py          # 一键运行，导出Excel报告和图表
│   ├── app.py              # Streamlit交互应用
│   ├── requirements.txt    # 依赖包
│   └── src/
│       ├── data_fetcher.py
│       ├── data_cleaner.py
│       ├── performance.py  # 绩效指标（夏普、索提诺、卡玛、最大回撤等）
│       ├── attribution.py  # 业绩归因（Brinson、Campisi）
│       ├── style_analysis.py  # 风格归因（FF三因子/五因子、Carhart）
│       ├── manager_ability.py # 基金经理能力（TM/HM择时、选股Alpha）
│       ├── fund_selection.py  # 基金打分筛选、FOF组合构建
│       ├── visualization.py   # plotly可视化
│       └── simulated_data.py  # 模拟数据（无网络时也能跑）
├── data/
│   ├── raw/                # 原始数据（基金净值、基准指数）
│   └── processed/          # 处理后的数据
└── results/
    ├── figures/            # 生成的图表（png）
    └── reports/            # 导出的Excel报告
```

## 核心功能

### 绩效指标
年化收益、累计收益、年化波动率、最大回撤、夏普、索提诺、卡玛、特雷诺、信息比率、胜率、盈亏比、跟踪误差、Jensen's Alpha、Beta、R²

### 业绩归因
- Brinson模型：超额收益拆成配置效应、选股效应、交互效应，按行业分解
- Campisi模型：债券基金归因（收入效应、国债效应、利差效应、选择效应）

### 风格归因
- Fama-French三因子（市场、规模SMB、价值HML）
- Fama-French五因子（加盈利RMW、投资CMA）
- Carhart四因子（加动量MOM）

### 基金经理能力
- 选股能力：CAPM的Jensen's Alpha
- 择时能力：Treynor-Mazuy（TM）模型、Henriksson-Merton（HM）模型
- 支持滚动窗口分析

### 基金筛选与FOF组合
- 多指标z-score加权打分排序
- 四种组合构建：等权、风险平价、最小方差、最大夏普
- 组合绩效回测与对比

## 快速开始

### 安装依赖

```bash
cd code
pip install -r requirements.txt
```

### 获取数据

```bash
python fetch_data.py
```

会从akshare拉取9只基金的历史净值和沪深300基准，保存到 `data/raw/`。

### 运行分析

```bash
python run_all.py
```

运行完在 `results/figures/` 生成7张图表，`results/reports/` 生成Excel报告（含绩效指标、打分排名、基金经理能力、Brinson归因、风格归因、FOF组合绩效等sheet）。

### 启动交互页面

```bash
streamlit run app.py
```

## 样本基金

| 类型 | 基金 | 代码 |
|------|------|------|
| 股票型 | 易方达消费行业 | 110022 |
| 股票型 | 招商中证白酒 | 161725 |
| 股票型 | 华夏成长 | 000001 |
| 混合型 | 易方达蓝筹精选 | 005827 |
| 混合型 | 汇添富蓝筹稳健 | 519066 |
| 混合型 | 兴全合润 | 163406 |
| 债券型 | 易方达稳健收益A | 110007 |
| 债券型 | 中加纯债 | 000914 |
| 债券型 | 华安纯债 | 000216 |

基准：沪深300ETF（510300）

## 技术栈

数据获取：akshare | 数据处理：pandas, numpy, scipy | 统计建模：statsmodels | 可视化：plotly | Web应用：Streamlit | 报告导出：openpyxl

## 几点说明

- Brinson归因用的行业是当前市场关注度较高的10个（电力设备、电子、医药生物、食品饮料、计算机、汽车、有色金属、银行、非银金融、国防军工）
- Fama-French因子目前用的模拟因子，实际做研究建议从CSMAR/RESSET获取真实因子数据
- 无风险利率默认2.5%（参考10年期国债），在config.py里改
- akshare接口偶尔会变，fetch_data.py跑不通的时候看一下报错信息调整参数

## 免责声明

本项目仅供学习研究使用，不构成任何投资建议。基金有风险，投资需谨慎。
