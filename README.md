# 慧策 - A股量化选股工具集

基于 `akshare` 数据源和纯 `numpy/pandas` 计算的A股量化选股与回测工具。

## 功能模块

### 1. 波段选股筛选器 (`band_screener.py`)

**策略：缩量回踩5日线后3-5日涨10%**

| 模式 | 说明 |
|------|------|
| `backtest` | 历史回测，统计信号成功率、平均涨幅、月度分布 |
| `screen` | 实时扫描当前符合条件的个股，带综合评分 |

**选股池：** 沪深300 + 中证500 成分股

**筛选条件：**
- 近20日日均成交额 >= 1亿
- 20日线向上，多头排列（MA5 > MA10 > MA20）
- 20日振幅15%-50%，日均波动1.5%-6%
- 缩量回踩5日线（量缩至5日均量70%以下）
- 近60日存在健康波段基因

**用法：**
```bash
# 回测模式
python src/band_screener.py display_only backtest 20250101 20250621

# 实时筛选
python src/band_screener.py display_only screen
```

---

### 2. 创业板反弹筛选器 (`cyb_rebound_screener.py`)

**策略：站稳MA250/MA30/MA5均线，寻找10%-15%反弹空间**

- 专门针对创业板（300/301开头）
- 当前收盘价站稳250日线、30日线、5日线
- 250日线必须拐头向上（大趋势保护）
- 从近期高点回落8%-30%，反弹空间10%-15%
- 综合评分：均线排列 + 量价关系 + 缩量企稳 + 趋势角度

**用法：**
```bash
python src/cyb_rebound_screener.py
```

---

## 环境要求

```bash
pip install akshare numpy pandas
```

- Python >= 3.10
- akshare >= 1.18
- numpy >= 2.0
- pandas >= 3.0

## 项目结构

```
huice/
├── src/
│   ├── band_screener.py          # 波段选股回测
│   ├── cyb_rebound_screener.py   # 创业板反弹筛选
│   └── codeact_sdk.py            # SDK Mock（独立运行用）
├── codeact/output/               # 结果输出目录（自动创建）
├── .gitignore
└── README.md
```

## 免责声明

本工具仅供学习研究使用，不构成任何投资建议。股市有风险，投资需谨慎。
