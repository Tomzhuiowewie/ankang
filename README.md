# 项目说明文档
## 1. 项目概述
该项目是一个水电站优化调度系统，主要功能包括水力发电优化配置、径流预测和发电计划制定。系统通过数学建模和机器学习方法，实现了水电站的高效运行调度，兼顾生态流量、防洪和水位控制等多目标需求。

## 2. 项目结构
/work-data/hz/ankang/
├── Basin_shp/            # 流域Shapefile数据
├── lstm_input/           # LSTM模型输入数据
├── models/               # 训练好的模型文件
├── raw_data/             # 原始数据
├── Optimize_config.py    # 优化配置主程序
├── Optimize_config2.py   # 备用优化配置
├── power_generation.py   # 发电计算模块
├── rain_flow_llm.py      # 降雨径流LLM模型
├── rain_flow_lstm.py     # 降雨径流LSTM预测模型
├── config.ini            # 系统配置文件
├── test.py               # 测试脚本
└── read_shp.ipynb        # Shapefile读取脚本(安康水库集水区)

## 3. 核心功能模块
### 3.1 优化配置模块 (Optimize_config.py)
实现水电站优化调度的核心算法，基于pymoo框架进行多目标优化。

主要功能：
- 机组功率优化分配
- 水位和库容动态控制
- 考虑生态流量约束的调度策略
- 基于NHQ曲线的流量计算

关键类和函数：
- HydroProblem: 定义优化问题的目标函数和约束条件
- IntegerSampling: 实现整数决策变量的采样
- level2storage/storage2level: 水位-库容转换

### 3.2 径流预测模块 (rain_flow_lstm.py)
基于LSTM神经网络的径流预测模型。

主要功能：
- 数据预处理和特征工程
- LSTM模型构建与训练
- 多步径流预测
- 模型评估与结果可视化

关键类：RunoffPredictionModel: 封装了LSTM预测的完整流程

## 4. 数据说明
### 4.1 原始数据 (raw_data)
NHQ_CURVEID_*.csv: 机组出力-水头-流量曲线数据
storage_CURVEID.csv: 水位-库容曲线数据
time_series.csv: 时间序列数据
### 4.2 模型输入数据 (lstm_input)
data.xlsx: LSTM模型训练数据
包含降雨、径流等特征数据