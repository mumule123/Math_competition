# 轴承故障诊断域适应数学建模项目

## 项目概述

本项目是一个基于机器学习的轴承故障诊断系统，采用域适应（Domain Adaptation）技术来解决源域和目标域数据分布差异的问题。通过提取多维特征并训练分类模型，实现对轴承故障的自动识别和分类。项目包含基线方法和改进的复现方法两种实现方案。

## 数据集

### 源域数据集 (Source Domain)
- **位置**: `datasets/源域数据集/`
- **采样率**: 12kHz 和 48kHz
- **故障类型**:
  - Ball_Fault (滚珠故障)
  - Inner_Race_Fault (内圈故障)
  - Outer_Race_Fault (外圈故障)
  - Normal (正常状态)
- **数据结构**:
  - 12kHz_DE_data: 12kHz采样率的驱动端数据
  - 48kHz_DE_data: 48kHz采样率的驱动端数据
  - 48kHz_Normal_data: 48kHz采样率的正常轴承数据

### 目标域数据集 (Target Domain)
- **位置**: `datasets/目标域数据集/`
- **文件**: A.mat 到 P.mat (16个测试样本)
- **采样率**: 32kHz
- **用途**: 用于测试模型在未知域上的泛化能力

## 方法

### 基线方法 (Baseline Methods)

#### 1. 数据分析 (01_数据分析/)
- `advanced_kde_analysis.py`: 高级核密度估计分析
  - 分析源域和目标域特征分布差异
  - 生成类似论文风格的分布对比图
- `domain_distribution_analysis.py`: 域分布分析
  - 统计分析不同域的数据特征

#### 2. 特征提取 (02_特征提取/)
- `comprehensive_feature_extraction.py`: 综合特征提取器
  - **特征维度**: 54维特征向量
  - **时域特征**: 均值、标准差、RMS、峰度、偏度、冲击因子等
  - **频域特征**: 谱质心、谱扩展、功率谱密度、阶次分析等
  - **时频域特征**: VMD模态能量、小波变换特征、包络分析等
- 输出: `comprehensive_features.csv` (包含54维特征)

#### 3. 源域分类器 (03_源域分类器/)
- `classificator.py`: 多模型分类器
  - 支持算法: Random Forest, SVM, Gradient Boosting, Logistic Regression
  - 处理类别不平衡问题
  - 模型评估和性能比较
  - 输出分类报告和混淆矩阵

#### 4. 结果可视化 (04_结果可视化/)
- 各类分布图、混淆矩阵、特征重要性分析
- KDE分布对比图
- 模型性能可视化
- 特征相关性分析图

### 137维度复现方法 (05_junlan_method/)

#### 方法概述
- **完整复现**: 02到04的完整流程实现
- **特征维度**: 137维特征向量（相比基线的54维大幅提升）
- **域适应增强**: 基于域适应技术的改进方法
- **一体化设计**: 所有的结果和代码都在该文件夹下面

#### 特征体系 (137维)
- **时域统计特征**: 19个
  - 基础统计量（均值、方差、峰值等）
  - 形态因子（波形因子、峰值因子等）
  - 冲击指标（冲击能量比等）
- **频域特征**: 8个
  - 谱质心、谱扩展、谱滚降点
  - 功率谱密度特征
- **频带能量特征**: 11个
  - 多频带能量分布
  - 频带能量比
- **阶比分析特征**: 4个
  - 各阶次幅值（1-3阶）
  - 阶次能量
- **包络分析特征**: 16个
  - 包络均值、方差、峰度
  - 包络谱特征
- **变分模态分解(VMD)特征**: 13个
  - VMD模态能量、方差、峰度
  - 重构误差
- **小波分析特征**: 8个
  - 多尺度小波能量
  - 小波系数统计
- **故障特征频率相关**: 16个
  - 轴承故障特征频率
  - 频率相关系数
- **健康指标**: 4个
  - 综合健康评估指标
  - 故障严重程度指标
- **STFT时频特征**: 6个
  - 短时傅里叶变换特征
  - 时频能量分布
- **递归图(RQA)特征**: 7个
  - 递归量化分析指标
  - 非线性动力学特征
- **GASF图像特征**: 6个
  - Gramian角场图像特征
  - 图像纹理特征
- **倒谱特征**: 3个
  - 倒谱系数
  - 倒谱峰值
- **标签特征**: 2个
  - 域标签、故障类型标签

## 安装依赖

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn pywt
```

## 使用方法

### 基线方法使用

#### 1. 数据预处理和特征提取
```python
from comprehensive_feature_extraction import ComprehensiveFeatureExtractor

extractor = ComprehensiveFeatureExtractor(data_path="datasets/")
extractor.load_data()
extractor.extract_all_features()
extractor.save_features("comprehensive_features.csv")
```

#### 2. 训练分类器
```python
from classificator import SourceDomainClassifier

classifier = SourceDomainClassifier("comprehensive_features.csv")
classifier.load_data()
classifier.train_models()
classifier.evaluate_models()
```

#### 3. 数据分析和可视化
```python
from advanced_kde_analysis import AdvancedKDEAnalyzer

analyzer = AdvancedKDEAnalyzer("datasets/")
analyzer.load_data()
analyzer.build_feature_dataset()
analyzer.plot_domain_distributions()
```

### 137维度方法使用

#### 一体化运行
```python
# 05_junlan_method文件夹下的完整流程
from comprehensive_feature_extraction import ComprehensiveFeatureExtractor
from classificator import SourceDomainClassifier

# 特征提取 (137维)
extractor = ComprehensiveFeatureExtractor(data_path="../datasets/")
extractor.load_data()
extractor.extract_all_features()
extractor.save_features("comprehensive_features.csv")

# 分类训练
classifier = SourceDomainClassifier("comprehensive_features.csv")
classifier.load_data()
classifier.train_models()
classifier.evaluate_models()
```

## 主要结果

- **基线方法特征维度**: 54维综合特征
- **137维度方法特征维度**: 137维特征向量
- 支持的分类算法: Random Forest, SVM, Gradient Boosting, Logistic Regression
- 可视化输出: KDE分布图、混淆矩阵、特征重要性、性能对比图
- 结果文件位置: `05_junlan_method/results/`

## 项目结构

```
├── 01_数据分析/                 # 数据分析模块 (基线方法)
│   ├── advanced_kde_analysis.py
│   └── domain_distribution_analysis.py
├── 02_特征提取/                 # 特征提取模块 (基线方法-54维)
│   ├── comprehensive_feature_extraction.py
│   └── comprehensive_features.csv
├── 03_源域分类器/               # 源域分类器 (基线方法)
│   ├── classificator.py
│   └── __pycache__/
├── 04_结果可视化/               # 结果可视化 (基线方法)
│   ├── *.png                    # 可视化结果图
├── 05_junlan_method/            # 137维度复现方法 (完整复现02-04)
│   ├── classificator.py         # 分类器代码
│   ├── comprehensive_feature_extraction.py  # 137维特征提取
│   ├── comprehensive_features.csv  # 137维特征数据
│   └── results/                  # 所有结果输出
│       ├── *.png                 # 可视化结果
│       └── *.csv                 # 分类结果
└── datasets/                     # 数据集
    ├── 源域数据集/
    └── 目标域数据集/
```

## 技术特点

- **双重方法对比**: 基线方法(54维) vs 137维度复现方法
- **多维特征融合**: 结合时域、频域、时频域和非线性特征
- **域适应技术**: 解决源域和目标域分布差异
- **鲁棒性设计**: 处理采样率差异和类别不平衡
- **一体化复现**: 05文件夹包含完整的实验流程和结果
- **可视化分析**: 提供直观的分布对比和诊断结果

## 注意事项

- 数据文件为MATLAB格式(.mat)，需要scipy.io.loadmat读取
- 137维特征提取过程可能需要较长时间，取决于数据量
- 建议使用Python 3.7+环境运行
- 05_junlan_method文件夹包含完整的实验复现代码

## 贡献

欢迎提交Issue和Pull Request来改进本项目。