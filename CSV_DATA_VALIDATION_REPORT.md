# CSV数据验证报告

## 数据概览

### V1版本 (`02_特征提取/comprehensive_features.csv`)
- **数据行数**: 396行 (包含数据行，不含表头)
- **总列数**: 51列
- **特征数量**: 49个特征 (不包括domain和label列)
- **域分布**:
  - Source: 348样本
  - Target: 48样本
- **标签分布**:
  - Ball_Fault: 84样本
  - Inner_Race_Fault: 84样本  
  - Outer_Race_Fault: 168样本
  - Normal: 12样本
  - 空标签 (目标域): 48样本

### V2版本 (`05_junlan_method/comprehensive_featuresV2.csv`)
- **数据行数**: 396行 (包含数据行，不含表头)
- **总列数**: 119列
- **特征数量**: 117个特征 (不包括domain和label列)
- **域分布**:
  - Source: 348样本
  - Target: 48样本
- **标签分布**:
  - Ball_Fault: 84样本
  - Inner_Race_Fault: 84样本
  - Outer_Race_Fault: 168样本
  - Normal: 12样本
  - 空标签 (目标域): 48样本

## 数据一致性验证

### ✅ 样本数量一致性
- 两个CSV文件都包含相同的样本数量 (396行)
- 源域和目标域的样本分布完全一致
- 标签分布完全一致

### ✅ 特征数量验证
- **V1版本**: 49个特征 ✅ 
- **V2版本**: 117个特征 ✅ 
- **新增特征**: V2相比V1新增了68个特征

## 详细特征列表分析

### V1版本完整特征列表 (49个特征)

**时域特征 (15个):**
1. `mean` - 均值
2. `std` - 标准差
3. `rms` - 均方根值
4. `max` - 最大值
5. `min` - 最小值
6. `peak_to_peak` - 峰峰值
7. `skewness` - 偏度
8. `kurtosis` - 峭度
9. `energy` - 能量
10. `power` - 功率
11. `impulse_factor` - 脉冲因子
12. `crest_factor` - 峰值因子
13. `shape_factor` - 波形因子
14. `impact_energy_ratio` - 冲击能量比
15. `cyclostationarity` - 循环平稳性度量

**频域特征 (12个):**
16. `spectral_centroid` - 频谱重心
17. `spectral_spread` - 频谱扩散度
18. `spectral_rolloff` - 频谱滚降点
19. `spectral_flux` - 频谱通量
20. `psd_mean` - 功率谱密度均值
21. `psd_std` - 功率谱密度标准差
22. `psd_max` - 功率谱密度最大值
23. `psd_peak_freq` - 功率谱密度峰值频率
24. `order_1_amplitude` - 1阶幅值
25. `order_2_amplitude` - 2阶幅值
26. `order_3_amplitude` - 3阶幅值
27. `order_energy` - 阶次能量

**时频域特征 (22个):**
28. `envelope_mean` - 包络均值
29. `envelope_std` - 包络标准差
30. `envelope_kurtosis` - 包络峭度
31. `envelope_skewness` - 包络偏度
32. `vmd_mode_1_energy` - VMD模态1能量
33. `vmd_mode_1_std` - VMD模态1标准差
34. `vmd_mode_1_kurtosis` - VMD模态1峭度
35. `vmd_mode_2_energy` - VMD模态2能量
36. `vmd_mode_2_std` - VMD模态2标准差
37. `vmd_mode_2_kurtosis` - VMD模态2峭度
38. `vmd_mode_3_energy` - VMD模态3能量
39. `vmd_mode_3_std` - VMD模态3标准差
40. `vmd_mode_3_kurtosis` - VMD模态3峭度
41. `vmd_reconstruction_error` - VMD重构误差
42. `wavelet_scale_2_energy` - 小波尺度2能量
43. `wavelet_scale_2_std` - 小波尺度2标准差
44. `wavelet_scale_4_energy` - 小波尺度4能量
45. `wavelet_scale_4_std` - 小波尺度4标准差
46. `wavelet_scale_8_energy` - 小波尺度8能量
47. `wavelet_scale_8_std` - 小波尺度8标准差
48. `wavelet_scale_16_energy` - 小波尺度16能量
49. `wavelet_scale_16_std` - 小波尺度16标准差

### V2版本新增特征列表 (68个特征)

**时域增强特征 (3个):**
50. `time_clearance_factor` - 间隙因子
51. `time_var` - 时域方差  
52. `time_energy_ratio` - 时域能量比

**频域增强特征 (12个):**
53. `freq_energy_vlf` - 极低频能量
54. `freq_vlf_normalized` - 极低频归一化能量
55. `freq_energy_lf` - 低频能量
56. `freq_lf_normalized` - 低频归一化能量
57. `freq_energy_mf` - 中频能量
58. `freq_mf_normalized` - 中频归一化能量
59. `freq_energy_hf` - 高频能量
60. `freq_hf_normalized` - 高频归一化能量
61. `freq_energy_vhf` - 极高频能量
62. `freq_vhf_normalized` - 极高频归一化能量
63. `freq_hf_lf_ratio` - 高低频比
64. `freq_entropy` - 频谱熵

**高级包络特征 (12个):**
65. `env_peak` - 包络峰值hui
66. `env_rms` - 包络均方根
67. `env_shape_factor` - 包络波形因子
68. `env_impulse_factor` - 包络脉冲因子
69. `env_clearance_factor` - 包络间隙因子
70. `env_coefficient_variation` - 包络变异系数
71. `env_freq_mean` - 包络频率均值
72. `env_freq_peak` - 包络频率峰值
73. `env_modulation_index` - 包络调制指数
74. `env_energy_concentration` - 包络能量集中度
75. `env_order_1x` - 包络1阶频率
76. `env_order_2x` - 包络2阶频率

**故障特征频率分析 (17个):**
77. `fault_bpfo_amplitude` - 外圈故障频率幅值
78. `fault_bpfi_amplitude` - 内圈故障频率幅值
79. `fault_bsf_amplitude` - 滚珠故障频率幅值
80. `fault_ftf_amplitude` - 保持架故障频率幅值
81. `fault_bpfo_ratio` - 外圈故障频率比值
82. `fault_bpfi_ratio` - 内圈故障频率比值
83. `fault_bsf_ratio` - 滚珠故障频率比值
84. `fault_ftf_ratio` - 保持架故障频率比值
85. `norm_bpfo` - 归一化外圈故障特征
86. `norm_bpfi` - 归一化内圈故障特征
87. `norm_bsf` - 归一化滚珠故障特征
88. `norm_ftf` - 归一化保持架故障特征
89. `bpfo_bpfi_ratio` - 外圈内圈故障比值
90. `bsf_bpfo_ratio` - 滚珠外圈故障比值
91. `fault_energy_total` - 总故障能量
92. `fault_dominance` - 故障主导性
93. `norm_total_fault_ratio` - 归一化总故障比值
94. `health_indicator` - 健康指标
95. `fault_indicator` - 故障指标

**STFT时频特征 (6个):**
96. `stft_freq_centroid` - STFT频率重心
97. `stft_time_centroid` - STFT时间重心
98. `stft_freq_entropy` - STFT频率熵
99. `stft_time_entropy` - STFT时间熵
100. `stft_spectral_flatness` - STFT频谱平坦度
101. `stft_peak_to_average` - STFT峰均比

**RQA递归量化分析特征 (7个):**
102. `rqa_recurrence_rate` - 递归率
103. `rqa_determinism` - 确定性
104. `rqa_avg_diagonal_length` - 平均对角线长度
105. `rqa_max_diagonal_length` - 最大对角线长度
106. `rqa_laminarity` - 层流性
107. `rqa_trapping_time` - 陷阱时间
108. `rqa_entropy` - RQA熵

**GASF图像特征 (6个):**
109. `gasf_mean` - GASF均值
110. `gasf_std` - GASF标准差
111. `gasf_contrast` - GASF对比度
112. `gasf_uniformity` - GASF一致性
113. `gasf_symmetry` - GASF对称性
114. `gasf_diagonal_mean` - GASF对角线均值

**倒谱分析特征 (3个):**
115. `cepstral_low_quefrency` - 低倒频特征
116. `cepstral_high_quefrency` - 高倒频特征
117. `cepstral_peak` - 倒谱峰值

### 重叠特征分析

**完全重叠的特征 (49个):**
V1版本的所有49个特征在V2版本中都完全保留，数值完全一致。这确保了两个版本之间的兼容性和可比性。

**V2版本新增的特征 (68个):**
V2版本在保持V1版本所有特征的基础上，新增了68个高级特征，主要集中在：
- 故障诊断专用特征（17个）
- 高级包络分析特征（12个）
- 频域能量分解特征（12个）
- 高级信号分析特征（24个）
- 时域增强特征（3个）



## 数据类型验证

### ✅ 数值特征
- 所有特征列都包含浮点数值
- 数值范围合理，包含正负值
- 科学计数法表示的小数值正确解析
- 未发现明显的数值异常

### ✅ 分类特征
- `domain`列: 包含"Source"和"Target"两个值
- `label`列: 包含"Ball_Fault", "Inner_Race_Fault", "Outer_Race_Fault", "Normal"四个故障类型，目标域样本为空字符串

## 数据质量评估

### ✅ 完整性
- 无缺失数据行
- 所有特征列都有数值
- 样本标识完整

### ✅ 一致性
- 两个文件的样本顺序和数量完全一致
- 共同特征的数值完全相同
- 域标签和故障标签分布一致

### ✅ 准确性
- 特征数值在合理范围内
- 统计特征(均值、标准差等)数值合理
- 频域特征和时频域特征数值符合预期

## 结论

### ✅ 数据验证通过
1. **样本数量正确**: 两个CSV文件都包含396个样本
2. **特征数量正确**: V1版本49个特征，V2版本117个特征
3. **数据类型正确**: 数值特征为浮点型，分类特征为字符串型
4. **数据分布正确**: 源域348样本，目标域48样本，标签分布合理
5. **数据质量良好**: 无缺失值，数值范围合理，格式规范

### 修正README中的特征数量
- **V1版本实际特征数**: 49个 ✅
- **V2版本实际特征数**: 117个 ✅
- **新增特征数**: 68个 ✅

### 数据可用性评估
两个CSV文件的数据质量优良，可以直接用于：
- 机器学习模型训练
- 跨域适应学习
- 故障诊断分析
- 特征重要性分析
- 模型性能对比