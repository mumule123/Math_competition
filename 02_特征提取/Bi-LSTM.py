#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
源域数据集分类器
基于QNN-Bi-LSTM模型进行轴承故障分类
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight
import warnings
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import scipy.io
from tqdm import tqdm
import random

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 设置随机种子
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# 自定义二次卷积层 (QConv)
# 该层的实现基于论文中 Table 1 描述的算法
class QConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(QConv1d, self).__init__()
        # 定义三个卷积核，分别对应 W_r, W_g, W_b
        # F_r = X * W_r + B_r
        # F_g = X * W_g + B_g
        # F_b = X^2 * W_b + B_b
        self.conv_r = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        self.conv_g = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        self.conv_b = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        
        # 定义额外的偏置项 b
        self.bias_b = nn.Parameter(torch.randn(out_channels))

    def forward(self, x):
        # 步骤 1.1: 执行三个卷积操作
        F_r = self.conv_r(x)
        F_g = self.conv_g(x)
        F_b = self.conv_b(x**2) # 对输入 x 进行平方操作
        
        # 步骤 1.2: 计算点积 P = F_r * F_g
        P = F_r * F_g
        
        # 最终输出 = P + F_b + bias_b
        output = P + F_b + self.bias_b.view(1, -1, 1)
        
        return output

# QNN-Bi-LSTM 混合模型
class QNN_BiLSTM_Model(nn.Module):
    def __init__(self, input_length=2048, num_classes=10):
        super(QNN_BiLSTM_Model, self).__init__()
        
        # QNN 特征提取模块
        self.qnn_block = nn.Sequential(
            QConv1d(in_channels=1, out_channels=128, kernel_size=100),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        
        # 根据 QNN 输出计算 Bi-LSTM 的输入维度
        # L_out = floor((L_in + 2*padding - kernel_size)/stride) + 1
        # QConv 输出长度: floor((2048 + 0 - 100)/1) + 1 = 1949
        # MaxPool 输出长度: floor((1949 + 0 - 2)/2) + 1 = 974
        qnn_output_length = 974
        
        # Bi-LSTM 时序处理模块
        self.bilstm_block = nn.Sequential(
            nn.LSTM(input_size=128, hidden_size=128, num_layers=3, batch_first=True, bidirectional=True, dropout=0.3),
        )
        
        # 分类器 - 减少dropout
        # Bi-LSTM 的输出维度是 hidden_size * 2 (因为是双向)
        self.classifier = nn.Sequential(
            nn.Linear(256, 128), # 256 = 128 * 2 (hidden_size * bidirectional)
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
            nn.Softmax(dim=1)
        )
        
    def forward(self, x):
        # 输入形状应为 (batch_size, channels, length) -> (N, 1, 2048)
        
        # 1. QNN 特征提取
        x = self.qnn_block(x)
        
        # 2. 转换形状以适应 Bi-LSTM
        # Bi-LSTM 需要 (batch_size, sequence_length, features)
        x = x.permute(0, 2, 1)
        
        # 3. Bi-LSTM 时序处理
        # Bi-LSTM 返回 output 和 (h_n, c_n)
        # 我们只取 output
        lstm_output, (h_n, c_n) = self.bilstm_block(x)
        
        # 4. 提取 Bi-LSTM 的最后一个隐藏状态
        # 因为是双向，h_n 的形状是 (num_layers * 2, batch, hidden_size)
        # 最后一个隐藏状态是 h_n[-2, :, :] 和 h_n[-1, :, :] 的拼接
        final_state = torch.cat((h_n[-2, :, :], h_n[-1, :, :]), dim=1)
        
        # 5. 分类
        output = self.classifier(final_state)
        
        return output

class BearingDataset(Dataset):
    """轴承数据集类"""
    def __init__(self, data, labels):
        # 确保数据形状正确 (N, 2048) -> (N, 1, 2048)
        if data.ndim == 2:
            data = data.reshape(data.shape[0], 1, data.shape[1])
        self.data = torch.FloatTensor(data)
        self.labels = torch.LongTensor(labels)
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

class QNN_BiLSTM_Classifier:
    """QNN-Bi-LSTM轴承故障分类器"""
    
    def __init__(self, data_path, input_length=2048, num_classes=10, batch_size=32):
        self.data_path = data_path
        self.input_length = input_length
        self.num_classes = num_classes
        self.batch_size = batch_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.best_model = None
        self.best_accuracy = 0
        
    def load_mat_data(self, file_path):
        """加载单个.mat文件"""
        try:
            mat_data = scipy.io.loadmat(file_path)
            # 查找振动信号数据（通常在DE_time或类似字段中）
            keys = [k for k in mat_data.keys() if not k.startswith('__')]
            if 'DE_time' in keys:
                signal = mat_data['DE_time'].flatten()
            elif 'FE_time' in keys:
                signal = mat_data['FE_time'].flatten()
            else:
                # 尝试找到包含信号的字段
                for key in keys:
                    if isinstance(mat_data[key], np.ndarray) and len(mat_data[key].shape) >= 1:
                        signal = mat_data[key].flatten()
                        break
                else:
                    raise ValueError(f"无法在 {file_path} 中找到振动信号数据")
            
            # 截取或填充到指定长度
            if len(signal) > self.input_length:
                signal = signal[:self.input_length]
            else:
                signal = np.pad(signal, (0, self.input_length - len(signal)), 'constant')
            
            return signal
        except Exception as e:
            print(f"加载 {file_path} 失败: {e}")
            return None
    
    def load_source_domain_data(self):
        """加载源域数据"""
        print("Loading source domain data...")
        
        data_list = []
        labels = []
        
        # 轴承故障类型映射
        fault_types = {
            'B': 0,   # 球故障
            'IR': 1,  # 内圈故障  
            'OR': 2,  # 外圈故障
            'Normal': 3  # 正常
        }
        
        source_path = os.path.join(self.data_path, "源域数据集")
        
        # 加载多个频率的数据
        data_folders = ["12kHz_DE_data", "12kHz_FE_data", "48kHz_DE_data"]
        
        for data_folder in data_folders:
            folder_path = os.path.join(source_path, data_folder)
            if not os.path.exists(folder_path):
                print(f"Folder {data_folder} not found, skipping...")
                continue
                
            print(f"Loading data from {data_folder}...")
            
            for fault_type, label in fault_types.items():
                if fault_type == 'Normal':
                    continue  # 正常数据在其他文件夹
                    
                fault_path = os.path.join(folder_path, fault_type)
                if not os.path.exists(fault_path):
                    continue
                    
                print(f"  Loading {fault_type} data from {data_folder}...")
                
                if fault_type == 'OR':
                    # OR文件夹有子文件夹：Centered, Opposite, Orthogonal
                    for sub_dir in os.listdir(fault_path):
                        sub_path = os.path.join(fault_path, sub_dir)
                        if not os.path.isdir(sub_path):
                            continue
                        self._load_bearing_data_from_dir(sub_path, label, data_list, labels)
                else:
                    # B和IR文件夹直接包含轴承编号
                    self._load_bearing_data_from_dir(fault_path, label, data_list, labels)
        
        # 加载正常数据
        normal_path = os.path.join(source_path, "48kHz_Normal_data")
        if os.path.exists(normal_path):
            print("Loading Normal data...")
            for file_name in os.listdir(normal_path):
                if file_name.endswith('.mat'):
                    file_path = os.path.join(normal_path, file_name)
                    signal = self.load_mat_data(file_path)
                    if signal is not None:
                        data_list.append(signal)
                        labels.append(fault_types['Normal'])
        
        self.X = np.array(data_list)
        self.y = np.array(labels)
        
        print(f"Loaded data shape: {self.X.shape}")
        print(f"Label distribution: {np.bincount(self.y) if len(self.y) > 0 else 'No labels'}")
        
        return self.X, self.y
    
    def _load_bearing_data_from_dir(self, dir_path, label, data_list, labels):
        """从目录加载轴承数据"""
        # 遍历所有轴承编号
        for bearing_dir in os.listdir(dir_path):
            bearing_path = os.path.join(dir_path, bearing_dir)
            if not os.path.isdir(bearing_path):
                continue
                
            # 遍历该轴承的所有.mat文件
            for file_name in os.listdir(bearing_path):
                if file_name.endswith('.mat'):
                    file_path = os.path.join(bearing_path, file_name)
                    signal = self.load_mat_data(file_path)
                    if signal is not None:
                        data_list.append(signal)
                        labels.append(label)
    
    def prepare_data(self):
        """准备数据"""
        print("Original class distribution:", np.bincount(self.y))
        
        # 不使用SMOTE，直接使用类别权重来处理不平衡
        # 计算类别权重
        from sklearn.utils.class_weight import compute_class_weight
        class_weights = compute_class_weight('balanced', classes=np.unique(self.y), y=self.y)
        self.class_weights = torch.FloatTensor(class_weights).to(self.device)
        print("Class weights:", class_weights)
        
        # 分割数据
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
        )
        
        # 创建数据集
        train_dataset = BearingDataset(self.X_train, self.y_train)
        test_dataset = BearingDataset(self.X_test, self.y_test)
        
        # 创建数据加载器
        self.train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        self.test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)
        
        print(f"Training set: {len(self.X_train)} samples")
        print(f"Test set: {len(self.X_test)} samples")
        
        return self.train_loader, self.test_loader
    
    def build_model(self):
        """构建模型"""
        self.model = QNN_BiLSTM_Model(
            input_length=self.input_length, 
            num_classes=self.num_classes
        ).to(self.device)
        
        print(f"Model built and moved to {self.device}")
        return self.model
    
    def train_model(self, epochs=50, learning_rate=0.001):
        """训练模型"""
        print("\n=== Training QNN-Bi-LSTM Model ===")
        
        # 损失函数和优化器 - 使用类别权重
        criterion = nn.CrossEntropyLoss(weight=self.class_weights)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=1e-4)
        
        # 学习率调度器 - 使用余弦退火
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        best_accuracy = 0
        patience = 40  # 早停耐心值
        patience_counter = 0
        
        for epoch in range(epochs):
            # 训练阶段
            self.model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            
            for inputs, labels in tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                # 前向传播
                outputs = self.model(inputs)
                loss = criterion(outputs, labels)
                
                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                # 统计
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()
            
            train_accuracy = 100 * train_correct / train_total
            
            # 验证阶段
            val_accuracy = self.evaluate_model()
            
            # 更新学习率
            scheduler.step()
            
            print(f"Epoch {epoch+1}/{epochs}:")
            print(f"  Train Loss: {train_loss/len(self.train_loader):.4f}")
            print(f"  Train Acc: {train_accuracy:.2f}%")
            print(f"  Val Acc: {val_accuracy:.2f}%")
            print(f"  LR: {scheduler.get_last_lr()[0]:.6f}")
            
            # 早停检查
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                self.best_accuracy = val_accuracy
                self.best_model = self.model.state_dict().copy()
                patience_counter = 0
                print(f"  New best model saved with accuracy: {best_accuracy:.2f}%")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break
        
        # 加载最佳模型
        self.model.load_state_dict(self.best_model)
        print(f"\nTraining completed. Best validation accuracy: {self.best_accuracy:.2f}%")
        
        return self.model
    
    def evaluate_model(self):
        """评估模型"""
        self.model.eval()
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in self.test_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        accuracy = 100 * correct / total
        
        # 保存预测结果用于详细评估
        self.y_pred = np.array(all_preds)
        self.y_true = np.array(all_labels)
        
        return accuracy
    
    def detailed_evaluation(self):
        """详细评估"""
        print("\n=== Detailed Model Evaluation ===")
        
        # 获取实际的类别数量
        unique_labels = np.unique(self.y_true)
        target_names = ['Ball', 'Inner Race', 'Outer Race', 'Normal']
        actual_target_names = [target_names[i] for i in unique_labels]
        
        # 分类报告
        print("\nClassification Report:")
        print(classification_report(self.y_true, self.y_pred, 
                                  target_names=actual_target_names))
        
        # 混淆矩阵
        cm = confusion_matrix(self.y_true, self.y_pred)
        print(f"\nConfusion Matrix:")
        print(cm)
        
        # 计算各种指标
        precision, recall, f1, support = precision_recall_fscore_support(
            self.y_true, self.y_pred, average=None
        )
        
        # 创建结果DataFrame
        results_df = pd.DataFrame({
            'Class': actual_target_names,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'Support': support
        })
        
        print(f"\nDetailed Metrics:")
        print(results_df)
        
        return results_df, cm
    
    def predict_target_domain(self):
        """预测目标域数据"""
        print("\n=== Target Domain Predictions ===")
        
        target_path = os.path.join(self.data_path, "目标域数据集")
        target_data = []
        target_files = []
        
        # 加载目标域数据
        for file_name in os.listdir(target_path):
            if file_name.endswith('.mat'):
                file_path = os.path.join(target_path, file_name)
                signal = self.load_mat_data(file_path)
                if signal is not None:
                    target_data.append(signal)
                    target_files.append(file_name)
        
        if not target_data:
            print("No target domain data found")
            return None, None
        
        target_data = np.array(target_data)
        target_dataset = BearingDataset(target_data, np.zeros(len(target_data)))  # 标签无关
        target_loader = DataLoader(target_dataset, batch_size=self.batch_size, shuffle=False)
        
        self.model.eval()
        predictions = []
        probabilities = []
        
        with torch.no_grad():
            for inputs, _ in target_loader:
                inputs = inputs.to(self.device)
                outputs = self.model(inputs)
                probs = F.softmax(outputs, dim=1)
                
                _, predicted = torch.max(outputs.data, 1)
                predictions.extend(predicted.cpu().numpy())
                probabilities.extend(probs.cpu().numpy())
        
        predictions = np.array(predictions)
        probabilities = np.array(probabilities)
        
        print(f"Predicted classes: {np.unique(predictions, return_counts=True)}")
        
        return predictions, probabilities

def main():
    """主函数"""
    current_path = os.path.abspath(os.path.dirname(__file__))
    last_path = os.path.abspath(os.path.join(current_path, ".."))
    data_path = os.path.join(last_path, "datasets")
    
    # 创建QNN-Bi-LSTM分类器
    classifier = QNN_BiLSTM_Classifier(data_path, input_length=2048, num_classes=4, batch_size=16)  # 减小batch_size
    
    # 加载源域数据
    classifier.load_source_domain_data()
    
    # 根据实际数据动态调整类别数
    unique_labels = np.unique(classifier.y)
    actual_num_classes = len(unique_labels)
    print(f"Actual number of classes: {actual_num_classes}")
    print(f"Unique labels: {unique_labels}")
    
    # 如果类别数不匹配，重新创建模型
    if actual_num_classes != classifier.num_classes:
        print(f"Adjusting num_classes from {classifier.num_classes} to {actual_num_classes}")
        classifier.num_classes = actual_num_classes
        classifier.model = QNN_BiLSTM_Model(
            input_length=classifier.input_length, 
            num_classes=classifier.num_classes
        ).to(classifier.device)
    
    # 准备数据
    classifier.prepare_data()
    
    # 构建模型
    classifier.build_model()
    
    # 训练模型 - 调整学习率和优化器
    classifier.train_model(epochs=100, learning_rate=0.0005)  # 稍微提高学习率
    
    # 详细评估
    classifier.detailed_evaluation()
    
    # 预测目标域
    classifier.predict_target_domain()
    
    return classifier

if __name__ == "__main__":
    classifier = main()
