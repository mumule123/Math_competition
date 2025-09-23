import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal, stats
from scipy.signal import resample, welch, find_peaks, hilbert, stft
from scipy.fft import fft, fftfreq, ifft
import os
import glob
from scipy.io import loadmat
import warnings
import time
warnings.filterwarnings('ignore')

# 新增导入用于高级特征
from scipy.signal import spectrogram
from scipy.spatial.distance import pdist, squareform

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

class ComprehensiveFeatureExtractor:
    
    def __init__(self, data_path, target_sr=32000):
        self.data_path = data_path
        self.target_sr = target_sr
        self.segment_length = 2048
        self.overlap_ratio = 0.5
        
        # 轴承几何参数 (用于故障频率计算)
        self.bearing_params = {
            'N_balls': 8,      # 滚珠数量
            'd': 0.0285,       # 滚珠直径 (m)
            'D': 0.125,        # 节圆直径 (m)
            'contact_angle': 0 # 接触角 (度)
        }
        
        # 配置
        self.fault_types = {'B': 'Ball_Fault', 'IR': 'Inner_Race_Fault', 
                           'OR': 'Outer_Race_Fault', 'N': 'Normal'}
        self.loads = {'0': '0hp', '1': '1hp', '2': '2hp', '3': '3hp'}
        
    def load_data(self):
        """加载所有数据"""
        print("Loading data...")
        self.source_data = self._load_domain_data("源域数据集", is_source=True)
        self.target_data = self._load_domain_data("目标域数据集", is_source=False)
        print(f"Loaded: {len(self.source_data)} source files, {len(self.target_data)} target files")
        
    def _load_domain_data(self, domain_path, is_source=True):
        """统一的数据加载函数"""
        data = {}
        full_path = os.path.join(self.data_path, domain_path)
        
        if is_source:
            # 源域数据加载
            for sr_dir in ["12kHz_DE_data", "48kHz_DE_data"]:
                sr_path = os.path.join(full_path, sr_dir)
                if os.path.exists(sr_path):
                    sampling_rate = 12000 if "12kHz" in sr_dir else 48000
                    data.update(self._load_fault_data(sr_path, sampling_rate))
            
            # 正常数据
            normal_path = os.path.join(full_path, "48kHz_Normal_data")
            if os.path.exists(normal_path):
                data.update(self._load_normal_data(normal_path, 48000))
        else:
            # 目标域数据加载
            for mat_file in glob.glob(os.path.join(full_path, "*.mat")):
                try:
                    signal_data = self._extract_signal_data(loadmat(mat_file))
                    if signal_data is not None:
                        filename = os.path.basename(mat_file)
                        data[filename] = {
                            'data': signal_data,
                            'sampling_rate': self.target_sr,
                            'location': 'DE'
                        }
                except Exception as e:
                    print(f"Failed to load: {mat_file}, Error: {e}")
        
        return data
    
    def _load_fault_data(self, base_path, sampling_rate):
        """加载故障数据"""
        data = {}
        for fault_type in ['B', 'IR', 'OR']:
            fault_path = os.path.join(base_path, fault_type)
            if os.path.exists(fault_path):
                if fault_type == 'OR':
                    # OR数据有特殊的二层目录结构：OR/Centered/0007/, OR/Opposite/0007/, OR/Orthogonal/0007/
                    for position_dir in os.listdir(fault_path):
                        position_path = os.path.join(fault_path, position_dir)
                        if os.path.isdir(position_path):
                            for load_dir in os.listdir(position_path):
                                load_path = os.path.join(position_path, load_dir)
                                if os.path.isdir(load_path):
                                    for mat_file in glob.glob(os.path.join(load_path, "*.mat")):
                                        try:
                                            signal_data = self._extract_signal_data(loadmat(mat_file))
                                            if signal_data is not None:
                                                filename = os.path.basename(mat_file)
                                                key = f"{sampling_rate}Hz_{fault_type}_{position_dir}_{load_dir}_{filename}"
                                                data[key] = {
                                                    'data': signal_data,
                                                    'fault_type': self.fault_types[fault_type],
                                                    'sampling_rate': sampling_rate,
                                                    'location': 'DE',
                                                    'position': position_dir
                                                }
                                        except Exception as e:
                                            print(f"Failed to load: {mat_file}, Error: {e}")
                else:
                    # B和IR数据的标准结构：B/0007/, IR/0007/
                    for load_dir in os.listdir(fault_path):
                        load_path = os.path.join(fault_path, load_dir)
                        if os.path.isdir(load_path):
                            for mat_file in glob.glob(os.path.join(load_path, "*.mat")):
                                try:
                                    signal_data = self._extract_signal_data(loadmat(mat_file))
                                    if signal_data is not None:
                                        filename = os.path.basename(mat_file)
                                        key = f"{sampling_rate}Hz_{fault_type}_{load_dir}_{filename}"
                                        data[key] = {
                                            'data': signal_data,
                                            'fault_type': self.fault_types[fault_type],
                                            'sampling_rate': sampling_rate,
                                            'location': 'DE'
                                        }
                                except Exception as e:
                                    print(f"Failed to load: {mat_file}, Error: {e}")
        return data
    def _load_normal_data(self, normal_path, sampling_rate):
        """加载正常数据"""
        data = {}
        for mat_file in glob.glob(os.path.join(normal_path, "*.mat")):
            try:
                signal_data = self._extract_signal_data(loadmat(mat_file))
                if signal_data is not None:
                    filename = os.path.basename(mat_file)
                    data[f"{sampling_rate}Hz_Normal_{filename}"] = {
                        'data': signal_data,
                        'fault_type': 'Normal',
                        'sampling_rate': sampling_rate,
                        'location': 'DE'
                    }
            except Exception as e:
                print(f"Failed to load: {mat_file}, Error: {e}")
        return data
    
    def _extract_signal_data(self, mat_data):
        """提取信号数据"""
        possible_keys = ['X', 'x', 'data', 'signal', 'vibration', 'DE', 'FE', 'BA']
        
        for key in possible_keys:
            if key in mat_data:
                data = mat_data[key]
                if isinstance(data, np.ndarray):
                    return data.flatten() if data.ndim > 1 else data
        
        # 尝试其他字段
        for key in mat_data.keys():
            if not key.startswith('__'):
                data = mat_data[key]
                if isinstance(data, np.ndarray) and data.size > 1000:
                    return data.flatten() if data.ndim > 1 else data
        return None
    
    def preprocess_signal(self, signal_data, original_sr):
        """信号预处理 - 重采样 + 特征尺度归一化"""
        # 1. 重采样到目标采样率
        if original_sr != self.target_sr:
            num_samples = int(len(signal_data) * self.target_sr / original_sr)
            signal_data = resample(signal_data, num_samples)
        
        # 2. 去噪处理
        nyquist = self.target_sr / 2
        cutoff = nyquist * 0.8
        b, a = signal.butter(4, cutoff / nyquist, btype='low')
        signal_data = signal.filtfilt(b, a, signal_data)
        
        # 3. 特征尺度归一化
        signal_data = (signal_data - np.mean(signal_data)) / np.std(signal_data)
        
        # 4. 分段
        return self._segment_signal(signal_data)
    
    def _segment_signal(self, signal_data):
        """信号分段"""
        segment_length = self.segment_length
        overlap_length = int(segment_length * self.overlap_ratio)
        step_length = segment_length - overlap_length
        
        segments = []
        for i in range(0, len(signal_data) - segment_length + 1, step_length):
            segment = signal_data[i:i + segment_length]
            if len(segment) == segment_length:
                segments.append(segment)
        return segments
    
    def extract_time_domain_features(self, signal_data):
        """时域特征提取"""
        features = {}
        
        # 基础统计特征
        features.update({
            'mean': np.mean(signal_data),
            'std': np.std(signal_data),
            'rms': np.sqrt(np.mean(signal_data**2)),
            'max': np.max(signal_data),
            'min': np.min(signal_data),
            'peak_to_peak': np.max(signal_data) - np.min(signal_data),
            'skewness': stats.skew(signal_data),
            'kurtosis': stats.kurtosis(signal_data),
            'energy': np.sum(signal_data**2),
            'power': np.mean(signal_data**2)
        })
        
        # 波形因子
        features.update({
            'impulse_factor': features['max'] / np.mean(np.abs(signal_data)),
            'crest_factor': features['max'] / features['rms'],
            'shape_factor': features['rms'] / np.mean(np.abs(signal_data))
        })
        
        # 冲击指标 - 重点关注跨域鲁棒性
        signal_abs = np.abs(signal_data)
        threshold = np.mean(signal_abs) + 3 * np.std(signal_abs)
        impact_indices = signal_abs > threshold
        features['impact_energy_ratio'] = np.sum(signal_data[impact_indices]**2) / features['energy']
        
        # 循环平稳性度量 - 反映周期性冲击
        features['cyclostationarity'] = self._calculate_cyclostationarity(signal_data)
        
        # 高级时域特征
        features.update({
            'time_clearance_factor': features['max'] / (np.mean(np.sqrt(np.abs(signal_data))))**2,
            'time_var': features['std']**2,
            'time_energy_ratio': features['energy'] / len(signal_data)
        })
        
        return features
    
    def _calculate_cyclostationarity(self, signal_data):
        """计算循环平稳性度量"""
        # 简化的循环平稳性计算
        # 使用自相关函数的周期性来度量
        autocorr = np.correlate(signal_data, signal_data, mode='full')
        autocorr = autocorr[autocorr.size // 2:]
        
        # 寻找周期性峰值
        peaks, _ = find_peaks(autocorr[:len(autocorr)//4], height=np.max(autocorr)*0.1)
        if len(peaks) > 1:
            period = np.mean(np.diff(peaks))
            return 1.0 / period if period > 0 else 0
        return 0
    
    def _calculate_fault_frequencies(self, rpm):
        """计算轴承故障特征频率"""
        f_r = rpm / 60  # 转频 (Hz)
        N = self.bearing_params['N_balls']
        d = self.bearing_params['d']
        D = self.bearing_params['D']
        alpha = np.radians(self.bearing_params['contact_angle'])
        
        # 轴承故障频率计算公式
        BPFO = f_r * N/2 * (1 - d/D * np.cos(alpha))  # 外圈故障频率
        BPFI = f_r * N/2 * (1 + d/D * np.cos(alpha))  # 内圈故障频率
        BSF = f_r * D/d * (1 - (d/D * np.cos(alpha))**2)  # 滚珠故障频率
        FTF = f_r * (1 - d/D * np.cos(alpha))  # 保持架故障频率
        
        return {
            'BPFO': BPFO,
            'BPFI': BPFI,
            'BSF': BSF,
            'FTF': FTF,
            'fundamental': f_r
        }
    
    def _get_fault_frequency_amplitude(self, freqs, magnitude, fault_freq, bandwidth=5):
        """获取特定故障频率的幅值"""
        # 找到故障频率附近的频率索引
        freq_indices = np.where((freqs >= fault_freq - bandwidth) & (freqs <= fault_freq + bandwidth))[0]
        
        if len(freq_indices) > 0:
            # 返回该频段内的最大幅值
            return np.max(magnitude[freq_indices])
        else:
            # 如果没有找到，返回0
            return 0.0
        """计算循环平稳性度量"""
        # 简化的循环平稳性计算
        # 使用自相关函数的周期性来度量
        autocorr = np.correlate(signal_data, signal_data, mode='full')
        autocorr = autocorr[autocorr.size // 2:]
        
        # 寻找周期性峰值
        peaks, _ = find_peaks(autocorr[:len(autocorr)//4], height=np.max(autocorr)*0.1)
        if len(peaks) > 1:
            period = np.mean(np.diff(peaks))
            return 1.0 / period if period > 0 else 0
        return 0
    
    def extract_frequency_domain_features(self, signal_data):
        """频域特征提取"""
        features = {}
        
        # FFT分析
        fft_data = fft(signal_data)
        freqs = fftfreq(len(signal_data), 1/self.target_sr)
        magnitude = np.abs(fft_data)
        
        # 只取正频率部分
        positive_freqs = freqs[:len(freqs)//2]
        positive_magnitude = magnitude[:len(magnitude)//2]
        
        # 基础频域特征
        spectral_centroid = np.sum(positive_freqs * positive_magnitude) / np.sum(positive_magnitude)
        features.update({
            'spectral_centroid': spectral_centroid,
            'spectral_spread': np.sqrt(np.sum(((positive_freqs - spectral_centroid)**2) * positive_magnitude) / np.sum(positive_magnitude)),
            'spectral_rolloff': self._calculate_spectral_rolloff(positive_freqs, positive_magnitude),
            'spectral_flux': self._calculate_spectral_flux(positive_magnitude)
        })
        
        # 功率谱密度分析
        freqs_psd, psd = welch(signal_data, fs=self.target_sr, nperseg=min(512, len(signal_data)//4))
        features.update({
            'psd_mean': np.mean(psd),
            'psd_std': np.std(psd),
            'psd_max': np.max(psd),
            'psd_peak_freq': freqs_psd[np.argmax(psd)]
        })
        
        # 阶次分析 - 缓解转速差异
        features.update(self._order_analysis(signal_data))
        
        # 频域能量分解特征
        features.update(self._frequency_energy_decomposition(positive_freqs, positive_magnitude))
        
        # 频谱熵
        features['freq_entropy'] = self._calculate_spectral_entropy(positive_magnitude)
        
        return features
    
    def _calculate_spectral_rolloff(self, freqs, magnitude, rolloff_threshold=0.85):
        """计算频谱滚降点"""
        cumsum = np.cumsum(magnitude)
        rolloff_index = np.where(cumsum >= rolloff_threshold * cumsum[-1])[0]
        return freqs[rolloff_index[0]] if len(rolloff_index) > 0 else freqs[-1]
    
    def _calculate_spectral_flux(self, magnitude):
        """计算频谱通量"""
        if len(magnitude) < 2:
            return 0
        diff = np.diff(magnitude)
        return np.sum(np.abs(diff))
    
    def _order_analysis(self, signal_data):
        """阶次分析 - 频率归一化到转速"""
        features = {}
        
        # 简化的阶次分析
        # 假设转速为600rpm (10Hz)
        assumed_rpm = 600
        fundamental_freq = assumed_rpm / 60  # 10Hz
        
        # 计算主要阶次频率
        order_freqs = [fundamental_freq * i for i in range(1, 21)]  # 1-20阶
        
        # FFT分析
        fft_data = fft(signal_data)
        freqs = fftfreq(len(signal_data), 1/self.target_sr)
        magnitude = np.abs(fft_data)
        
        # 计算各阶次幅值
        order_amplitudes = []
        for order_freq in order_freqs:
            # 找到最接近的频率索引
            freq_idx = np.argmin(np.abs(freqs - order_freq))
            if freq_idx < len(magnitude):
                order_amplitudes.append(magnitude[freq_idx])
            else:
                order_amplitudes.append(0)
        
        features['order_1_amplitude'] = order_amplitudes[0]
        features['order_2_amplitude'] = order_amplitudes[1]
        features['order_3_amplitude'] = order_amplitudes[2]
        features['order_energy'] = np.sum(np.array(order_amplitudes)**2)
        
        return features
    
    def _frequency_energy_decomposition(self, freqs, magnitude):
        """频域能量分解特征"""
        features = {}
        
        # 假设转速为600rpm (10Hz)
        fundamental_freq = 10  # Hz
        
        # 定义频段边界 (相对于转频)
        freq_ranges = {
            'vlf': (0, 0.1 * fundamental_freq),      # 极低频
            'lf': (0.1 * fundamental_freq, fundamental_freq),  # 低频
            'mf': (fundamental_freq, 10 * fundamental_freq),   # 中频
            'hf': (10 * fundamental_freq, 50 * fundamental_freq), # 高频
            'vhf': (50 * fundamental_freq, np.max(freqs))      # 极高频
        }
        
        total_energy = np.sum(magnitude**2)
        
        for band_name, (low_freq, high_freq) in freq_ranges.items():
            # 找到该频段的频率索引
            band_indices = (freqs >= low_freq) & (freqs <= high_freq)
            band_energy = np.sum(magnitude[band_indices]**2)
            
            features[f'freq_energy_{band_name}'] = band_energy
            features[f'freq_{band_name}_normalized'] = band_energy / total_energy if total_energy > 0 else 0
        
        # 高低频比
        hf_energy = features['freq_energy_hf']
        lf_energy = features['freq_energy_lf']
        features['freq_hf_lf_ratio'] = hf_energy / lf_energy if lf_energy > 0 else 0
        
        return features
    
    def _calculate_spectral_entropy(self, magnitude):
        """计算频谱熵"""
        # 归一化幅度谱
        normalized_magnitude = magnitude / np.sum(magnitude) if np.sum(magnitude) > 0 else magnitude
        
        # 计算熵
        entropy = 0
        for amp in normalized_magnitude:
            if amp > 0:
                entropy -= amp * np.log2(amp)
        
        # 归一化熵 (0-1)
        max_entropy = np.log2(len(magnitude)) if len(magnitude) > 1 else 1
        return entropy / max_entropy if max_entropy > 0 else 0
    
    def _advanced_envelope_features(self, envelope):
        """高级包络特征"""
        features = {}
        
        # 基础包络统计特征
        envelope_mean = np.mean(envelope)
        envelope_std = np.std(envelope)
        
        features.update({
            'env_peak': np.max(envelope),
            'env_rms': np.sqrt(np.mean(envelope**2)),
            'env_shape_factor': np.sqrt(np.mean(envelope**2)) / np.mean(np.abs(envelope)),
            'env_impulse_factor': np.max(envelope) / np.mean(np.abs(envelope)),
            'env_clearance_factor': np.max(envelope) / (np.mean(np.sqrt(np.abs(envelope))))**2,
            'env_coefficient_variation': envelope_std / envelope_mean if envelope_mean > 0 else 0
        })
        
        # 包络频谱分析
        try:
            # 计算包络的FFT
            envelope_fft = fft(envelope)
            envelope_freqs = fftfreq(len(envelope), 1/self.target_sr)
            envelope_magnitude = np.abs(envelope_fft)
            
            # 只取正频率部分
            positive_freqs = envelope_freqs[:len(envelope_freqs)//2]
            positive_magnitude = envelope_magnitude[:len(envelope_magnitude)//2]
            
            # 包络频谱重心
            features['env_freq_mean'] = np.sum(positive_freqs * positive_magnitude) / np.sum(positive_magnitude)
            
            # 包络峰值频率
            features['env_freq_peak'] = positive_freqs[np.argmax(positive_magnitude)]
            
            # 调制指数 (包络标准差/包络均值)
            features['env_modulation_index'] = envelope_std / envelope_mean if envelope_mean > 0 else 0
            
            # 包络能量集中度 (前10%频率的能量占比)
            sorted_indices = np.argsort(positive_magnitude)[::-1]
            top_10_percent = int(len(sorted_indices) * 0.1)
            top_energy = np.sum(positive_magnitude[sorted_indices[:top_10_percent]]**2)
            total_energy = np.sum(positive_magnitude**2)
            features['env_energy_concentration'] = top_energy / total_energy if total_energy > 0 else 0
            
            # 包络阶次幅值 (假设转频为10Hz)
            fundamental_freq = 10  # Hz
            order_1_freq = fundamental_freq
            order_2_freq = 2 * fundamental_freq
            
            order_1_idx = np.argmin(np.abs(positive_freqs - order_1_freq))
            order_2_idx = np.argmin(np.abs(positive_freqs - order_2_freq))
            
            features['env_order_1x'] = positive_magnitude[order_1_idx] if order_1_idx < len(positive_magnitude) else 0
            features['env_order_2x'] = positive_magnitude[order_2_idx] if order_2_idx < len(positive_magnitude) else 0
            
        except Exception as e:
            print(f"Advanced envelope feature extraction failed: {e}")
            # 设置默认值
            features.update({
                'env_freq_mean': 0,
                'env_freq_peak': 0,
                'env_modulation_index': 0,
                'env_energy_concentration': 0,
                'env_order_1x': 0,
                'env_order_2x': 0
            })
        
        return features
    
    def extract_time_frequency_features(self, signal_data):
        """时频域特征提取 - 使用VMD和包络分析"""
        features = {}
        
        # 包络分析
        envelope = np.abs(hilbert(signal_data))
        features.update({
            'envelope_mean': np.mean(envelope),
            'envelope_std': np.std(envelope),
            'envelope_kurtosis': stats.kurtosis(envelope),
            'envelope_skewness': stats.skew(envelope)
        })
        
        # 高级包络特征
        features.update(self._advanced_envelope_features(envelope))
        
        # 简化的VMD特征
        features.update(self._vmd_features(signal_data))
        
        # 小波变换特征
        features.update(self._wavelet_features(signal_data))
        
        return features
    
    def _vmd_features(self, signal_data):
        """变分模态分解特征"""
        features = {}
        
        # 简化的VMD实现
        # 使用经验模态分解(EMD)的简化版本
        try:
            # 这里使用简化的分解方法
            # 实际应用中可以使用PyEMD库
            
            # 分解为3个模态
            modes = self._simple_emd(signal_data, num_modes=3)
            
            for i, mode in enumerate(modes):
                features[f'vmd_mode_{i+1}_energy'] = np.sum(mode**2)
                features[f'vmd_mode_{i+1}_std'] = np.std(mode)
                features[f'vmd_mode_{i+1}_kurtosis'] = stats.kurtosis(mode)
            
            # 重构误差
            reconstructed = np.sum(modes, axis=0)
            features['vmd_reconstruction_error'] = np.mean((signal_data - reconstructed)**2)
            
        except Exception as e:
            print(f"VMD feature extraction failed: {e}")
            # 使用默认值
            for i in range(3):
                features[f'vmd_mode_{i+1}_energy'] = 0
                features[f'vmd_mode_{i+1}_std'] = 0
                features[f'vmd_mode_{i+1}_kurtosis'] = 0
            features['vmd_reconstruction_error'] = 0
        
        return features
    
    def _simple_emd(self, signal_data, num_modes=3):
        """简化的经验模态分解"""
        modes = []
        residual = signal_data.copy()
        
        for _ in range(num_modes):
            # 简化的分解过程
            # 实际应用中应该使用完整的EMD算法
            
            # 找到局部极值
            maxima_indices = find_peaks(residual)[0]
            minima_indices = find_peaks(-residual)[0]
            
            if len(maxima_indices) > 1 and len(minima_indices) > 1:
                # 插值得到上下包络
                maxima_values = residual[maxima_indices]
                minima_values = residual[minima_indices]
                
                # 简化的包络估计
                upper_envelope = np.interp(np.arange(len(residual)), maxima_indices, maxima_values)
                lower_envelope = np.interp(np.arange(len(residual)), minima_indices, minima_values)
                
                # 计算均值
                mean_envelope = (upper_envelope + lower_envelope) / 2
                
                # 提取模态
                mode = residual - mean_envelope
                modes.append(mode)
                residual = mean_envelope
            else:
                modes.append(residual)
                break
        
        return modes
    
    def _wavelet_features(self, signal_data):
        """小波变换特征"""
        features = {}
        
        try:
            # 使用简化的离散小波变换
            # 实际应用中可以使用PyWavelets库
            
            # 简化的多尺度分析
            scales = [2, 4, 8, 16]
            
            for scale in scales:
                # 简化的尺度分析
                downsampled = signal_data[::scale]
                if len(downsampled) > 10:
                    features[f'wavelet_scale_{scale}_energy'] = np.sum(downsampled**2)
                    features[f'wavelet_scale_{scale}_std'] = np.std(downsampled)
                else:
                    features[f'wavelet_scale_{scale}_energy'] = 0
                    features[f'wavelet_scale_{scale}_std'] = 0
            
        except Exception as e:
            print(f"Wavelet feature extraction failed: {e}")
            for scale in [2, 4, 8, 16]:
                features[f'wavelet_scale_{scale}_energy'] = 0
                features[f'wavelet_scale_{scale}_std'] = 0
        
        return features
    
    def extract_fault_frequency_features(self, signal_data, rpm=600):
        """提取故障特征频率分析特征"""
        features = {}
        
        # 计算轴承故障频率
        fault_freqs = self._calculate_fault_frequencies(rpm)
        
        # FFT分析
        fft_data = fft(signal_data)
        freqs = fftfreq(len(signal_data), 1/self.target_sr)
        magnitude = np.abs(fft_data)
        
        # 只取正频率部分
        positive_freqs = freqs[:len(freqs)//2]
        positive_magnitude = magnitude[:len(magnitude)//2]
        
        # 获取各故障频率的幅值
        features['fault_bpfo_amplitude'] = self._get_fault_frequency_amplitude(positive_freqs, positive_magnitude, fault_freqs['BPFO'])
        features['fault_bpfi_amplitude'] = self._get_fault_frequency_amplitude(positive_freqs, positive_magnitude, fault_freqs['BPFI'])
        features['fault_bsf_amplitude'] = self._get_fault_frequency_amplitude(positive_freqs, positive_magnitude, fault_freqs['BSF'])
        features['fault_ftf_amplitude'] = self._get_fault_frequency_amplitude(positive_freqs, positive_magnitude, fault_freqs['FTF'])
        
        # 基频幅值 (用于计算比值)
        fundamental_idx = np.argmin(np.abs(positive_freqs - fault_freqs['fundamental']))
        fundamental_amplitude = positive_magnitude[fundamental_idx] if fundamental_idx < len(positive_magnitude) else 1.0
        
        # 故障频率比值 (消除转速和负载影响)
        features['fault_bpfo_ratio'] = features['fault_bpfo_amplitude'] / fundamental_amplitude if fundamental_amplitude > 0 else 0
        features['fault_bpfi_ratio'] = features['fault_bpfi_amplitude'] / fundamental_amplitude if fundamental_amplitude > 0 else 0
        features['fault_bsf_ratio'] = features['fault_bsf_amplitude'] / fundamental_amplitude if fundamental_amplitude > 0 else 0
        features['fault_ftf_ratio'] = features['fault_ftf_amplitude'] / fundamental_amplitude if fundamental_amplitude > 0 else 0
        
        # 归一化故障特征 (消除信号强度影响)
        total_energy = np.sum(positive_magnitude**2)
        features['norm_bpfo'] = features['fault_bpfo_amplitude'] / np.sqrt(total_energy) if total_energy > 0 else 0
        features['norm_bpfi'] = features['fault_bpfi_amplitude'] / np.sqrt(total_energy) if total_energy > 0 else 0
        features['norm_bsf'] = features['fault_bsf_amplitude'] / np.sqrt(total_energy) if total_energy > 0 else 0
        features['norm_ftf'] = features['fault_ftf_amplitude'] / np.sqrt(total_energy) if total_energy > 0 else 0
        
        # 故障频率交叉比值
        features['bpfo_bpfi_ratio'] = features['fault_bpfo_amplitude'] / features['fault_bpfi_amplitude'] if features['fault_bpfi_amplitude'] > 0 else 0
        features['bsf_bpfo_ratio'] = features['fault_bsf_amplitude'] / features['fault_bpfo_amplitude'] if features['fault_bpfo_amplitude'] > 0 else 0
        
        # 综合故障指标
        fault_amplitudes = [features['fault_bpfo_amplitude'], features['fault_bpfi_amplitude'], 
                          features['fault_bsf_amplitude'], features['fault_ftf_amplitude']]
        
        features['fault_energy_total'] = np.sum(np.array(fault_amplitudes)**2)
        features['fault_dominance'] = np.max(fault_amplitudes) / np.sum(fault_amplitudes) if np.sum(fault_amplitudes) > 0 else 0
        features['norm_total_fault_ratio'] = features['fault_energy_total'] / total_energy if total_energy > 0 else 0
        
        # 健康指标 (0-1范围，1表示健康)
        max_fault_ratio = 0.1  # 经验阈值
        features['health_indicator'] = 1.0 / (1.0 + features['norm_total_fault_ratio'] / max_fault_ratio)
        
        # 故障指示器 (综合考虑多个因素)
        fault_scores = [
            features['fault_bpfo_ratio'] * 0.3,  # 外圈权重
            features['fault_bpfi_ratio'] * 0.3,  # 内圈权重
            features['fault_bsf_ratio'] * 0.25,  # 滚珠权重
            features['fault_ftf_ratio'] * 0.15   # 保持架权重
        ]
        features['fault_indicator'] = np.sum(fault_scores)
        
        return features
    
    def extract_advanced_signal_features(self, signal_data):
        """提取高级信号分析特征"""
        features = {}
        
        # STFT时频特征
        features.update(self._stft_features(signal_data))
        
        # RQA非线性特征
        features.update(self._rqa_features(signal_data))
        
        # GASF图像特征
        features.update(self._gasf_features(signal_data))
        
        # 倒谱分析特征
        features.update(self._cepstral_features(signal_data))
        
        return features
    
    def _stft_features(self, signal_data):
        """STFT时频特征"""
        features = {}
        
        try:
            # 计算STFT
            f, t, Zxx = stft(signal_data, fs=self.target_sr, nperseg=256, noverlap=128)
            magnitude = np.abs(Zxx)
            
            # 时频重心
            features['stft_freq_centroid'] = np.sum(f[:, np.newaxis] * magnitude) / np.sum(magnitude)
            features['stft_time_centroid'] = np.sum(t[np.newaxis, :] * magnitude) / np.sum(magnitude)
            
            # 频率和时间熵
            freq_probs = np.sum(magnitude, axis=1) / np.sum(magnitude)
            time_probs = np.sum(magnitude, axis=0) / np.sum(magnitude)
            
            features['stft_freq_entropy'] = -np.sum(freq_probs * np.log2(freq_probs + 1e-10))
            features['stft_time_entropy'] = -np.sum(time_probs * np.log2(time_probs + 1e-10))
            
            # 频谱平坦度
            features['stft_spectral_flatness'] = np.exp(np.mean(np.log(magnitude + 1e-10))) / np.mean(magnitude)
            
            # 峰均比
            features['stft_peak_to_average'] = np.max(magnitude) / np.mean(magnitude)
            
        except Exception as e:
            print(f"STFT feature extraction failed: {e}")
            features.update({
                'stft_freq_centroid': 0, 'stft_time_centroid': 0,
                'stft_freq_entropy': 0, 'stft_time_entropy': 0,
                'stft_spectral_flatness': 0, 'stft_peak_to_average': 0
            })
        
        return features
    
    def _rqa_features(self, signal_data):
        """递归量化分析(RQA)特征 - 平衡版本"""
        features = {}
        
        try:
            # 使用合理的信号长度，既保证特征质量又控制计算复杂度
            if len(signal_data) > 1024:
                # 使用下采样而不是简单截断，保留信号特征
                step = len(signal_data) // 1024
                signal_data = signal_data[::step][:1024]
            
            # 创建相空间重构 (嵌入维度=3, 延迟=1)
            embedded = self._phase_space_reconstruction(signal_data, dimension=3, delay=1)
            
            if embedded.shape[0] > 20:  # 提高最小要求
                # 为大型数据集使用采样策略
                if embedded.shape[0] > 200:
                    # 均匀采样200个点
                    indices = np.linspace(0, embedded.shape[0]-1, 200, dtype=int)
                    embedded_sample = embedded[indices]
                else:
                    embedded_sample = embedded
                
                # 计算距离矩阵
                distances = squareform(pdist(embedded_sample))
                
                # 自适应阈值计算
                threshold = np.percentile(distances, 10)  # 使用10%分位数作为阈值
                recurrence_matrix = distances < threshold
                
                # 递归率
                features['rqa_recurrence_rate'] = np.sum(recurrence_matrix) / (recurrence_matrix.shape[0] ** 2)
                
                # 改进的确定性计算 - 检测真正的对角线结构
                diagonal_lines = []
                min_line_length = 2
                
                # 检查主对角线附近的递归结构
                for offset in range(1, min(20, len(recurrence_matrix))):
                    i = 0
                    while i < len(recurrence_matrix) - offset:
                        if recurrence_matrix[i, i + offset]:
                            line_length = 1
                            j = i + 1
                            while j < len(recurrence_matrix) - offset and recurrence_matrix[j, j + offset]:
                                line_length += 1
                                j += 1
                            if line_length >= min_line_length:
                                diagonal_lines.append(line_length)
                            i = j
                        else:
                            i += 1
                
                if diagonal_lines:
                    features['rqa_determinism'] = len(diagonal_lines) / max(1, np.sum(recurrence_matrix))
                    features['rqa_avg_diagonal_length'] = np.mean(diagonal_lines)
                    features['rqa_max_diagonal_length'] = np.max(diagonal_lines)
                else:
                    features['rqa_determinism'] = 0
                    features['rqa_avg_diagonal_length'] = 0
                    features['rqa_max_diagonal_length'] = 0
                
                # 改进的层流性计算 - 检测垂直线结构
                vertical_lines = []
                for j in range(len(recurrence_matrix)):
                    i = 0
                    while i < len(recurrence_matrix):
                        if recurrence_matrix[i, j]:
                            line_length = 1
                            k = i + 1
                            while k < len(recurrence_matrix) and recurrence_matrix[k, j]:
                                line_length += 1
                                k += 1
                            if line_length >= min_line_length:
                                vertical_lines.append(line_length)
                            i = k
                        else:
                            i += 1
                
                if vertical_lines:
                    features['rqa_laminarity'] = len(vertical_lines) / max(1, np.sum(recurrence_matrix))
                    features['rqa_trapping_time'] = np.mean(vertical_lines)
                else:
                    features['rqa_laminarity'] = 0
                    features['rqa_trapping_time'] = 0
                
                # 递归熵 - 基于对角线长度分布
                if diagonal_lines:
                    hist, _ = np.histogram(diagonal_lines, bins=min(10, len(set(diagonal_lines))), density=True)
                    hist = hist[hist > 0]
                    features['rqa_entropy'] = -np.sum(hist * np.log2(hist + 1e-10))
                else:
                    features['rqa_entropy'] = 0
                    
            else:
                features.update({
                    'rqa_recurrence_rate': 0, 'rqa_determinism': 0,
                    'rqa_avg_diagonal_length': 0, 'rqa_max_diagonal_length': 0,
                    'rqa_laminarity': 0, 'rqa_trapping_time': 0, 'rqa_entropy': 0
                })
                
        except Exception as e:
            print(f"RQA feature extraction failed: {e}")
            features.update({
                'rqa_recurrence_rate': 0, 'rqa_determinism': 0,
                'rqa_avg_diagonal_length': 0, 'rqa_max_diagonal_length': 0,
                'rqa_laminarity': 0, 'rqa_trapping_time': 0, 'rqa_entropy': 0
            })
        
        return features
    
    def _phase_space_reconstruction(self, signal, dimension=3, delay=1):
        """相空间重构"""
        N = len(signal)
        embedded = np.zeros((N - (dimension-1)*delay, dimension))
        
        for i in range(dimension):
            embedded[:, i] = signal[i*delay:N - (dimension-1-i)*delay]
        
        return embedded
    
    def _gasf_features(self, signal_data):
        """Gramian Angular Field (GASF)特征 - 平衡版本"""
        features = {}
        
        try:
            # 使用合理的信号长度，保证特征质量
            if len(signal_data) > 256:
                # 使用下采样保留信号特征
                step = len(signal_data) // 256
                signal_data = signal_data[::step][:256]
            elif len(signal_data) < 32:
                # 信号太短，用零填充
                signal_data = np.pad(signal_data, (0, 32 - len(signal_data)), 'constant')
            
            # 归一化到[-1, 1]
            signal_range = np.max(signal_data) - np.min(signal_data)
            if signal_range > 1e-10:
                normalized = 2 * (signal_data - np.min(signal_data)) / signal_range - 1
            else:
                normalized = np.zeros_like(signal_data)
            
            # 为了计算效率，对于长信号使用分块计算
            if len(normalized) > 128:
                # 分成几个重叠的块来计算GASF特征
                block_size = 128
                overlap = 32
                step_size = block_size - overlap
                
                block_features = []
                for start in range(0, len(normalized) - block_size + 1, step_size):
                    block = normalized[start:start + block_size]
                    block_gasf = self._compute_gasf_block(block)
                    block_features.append(block_gasf)
                
                if block_features:
                    # 合并所有块的特征
                    gasf_stats = np.concatenate(block_features)
                    features['gasf_mean'] = np.mean(gasf_stats)
                    features['gasf_std'] = np.std(gasf_stats)
                    features['gasf_contrast'] = np.std(gasf_stats) / (np.mean(gasf_stats) + 1e-10)
                    features['gasf_uniformity'] = np.mean(gasf_stats**2)
                    features['gasf_symmetry'] = 1.0  # 对于分块方法，假设对称性
                    features['gasf_diagonal_mean'] = np.mean(gasf_stats)
                else:
                    self._set_default_gasf_features(features)
            else:
                # 对于短信号，使用向量化的完整GASF计算
                phi = np.arccos(np.clip(normalized, -1, 1))
                phi_i, phi_j = np.meshgrid(phi, phi, indexing='ij')
                gasf = np.cos(phi_i + phi_j)
                
                # GASF统计特征
                features['gasf_mean'] = np.mean(gasf)
                features['gasf_std'] = np.std(gasf)
                features['gasf_contrast'] = np.std(gasf) / (np.mean(gasf) + 1e-10)
                
                # 均匀性 (能量集中度)
                features['gasf_uniformity'] = np.sum(gasf**2) / (gasf.shape[0] * gasf.shape[1])
                
                # 对称性
                upper_triangle = np.triu(gasf, k=1)
                lower_triangle = np.tril(gasf, k=-1)
                symmetry_diff = np.abs(upper_triangle - lower_triangle.T)
                features['gasf_symmetry'] = 1 - np.mean(symmetry_diff)
                
                # 对角线均值
                features['gasf_diagonal_mean'] = np.mean(np.diag(gasf))
            
        except Exception as e:
            print(f"GASF feature extraction failed: {e}")
            self._set_default_gasf_features(features)
        
        return features
    
    def _compute_gasf_block(self, signal_block):
        """计算单个信号块的GASF特征"""
        try:
            phi = np.arccos(np.clip(signal_block, -1, 1))
            phi_i, phi_j = np.meshgrid(phi, phi, indexing='ij')
            gasf = np.cos(phi_i + phi_j)
            
            # 返回关键统计特征
            return np.array([
                np.mean(gasf),
                np.std(gasf),
                np.mean(np.diag(gasf)),
                np.sum(gasf**2) / gasf.size,
                np.max(gasf),
                np.min(gasf)
            ])
        except:
            return np.zeros(6)
    
    def _set_default_gasf_features(self, features):
        """设置默认的GASF特征值"""
        features.update({
            'gasf_mean': 0, 'gasf_std': 0, 'gasf_contrast': 0,
            'gasf_uniformity': 0, 'gasf_symmetry': 0, 'gasf_diagonal_mean': 0
        })
    
    def _cepstral_features(self, signal_data):
        """倒谱分析特征"""
        features = {}
        
        try:
            # 计算功率谱
            freqs, psd = welch(signal_data, fs=self.target_sr, nperseg=512)
            
            # 计算倒谱 (功率谱的对数再FFT)
            log_psd = np.log(psd + 1e-10)
            cepstrum = np.abs(fft(log_psd))
            
            # 倒频率 (quefrency)
            quefrency = np.arange(len(cepstrum)) / self.target_sr
            
            # 低倒频率成分 (对应谐波族)
            low_quefrency_mask = quefrency < 0.01  # < 10ms
            features['cepstral_low_quefrency'] = np.sum(cepstrum[low_quefrency_mask])
            
            # 高倒频率成分 (对应冲击)
            high_quefrency_mask = (quefrency > 0.01) & (quefrency < 0.1)
            features['cepstral_high_quefrency'] = np.sum(cepstrum[high_quefrency_mask])
            
            # 倒谱峰值
            features['cepstral_peak'] = np.max(cepstrum)
            
        except Exception as e:
            print(f"Cepstral feature extraction failed: {e}")
            features.update({
                'cepstral_low_quefrency': 0,
                'cepstral_high_quefrency': 0,
                'cepstral_peak': 0
            })
        
        return features
    
    def extract_all_features(self, signal_data):
        """提取所有特征 - 智能版本"""
        features = {}
        
        # 检查信号质量
        signal_quality = self._assess_signal_quality(signal_data)
        
        # 基础特征（总是计算）
        features.update(self.extract_time_domain_features(signal_data))
        features.update(self.extract_frequency_domain_features(signal_data))
        
        # 根据信号质量决定是否计算高级特征
        if signal_quality['sufficient_length'] and signal_quality['adequate_variation']:
            # 时频域特征
            features.update(self.extract_time_frequency_features(signal_data))
            
            # 故障特征频率分析特征
            features.update(self.extract_fault_frequency_features(signal_data))
            
            # 高级信号分析特征
            features.update(self.extract_advanced_signal_features(signal_data))
        else:
            # 信号质量不足，使用默认值
            features.update(self._get_default_advanced_features())
        
        return features
    
    def _assess_signal_quality(self, signal_data):
        """评估信号质量"""
        quality = {
            'sufficient_length': len(signal_data) >= 512,  # 至少512个采样点
            'adequate_variation': np.std(signal_data) > 1e-6,  # 有足够的变化
            'not_constant': len(np.unique(signal_data)) > 10,  # 不是常数信号
            'finite_values': np.all(np.isfinite(signal_data))  # 所有值都是有限的
        }
        return quality
    
    def _get_default_advanced_features(self):
        """获取默认的高级特征值"""
        default_features = {}
        
        # 时频域特征默认值
        wavelet_features = [f'wavelet_scale_{i}_{stat}' for i in [1,2,4,8] for stat in ['mean', 'std', 'energy']]
        for feature in wavelet_features:
            default_features[feature] = 0
        
        default_features.update({
            'stft_peak_freq': 0, 'stft_bandwidth': 0, 'stft_spectral_centroid': 0
        })
        
        # 故障频率特征默认值
        default_features.update({
            'bpfi_amplitude': 0, 'bpfo_amplitude': 0, 'bsf_amplitude': 0, 'ftf_amplitude': 0,
            'harmonic_bpfi': 0, 'harmonic_bpfo': 0, 'harmonic_bsf': 0,
            'fault_freq_energy_ratio': 0, 'envelope_fault_indicators': 0
        })
        
        # STFT特征默认值
        default_features.update({
            'stft_freq_centroid': 0, 'stft_time_centroid': 0,
            'stft_freq_entropy': 0, 'stft_time_entropy': 0,
            'stft_spectral_flatness': 0, 'stft_peak_to_average': 0
        })
        
        # RQA特征默认值
        default_features.update({
            'rqa_recurrence_rate': 0, 'rqa_determinism': 0,
            'rqa_avg_diagonal_length': 0, 'rqa_max_diagonal_length': 0,
            'rqa_laminarity': 0, 'rqa_trapping_time': 0, 'rqa_entropy': 0
        })
        
        # GASF特征默认值
        default_features.update({
            'gasf_mean': 0, 'gasf_std': 0, 'gasf_contrast': 0,
            'gasf_uniformity': 0, 'gasf_symmetry': 0, 'gasf_diagonal_mean': 0
        })
        
        # 倒谱特征默认值
        default_features.update({
            'cepstral_low_quefrency': 0, 'cepstral_high_quefrency': 0, 'cepstral_peak': 0
        })
        
        return default_features
    
    def build_comprehensive_dataset(self):
        """构建全面的数据集"""
        print("Building comprehensive dataset...")
        
        source_features, target_features = [], []
        source_labels = []
        
        # 处理源域数据
        print(f"Processing {len(self.source_data)} source files...")
        start_time = time.time()
        
        for i, (filename, data_info) in enumerate(self.source_data.items()):
            file_start_time = time.time()
            print(f"  Processing source file {i+1}/{len(self.source_data)}: {filename}")
            segments = self.preprocess_signal(data_info['data'], data_info['sampling_rate'])
            
            for j, segment in enumerate(segments[:3]):  # 使用3个分段
                segment_start_time = time.time()
                features = self.extract_all_features(segment)
                source_features.append(features)
                source_labels.append(data_info['fault_type'])
                
                segment_time = time.time() - segment_start_time
                print(f"    Segment {j+1}/3 completed in {segment_time:.2f}s ({len(features)} features)")
            
            file_time = time.time() - file_start_time
            avg_time_per_file = (time.time() - start_time) / (i + 1)
            remaining_files = len(self.source_data) - (i + 1)
            eta = remaining_files * avg_time_per_file
            
            print(f"    File completed in {file_time:.2f}s. ETA: {eta/60:.1f} minutes")
        
        # 处理目标域数据
        print(f"Processing {len(self.target_data)} target files...")
        target_start_time = time.time()
        
        for i, (filename, data_info) in enumerate(self.target_data.items()):
            print(f"  Processing target file {i+1}/{len(self.target_data)}: {filename}")
            segments = self.preprocess_signal(data_info['data'], data_info['sampling_rate'])
            
            for j, segment in enumerate(segments[:3]):  # 使用3个分段
                features = self.extract_all_features(segment)
                target_features.append(features)
        
        # 创建DataFrame
        source_df = pd.DataFrame(source_features)
        source_df['domain'] = 'Source'
        source_df['label'] = source_labels
        
        target_df = pd.DataFrame(target_features)
        target_df['domain'] = 'Target'
        
        self.dataset = pd.concat([source_df, target_df], ignore_index=True)
        
        print(f"Comprehensive dataset built: {len(source_df)} source samples, {len(target_df)} target samples")
        print(f"Total features: {len(source_df.columns) - 2}")  # 减去domain和label列
        print(f"Source labels: {dict(pd.Series(source_labels).value_counts())}")
        
        return self.dataset
    
    def plot_domain_feature_distributions(self, save_path=None):
        """绘制源域和目标域特征分布对比"""
        # 选择部分重要特征进行可视化
        feature_cols = [col for col in self.dataset.columns if col not in ['domain', 'label']]
        important_features = feature_cols[:12]  # 选择前12个特征
        
        fig, axes = plt.subplots(3, 4, figsize=(20, 15))
        axes = axes.flatten()
        
        for i, feature in enumerate(important_features):
            if i < len(axes):
                # 源域和目标域数据
                source_data = self.dataset[self.dataset['domain'] == 'Source'][feature]
                target_data = self.dataset[self.dataset['domain'] == 'Target'][feature]
                
                # 绘制KDE图
                axes[i].hist(source_data, bins=30, alpha=0.7, label='Source', density=True, color='blue')
                axes[i].hist(target_data, bins=30, alpha=0.7, label='Target', density=True, color='red')
                axes[i].set_title(f'{feature}')
                axes[i].legend()
                axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_feature_robustness(self):
        """分析特征跨域鲁棒性"""
        print("\n=== Feature Robustness Analysis ===")
        
        feature_cols = [col for col in self.dataset.columns if col not in ['domain', 'label']]
        robustness_scores = {}
        
        for feature in feature_cols:
            source_data = self.dataset[self.dataset['domain'] == 'Source'][feature]
            target_data = self.dataset[self.dataset['domain'] == 'Target'][feature]
            
            # 计算Wasserstein距离
            from scipy.stats import wasserstein_distance
            wd = wasserstein_distance(source_data, target_data)
            
            # 计算重叠度
            min_val = min(source_data.min(), target_data.min())
            max_val = max(source_data.max(), target_data.max())
            
            # 创建直方图
            bins = np.linspace(min_val, max_val, 50)
            source_hist, _ = np.histogram(source_data, bins=bins, density=True)
            target_hist, _ = np.histogram(target_data, bins=bins, density=True)
            
            # 计算重叠面积
            overlap = np.minimum(source_hist, target_hist)
            overlap_score = np.sum(overlap) / np.sum(np.maximum(source_hist, target_hist))
            
            robustness_scores[feature] = {
                'wasserstein_distance': wd,
                'overlap_score': overlap_score,
                'robustness_score': 1 / (1 + wd) * overlap_score
            }
        
        # 按鲁棒性得分排序
        sorted_features = sorted(robustness_scores.items(), 
                               key=lambda x: x[1]['robustness_score'], reverse=True)
        
        print("Top 10 most robust features:")
        for i, (feature, scores) in enumerate(sorted_features[:10]):
            print(f"{i+1:2d}. {feature:25s} - Robustness: {scores['robustness_score']:.4f}")
        
        return robustness_scores

def main():
    """主函数"""


    current_path = os.path.abspath(os.path.dirname(__file__))
    last_path = os.path.abspath(os.path.join(current_path,".."))
    data_path = os.path.join(last_path,"datasets")
    
    
    # 创建特征提取器
    extractor = ComprehensiveFeatureExtractor(data_path)
    
    # 加载数据
    extractor.load_data()
    
    # 构建全面数据集
    dataset = extractor.build_comprehensive_dataset()
    
    # 保存数据集
    dataset.to_csv(os.path.join(last_path,"05_junlan_method","comprehensive_featuresV2.csv"), index=False)
    print("Comprehensive features saved to comprehensive_featuresV2.csv")
    
    # 绘制特征分布
    extractor.plot_domain_feature_distributions(save_path=os.path.join(last_path,"05_junlan_method","comprehensive_feature_distributions.png"))
    # 分析特征鲁棒性
    robustness_scores = extractor.analyze_feature_robustness()
    
    return extractor, dataset

if __name__ == "__main__":
    extractor, dataset = main()
