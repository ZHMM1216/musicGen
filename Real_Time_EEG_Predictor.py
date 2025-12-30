"""
===================================================================================
脑电助眠系统 - 实时预测器 (Real-Time EEG Predictor)
===================================================================================

项目背景：
    本系统旨在通过实时监测用户的脑电信号（EEG），智能判断用户的放松/专注状态，
    并自动生成适合当前状态的助眠音乐提示词（Prompt），用于驱动 MusicGen 等音乐生成模型。

系统架构（三层设计）：
    1. 感知层 (Perception Layer)：深度学习模型 EEGBiFormer 实时分类 Alert/Relaxed
    2. 信号处理层 (Signal Processing)：计算 Alpha/Theta 等脑波功率特征
    3. 决策层 (Decision Layer)：融合模型输出和物理特征，生成音乐 Prompt

核心流程：
    原始EEG数据 -> 滤波预处理 -> 深度学习推理 -> 信号特征提取 -> 决策引擎 -> 音乐Prompt

===================================================================================
"""

# ==========================================
# 库导入说明
# ==========================================
import torch              # PyTorch 深度学习框架，用于加载和运行神经网络模型
import torch.nn as nn     # PyTorch 神经网络模块
import numpy as np        # 数值计算库，用于数组操作和数学运算
import os                 # 操作系统接口，用于文件路径处理
import glob               # 文件路径模式匹配，用于批量读取文件
import pandas as pd       # 数据处理库，用于读取 CSV 格式的 EEG 数据
from serial import Serial # 串口通信库，用于实时接收硬件设备的 EEG 数据（可选）
from scipy.signal import butter, filtfilt, welch  # 信号处理工具：滤波器设计、零相位滤波、功率谱估计
from collections import deque, Counter  # deque: 高效的双端队列，用于滑动窗口缓冲区
import time               # 时间相关函数（本代码中暂未使用，但可用于性能分析）



# ==========================================
# 1. 信号处理工具函数
# ==========================================

def bandpass_filter(data, sampling_rate, lowcut, highcut):
    """
    巴特沃斯带通滤波器 (Butterworth Bandpass Filter)
    
    功能：
        去除 EEG 信号中的低频漂移（如头部移动）和高频噪声（如肌电干扰），
        只保留有效的脑电频段（通常为 0.5-40Hz）。
    
    参数：
        data (np.ndarray): 原始 EEG 数据，形状为 (时间点数, 通道数)，例如 (404, 16)
        sampling_rate (int): 采样率，单位 Hz，本项目中为 202 Hz
        lowcut (float): 截止频率下限，单位 Hz，例如 0.5 Hz
        highcut (float): 截止频率上限，单位 Hz，例如 40 Hz
    
    返回：
        np.ndarray: 滤波后的数据，形状与输入相同
    
    原理：
        1. 计算奈奎斯特频率 (Nyquist Frequency)：采样率的一半，是能处理的最高频率
        2. 将截止频率归一化到 [0, 1] 区间
        3. 使用 butter() 设计 4 阶巴特沃斯滤波器的系数 (b, a)
        4. 使用 filtfilt() 进行零相位滤波（前向+后向滤波，避免相位失真）
    
    注意：
        - axis=0 表示沿时间轴滤波，不对通道间混淆
        - 使用 float64 精度以提高数值稳定性
    """
    # 步骤 1: 计算奈奎斯特频率
    nyq = 0.5 * sampling_rate  # 例如：202 / 2 = 101 Hz
    
    # 步骤 2: 归一化截止频率
    low = lowcut / nyq   # 例如：0.5 / 101 ≈ 0.00495
    high = highcut / nyq # 例如：40 / 101 ≈ 0.396
    
    # 步骤 3: 设计滤波器系数
    # order=4: 4阶滤波器，阶数越高，过渡带越陡峭，但计算量越大
    # btype='band': 带通滤波器（保留 low 到 high 之间的频率）
    b, a = butter(4, [low, high], btype='band')
    
    # 步骤 4: 零相位滤波
    # filtfilt 会先正向滤波一次，再反向滤波一次，消除相位延迟
    # axis=0: 沿第 0 维（时间轴）滤波
    return filtfilt(b, a, data.astype(np.float64), axis=0)

def calculate_band_powers(data, fs=202):
    """
    计算 EEG 数据的脑波频段功率 (Band Power Calculation)
    
    功能：
        将时域 EEG 信号转换为频域，计算 Theta、Alpha、Beta 三个关键频段的绝对功率。
        这些物理特征可以辅助深度学习模型，提高决策的可解释性。
    
    参数：
        data (np.ndarray): 滤波后的 EEG 数据，形状为 (通道数, 时间点数)，例如 (16, 404)
                          注意：这里需要转置后的数据！
        fs (int): 采样率，单位 Hz，默认 202 Hz
    
    返回：
        dict: 包含三个频段功率的字典，例如：
              {'theta': 123456.78, 'alpha': 234567.89, 'beta': 345678.90}
    
    脑波频段说明：
        - Theta (θ, 4-8 Hz)：深度放松、困倦、潜意识活动
        - Alpha (α, 8-13 Hz)：闭眼静息、放松、心流状态
        - Beta (β, 13-30 Hz)：清醒、专注、焦虑、逻辑思考
    
    原理：
        1. 空间平均：将 16 个通道的数据取平均，得到全脑的平均信号
        2. Welch 方法：将信号分段，对每段做 FFT，然后平均，得到平滑的功率谱密度 (PSD)
        3. 频段积分：使用梯形法则计算每个频段下 PSD 曲线的面积，即绝对功率
    
    注意：
        - nperseg=fs 意味着每段长度为 1 秒，频率分辨率约为 1 Hz
        - 绝对功率的单位为 μV²（微伏平方）
    """
    # 步骤 1: 定义脑波频段范围（单位：Hz）
    bands = {
        'theta': (4, 8),    # Theta 波：4-8 Hz
        'alpha': (8, 13),   # Alpha 波：8-13 Hz
        'beta': (13, 30)    # Beta 波：13-30 Hz
    }
    
    # 步骤 2: 空间平均（跨通道平均）
    # 输入 data 形状：(16, 404) -> 输出 avg_data 形状：(404,)
    # 这样做的原因：简化计算，获得全脑的平均活动模式
    avg_data = np.mean(data, axis=0) 
    
    # 步骤 3: 使用 Welch 方法计算功率谱密度 (Power Spectral Density, PSD)
    # freqs: 频率轴，例如 [0, 1, 2, ..., 101] Hz
    # psd: 对应每个频率的功率密度值，单位 μV²/Hz
    # nperseg=fs: 每段长度为采样率（即 1 秒的数据），保证频率分辨率为 1 Hz
    freqs, psd = welch(avg_data, fs, nperseg=fs)
    
    # 步骤 4: 计算各频段的绝对功率（积分）
    powers = {}
    for band, (low, high) in bands.items():
        # 4.1 找到对应频率范围的索引掩码
        # 例如：对于 alpha (8-13 Hz)，找到 freqs 中所有 >= 8 且 <= 13 的索引
        idx_band = np.logical_and(freqs >= low, freqs <= high)
        
        # 4.2 使用梯形法则 (Trapezoidal Rule) 计算曲线下面积
        # 这就是该频段的绝对功率，单位 μV²
        powers[band] = np.trapz(psd[idx_band], freqs[idx_band])
        
    return powers

# ==========================================
# 2. 决策引擎 (Decision Layer)
# ==========================================

class DecisionEngine:
    """
    决策引擎：融合深度学习模型输出和物理信号特征，生成音乐生成提示词
    
    设计理念：
        单纯依赖深度学习模型可能存在"黑盒"问题，难以解释。
        通过引入物理可解释的脑波特征（Alpha/Theta 比值），可以：
        1. 提高系统的鲁棒性（当模型不确定时，物理特征可以辅助决策）
        2. 增强可解释性（用户可以理解为什么系统做出某个决策）
        3. 实现平滑过渡（避免音乐风格突变）
    
    核心指标：
        放松指数 R (Relaxation Index)：0 到 1 之间的连续值
        - R 接近 0：用户处于高度紧张/专注状态 -> 播放舒缓的环境音
        - R 接近 0.5：用户处于中等状态 -> 播放轻柔的钢琴音乐
        - R 接近 1：用户已深度放松 -> 播放深度睡眠音乐（Theta 波音乐）
    """
    
    def __init__(self):
        """
        初始化决策引擎，定义音乐生成提示词模板
        
        Prompt 设计原则（深度优化版）：
            1. 明确音乐风格和流派（lo-fi, ambient, cinematic）
            2. 精确指定 BPM（60 bpm, 40 bpm）和频率（432Hz, theta waves）
            3. 具体乐器描述（cello, piano, drone）
            4. 环境音效（rain sounds, nature sounds, deep space）
            5. 情绪氛围和音质（comforting, ethereal, high fidelity）
        
        这些 Prompt 将直接输入到 MusicGen 或其他音乐生成模型中。
        """
        # [修改] 深度优化的 Prompt 策略：加入 BPM、具体乐器 (Cello, Piano) 和环境音
        self.prompts = {
            # 状态：紧张 (R < 0.4) -> 策略：Lo-fi 降噪，心率同步
            'high_stress': "lo-fi chill beat, gentle rain sounds, soft piano chords, 60 bpm, comforting atmosphere, high fidelity, stress relief",
            
            # 状态：中性 (0.4 <= R < 0.7) -> 策略：加入大提琴和自然声，引导放松
            'neutral': "ambient cinematic music, slow tempo cello and piano, steady rhythm, ethereal nature sounds, peaceful, emotional, 432Hz",
            
            # 状态：放松 (R >= 0.7) -> 策略：Theta 波与 Drone 音乐，维持深度睡眠
            'relaxed': "deep sleep meditation music, theta waves, ambient drone, 40 bpm, very slow, minimal melodies, deep space atmosphere"
        }

    def compute_relaxation_index(self, alpha_power, theta_power, model_prob_relaxed):
        """
        计算综合放松指数 R (Relaxation Index)
        
        公式：
            R = w1 * norm(Alpha/Theta) + w3 * P(Relaxed)
            
            其中：
            - norm(Alpha/Theta): 归一化的 Alpha/Theta 比值（物理特征）
            - P(Relaxed): 深度学习模型预测的 "Relaxed" 类别概率
            - w1, w3: 权重系数，控制两种特征的重要性
        
        参数：
            alpha_power (float): Alpha 波段的绝对功率，单位 μV²
            theta_power (float): Theta 波段的绝对功率，单位 μV²
            model_prob_relaxed (float): 模型预测的 Relaxed 概率，范围 [0, 1]
        
        返回：
            float: 放松指数 R，范围 [0, 1]
        
        设计思路：
            1. 物理特征（Alpha/Theta）占 40%：提供可解释性和鲁棒性
            2. 深度学习模型占 60%：利用模型的强大模式识别能力
            3. 可根据实际体验调整权重比例
        """
        # 步骤 1: 防止除以零的安全措施
        # 如果功率值过小（接近 0），设置为一个极小值
        if theta_power <= 1e-9: 
            theta_power = 1e-9
        if alpha_power <= 1e-9: 
            alpha_power = 1e-9

        # 步骤 2: 计算 Alpha/Theta 比值
        # 生理学意义：该比值越高，通常代表越放松（Alpha 波增强）
        ratio_at = alpha_power / theta_power
        
        # 步骤 3: 归一化到 [0, 1] 区间
        # 假设正常情况下 Alpha/Theta 比值在 0-2 之间
        # 使用 np.clip 确保不会超出范围
        norm_at = np.clip(ratio_at, 0, 2.0) / 2.0 
        
        # 步骤 4: 设置权重系数
        # w1: 物理特征权重（40%）
        # w3: 深度学习模型权重（60%）
        # 注意：w1 + w3 = 1.0，保证 R 在 [0, 1] 范围内
        w1, w3 = 0.4, 0.6
        
        # 步骤 5: 计算综合放松指数
        R = w1 * norm_at + w3 * model_prob_relaxed
        
        return R

    def generate_prompt(self, relaxation_index):
        """
        根据放松指数 R 生成对应的音乐提示词
        
        参数：
            relaxation_index (float): 放松指数 R，范围 [0, 1]
        
        返回：
            str: 音乐生成提示词 (Prompt)
        
        决策规则：
            - R < 0.4: 用户很紧张/专注 -> 播放舒缓环境音
            - 0.4 <= R < 0.7: 用户状态一般 -> 播放轻柔钢琴音乐
            - R >= 0.7: 用户已深度放松 -> 播放深度睡眠音乐
        
        注意：
            这些阈值（0.4, 0.7）是经验值，可以根据实际用户反馈进行调整。
        """
        if relaxation_index < 0.4:
            return self.prompts['high_stress']  # 高压力状态
        elif relaxation_index < 0.7:
            return self.prompts['neutral']      # 中等状态
        else:
            return self.prompts['relaxed']      # 深度放松状态

# ==========================================
# 3. 深度学习模型定义 (Perception Layer)
# ==========================================

class EEGBiFormer(nn.Module):
    """
    EEGBiFormer: 基于 CNN + Transformer 的脑电信号分类模型
    
    架构设计：
        1. 输入归一化层 (BatchNorm1d)：稳定训练过程
        2. 特征提取器 (CNN)：3 层卷积网络，逐步提取时域特征
        3. Transformer 编码器：捕捉长距离时间依赖关系
        4. 分类头 (MLP)：将特征映射到类别概率
    
    输入：
        - 形状：(batch_size, time_points, channels)，例如 (1, 404, 16)
        - 含义：1 个样本，404 个时间点，16 个 EEG 通道
    
    输出：
        - 形状：(batch_size, num_classes)，例如 (1, 2)
        - 含义：每个类别的 logits（未归一化的分数）
    
    注意：
        此模型定义必须与训练时（main.py）的定义完全一致，否则无法加载权重！
    """
    
    def __init__(self, num_classes, in_channels=16, dim=256):
        """
        初始化模型结构
        
        参数：
            num_classes (int): 分类类别数，本项目中为 2（Alert, Relaxed）
            in_channels (int): 输入通道数，即 EEG 电极数量，默认 16
            dim (int): Transformer 的隐藏维度，默认 256
        """
        super().__init__()
        
        # 层 1: 输入归一化
        # 对每个通道独立进行 Batch Normalization，加速收敛
        self.input_norm = nn.BatchNorm1d(in_channels)
        
        # 层 2: 特征提取器（3 层 CNN）
        # 每层包含：卷积 -> 批归一化 -> ReLU 激活
        # kernel_size=9: 卷积核大小，捕捉局部时间模式
        # padding=4: 保持时间维度不变（9//2 = 4）
        self.feature_extractor = nn.Sequential(
            # 第 1 层：16 -> 64 通道
            nn.Conv1d(in_channels, 64, kernel_size=9, padding=4, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            
            # 第 2 层：64 -> 128 通道
            nn.Conv1d(64, 128, kernel_size=9, padding=4, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            
            # 第 3 层：128 -> 256 通道
            nn.Conv1d(128, dim, kernel_size=9, padding=4, bias=False),
            nn.BatchNorm1d(dim),
            nn.ReLU()
        )
        
        # 层 3: Transformer 编码器
        # 用于捕捉长距离的时间依赖关系（例如：脑电节律的周期性）
        # d_model=256: 输入特征维度
        # nhead=8: 多头注意力的头数
        # dim_feedforward=1024: 前馈网络的隐藏层维度（通常是 d_model 的 4 倍）
        # dropout=0.2: 防止过拟合
        # num_layers=2: 堆叠 2 层 Transformer 编码器
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=dim, 
                nhead=8, 
                dim_feedforward=dim*4, 
                dropout=0.2, 
                batch_first=True  # 输入形状为 (batch, seq, feature)
            ), 
            num_layers=2
        )
        
        # 层 4: 分类头（两层全连接网络）
        # 256 -> 128 -> num_classes
        self.head = nn.Sequential(
            nn.Linear(dim, dim//2),      # 256 -> 128
            nn.ReLU(),
            nn.Dropout(0.2),             # 防止过拟合
            nn.Linear(dim//2, num_classes)  # 128 -> 2
        )
    
    def forward(self, x):
        """
        前向传播
        
        参数：
            x (torch.Tensor): 输入数据，形状 (batch, time, channels)，例如 (1, 404, 16)
        
        返回：
            torch.Tensor: 输出 logits，形状 (batch, num_classes)，例如 (1, 2)
        
        数据流：
            输入 (1, 404, 16) 
            -> 转置 (1, 16, 404) 
            -> BatchNorm 
            -> CNN (1, 256, 404) 
            -> 转置 (1, 404, 256) 
            -> Transformer (1, 404, 256) 
            -> 平均池化 (1, 256) 
            -> 分类头 (1, 2)
        """
        # 步骤 1: 数值安全处理（防止 NaN 和 Inf）
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = torch.clamp(x, min=-20.0, max=20.0)
        
        # 步骤 2: 转置以适配 Conv1d（需要 (batch, channels, time)）
        x = x.transpose(1, 2)  # (1, 404, 16) -> (1, 16, 404)
        
        # 步骤 3: 输入归一化
        x = self.input_norm(x)
        
        # 步骤 4: CNN 特征提取
        x = self.feature_extractor(x)  # (1, 16, 404) -> (1, 256, 404)
        
        # 步骤 5: 转置回 (batch, time, features) 以适配 Transformer
        x = x.transpose(1, 2)  # (1, 256, 404) -> (1, 404, 256)
        
        # 步骤 6: Transformer 编码
        x = self.transformer(x)  # (1, 404, 256) -> (1, 404, 256)
        
        # 步骤 7: 时间维度平均池化（将所有时间点的特征取平均）
        x = x.mean(dim=1)  # (1, 404, 256) -> (1, 256)
        
        # 步骤 8: 分类头输出
        return self.head(x)  # (1, 256) -> (1, 2)

# ==========================================
# 4. 实时预测器 (System Integration)
# ==========================================

class RealTimePredictor:
    def __init__(self, model_path, class_names, serial_port=None, window_size=404, stride=202, sampling_rate=202):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.class_names = class_names
        self.num_classes = len(class_names)
        self.model = self.load_model(model_path)
        
        # 初始化决策引擎
        self.decision_engine = DecisionEngine()
        
        # 串口设置
        self.ser = None
        if serial_port:
            try: self.ser = Serial(port=serial_port, baudrate=3000000); print(f"Open serial: {serial_port}")
            except Exception as e: print(f"Serial Error: {e}")
            
        # 数据缓冲区
        self.window_size = window_size
        self.stride = stride
        self.sampling_rate = sampling_rate
        self.buffer = deque(maxlen=self.window_size)
        self._initialize_buffer()

    def _initialize_buffer(self):
        self.buffer.clear()
        [self.buffer.append(np.zeros(16)) for _ in range(self.window_size)]

    def load_model(self, model_path):
        print(f"Loading model from {model_path}...")
        model = EEGBiFormer(num_classes=self.num_classes).to(self.device)
        try: 
            model.load_state_dict(torch.load(model_path, map_location=self.device))
            model.eval()
            return model
        except FileNotFoundError: print("Model not found!"); exit()

    def preprocess_window(self, window_data):
        # 1. 滤波 (0.5-40Hz，与训练一致)
        processed_data = bandpass_filter(window_data, sampling_rate=self.sampling_rate, lowcut=0.5, highcut=40)
        # 2. 标准化
        for i in range(processed_data.shape[1]):
            mean, std = np.mean(processed_data[:, i]), np.std(processed_data[:, i])
            processed_data[:, i] = (processed_data[:, i] - mean) / std if std > 1e-8 else 0.0
        # 3. 裁剪
        np.clip(processed_data, -20.0, 20.0, out=processed_data)
        return processed_data.astype(np.float32)

    def predict_full_cycle(self):
        """
        执行完整的：感知 -> 信号分析 -> 决策 流程
        返回: (Prompt, Relaxation_Index, Model_Prob, Alpha_Power)
        """
        # 1. 获取原始数据 (用于信号功率计算) 和 预处理数据 (用于深度学习)
        raw_window = np.array(self.buffer) # Shape: (404, 16)
        processed_window = self.preprocess_window(raw_window)
        
        # 2. 深度学习推理 (感知层)
        input_tensor = torch.from_numpy(processed_window).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
            # 关键：根据 main.py 的输出，Index 1 是 "Relaxed/Rest"
            # 如果 class_names=['Alert', 'Relaxed']，则取 probs[0][1]
            prob_relaxed = probs[0][1].item() 
            
        # 3. 信号处理特征提取 (辅助决策)
        # 注意：calculate_band_powers 需要输入的形状是 (channels, time) -> (16, 404)
        # 我们使用原始滤波后的数据，避免 Z-score 破坏功率的物理意义
        filtered_raw = bandpass_filter(raw_window, self.sampling_rate, 0.5, 40)
        band_powers = calculate_band_powers(filtered_raw.T, fs=self.sampling_rate)
        
        # 4. 决策逻辑 (映射层)
        R = self.decision_engine.compute_relaxation_index(
            alpha_power=band_powers['alpha'], 
            theta_power=band_powers['theta'], 
            model_prob_relaxed=prob_relaxed
        )
        
        prompt = self.decision_engine.generate_prompt(R)
        
        return prompt, R, prob_relaxed, band_powers['alpha']
