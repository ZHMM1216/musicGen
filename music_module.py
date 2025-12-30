"""
===================================================================================
音乐生成模块 (Music Generation Module)
===================================================================================

项目背景：
    本模块是脑电助眠系统的音乐生成部分，负责根据用户的放松状态自动生成
    适合的助眠音乐。使用 Meta 的 MusicGen 模型，通过文本提示词 (Prompt)
    生成高质量的音乐片段。

核心功能：
    1. 加载预训练的 MusicGen 模型
    2. 根据文本 Prompt 生成音乐
    3. 保存生成的音频文件
    4. 与脑电预测系统集成

技术栈：
    - MusicGen: Meta 开源的音乐生成模型
    - AudioCraft: Meta 的音频处理工具包
    - PyTorch: 深度学习框架
    - torchaudio: 音频处理库

===================================================================================
"""

# ==========================================
# 库导入说明
# ==========================================
import torchaudio        # PyTorch 的音频处理库，用于音频的加载、保存和处理
from audiocraft.models import MusicGen  # Meta 的 MusicGen 音乐生成模型
from audiocraft.data.audio import audio_write  # AudioCraft 的音频写入工具，支持响度归一化
import torch             # PyTorch 深度学习框架
import os                # 操作系统接口，用于文件和目录操作
import uuid              # 通用唯一识别码生成器，用于创建唯一的文件名

class MusicGenerator:
    """
    音乐生成器类：封装 MusicGen 模型的加载和音乐生成功能
    
    设计理念：
        将复杂的音乐生成流程封装成简单易用的接口，使得其他模块
        （如脑电预测器）可以轻松调用音乐生成功能。
    
    主要功能：
        1. 模型初始化：加载预训练的 MusicGen 模型
        2. 音乐生成：根据文本 Prompt 生成音乐
        3. 文件管理：自动保存生成的音频文件
    
    使用示例：
        >>> generator = MusicGenerator(model_path='./models/musicgen-small')
        >>> audio_path = generator.generate_music("relaxing piano music")
        >>> print(f"音乐已保存到: {audio_path}")
    """
    
    def __init__(self, model_path, device='cuda'):
        """
        初始化音乐生成器
        
        参数：
            model_path (str): MusicGen 模型的本地路径
                            例如：'./models/musicgen-small' 或 'facebook/musicgen-small'
                            支持的模型：
                            - musicgen-small (300M 参数，速度快)
                            - musicgen-medium (1.5B 参数，质量好)
                            - musicgen-large (3.3B 参数，质量最好但慢)
            
            device (str): 运行设备，'cuda' 表示 GPU，'cpu' 表示 CPU
                         默认 'cuda'，如果没有 GPU 会自动降级到 CPU
        
        工作流程：
            1. 打印加载信息
            2. 从本地或 Hugging Face 加载预训练模型
            3. 设置音乐生成参数（时长、采样率等）
            4. 确认设备并移动模型
        """
        # 步骤 1: 打印加载信息，让用户知道正在进行的操作
        print(f"正在加载 MusicGen 模型: {model_path} ...")
        
        # 步骤 2: 加载预训练模型
        # get_pretrained() 方法会：
        # - 如果 model_path 是本地路径，直接加载
        # - 如果是 Hugging Face 模型名，自动下载并缓存
        self.model = MusicGen.get_pretrained(model_path)
        
        # 步骤 3: 设置音乐生成参数
        # duration: 生成音乐的时长（秒）
        # 15秒适合演示和快速测试，实际应用中可以设置为 30-60 秒
        self.model.set_generation_params(duration=15)
        
        # 步骤 4: 保存设备信息
        # 虽然 MusicGen 会自动处理设备，但保存这个信息便于后续使用
        self.device = device
        
        # 步骤 5: 打印完成信息
        print("MusicGen 模型加载完成！")
        print(f"  - 模型类型: {model_path}")
        print(f"  - 生成时长: 15 秒")
        print(f"  - 采样率: {self.model.sample_rate} Hz")
        print(f"  - 运行设备: {device}")

    def generate_music(self, prompt, duration=10, output_folder='./generated_music'):
        """
        根据文本提示词生成音乐并保存为 WAV 文件
        
        参数：
            prompt (str): 音乐生成的文本提示词
                         例如：
                         - "relaxing piano music"
                         - "lo-fi chill beat, gentle rain sounds, 60 bpm"
                         - "deep sleep meditation music, theta waves"
                         
                         提示词设计技巧：
                         1. 明确音乐风格（ambient, lo-fi, classical）
                         2. 指定乐器（piano, cello, guitar）
                         3. 描述节奏（60 bpm, slow tempo）
                         4. 添加氛围（relaxing, peaceful, energetic）
            
            duration (int): 生成音乐的时长（秒），默认 10 秒
                           建议范围：2-30 秒
                           时长越长，生成时间越久，显存占用越大
            
            output_folder (str): 输出文件夹路径，默认 './generated_music'
                                如果文件夹不存在，会自动创建
        
        返回：
            str: 生成的音频文件的完整路径（包含 .wav 后缀）
                例如：'./generated_music/a1b2c3d4-e5f6-7890-abcd-ef1234567890.wav'
        
        工作流程：
            1. 检查并创建输出文件夹
            2. 动态设置生成时长
            3. 打印生成信息
            4. 调用 MusicGen 模型生成音频
            5. 生成唯一文件名
            6. 保存音频文件（带响度归一化）
            7. 返回文件路径
        
        技术细节：
            - 生成的音频格式：WAV（无损）
            - 采样率：32000 Hz（MusicGen 默认）
            - 声道数：1（单声道）或 2（立体声）
            - 响度归一化：使用 "loudness" 策略，headroom 16dB
        """
        # 步骤 1: 检查输出文件夹是否存在，不存在则创建
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)

        # 步骤 2: 动态设置生成时长
        # 这是关键修改：每次生成前都重新设置时长参数
        self.model.set_generation_params(duration=duration)
        
        # 步骤 3: 打印生成信息，让用户知道正在进行的操作
        print(f"正在为提示词生成音乐: '{prompt}' (时长: {duration}秒) ...")
        
        # 步骤 4: 准备输入数据
        # MusicGen 的 generate() 方法接受列表形式的 prompt
        # 即使只有一个 prompt，也需要放在列表中
        # 这样设计是为了支持批量生成（一次生成多首音乐）
        descriptions = [prompt]
        
        # 步骤 5: 调用模型生成音频
        # 返回值 wav 是一个 PyTorch 张量，形状为 (batch_size, channels, time_steps)
        # 例如：(1, 1, 480000) 表示 1 个样本，1 个声道，480000 个采样点（15秒 @ 32kHz）
        wav = self.model.generate(descriptions) 

        # 步骤 5: 生成唯一的文件名
        # 使用 UUID (Universally Unique Identifier) 确保文件名不会重复
        # uuid.uuid4() 生成一个随机的 UUID，例如：'a1b2c3d4-e5f6-7890-abcd-ef1234567890'
        filename = str(uuid.uuid4())
        
        # 步骤 6: 构建完整的文件路径（不含后缀）
        file_path = os.path.join(output_folder, filename)
        
        # 步骤 7: 保存音频文件
        # audio_write() 函数会自动添加 .wav 后缀
        # 参数说明：
        # - file_path: 文件路径（不含后缀）
        # - wav[0].cpu(): 将第一个样本从 GPU 移到 CPU（如果在 GPU 上）
        # - self.model.sample_rate: 采样率（通常是 32000 Hz）
        # - strategy="loudness": 使用响度归一化策略，确保音量一致
        # - loudness_headroom_db=16: 留出 16dB 的余量，防止削波失真
        audio_write(
            file_path, 
            wav[0].cpu(),  # 取第一个样本并移到 CPU
            self.model.sample_rate,  # 采样率
            strategy="loudness",  # 响度归一化策略
            loudness_headroom_db=16  # 响度余量（dB）
        )
        
        # 步骤 8: 构建完整的文件路径（含 .wav 后缀）并返回
        full_path = file_path + ".wav"
        print(f"音乐生成完成！文件保存至: {full_path}")
        
        return full_path

# ==========================================
# 测试代码 (仅在直接运行此文件时执行)
# ==========================================
if __name__ == "__main__":
    """
    测试音乐生成器的基本功能
    
    使用说明：
        1. 确保已安装 audiocraft 库：pip install audiocraft
        2. 下载 MusicGen 模型到本地，或使用 Hugging Face 自动下载
        3. 修改 MODEL_PATH 为你的模型路径
        4. 运行此文件：python music_module.py
    
    预期输出：
        - 打印模型加载信息
        - 打印音乐生成进度
        - 在 ./generated_music 文件夹中生成一个 WAV 文件
    """
    # 配置模型路径
    # 选项 1: 使用本地下载的模型（推荐，速度快）
    MODEL_PATH = '/root/autodl-tmp/models/musicgen-small'
    
    # 选项 2: 使用 Hugging Face 自动下载（首次运行会下载，较慢）
    # MODEL_PATH = 'facebook/musicgen-small'
    
    # 步骤 1: 创建音乐生成器实例
    print("=" * 70)
    print("音乐生成器测试程序")
    print("=" * 70)
    gen = MusicGenerator(MODEL_PATH)
    
    # 步骤 2: 生成测试音乐
    print("\n" + "=" * 70)
    print("开始生成测试音乐")
    print("=" * 70)
    test_prompt = "relaxing piano music, soft melody, peaceful atmosphere"
    path = gen.generate_music(test_prompt)
    
    # 步骤 3: 打印结果
    print("\n" + "=" * 70)
    print("测试完成！")
    print("=" * 70)
    print(f"生成的音乐位于: {path}")
    print(f"提示词: {test_prompt}")
    print("\n提示：你可以使用任何音频播放器打开生成的 WAV 文件")