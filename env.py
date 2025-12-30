import torch
import os
import sys

def check_step(name):
    print(f"\n{'='*20} 正在检查: {name} {'='*20}")

def success(msg):
    print(f"✅ [成功] {msg}")

def fail(msg):
    print(f"❌ [失败] {msg}")
    sys.exit(1)

# ================= 1. 检查 PyTorch 与 CUDA =================
check_step("PyTorch & CUDA")
try:
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"Python 版本: {sys.version.split()[0]}")
    
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0)
        success(f"检测到 CUDA！设备数量: {device_count}, 型号: {gpu_name}")
        
        # 测试简单的 Tensor 运算
        x = torch.tensor([1.0]).cuda()
        success("GPU Tensor 运算测试正常")
    else:
        fail("未检测到 CUDA，MusicGen 运行会非常慢！")
except Exception as e:
    fail(f"PyTorch 检查出错: {e}")

# ================= 2. 检查 FFmpeg (音频处理核心) =================
check_step("FFmpeg")
exit_code = os.system('ffmpeg -version > /dev/null 2>&1')
if exit_code == 0:
    success("FFmpeg 已安装且系统可识别")
else:
    fail("找不到 FFmpeg！请运行: sudo apt-get install ffmpeg")

# ================= 3. 检查 AudioCraft & MusicGen =================
check_step("MusicGen 模型加载与生成")
try:
    from audiocraft.models import MusicGen
    from audiocraft.data.audio import audio_write
    
    # 设置模型路径 (你之前下载的路径)
    model_path = "/root/autodl-tmp/models/musicgen-small"
    
    if not os.path.exists(model_path):
        fail(f"模型路径不存在: {model_path}\n请确认你是否已经完成了模型下载步骤。")
        
    print(f"正在从本地加载模型: {model_path} ...")
    model = MusicGen.get_pretrained(model_path)
    success("模型加载成功！")
    
    # 简单的生成测试
    print("正在尝试生成 2秒 的音频 (预热测试)...")
    model.set_generation_params(duration=2)
    wav = model.generate(["testing sound environment"], progress=True)
    
    # 保存测试文件
    output_path = "env_test_output"
    audio_write(output_path, wav[0].cpu(), model.sample_rate, strategy="loudness")
    success(f"音频生成成功！已保存为 {output_path}.wav")
    
except ImportError as e:
    fail(f"AudioCraft 导入失败: {e}\n可能是安装未完成。")
except Exception as e:
    fail(f"MusicGen 运行出错: {e}")

# ================= 4. 检查 EEG 模型依赖 =================
check_step("EEG 项目依赖")
try:
    import pandas
    import numpy
    from scipy.signal import butter
    success("Pandas, Numpy, Scipy 均可正常导入")
except ImportError as e:
    fail(f"缺少数据处理库: {e}\n请运行 pip install pandas scipy numpy")

print(f"\n{'='*60}")
print("🎉 恭喜！所有环境检查通过！系统已准备就绪！")
print(f"{'='*60}\n")