"""
===================================================================================
脑电助眠系统 - Web 服务器 (EEG-Music Web Server)
===================================================================================

项目背景：
    本模块是脑电助眠系统的 Web 服务端，提供 HTTP API 接口，允许用户通过
    网页上传 EEG 数据文件，系统自动分析并生成对应的助眠音乐。

核心功能：
    1. 接收用户上传的 EEG CSV 文件
    2. 调用脑电预测器分析用户状态
    3. 根据放松指数生成音乐 Prompt
    4. 调用 MusicGen 生成助眠音乐
    5. 返回生成的音频文件供用户下载

技术栈：
    - Flask: 轻量级 Web 框架
    - PyTorch: 深度学习推理
    - Pandas: 数据处理
    - NumPy: 数值计算

API 端点：
    - GET  /           : 首页（HTML 界面）
    - GET  /health     : 健康检查
    - POST /generate_from_eeg : 上传 EEG 文件并生成音乐

===================================================================================
"""

# ==========================================
# 库导入说明
# ==========================================
from flask import Flask, request, send_file, jsonify, render_template
# Flask: Web 框架核心
# - Flask: 应用实例
# - request: 处理 HTTP 请求
# - send_file: 发送文件响应
# - jsonify: 返回 JSON 响应
# - render_template: 渲染 HTML 模板

import os                # 操作系统接口，用于文件和目录操作
import pandas as pd      # 数据处理，用于读取 CSV 文件
import numpy as np       # 数值计算，用于统计分析
import torch             # PyTorch 深度学习框架

# 导入自定义模块
from Real_Time_EEG_Predictor import RealTimePredictor      # 脑电信号预测器
from music_module import MusicGenerator      # 音乐生成器

# ==========================================
# Flask 应用初始化
# ==========================================
# 创建 Flask 应用实例
# __name__ 参数帮助 Flask 确定资源位置（如模板、静态文件）
app = Flask(__name__)

# ==========================================
# 配置区域 (Configuration)
# ==========================================
# 这些配置参数可以根据实际部署环境进行调整

# 脑电预测模型路径
# 这是训练好的 EEGBiFormer 模型权重文件
EEG_MODEL_PATH = 'best_model.pth' 

# MusicGen 模型路径
# 可以是本地路径或 Hugging Face 模型名称
# 本地路径示例：'/root/autodl-tmp/models/musicgen-small'
# Hugging Face 示例：'facebook/musicgen-small'
MUSICGEN_PATH = '/root/autodl-tmp/models/musicgen-small'

# 临时文件上传目录
# 用户上传的 EEG 文件会暂时保存在这里，处理完后删除
UPLOAD_FOLDER = './temp_uploads'

# 分类类别名称
# 必须与训练模型时的类别顺序一致：Alert=0, Relaxed=1
CLASS_NAMES = ['Alert', 'Relaxed']

# 创建上传文件夹（如果不存在）
# exist_ok=True 表示如果文件夹已存在也不报错
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ==========================================
# 全局模型加载 (Global Model Initialization)
# ==========================================
# 在服务器启动时加载模型，避免每次请求都重新加载
# 这样可以显著提高响应速度

# 步骤 1: 检测可用设备（GPU 或 CPU）
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"正在服务器上初始化模型 (Device: {device})...")

# 步骤 2: 尝试加载模型
try:
    # 2.1 初始化脑电预测器
    # serial_port=None 表示不使用串口实时数据，只处理文件
    eeg_predictor = RealTimePredictor(
        model_path=EEG_MODEL_PATH,      # 模型权重文件路径
        class_names=CLASS_NAMES,        # 类别名称列表
        serial_port=None                # 不使用串口（文件模式）
    )
    
    # 2.2 初始化音乐生成器
    music_gen = MusicGenerator(
        MUSICGEN_PATH,                  # MusicGen 模型路径
        device=device                   # 运行设备
    )
    
    # 2.3 打印成功信息
    print("系统初始化完成，等待请求")
    
except Exception as e:
    # 步骤 3: 错误处理
    # 如果模型加载失败，打印错误信息但不终止服务器
    # 这样可以让服务器继续运行，返回友好的错误信息给用户
    print(f"模型加载失败: {e}")
    print("服务器将以降级模式运行（无法处理请求）")
    
    # 将模型设置为 None，后续请求会检查并返回错误
    eeg_predictor = None
    music_gen = None

# ==========================================
# 核心业务逻辑函数
# ==========================================

def analyze_eeg_file(filepath):
    """
    分析 EEG 文件并生成音乐 Prompt
    
    功能：
        1. 读取 CSV 格式的 EEG 数据
        2. 使用滑动窗口逐段分析
        3. 计算平均放松指数 R
        4. 生成对应的音乐 Prompt
    
    参数：
        filepath (str): EEG CSV 文件的完整路径
    
    返回：
        tuple: (avg_R, final_prompt, error)
            - avg_R (float): 平均放松指数，范围 [0, 1]
            - final_prompt (str): 生成的音乐 Prompt
            - error (str): 错误信息，如果成功则为 None
    
    CSV 文件格式要求：
        - 第一行：表头（会被跳过）
        - 第 1 列：时间戳（会被忽略）
        - 第 2-17 列：16 个 EEG 通道的数据
        - 采样率：202 Hz
    
    工作流程：
        原始数据 -> 滑动窗口 -> 逐段预测 -> 平均 R 值 -> 生成 Prompt
    """
    # 步骤 1: 读取 CSV 文件
    try:
        # skiprows=1: 跳过第一行表头
        # usecols=range(1, 17): 只读取第 2-17 列（16 个 EEG 通道）
        # .values: 转换为 NumPy 数组
        data = pd.read_csv(filepath, skiprows=1, usecols=range(1, 17)).values
    except Exception as e:
        # 文件读取失败（文件不存在、格式错误等）
        return None, None, f"文件读取错误: {str(e)}"

    # 步骤 2: 检查模型是否已加载
    if eeg_predictor is None:
        return None, None, "服务端模型未加载，请检查服务器日志"

    # 步骤 3: 初始化预测器的缓冲区
    # 清空之前的数据，准备处理新文件
    eeg_predictor._initialize_buffer()
    
    # 步骤 4: 准备滑动窗口参数
    results = []  # 存储每个窗口的放松指数 R
    window_size = eeg_predictor.window_size  # 窗口大小（404 个点，约 2 秒）
    stride = eeg_predictor.stride            # 滑动步长（202 个点，约 1 秒）

    print(f"正在分析文件: {len(data)} 个数据点 ({len(data)/202:.1f} 秒)...")

    # 步骤 5: 滑动窗口分析
    # 遍历每个数据点，模拟实时数据流
    for i, frame in enumerate(data):
        # 5.1 将当前帧添加到缓冲区
        eeg_predictor.buffer.append(frame)
        
        # 5.2 检查是否可以进行预测
        # 条件：缓冲区已满（i >= window_size）且到达预测点（每隔 stride 个点）
        if i >= window_size and (i - window_size) % stride == 0:
            # 5.3 执行完整的预测周期
            # 返回：音乐 Prompt、放松指数 R、模型概率、Alpha 功率
            prompt, R, prob, alpha = eeg_predictor.predict_full_cycle()
            
            # 5.4 记录放松指数
            results.append(R)

    # 步骤 6: 检查是否有足够的数据进行预测
    if not results:
        # 数据太短，无法填满一个窗口
        return None, None, "数据太短，无法进行有效预测 (需要至少 404 个数据点，约 2 秒)"

    # 步骤 7: 计算平均放松指数
    avg_R = np.mean(results)
    
    # 步骤 8: 根据平均 R 值生成最终的音乐 Prompt
    final_prompt = eeg_predictor.decision_engine.generate_prompt(avg_R)
    
    # 步骤 9: 返回结果
    # print(f"分析完成！平均放松指数 R = {avg_R:.4f}")
    return avg_R, final_prompt, None

# ==========================================
# API 路由定义 (API Routes)
# ==========================================

# ========== 路由 1: 首页 ==========
@app.route('/', methods=['GET'])
def index():
    """
    首页路由：渲染 HTML 用户界面
    
    HTTP 方法：GET
    URL：http://your-server:6006/
    
    功能：
        返回一个 HTML 页面，用户可以通过网页上传 EEG 文件
    
    返回：
        HTML 页面（templates/index.html）
    
    使用示例：
        在浏览器中访问：http://localhost:6006/
    """
    # render_template() 会在 templates/ 文件夹中查找 index.html
    return render_template('index.html')


# ========== 路由 2: 健康检查 ==========
@app.route('/health', methods=['GET'])
def health_check():
    """
    健康检查端点：用于监控服务器状态
    
    HTTP 方法：GET
    URL：http://your-server:6006/health
    
    功能：
        返回服务器运行状态，用于负载均衡器或监控系统
    
    返回：
        JSON: {"status": "ok", "message": "..."}
    
    使用示例：
        curl http://localhost:6006/health
    """
    return jsonify({
        "status": "ok", 
        "message": "EEG-Music Server is running",
        "models_loaded": eeg_predictor is not None and music_gen is not None
    })


# ========== 路由 3: 主要业务逻辑 ==========
@app.route('/generate_from_eeg', methods=['POST'])
def process_eeg_flow():
    """
    核心 API：上传 EEG 文件并生成音乐
    
    HTTP 方法：POST
    URL：http://your-server:6006/generate_from_eeg
    Content-Type：multipart/form-data
    
    请求参数：
        file (File): EEG CSV 文件
        duration (int, 可选): 音乐生成时长（秒），默认 10 秒，范围 2-30 秒
    
    返回：
        成功：音频文件（WAV 格式）
        失败：JSON 错误信息
    
    完整流程：
        1. 接收上传的文件和时长参数
        2. 保存到临时目录
        3. 分析 EEG 数据
        4. 生成音乐 Prompt
        5. 调用 MusicGen 生成指定时长的音乐
        6. 返回音频文件
        7. 清理临时文件
    
    使用示例（curl）：
        curl -X POST -F "file=@test.csv" -F "duration=15" http://localhost:6006/generate_from_eeg -o output.wav
    
    使用示例（Python）：
        import requests
        files = {'file': open('test.csv', 'rb')}
        data = {'duration': 15}
        response = requests.post('http://localhost:6006/generate_from_eeg', files=files, data=data)
        with open('output.wav', 'wb') as f:
            f.write(response.content)
    """
    # 步骤 1: 检查请求中是否包含文件
    if 'file' not in request.files:
        return jsonify({"error": "没有上传文件，请在请求中包含 'file' 字段"}), 400
    
    # 步骤 2: 获取上传的文件对象
    file = request.files['file']
    
    # 步骤 3: 检查文件名是否为空
    if file.filename == '':
        return jsonify({"error": "文件名为空，请选择有效的文件"}), 400

    # 步骤 4: 获取前端传来的时长参数
    # 如果前端没传，默认使用 10 秒
    try:
        duration = int(request.form.get('duration', 10))
    except ValueError:
        duration = 10
    
    # 步骤 5: 限制时长范围，防止恶意请求导致显存爆满
    if duration > 30:
        duration = 30
    if duration < 2:
        duration = 2
    
    print(f"请求生成时长: {duration} 秒")

    # 步骤 6: 保存上传的文件到临时目录
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)
    print(f"文件已保存: {filepath}")

    try:
        # 步骤 7: 分析 EEG 文件
        avg_R, prompt, error = analyze_eeg_file(filepath)
        
        # 步骤 8: 检查分析是否成功
        if error:
            # 分析失败，返回错误信息
            return jsonify({"error": error}), 500
        
        # 步骤 9: 打印分析结果
        print(f"分析完成! R指数: {avg_R:.4f}")
        print(f"生成 Prompt: {prompt}")

        # 步骤 10: 检查音乐生成器是否可用
        if music_gen:
            # 10.1 生成指定时长的音乐（关键修改：传入 duration 参数）
            music_path = music_gen.generate_music(prompt, duration=duration)
            
            # 10.2 构建响应文件名（包含 R 值和时长信息）
            response_filename = f"music_R{avg_R:.2f}_{duration}s.wav"
            
            # 10.3 返回音频文件
            # mimetype: 指定 MIME 类型
            # as_attachment: 作为附件下载
            # download_name: 下载时的文件名
            return send_file(
                music_path,                    # 文件路径
                mimetype="audio/wav",          # MIME 类型
                as_attachment=True,            # 作为附件
                download_name=response_filename  # 下载文件名
            )
        else:
            # 音乐生成器未加载
            return jsonify({"error": "MusicGen 模型未加载，无法生成音乐"}), 500

    except Exception as e:
        # 步骤 11: 捕获并处理任何异常
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()  # 打印完整的错误堆栈
        return jsonify({"error": f"服务器内部错误: {str(e)}"}), 500
    
    finally:
        # 步骤 12: 清理临时文件（无论成功或失败都会执行）
        if os.path.exists(filepath):
            os.remove(filepath)
            print(f"临时文件已删除: {filepath}")

# ==========================================
# 服务器启动入口
# ==========================================
if __name__ == '__main__':
    """
    启动 Flask 开发服务器
    
    参数说明：
        host='0.0.0.0': 监听所有网络接口
                       - 0.0.0.0: 允许外部访问
                       - 127.0.0.1: 只允许本地访问
        
        port=6006: 监听端口号
                  - 可以改为任何未被占用的端口
                  - 常用端口：5000, 8000, 8080, 6006
    
    访问方式：
        - 本地访问：http://localhost:6006
        - 局域网访问：http://your-ip:6006
        - 公网访问：需要配置防火墙和端口转发
    
    生产环境部署：
        不要使用 Flask 自带的开发服务器！
        推荐使用：
        - Gunicorn: gunicorn -w 4 -b 0.0.0.0:6006 server:app
        - uWSGI: uwsgi --http 0.0.0.0:6006 --wsgi-file server.py --callable app
        - Nginx + Gunicorn: 反向代理 + 负载均衡
    
    调试模式：
        开发时可以启用调试模式（自动重载、详细错误信息）：
        app.run(host='0.0.0.0', port=6006, debug=True)
        
        ⚠️ 警告：生产环境中绝对不要启用 debug=True！
    """
    print("\n" + "="*70)
    print("启动 EEG-Music Web Server")
    print("="*70)
    print(f"访问地址: http://localhost:6006")
    print("="*70)
    print("提示：按 Ctrl+C 停止服务器\n")
    
    # 启动服务器
    app.run(
        host='0.0.0.0',  # 监听所有网络接口
        port=6006,       # 端口号
        debug=False      # 生产环境设为 False
    )
