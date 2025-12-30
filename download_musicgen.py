import os
from huggingface_hub import snapshot_download

# 设置环境变量以确保使用国内镜像（如果是国内服务器）
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

print("开始下载 MusicGen 模型...")

snapshot_download(
    repo_id="facebook/musicgen-small",
    local_dir="/root/autodl-tmp/models/musicgen-small",
    local_dir_use_symlinks=False,  # 确保下载的是真实文件而不是链接
    resume_download=True,          # 支持断点续传
    max_workers=4                  # 稍微限制并发数，防止网络拥堵
)

print("下载完成！")