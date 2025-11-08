import os
import sys

# 添加当前目录到Python路径
sys.path.insert(0, os.path.abspath('.'))

print("开始测试轻量级FY4雾检测模型...")
print(f"当前工作目录: {os.getcwd()}")
print(f"配置文件: configs/deeplabv3plus/deeplabv3plus_light_fy4.py")

# 使用相对路径调用训练脚本
train_script = 'tools/train.py'
config_file = 'configs/deeplabv3plus/deeplabv3plus_light_fy4.py'
work_dir = 'work_dirs/fy4_fog_detection_light_test'

# 创建工作目录
if not os.path.exists(work_dir):
    os.makedirs(work_dir)
    print(f"创建工作目录: {work_dir}")

# 运行训练命令
import subprocess
cmd = [
    sys.executable,  # 使用当前Python解释器
    train_script,
    config_file,
    '--work-dir', work_dir
]

print(f"\n执行命令: {' '.join(cmd)}")
print("\n=== 开始训练 ===\n")

try:
    subprocess.run(cmd, check=True)
except subprocess.CalledProcessError as e:
    print(f"\n训练失败，错误码: {e.returncode}")
    print("请检查上面的错误信息")
else:
    print("\n训练成功完成！")