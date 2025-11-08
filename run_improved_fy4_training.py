import os
import sys

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from mmengine.config import Config
from mmengine.runner import Runner
from mmseg.utils import register_all_modules

# Windows多进程支持
def main():
    # 注册所有模块
    register_all_modules()

    # 加载改进后的配置文件
    cfg = Config.fromfile('configs/deeplabv3plus/deeplabv3plus_light_fy4.py')

    # 设置工作目录
    cfg.work_dir = 'work_dirs/fy4_fog_detection_improved'

    # 确保工作目录存在
    os.makedirs(cfg.work_dir, exist_ok=True)

    # 打印配置信息
    print('配置已加载，工作目录:', cfg.work_dir)
    print('使用的模型结构:', cfg.model.type if hasattr(cfg.model, 'type') else 'DeepLabV3Plus')
    print('训练轮数:', cfg.train_cfg.max_iters)
    print('验证间隔:', cfg.train_cfg.val_interval)

    # 创建并运行runner
    runner = Runner.from_cfg(cfg)
    runner.train()

if __name__ == '__main__':
    # 解决Windows多进程问题
    import multiprocessing
    multiprocessing.freeze_support()
    main()