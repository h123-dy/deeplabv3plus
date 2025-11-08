import os
import numpy as np
from PIL import Image
import glob

# 正确的数据集路径
data_root = 'mmseg/data/FY4'

# 获取所有标签文件
train_ann_files = glob.glob(os.path.join(data_root, 'train', '*.png'))
val_ann_files = glob.glob(os.path.join(data_root, 'val', '*.png'))
ann_files = train_ann_files + val_ann_files

print(f'找到 {len(ann_files)} 个标签文件')

# 统计标签分布
total_pixels = 0
background_pixels = 0
fog_pixels = 0
other_pixels = 0

for ann_file in ann_files[:10]:  # 只检查前10个文件以节省时间
    try:
        # 读取标签文件
        seg_map = Image.open(ann_file)
        seg_map = np.array(seg_map)
        
        # 打印文件信息和标签统计
        print(f'\n文件: {os.path.basename(ann_file)}')
        print(f'形状: {seg_map.shape}')
        print(f'像素值范围: [{seg_map.min()}, {seg_map.max()}]')
        print(f'唯一像素值: {np.unique(seg_map)}')
        
        # 统计像素
        file_total = seg_map.size
        file_background = np.sum(seg_map == 0)
        file_fog = np.sum(seg_map == 255)
        file_other = file_total - file_background - file_fog
        
        print(f'背景像素 (0): {file_background} ({file_background/file_total*100:.2f}%)')
        print(f'雾像素 (255): {file_fog} ({file_fog/file_total*100:.2f}%)')
        print(f'其他像素: {file_other} ({file_other/file_total*100:.2f}%)')
        
        # 累计统计
        total_pixels += file_total
        background_pixels += file_background
        fog_pixels += file_fog
        other_pixels += file_other
        
    except Exception as e:
        print(f'处理文件 {ann_file} 时出错: {e}')

# 打印总体统计
print('\n=== 总体统计（前10个文件）===')
print(f'总像素数: {total_pixels}')
print(f'背景像素 (0): {background_pixels} ({background_pixels/total_pixels*100:.2f}%)')
print(f'雾像素 (255): {fog_pixels} ({fog_pixels/total_pixels*100:.2f}%)')
print(f'其他像素: {other_pixels} ({other_pixels/total_pixels*100:.2f}%)')