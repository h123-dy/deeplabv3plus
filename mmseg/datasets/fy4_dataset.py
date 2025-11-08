# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp
import numpy as np
from PIL import Image

from mmseg.registry import DATASETS, TRANSFORMS
from mmseg.datasets import BaseSegDataset
from mmcv.transforms import BaseTransform

@TRANSFORMS.register_module()
class LoadFY4ImageFromFile(BaseTransform):
    """Load FY4 image from npy file."""
    def __init__(self, to_float32=False, **kwargs):
        self.to_float32 = to_float32
    
    def transform(self, results):
        img_path = results['img_path']
        img = np.load(img_path)
        # 数据形状为(14, H, W)，需要转换为(H, W, 14)
        img = np.transpose(img, (1, 2, 0))
        
        if self.to_float32:
            img = img.astype(np.float32)
        
        results['img'] = img
        results['img_shape'] = img.shape[:2]
        results['ori_shape'] = img.shape[:2]
        results['img_path'] = img_path
        return results

@TRANSFORMS.register_module()
class LoadFY4Annotations(BaseTransform):
    """Load FY4 annotations."""
    def __init__(self, **kwargs):
        pass
    
    def transform(self, results):
        seg_map_path = results['seg_map_path']
        seg_map = Image.open(seg_map_path)
        seg_map = np.array(seg_map)
        
        # 对于RGB标签图，检查任一通道是否为255
        if len(seg_map.shape) == 3:
            # 如果任一通道为255，则视为雾类别
            fog_mask = np.any(seg_map == 255, axis=2)
            # 创建新的单通道标签图
            seg_map = np.zeros(seg_map.shape[:2], dtype=np.int64)
            # 雾类别设为1
            seg_map[fog_mask] = 1
        else:
            # 灰度图情况
            seg_map = seg_map.astype(np.int64)
            seg_map[seg_map == 255] = 1
        
        results['gt_seg_map'] = seg_map
        results['seg_fields'] = ['gt_seg_map']
        return results

@DATASETS.register_module()
class FY4Dataset(BaseSegDataset):
    """FY4 satellite cloud segmentation dataset."""
    
    METAINFO = dict(
        classes=('background', 'fog'),
        palette=[[0, 0, 0], [255, 255, 255]]
    )
    
    def __init__(self, 
                 img_suffix='.npy', 
                 seg_map_suffix='.png', 
                 **kwargs):
        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            **kwargs)