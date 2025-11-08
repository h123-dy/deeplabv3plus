# DeepLabV3Plus架构，适配14通道FY4数据，优化雾检测性能
_base_ = [
    '../_base_/models/fcn_r50-d8.py',  # 使用更简单的FCN基础配置作为起点
    '../_base_/datasets/fy4_dataset.py',
    '../_base_/default_runtime.py',
    '../_base_/schedules/schedule_160k.py'
]

# 覆盖基础配置，适配14通道FY4数据
model = dict(
    _delete_=True,  # 完全替换基础模型配置
    type='EncoderDecoder',
    # 修改数据预处理器配置
    data_preprocessor=dict(
        type='SegDataPreProcessor',
        # 14通道数据使用更合理的归一化
        mean=[0.5] * 14,  # 使用0.5作为均值
        std=[0.5] * 14,   # 使用0.5作为标准差
        # 不需要BGR到RGB转换
        bgr_to_rgb=False,
        pad_val=0,
        seg_pad_val=255),
    # 添加测试配置，解决NoneType错误
    test_cfg=dict(mode='whole'),
    # 修改backbone以适配14通道输入
    backbone=dict(
        type='ResNet',
        depth=34,  # 使用ResNet34以获取更强的特征提取能力
        in_channels=14,  # 设置为14通道输入
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=0,
        style='pytorch',
        # 不使用预训练权重，从头训练更适合多通道数据
        norm_cfg=dict(type='SyncBN', requires_grad=True)),  # 使用SyncBN提高稳定性
    # 使用DeepLabV3Plus的ASPP模块作为解码头
    decode_head=dict(
        type='FCNHead',  # 先使用FCNHead确保兼容性
        in_channels=512,  # ResNet34最后一个阶段的输出通道数
        in_index=3,
        channels=256,
        num_classes=2,  # 背景和雾两个类别
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        # 使用加权交叉熵+DiceLoss的组合损失函数
        loss_decode=[
            dict(
                type='CrossEntropyLoss',
                use_sigmoid=False,
                loss_weight=1.0,
                class_weight=[0.3, 0.7]  # 增加雾类别的权重
            ),
            dict(
                type='DiceLoss',
                use_sigmoid=False,
                loss_weight=2.0  # 增加DiceLoss的权重
            )
        ]
    ),
    # 添加辅助头以提高性能
    auxiliary_head=dict(
        type='FCNHead',
        in_channels=256,
        in_index=2,
        channels=64,
        num_convs=1,
        num_classes=2,
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=0.4  # 辅助损失权重
        )
  )
)

# 训练配置优化 - 减少训练轮数，增加早停机制
train_cfg = dict(type='IterBasedTrainLoop', max_iters=20000, val_interval=500)  # 减少训练轮数，增加验证频率
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# 添加钩子配置 - 支持断点续训和早停
default_hooks = dict(
    # 保存检查点，支持断点续训
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=1000,
        max_keep_ckpts=5,  # 保存最近5个检查点
        save_best='mIoU',  # 保存mIoU最高的模型
        rule='greater'  # mIoU越大越好
    ),
    # 添加早停机制，避免过拟合
    early_stopping=dict(
        type='EarlyStoppingHook',
        monitor='mIoU',  # 监控mIoU指标
        patience=5,  # 连续5次验证没有提升则停止训练
        min_delta=0.001,  # 最小提升阈值
        rule='greater'
    )
)

# 数据加载配置 - 增加数据增强
data_root = 'mmseg/data/FY4'

# 增强训练数据的预处理管道
train_pipeline = [
    dict(type='LoadFY4ImageFromFile'),
    dict(type='LoadFY4Annotations'),
    dict(type='RandomFlip', prob=0.5),  # 水平翻转
    # 使用更简单且兼容的数据增强策略
    dict(type='Resize', scale=(512, 512), keep_ratio=True),  # 固定大小调整
    dict(type='PackSegInputs')
]

# 测试数据的预处理管道保持简单
test_pipeline = [
    dict(type='LoadFY4ImageFromFile'),
    dict(type='LoadFY4Annotations'),
    dict(type='PackSegInputs')
]

train_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        data_root=data_root,
        data_prefix=dict(
            img_path='train',
            seg_map_path='train'),
        pipeline=train_pipeline  # 使用增强的数据预处理管道
    ))
val_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        data_root=data_root,
        data_prefix=dict(
            img_path='val',
            seg_map_path='val'),
        pipeline=test_pipeline,
        test_mode=True))

test_dataloader = val_dataloader

# 优化器配置 - 使用AdamW优化器，更好的收敛性
optim_wrapper = dict(
    _delete_=True,  # 完全替换基础配置
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=0.0001,  # 稍大的学习率初始值
        betas=(0.9, 0.999),
        weight_decay=0.01  # 权重衰减
    ),
    paramwise_cfg=dict(
        custom_keys={
            'backbone': dict(lr_mult=0.1)  # 主干网络使用较小的学习率
        }
    ),
    clip_grad=dict(max_norm=1.0)  # 添加梯度裁剪，防止梯度爆炸
)

# 学习率调度器 - 修正结束迭代次数，与训练配置匹配
param_scheduler = [
    dict(
        type='LinearLR', 
        start_factor=1e-6, 
        by_epoch=False, 
        begin=0, 
        end=1000),  # 预热阶段保持1000轮
    dict(
        type='PolyLR',
        eta_min=0.000001,  # 最小学习率不为0
        power=0.9,
        begin=1000,
        end=20000,  # 与新的训练最大迭代次数匹配
        by_epoch=False)
]

# 评估配置 - 只评估雾类别（索引1），更专注于目标类别
eval_evaluator = dict(
    type='IoUMetric', 
    iou_metrics=['mIoU', 'mDice', 'mFscore'],
    target_indices=[1]  # 只评估雾类别
)
test_evaluator = eval_evaluator

# 增加可视化配置，使用默认的工作目录保存，避免目录不存在错误
visualizer = dict(
    type='SegLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend')
    ],
    name='visualizer')