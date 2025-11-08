# dataset settings

# 数据集路径设置
data_root = 'mmseg/data/FY4'

train_pipeline = [
    dict(type='LoadFY4ImageFromFile'),
    dict(type='LoadFY4Annotations'),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackSegInputs')
]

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
        type='FY4Dataset',
        data_root=data_root,
        data_prefix=dict(
            img_path='train/',
            seg_map_path='train/'
        ),
        pipeline=train_pipeline))

val_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='FY4Dataset',
        data_root=data_root,
        data_prefix=dict(
            img_path='val/',
            seg_map_path='val/'
        ),
        pipeline=test_pipeline))

test_dataloader = val_dataloader

# 评估设置 - 只评估雾类别（索引1），不评估背景类别（索引0）
val_evaluator = dict(
    type='IoUMetric',
    iou_metrics=['mIoU', 'mDice', 'mFscore'],
    target_indices=[1])  # 只评估雾类别（类别索引为1）
test_evaluator = val_evaluator