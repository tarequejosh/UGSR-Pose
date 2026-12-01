# UGSR-Pose on RTMPose-s (COCO, 256x192).
#
# Step 1  RTMPose-s with the published COCO weights (frozen) + per-joint spread uncertainty.
# Step 2  A small refiner corrects only the K most uncertain joints of each person.
# Training updates the refiner only, so the run is short and plain RTMPose-s (k=0)
# keeps its published accuracy.
#
# All paths are relative to the repository root (the tools/ scripts change into it).

default_scope = 'mmpose'
custom_imports = dict(imports=['ugsr_pose'], allow_failed_imports=False)

# ------------------------------------------------------------------ runtime
max_epochs = 20
base_lr = 1e-3
train_cfg = dict(by_epoch=True, max_epochs=max_epochs, val_interval=5)
val_cfg = dict()
test_cfg = dict()
randomness = dict(seed=21)

load_from = 'checkpoints/rtmpose-s_coco_256x192.pth'  # published RTMPose-s weights
resume = False

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=1, save_best='coco/AP', rule='greater',
                    max_keep_ckpts=2),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='PoseVisualizationHook', enable=False))
custom_hooks = []

env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),  # ignored on Windows
    dist_cfg=dict(backend='nccl'))
vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(type='PoseLocalVisualizer', vis_backends=vis_backends, name='visualizer')
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True, num_digits=6)
log_level = 'INFO'
backend_args = dict(backend='local')

# ------------------------------------------------------------------ optimisation
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=base_lr, weight_decay=1e-4),
    clip_grad=dict(max_norm=5.0))
param_scheduler = [
    dict(type='LinearLR', start_factor=1e-3, by_epoch=False, begin=0, end=500),
    dict(type='CosineAnnealingLR', eta_min=base_lr * 0.05, begin=0, end=max_epochs,
         T_max=max_epochs, by_epoch=True, convert_to_iter_based=True),
]

# ------------------------------------------------------------------ model
codec = dict(type='SimCCLabel', input_size=(192, 256), sigma=(4.9, 5.66),
             simcc_split_ratio=2.0, normalize=False, use_dark=False)

model = dict(
    type='TopdownPoseEstimator',
    data_preprocessor=dict(type='PoseDataPreprocessor', mean=[123.675, 116.28, 103.53],
                           std=[58.395, 57.12, 57.375], bgr_to_rgb=True),
    backbone=dict(
        type='CSPNeXt', arch='P5', expand_ratio=0.5, deepen_factor=0.33, widen_factor=0.5,
        # stage 2 (stride 8, 128 ch) feeds the refiner; stage 4 (stride 32) feeds RTMPose.
        out_indices=(2, 4),
        channel_attention=True, norm_cfg=dict(type='BN'), act_cfg=dict(type='SiLU'),
        frozen_stages=4, norm_eval=True, init_cfg=None),
    head=dict(
        type='UGSRHead',
        in_channels=512, out_channels=17, input_size=codec['input_size'],
        in_featuremap_size=(6, 8), simcc_split_ratio=codec['simcc_split_ratio'],
        final_layer_kernel_size=7,
        gau_cfg=dict(hidden_dims=256, s=128, expansion_factor=2, dropout_rate=0.,
                     drop_path=0., act_fn='SiLU', use_rel_bias=False, pos_enc=False),
        loss=dict(type='KLDiscretLoss', use_target_weight=True, beta=10., label_softmax=True),
        decoder=codec,
        refiner_cfg=dict(in_channels=128, hidden_dims=256, patch_size=5, patch_spacing=8.0,
                         max_offset=24.0),
        freeze_base=True, refine_k=3, select='spread', train_select='all',
        loss_refine_weight=1.0, loss_unc_weight=0.1),
    test_cfg=dict(flip_test=True, refine_k=3, select='spread'))

# ------------------------------------------------------------------ data
dataset_type = 'CocoDataset'
data_mode = 'topdown'
data_root = 'data/coco/'
metainfo = dict(from_file='configs/_base_/datasets/coco.py')

train_pipeline = [
    dict(type='LoadImage', backend_args=backend_args),
    dict(type='GetBBoxCenterScale'),
    dict(type='RandomFlip', direction='horizontal'),
    dict(type='RandomHalfBody'),
    dict(type='RandomBBoxTransform', shift_factor=0., scale_factor=[0.75, 1.25],
         rotate_factor=60),
    dict(type='TopdownAffine', input_size=codec['input_size']),
    dict(type='RandomJointOcclusion', prob=0.5, max_patches=2, size_range=(0.1, 0.3)),
    dict(type='GenerateTarget', encoder=codec),
    dict(type='PackPoseInputs'),
]
val_pipeline = [
    dict(type='LoadImage', backend_args=backend_args),
    dict(type='GetBBoxCenterScale'),
    dict(type='TopdownAffine', input_size=codec['input_size']),
    dict(type='PackPoseInputs'),
]

train_dataloader = dict(
    batch_size=128, num_workers=8, persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(type=dataset_type, data_root=data_root, data_mode=data_mode,
                 metainfo=metainfo,
                 ann_file='annotations/person_keypoints_train2017.json',
                 data_prefix=dict(img='train2017/'), pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=64, num_workers=4, persistent_workers=True, drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False, round_up=False),
    # No bbox_file: ground-truth person boxes, to measure keypoint accuracy alone.
    dataset=dict(type=dataset_type, data_root=data_root, data_mode=data_mode,
                 metainfo=metainfo,
                 ann_file='annotations/person_keypoints_val2017.json',
                 data_prefix=dict(img='val2017/'), test_mode=True, pipeline=val_pipeline))
test_dataloader = val_dataloader

val_evaluator = [
    dict(type='CocoMetric', ann_file=data_root + 'annotations/person_keypoints_val2017.json'),
    dict(type='UGSRMetric'),
]
test_evaluator = val_evaluator
