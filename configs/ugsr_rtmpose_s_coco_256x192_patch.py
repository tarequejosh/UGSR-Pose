# High-resolution patch refiner (the selective-computation method), on frozen RTMPose-s.
#
# Why (see docs/FINDINGS.md):
#   * refiners reading RTMPose-s's own (frozen) features never beat RTMPose-s (4 variants);
#   * re-running RTMPose-s on a 0.6x zoomed crop around a joint DOES carry new information
#     (+0.57 AP with a learned gate when all joints get one, re-centring alone: +0.00), but
#     one full extra pass per joint is far too expensive;
# so the extra computation here only touches small high-resolution patches: for each refined
# joint, a 64x64 patch at 2x the input resolution (a 32x32-input-pixel window), through
# RTMPose-s's stem + stage 1 (0.018 GFLOPs per joint, fine-tuned) and a small
# joint-conditioned soft-argmax head that also predicts log_b / log_b0 for gating.
# Trained on every labelled joint (selection and gating are decided at test time).
# RandomJointOcclusion is dropped: it would hide joints in the model input but not in the
# high-resolution copy.
_base_ = ['./ugsr_rtmpose_s_coco_256x192.py']

codec = dict(type='SimCCLabel', input_size=(192, 256), sigma=(4.9, 5.66),
             simcc_split_ratio=2.0, normalize=False, use_dark=False)
hr_factor = 2.0
meta_keys = ('id', 'img_id', 'img_path', 'category_id', 'crowd_index', 'ori_shape',
             'img_shape', 'input_size', 'input_center', 'input_scale', 'flip',
             'flip_direction', 'flip_indices', 'raw_ann_info', 'dataset_name', 'img_hr')

model = dict(
    head=dict(
        _delete_=True,
        type='UGSRPatchHead',
        in_channels=512, out_channels=17, input_size=codec['input_size'],
        in_featuremap_size=(6, 8), simcc_split_ratio=codec['simcc_split_ratio'],
        final_layer_kernel_size=7,
        gau_cfg=dict(hidden_dims=256, s=128, expansion_factor=2, dropout_rate=0.,
                     drop_path=0., act_fn='SiLU', use_rel_bias=False, pos_enc=False),
        loss=dict(type='KLDiscretLoss', use_target_weight=True, beta=10., label_softmax=True),
        decoder=codec,
        patch_cfg=dict(hr_factor=hr_factor, patch_size=64,
                       encoder_ckpt='checkpoints/rtmpose-s_coco_256x192.pth'),
        freeze_base=True, refine_k=3, select='spread', train_select='all',
        loss_refine_weight=1.0, loss_unc_weight=0.1, gate=True),
    test_cfg=dict(flip_test=True, refine_k=3, select='spread', gate=True))

train_pipeline = [
    dict(type='LoadImage'),
    dict(type='GetBBoxCenterScale'),
    dict(type='RandomFlip', direction='horizontal'),
    dict(type='RandomHalfBody'),
    dict(type='RandomBBoxTransform', shift_factor=0., scale_factor=[0.75, 1.25],
         rotate_factor=60),
    dict(type='TopdownAffineHR', input_size=codec['input_size'], hr_factor=hr_factor),
    dict(type='GenerateTarget', encoder=codec),
    dict(type='PackPoseInputs', meta_keys=meta_keys),
]
val_pipeline = [
    dict(type='LoadImage'),
    dict(type='GetBBoxCenterScale'),
    dict(type='TopdownAffineHR', input_size=codec['input_size'], hr_factor=hr_factor),
    dict(type='PackPoseInputs', meta_keys=meta_keys),
]
train_dataloader = dict(dataset=dict(pipeline=train_pipeline))
val_dataloader = dict(dataset=dict(pipeline=val_pipeline))
test_dataloader = val_dataloader
