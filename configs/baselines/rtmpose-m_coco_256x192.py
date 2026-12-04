# Plain RTMPose-m (official COCO weights, refine_k=0): a point on the accuracy-compute curve.
_base_ = ['../ugsr_rtmpose_s_coco_256x192.py']
model = dict(
    backbone=dict(deepen_factor=0.67, widen_factor=0.75),
    head=dict(in_channels=768, refiner_cfg=dict(in_channels=192), refine_k=0, select='none'),
    test_cfg=dict(refine_k=0, select='none'))
