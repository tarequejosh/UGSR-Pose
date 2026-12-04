# Plain RTMPose-t (official COCO weights, refine_k=0): a point on the accuracy-compute curve.
_base_ = ['../ugsr_rtmpose_s_coco_256x192.py']
model = dict(
    backbone=dict(deepen_factor=0.167, widen_factor=0.375),
    head=dict(in_channels=384, refiner_cfg=dict(in_channels=96), refine_k=0, select='none'),
    test_cfg=dict(refine_k=0, select='none'))
