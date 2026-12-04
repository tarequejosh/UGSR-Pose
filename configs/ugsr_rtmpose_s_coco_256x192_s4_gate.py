# Refiner on stride-4 features (backbone stage 1) + gate, trained on the 3 most uncertain joints.
#
# Why (5-epoch runs, val2017, K=3):
#   * the refiner made near-correct joints worse (errors of 1-5% of person size, i.e.
#     ~2-10 px, the range where OKS is most sensitive): stride-8 features are too coarse
#     to beat RTMPose's 0.5-px SimCC output there;
#   * gross errors (~50% of person size) cannot be fixed from local evidence, and
#     RTMPose's secondary SimCC peaks hardly help either (an oracle picking among them
#     beats random-direction decoys by only +0.005 KS), so more reach is not the answer.
# So this run aims the refiner at small errors with finer features:
#   stage 1 (stride 4, 64 ch) instead of stage 2 (stride 8, 128 ch); a 7x7 grid every 4 px
#   (+-12 px window); corrections up to 24 px; gate on (keep only where log_b < log_b0).
#
# Result (5 epochs, val2017, GT boxes, flip, K=3, single seed): AP 0.7331 (baseline 0.7331),
# occluded KS 0.6822 (baseline 0.6836), selected-joint KS gain -0.0027. No improvement:
# a local refiner on frozen RTMPose-s features does not beat RTMPose-s (docs/FINDINGS.md).
_base_ = ['./ugsr_rtmpose_s_coco_256x192_trainsel_spread.py']

model = dict(
    backbone=dict(out_indices=(1, 4)),
    head=dict(
        refiner_cfg=dict(in_channels=64, patch_size=7, patch_spacing=4.0, max_offset=24.0,
                         predict_coarse_unc=True),
        gate=True),
    test_cfg=dict(gate=True))
