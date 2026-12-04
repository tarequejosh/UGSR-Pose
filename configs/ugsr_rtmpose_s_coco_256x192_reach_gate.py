# Refiner with more reach + gating, trained on the 3 most uncertain joints (train_select).
#
# Why (5-epoch runs, val2017, K=3): the refiner's corrections were too small to fix gross
# errors (joints off by ~50% of person size moved only ~5%) and added noise to joints that
# were already nearly right (errors < 10% of person size got slightly worse), so occluded
# OKS fell 0.6837 -> 0.6817. Two changes:
#   reach:  sample the stride-8 map every 16 px instead of 8 (5x5 grid covers +-32 px)
#           and allow corrections up to 64 px instead of 24.
#   gate:   the refiner also predicts RTMPose's own error at the joint (log_b0) and a
#           correction is kept only where it predicts a smaller refined error (log_b).
_base_ = ['./ugsr_rtmpose_s_coco_256x192_trainsel_spread.py']

model = dict(
    head=dict(
        refiner_cfg=dict(patch_spacing=16.0, max_offset=64.0, predict_coarse_unc=True),
        gate=True),
    test_cfg=dict(gate=True))
