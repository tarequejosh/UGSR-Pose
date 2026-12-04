# Same as ugsr_rtmpose_s_coco_256x192.py, but the refiner is trained only on the
# refine_k (=3) most uncertain joints of each person, the joints it is given at test time.
#
# Why: with train_select='all' (5 epochs), the refiner lowered training error by 8% but
# made the selected (mostly occluded) val joints slightly worse: occluded OKS
# 0.6837 -> 0.6808 at K=3, while refining all 17 joints raised AP 0.7331 -> 0.7339.
# It learned to fix easy joints, not the uncertain ones it is sent at test time.
_base_ = ['./ugsr_rtmpose_s_coco_256x192.py']

model = dict(head=dict(train_select='spread'))
