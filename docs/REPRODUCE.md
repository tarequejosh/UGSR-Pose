# Reproducing every number in `docs/FINDINGS.md`

Run from the repository root with the global Python 3.12 (PyTorch 2.11 + CUDA 12.8). On this
machine `.bat` files must be called by full path (`NoDefaultCurrentDirectoryInExePath=1`).
Times are for one RTX 5060 laptop GPU.

## 0. Data and weights

```bat
run.bat data & run.bat data-train            :: COCO 2017 annotations, val2017, train2017
run.bat weights                              :: RTMPose-s (official)
```
RTMPose-t / -m (official OpenMMLab, COCO, 420 epochs, pt-aic-coco):
```
curl -L -o checkpoints/rtmpose-t_coco_256x192.pth https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-tiny_simcc-coco_pt-aic-coco_420e-256x192-e613ba3f_20230127.pth
curl -L -o checkpoints/rtmpose-m_coco_256x192.pth https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-coco_pt-aic-coco_420e-256x192-d8dd5ca4_20230127.pth
```
Detector boxes for val2017 (torchvision Faster R-CNN, ~10 min):
```
python tools/analysis/detect_persons.py
```

## 1. Baselines and cost (FINDINGS §1)

```
python tools/analysis/collect_zoom.py --zooms 1.0 0.75 0.6 0.45 --tag val2017          # RTMPose-s + zoom looks
python tools/analysis/collect_zoom.py --config configs/baselines/rtmpose-t_coco_256x192.py --checkpoint checkpoints/rtmpose-t_coco_256x192.pth --zooms --tag t_gt
python tools/analysis/collect_zoom.py --config configs/baselines/rtmpose-m_coco_256x192.py --checkpoint checkpoints/rtmpose-m_coco_256x192.pth --zooms --tag m_gt
python tools/analysis/collect_zoom.py --config configs/baselines/rtmpose-t_coco_256x192.py --checkpoint checkpoints/rtmpose-t_coco_256x192.pth --zooms --bbox-file data/coco/person_detection_results/frcnn_val2017.json --tag t_det
python tools/analysis/collect_zoom.py --config configs/baselines/rtmpose-m_coco_256x192.py --checkpoint checkpoints/rtmpose-m_coco_256x192.pth --zooms --bbox-file data/coco/person_detection_results/frcnn_val2017.json --tag m_det
python tools/analysis/collect_zoom.py --zooms 0.6 --bbox-file data/coco/person_detection_results/frcnn_val2017.json --tag s_det
python tools/analysis/complexity.py          # -> results/complexity.json
python tools/analysis/baseline_table.py      # -> results/baselines.json
```

## 2. Uncertainty signals (FINDINGS §2)

```
python tools/analysis/uncertainty_eval.py --refiner-cache results/cache/zoom_patch_gt.npz
```

## 3. Feature-based refiners (FINDINGS §3, negative)

```
python tools/train.py configs/ugsr_rtmpose_s_coco_256x192.py --epochs 5
python tools/train.py configs/ugsr_rtmpose_s_coco_256x192_trainsel_spread.py --epochs 5
python tools/train.py configs/ugsr_rtmpose_s_coco_256x192_reach_gate.py --epochs 5
python tools/train.py configs/ugsr_rtmpose_s_coco_256x192_s4_gate.py --epochs 5
python tools/analysis/diag_refine.py <config> <checkpoint> 3 spread 1000000 1     # per-bin diagnosis
python tools/analysis/oracle_candidates.py                                        # SimCC peak oracle
```

## 4. Zoomed second look (FINDINGS §4)

```
python tools/analysis/eval_policies.py --cache results/cache/zoom_val2017.npz      # hand-made gate, dev/test halves
python tools/analysis/learned_policy.py --zoom 0.6                                # also --zoom 1.0 / 0.75 / 0.45
```

## 5. Patch refiner (FINDINGS §5)

```
python tools/train.py configs/ugsr_rtmpose_s_coco_256x192_patch.py --epochs 6                      # seed 21, ~1 h
python tools/train.py configs/ugsr_rtmpose_s_coco_256x192_patch.py --epochs 6 --seed 22 --work-dir work_dirs/ugsr_rtmpose_s_coco_256x192_patch_seed22
python tools/train.py configs/ugsr_rtmpose_s_coco_256x192_patch.py --epochs 6 --seed 23 --work-dir work_dirs/ugsr_rtmpose_s_coco_256x192_patch_seed23
set C=configs/ugsr_rtmpose_s_coco_256x192_patch.py
set K=work_dirs/ugsr_rtmpose_s_coco_256x192_patch/epoch_6.pth
python tools/analysis/collect_refiner.py --config %C% --checkpoint %K% --tag patch_gt
python tools/analysis/collect_refiner.py --config %C% --checkpoint %K% --bbox-file data/coco/person_detection_results/frcnn_val2017.json --tag patch_det
python tools/analysis/learned_policy.py --cache results/cache/zoom_patch_gt.npz --zoom 0 --budgets 1 2 3 5 8 17 --name learned_patch_gt
python tools/analysis/refiner_breakdown.py
:: in-graph selector, trained on 12,800 train2017 people (val2017 untouched)
python tools/analysis/collect_refiner.py --config %C% --checkpoint %K% --ann-file annotations/person_keypoints_train2017.json --img-prefix train2017/ --max-batches 200 --tag patch_train_sub
python tools/analysis/train_selector.py
python tools/analysis/eval_selector.py
python tools/analysis/eval_selector.py --cache results/cache/zoom_patch_det.npz --budgets 3 5 --out results/selector_eval_det.json
:: no-flip variant (the deployed path has no flip test); this selector is the deploy default
python tools/analysis/collect_refiner.py --config %C% --checkpoint %K% --ann-file annotations/person_keypoints_train2017.json --img-prefix train2017/ --max-batches 200 --no-flip --tag patch_train_sub_noflip
python tools/analysis/collect_refiner.py --config %C% --checkpoint %K% --no-flip --tag patch_gt_noflip
python tools/analysis/train_selector.py --cache results/cache/zoom_patch_train_sub_noflip.npz --out work_dirs/selector/selector_patch_noflip.pth
python tools/analysis/eval_selector.py --cache results/cache/zoom_patch_gt_noflip.npz --selector work_dirs/selector/selector_patch_noflip.pth --out results/selector_eval_noflip.json
python tools/analysis/eval_selector.py --cache results/cache/zoom_patch_gt_noflip.npz --out results/selector_eval_noflip_mismatch.json
python tools/analysis/seed_summary.py
python tools/analysis/ap_uncertainty.py        :: half-sampling CI of the AP differences
```

## 6. Deployment (FINDINGS §5.3, §6)

```
python tools/analysis/benchmark_e2e.py --patch-ckpt %K%                    :: GPU, fp32
python tools/analysis/benchmark_e2e.py --patch-ckpt %K% --fp16
python tools/analysis/benchmark_e2e.py --patch-ckpt %K% --device cpu --iters 40 --people 1 4
python tools/deploy/export_onnx.py --ckpt %K% --k 0                        :: + onnxruntime check
python tools/deploy/export_onnx.py --ckpt %K% --k 3
python tools/deploy/eval_pipeline.py --ckpt %K% --k 0 3 5 17               :: deployable path, full val2017
python tools/deploy/eval_pipeline.py --ckpt %K% --k 3 --onnx deploy/ugsr_s_patch_learned_k3_p1.onnx
python tools/deploy/deploy_gain.py --ks 3 5 17                             :: per-joint gain + CI
```
On a Jetson (not done yet): copy `deploy/ugsr_s_patch_learned_k3_p1.onnx`, then
`trtexec --onnx=ugsr_s_patch_learned_k3_p1.onnx --fp16 --saveEngine=ugsr.engine` and time it
with `trtexec --loadEngine=ugsr.engine`; compare with the same export at `--k 0`.

## 7. Person-level cascade (FINDINGS §7)

```
set A=--ann-file annotations/person_keypoints_train2017.json --img-prefix train2017/ --max-batches 400 --zooms
python tools/analysis/collect_zoom.py %A% --tag s_train_sub
python tools/analysis/collect_zoom.py --config configs/baselines/rtmpose-m_coco_256x192.py --checkpoint checkpoints/rtmpose-m_coco_256x192.pth %A% --tag m_train_sub
python tools/analysis/collect_zoom.py --config configs/baselines/rtmpose-t_coco_256x192.py --checkpoint checkpoints/rtmpose-t_coco_256x192.pth %A% --tag t_train_sub
python tools/analysis/cascade.py --name s_to_m_gt --draws 30
python tools/analysis/cascade.py --cheap results/cache/zoom_t_gt.npz --better results/cache/zoom_m_gt.npz --models t,m --name t_to_m_gt --draws 30
python tools/analysis/cascade.py --train-cheap results/cache/zoom_s_train_sub.npz --train-better results/cache/zoom_m_train_sub.npz --name s_to_m_gt_trainrouter
python tools/analysis/cascade.py --cheap results/cache/zoom_t_gt.npz --better results/cache/zoom_m_gt.npz --models t,m --train-cheap results/cache/zoom_t_train_sub.npz --train-better results/cache/zoom_m_train_sub.npz --name t_to_m_gt_trainrouter
python tools/analysis/cascade.py --apply-cheap results/cache/zoom_s_det.npz --apply-better results/cache/zoom_m_det.npz --name s_to_m_det
python tools/analysis/cascade.py --cheap results/cache/zoom_t_gt.npz --better results/cache/zoom_m_gt.npz --apply-cheap results/cache/zoom_t_det.npz --apply-better results/cache/zoom_m_det.npz --models t,m --name t_to_m_det
```

## Tests

```
python tests/smoke_test.py
python -m pytest tests/test_metrics.py tests/test_zoom.py -q
```
