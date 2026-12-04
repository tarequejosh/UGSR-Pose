"""Evaluate selective-refinement policies offline from a zoom cache (collect_zoom.py).

A policy = (which joints get a zoomed second look) x (whether its answer replaces the
coarse one). Budget K = zoomed looks per person (each one RTMPose-s pass, x2 with flip).

Selection rules (all pick K joints per person):
    spread      K largest SimCC spreads (in image px, i.e. absolute uncertainty)
    spread_rel  K largest spreads relative to person size (scale-free)
    confidence  K lowest RTMPose scores
    random      K random joints (seeded)
    oracle      K joints whose zoomed answer would help most (needs ground truth; ceiling)
Replacement rules:
    replace     always take the zoomed answer
    gate        take it only if its spread is smaller than the coarse spread (no training)
    gate_t      gate with a margin: zoom_spread < t * coarse_spread (t tuned on the dev half)

Protocol: images of val2017 are split in two halves by image id. Settings are chosen on
'dev' and reported on 'test' (and vice versa as a check), never chosen on the reported half.

Usage:
    python tools/analysis/eval_policies.py --cache results/cache/zoom_val2017.npz
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'mmpose'), str(ROOT)]
os.chdir(ROOT)

from ugsr_pose.evaluation.functional import COCO_SIGMAS, keypoint_oks  # noqa: E402

ANN = 'data/coco/annotations/person_keypoints_val2017.json'


def split_mask(img_id, part):
    h = (np.asarray(img_id, np.int64) * 2654435761) % (2 ** 32)
    dev = (h % 2) == 0
    return {'dev': dev, 'test': ~dev, 'all': np.ones_like(dev)}[part]


class Cache:
    def __init__(self, path):
        d = np.load(path)
        self.d = d
        self.zooms = [float(z) for z in d['zooms']]
        self.N = len(d['id'])
        self.gt, self.area = d['gt'], d['gt_area']
        self.size = np.sqrt(np.maximum(d['area_box'], 1.0) / 1.25 ** 2)  # ~ person scale (px)
        self.ks0 = keypoint_oks(d['kp'], self.gt, self.area)

    def z(self, z, key):
        return self.d[f'z{z:g}_{key}']


def select(c: Cache, rule, k, z, rng):
    N, J = c.d['kscore'].shape
    if k <= 0:
        return np.zeros((N, J), bool)
    if rule == 'all' or k >= J:
        return np.ones((N, J), bool)
    if rule == 'spread':
        key = c.d['spread']
    elif rule == 'spread_rel':
        key = c.d['spread'] / c.size[:, None]
    elif rule == 'confidence':
        key = -c.d['kscore']
    elif rule == 'random':
        key = rng.random((N, J))
    elif rule == 'oracle':
        kz = keypoint_oks(c.z(z, 'kp'), c.gt, c.area)
        key = np.nan_to_num(kz - c.ks0, nan=-1.0)
    else:
        raise ValueError(rule)
    idx = np.argsort(-key, axis=1)[:, :k]
    m = np.zeros((N, J), bool)
    np.put_along_axis(m, idx, True, axis=1)
    return m


def apply(c: Cache, sel, z, rule, t=1.0):
    kp, sc = c.d['kp'].copy(), c.d['kscore'].copy()
    zkp, zsc, zsp = c.z(z, 'kp'), c.z(z, 'kscore'), c.z(z, 'spread')
    if rule == 'replace':
        use = sel
    elif rule in ('gate', 'gate_t'):
        use = sel & (zsp < t * c.d['spread'])
    else:
        raise ValueError(rule)
    kp[use] = zkp[use]
    sc[use] = zsc[use]
    return kp, sc, use


def ks_stats(c, kp, sel, mask):
    ks = keypoint_oks(kp, c.gt, c.area)[mask]
    ks0, v, s = c.ks0[mask], c.gt[mask][..., 2], sel[mask]
    out = dict(ks_all=np.nanmean(ks), ks_occl=np.nanmean(np.where(v == 1, ks, np.nan)),
               ks_vis=np.nanmean(np.where(v == 2, ks, np.nan)),
               ks_all_base=np.nanmean(ks0),
               ks_occl_base=np.nanmean(np.where(v == 1, ks0, np.nan)))
    diff = np.where(s & (v > 0), ks - ks0, np.nan)
    out['sel_gain'] = np.nanmean(diff) if np.isfinite(diff).any() else 0.0
    return out


def coco_ap(c: Cache, kp, sc, mask, metric_cache={}):
    """COCO keypoint AP of the people in `mask`, with MMPose's CocoMetric (same rescoring
    and OKS-NMS as the main evaluation), restricted to the images of the mask."""
    from mmpose.evaluation.metrics import CocoMetric
    from mmpose.datasets.datasets.utils import parse_pose_metainfo
    key = 'meta'
    if key not in metric_cache:
        metric_cache[key] = parse_pose_metainfo(dict(from_file='configs/_base_/datasets/coco.py'))
    m = CocoMetric(ann_file=ANN)
    m.dataset_meta = metric_cache[key]
    d = c.d
    res = []
    for i in np.nonzero(mask)[0]:
        pred = dict(id=int(d['id'][i]), img_id=int(d['img_id'][i]), category_id=1,
                    keypoints=kp[i:i + 1], keypoint_scores=sc[i:i + 1],
                    bbox_scores=np.array([d['bbox_score'][i]]),
                    areas=np.array([d['area_box'][i]]))
        res.append((pred, {}))
    # evaluate only on the images of this half
    img_ids = sorted(set(int(x) for x in d['img_id'][mask]))
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        orig = m.coco.getImgIds
        m.coco.getImgIds = lambda *a, **kw: img_ids  # noqa
        out = m.compute_metrics(res)
        m.coco.getImgIds = orig
    return out['AP'], out


def bootstrap_gain(c, kp, mask, n=1000, seed=0):
    """95% CI of the mean per-joint KS difference (policy - base), resampling images."""
    ks = keypoint_oks(kp, c.gt, c.area)
    diff = np.nan_to_num(ks - c.ks0, nan=0.0)[mask]
    cnt = (c.gt[..., 2] > 0)[mask]
    img = c.d['img_id'][mask]
    u, inv = np.unique(img, return_inverse=True)
    s_img = np.bincount(inv, diff.sum(1), len(u))
    n_img = np.bincount(inv, cnt.sum(1), len(u))
    rng = np.random.default_rng(seed)
    b = rng.integers(0, len(u), (n, len(u)))
    g = s_img[b].sum(1) / np.maximum(n_img[b].sum(1), 1)
    return float(s_img.sum() / n_img.sum()), np.percentile(g, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='results/cache/zoom_val2017.npz')
    ap.add_argument('--budgets', type=int, nargs='+', default=[1, 2, 3, 5, 8])
    ap.add_argument('--rules', nargs='+',
                    default=['random', 'confidence', 'spread', 'spread_rel', 'oracle'])
    ap.add_argument('--out', default='results/zoom_policies')
    ap.add_argument('--no-ap', action='store_true')
    args = ap.parse_args()
    c = Cache(args.cache)
    os.makedirs(args.out, exist_ok=True)
    dev, test = split_mask(c.d['img_id'], 'dev'), split_mask(c.d['img_id'], 'test')
    print(f'people: {c.N} (dev {dev.sum()}, test {test.sum()}); zooms {c.zooms}')

    # 1) choose the zoom and the gate margin on DEV with the spread rule at K=3
    rows = []
    best = None
    for z in c.zooms:
        for rule, ts in (('replace', [1.0]), ('gate_t', [0.6, 0.8, 1.0, 1.2])):
            for t in ts:
                sel = select(c, 'spread', 3, z, np.random.default_rng(0))
                kp, sc, use = apply(c, sel, z, rule, t)
                st = ks_stats(c, kp, sel, dev)
                rows.append(dict(z=z, rule=rule, t=t, **st, used=use[dev].sum(1).mean()))
                if best is None or st['ks_all'] > best[0]:
                    best = (st['ks_all'], z, rule, t)
    print('\nDEV tuning (select=spread, K=3): mean per-joint OKS')
    print(f'{"zoom":>5s} {"rule":>8s} {"t":>4s} {"KS all":>8s} {"KS occl":>8s} {"sel gain":>9s} {"used":>5s}')
    for r in rows:
        print(f'{r["z"]:5.2f} {r["rule"]:>8s} {r["t"]:4.1f} {r["ks_all"]:8.4f} {r["ks_occl"]:8.4f} '
              f'{r["sel_gain"]:+9.4f} {r["used"]:5.2f}')
    print(f'base: KS all {rows[0]["ks_all_base"]:.4f}  occl {rows[0]["ks_occl_base"]:.4f}')
    _, z, rule, t = best
    print(f'chosen on dev: zoom={z} rule={rule} t={t}')
    json.dump(dict(dev_tuning=rows, chosen=dict(z=z, rule=rule, t=t)),
              open(f'{args.out}/dev_tuning.json', 'w'), indent=1, default=float)

    # 2) report on TEST: budgets x selection rules with the chosen zoom / gate
    results = []
    base_ap = None if args.no_ap else coco_ap(c, c.d['kp'], c.d['kscore'], test)[0]
    if base_ap is not None:
        print(f'\nTEST base AP (RTMPose-s, GT boxes, flip): {base_ap:.4f}')
    print(f'\nTEST (zoom={z}, {rule}, t={t})')
    print(f'{"select":>11s} {"K":>2s} {"AP":>7s} {"dAP":>7s} {"KS all":>7s} {"dKS (95% CI)":>26s} '
          f'{"KS occl":>8s} {"used":>5s}')
    for k in args.budgets:
        for r in args.rules:
            sel = select(c, r, k, z, np.random.default_rng(0))
            kp, sc, use = apply(c, sel, z, rule, t)
            st = ks_stats(c, kp, sel, test)
            g, ci = bootstrap_gain(c, kp, test)
            a = None if args.no_ap else coco_ap(c, kp, sc, test)[0]
            results.append(dict(select=r, k=k, ap=a, ap_base=base_ap, ks_gain=g, ci=list(ci),
                                used=float(use[test].sum(1).mean()), **st))
            ap_s = '   -   ' if a is None else f'{a:7.4f}'
            dap = '   -   ' if a is None else f'{a - base_ap:+7.4f}'
            print(f'{r:>11s} {k:2d} {ap_s} {dap} {st["ks_all"]:7.4f} '
                  f'{g:+8.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] {st["ks_occl"]:8.4f} '
                  f'{use[test].sum(1).mean():5.2f}')
    json.dump(dict(chosen=dict(z=z, rule=rule, t=t), test=results),
              open(f'{args.out}/test_results.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
