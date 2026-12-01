"""Step 2 of the README: download COCO 2017 and the published RTMPose-s checkpoint.

    python tools/download_data.py                 # RTMPose-s weights + COCO val2017 (~1 GB)
    python tools/download_data.py --train         # + COCO train2017 (~18 GB) for training
    python tools/download_data.py --weights-only  # only the RTMPose-s weights (for the demo)

Files go to checkpoints/ and data/coco/ inside the repository. Downloads resume from
scratch if interrupted (delete the partial .zip and run again).
"""
import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RTMPOSE_S = dict(
    file='rtmpose-s_coco_256x192.pth',
    url=('https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/'
         'rtmpose-s_simcc-coco_pt-aic-coco_420e-256x192-8edcf0d7_20230127.pth'),
    sha256_prefix='8edcf0d7',  # OpenMMLab usually puts the first 8 hex digits of SHA-256 in the name
)
COCO = {
    'annotations_trainval2017.zip':
        'http://images.cocodataset.org/annotations/annotations_trainval2017.zip',
    'val2017.zip': 'http://images.cocodataset.org/zips/val2017.zip',
    'train2017.zip': 'http://images.cocodataset.org/zips/train2017.zip',
}


def download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f'[skip] {dest} exists')
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + '.part')
    print(f'[download] {url}')

    def hook(blocks, block_size, total):
        if total > 0:
            done = min(1.0, blocks * block_size / total)
            sys.stdout.write(f'\r  {done * 100:5.1f}% of {total / 1e6:.0f} MB')
            sys.stdout.flush()

    urllib.request.urlretrieve(url, str(tmp), reporthook=hook)
    tmp.replace(dest)
    print()


def unzip(zip_path: Path, out_dir: Path) -> None:
    print(f'[extract] {zip_path.name} -> {out_dir}')
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)


def check_sha(path: Path, prefix: str) -> None:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    digest = h.hexdigest()
    if digest.startswith(prefix):
        print(f'[ok] {path.name} sha256 starts with {prefix}')
    else:
        # Not fatal: OpenMMLab has re-uploaded a few files without renaming them.
        print(f'[warning] {path.name} sha256 {digest[:16]} does not start with {prefix}. '
              'If loading fails, delete the file and download it again.')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train', action='store_true', help='also download train2017 (~18 GB)')
    ap.add_argument('--weights-only', action='store_true')
    ap.add_argument('--keep-zips', action='store_true', help='keep the .zip files')
    args = ap.parse_args()

    ckpt = ROOT / 'checkpoints' / RTMPOSE_S['file']
    download(RTMPOSE_S['url'], ckpt)
    check_sha(ckpt, RTMPOSE_S['sha256_prefix'])
    if args.weights_only:
        return

    coco = ROOT / 'data' / 'coco'
    wanted = [('annotations_trainval2017.zip', coco / 'annotations' /
               'person_keypoints_val2017.json'),
              ('val2017.zip', coco / 'val2017')]
    if args.train:
        wanted.append(('train2017.zip', coco / 'train2017'))
    for name, marker in wanted:
        if marker.exists():
            print(f'[skip] {marker} exists')
            continue
        zip_path = coco / name
        download(COCO[name], zip_path)
        unzip(zip_path, coco)
        if not args.keep_zips:
            zip_path.unlink()
    print('\nDone. Data in data/coco, weights in checkpoints/.')


if __name__ == '__main__':
    main()
