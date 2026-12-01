"""
2D stage for MotionBERT: YOLOv3 + SORT + HRNet, then COCO -> Human3.6M conversion.

It is a separate script (called by ../demo.py in its own process) because the 2D code lives in
pose2d/lib, whose name clashes with MotionBERT's own top-level `lib` package.

Usage (from the MotionBERT root):
    python pose2d/run_pose2d.py --video ./demo/video/sample_video_TX.mp4 --out ./demo/output/x/input_2D/keypoints.npz

Saves `reconstruction`: (1, T, 17, 3) = (x, y, confidence), x and y in PIXELS, H36M joint order.
"""
import sys, os, argparse
import numpy as np, torch
from lib.preprocess import h36m_coco_format, revise_kpts
from lib.hrnet.gen_kpts import gen_video_kpts as hrnet_pose

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=str, required=True)
    parser.add_argument('--out', type=str, required=True)
    opts = parser.parse_args()

    # gen_video_kpts parses sys.argv itself: hide our own arguments from it
    sys.argv = sys.argv[:1]

    print('\nGenerating 2D pose...')
    with torch.no_grad():
        kpts, scores = hrnet_pose(opts.video, det_dim=416, num_peroson=1, gen_output=True)
    kpts, scores, valid = h36m_coco_format(kpts, scores)   # (1,T,17,2), (1,T,17)
    kpts = revise_kpts(kpts, scores, valid)
    print(f'[DEBUG] Number of frames : {kpts.shape[1]}')

    results = np.concatenate([kpts, scores[..., None]], axis=-1).astype(np.float32)   # (1,T,17,3)
    os.makedirs(os.path.dirname(opts.out), exist_ok=True)
    np.savez_compressed(opts.out, reconstruction=results)
    print('Generated 2D pose successfully!')
