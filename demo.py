"""
MotionBERT demo: 3D human pose estimation from a single-person video.

Pipeline (same first stage as the STCFormer / TCPFormer demos):
    1. get_pose2D : YOLOv3 + SORT + HRNet -> COCO -> H36M, (x, y, conf) in pixels
                    (run by pose2d/run_pose2d.py in its own process, see that file)
    2. get_pose3D : crop_scale normalisation, MotionBERT (lite) on clips of 243 frames,
                    flip test-time augmentation, then rendering of the 2D / 3D images
    3. img2video  : stitch the combined images into an .mp4 video

Usage (from the MotionBERT root):
    python demo.py --video sample_video_TX.mp4
"""
import sys, os, argparse, copy, glob, subprocess
import cv2, numpy as np, torch, torch.nn as nn
from tqdm import tqdm

from lib.utils.tools import get_config
from lib.utils.learning import load_backbone
from lib.utils.utils_data import crop_scale, flip_data

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D

plt.switch_backend('agg')                          # headless: figures are only saved to disk

# Scale applied to the 3D pose for drawing only (the 3D box of show3Dpose is sized for metres).
# The saved .npz keeps the raw model output.
DISPLAY_SCALE = 1.0


def camera_to_world(X, R, t=0):
    """Rotate (17, 3) points by quaternion R = (w, x, y, z), then translate by t."""
    q = np.tile(R, (*X.shape[:-1], 1))
    qvec = q[..., 1:]
    uv = np.cross(qvec, X)
    uuv = np.cross(qvec, uv)
    return X + 2 * (q[..., :1] * uv + uuv) + t


def show2Dpose(kps, img):
    """Draw the 2D skeleton (H36M format, 17 joints) on `img`. kps: (17, 2) pixels."""
    connections = [[0, 1], [1, 2], [2, 3], [0, 4], [4, 5],
                   [5, 6], [0, 7], [7, 8], [8, 9], [9, 10],
                   [8, 11], [11, 12], [12, 13], [8, 14], [14, 15], [15, 16]]
    LR = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], dtype=bool)
    lcolor, rcolor, thickness = (255, 0, 0), (0, 0, 255), 3

    for j, c in enumerate(connections):
        start = list(map(int, kps[c[0]]))
        end = list(map(int, kps[c[1]]))
        cv2.line(img, (start[0], start[1]), (end[0], end[1]), lcolor if LR[j] else rcolor, thickness)
        cv2.circle(img, (start[0], start[1]), thickness=-1, color=(0, 255, 0), radius=3)
        cv2.circle(img, (end[0], end[1]), thickness=-1, color=(0, 255, 0), radius=3)
    return img


def show3Dpose(vals, ax):
    """Plot the 3D skeleton `vals` (17, 3) on the matplotlib 3D axis `ax`."""
    ax.view_init(elev=15., azim=70)
    lcolor, rcolor = (0, 0, 1), (1, 0, 0)

    I = np.array([0, 0, 1, 4, 2, 5, 0, 7, 8, 8, 14, 15, 11, 12, 8, 9])
    J = np.array([1, 4, 2, 5, 3, 6, 7, 8, 14, 11, 15, 16, 12, 13, 9, 10])
    LR = np.array([0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0], dtype=bool)

    for i in np.arange(len(I)):
        x, y, z = [np.array([vals[I[i], j], vals[J[i], j]]) for j in range(3)]
        ax.plot(x, y, z, lw=2, color=lcolor if LR[i] else rcolor)

    RADIUS, RADIUS_Z = 0.72, 0.7
    xroot, yroot, zroot = vals[0, 0], vals[0, 1], vals[0, 2]
    ax.set_xlim3d([-RADIUS + xroot, RADIUS + xroot])
    ax.set_ylim3d([-RADIUS + yroot, RADIUS + yroot])
    ax.set_zlim3d([-RADIUS_Z + zroot, RADIUS_Z + zroot])
    ax.set_aspect('equal')

    white = (1.0, 1.0, 1.0, 0.0)
    ax.xaxis.set_pane_color(white)
    ax.yaxis.set_pane_color(white)
    ax.zaxis.set_pane_color(white)
    ax.tick_params('x', labelbottom=False)
    ax.tick_params('y', labelleft=False)
    ax.tick_params('z', labelleft=False)


def showimage(ax, img):
    """Show `img` on axis `ax` without ticks or frame."""
    ax.set_xticks([])
    ax.set_yticks([])
    plt.axis('off')
    ax.imshow(img)


def get_pose2D(video_path, output_dir, gpu):
    """Run the 2D stage in its own process; returns the path of the saved keypoints."""
    out = output_dir + 'input_2D/keypoints.npz'
    os.makedirs(output_dir + 'input_2D/', exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    subprocess.run([sys.executable, 'pose2d/run_pose2d.py', '--video', video_path, '--out', out],
                   check=True, env=env)
    return out


def get_pose3D(video_path, output_dir, config_path, ckpt_path):
    ## input: 2D keypoints (x, y, conf) in pixels
    results = np.load(output_dir + 'input_2D/keypoints.npz', allow_pickle=True)['reconstruction']
    kpts = results[0].astype(np.float32)                   # (N, 17, 3)
    N = len(kpts)

    cap = cv2.VideoCapture(video_path)
    video_length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if N != video_length:
        print(f'[WARNING] {N} frames of 2D keypoints for {video_length} video frames')

    # MotionBERT normalisation: the bounding box of the whole sequence is mapped to [-1, 1]
    inp = crop_scale(kpts, scale_range=[1, 1]).astype(np.float32)

    ## build the model and load the pretrained weights
    args = get_config(config_path)
    model = nn.DataParallel(load_backbone(args)).cuda()    # the checkpoint keys start with "module."
    ckpt = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(ckpt['model_pos'], strict=True)
    model.eval()

    ## run the model on clips of at most `maxlen` frames (the last one may be shorter)
    clip_len = args.maxlen
    print('\nGenerating 3D pose...')
    outs = []
    with torch.no_grad():
        for st in tqdm(range(0, N, clip_len)):
            x = torch.from_numpy(inp[st:st + clip_len]).unsqueeze(0).cuda()   # (1, T, 17, 3)
            if args.no_conf:
                x = x[:, :, :, :2]
            if args.flip:
                y = (model(x) + flip_data(model(flip_data(x)))) / 2
            else:
                y = model(x)
            if args.rootrel:
                y[:, :, 0, :] = 0
            else:
                y[:, 0, 0, 2] = 0                          # same as infer_wild.py
            outs.append(y[0].cpu().numpy())
    pose3d = np.concatenate(outs)                          # (N, 17, 3)

    ## save the raw model output
    os.makedirs(output_dir + 'output_3D/', exist_ok=True)
    np.savez_compressed(output_dir + 'output_3D/output_keypoints_3d.npz', reconstruction=pose3d)
    print('Generating 3D pose successfully!')

    ## rendering
    rot = np.array([0.1407056450843811, -0.1500701755285263, -0.755240797996521, 0.6223280429840088],
                   dtype='float32')                        # camera -> world quaternion (display only)
    output_dir_2D = output_dir + 'pose2D/'
    output_dir_3D = output_dir + 'pose3D/'
    os.makedirs(output_dir_2D, exist_ok=True)
    os.makedirs(output_dir_3D, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    for i in tqdm(range(N)):
        ret, img = cap.read()
        if not ret:
            break

        ## 2D (pixels)
        image = show2Dpose(kpts[i, :, :2], copy.deepcopy(img))
        cv2.imwrite(output_dir_2D + '%04d_2D.png' % i, image)

        ## 3D: this model keeps the root trajectory, so put the pelvis at the origin for display
        rel = (pose3d[i] - pose3d[i][0]) * DISPLAY_SCALE
        post_out = camera_to_world(rel, rot, 0)
        post_out[:, 2] -= np.min(post_out[:, 2])           # put the pose on the ground
        fig = plt.figure(figsize=(9.6, 5.4))
        gs = gridspec.GridSpec(1, 1)
        gs.update(wspace=-0.00, hspace=0.05)
        ax = plt.subplot(gs[0], projection='3d')
        show3Dpose(post_out, ax)
        plt.savefig(output_dir_3D + '%04d_3D.png' % i, dpi=200, format='png', bbox_inches='tight')
        plt.close(fig)
    cap.release()

    ## all: 2D image (left) + 3D rendering (right)
    image_2d_dir = sorted(glob.glob(os.path.join(output_dir_2D, '*.png')))
    image_3d_dir = sorted(glob.glob(os.path.join(output_dir_3D, '*.png')))
    output_dir_pose = output_dir + 'pose/'
    os.makedirs(output_dir_pose, exist_ok=True)

    print('\nGenerating demo...')
    for i in tqdm(range(len(image_2d_dir))):
        image_2d = plt.imread(image_2d_dir[i])
        image_3d = plt.imread(image_3d_dir[i])

        edge = (image_2d.shape[1] - image_2d.shape[0]) // 2    # centered square crop
        image_2d = image_2d[:, edge:image_2d.shape[1] - edge]
        edge = 102                                             # remove white margins
        image_3d = image_3d[edge:image_3d.shape[0] - edge, edge:image_3d.shape[1] - edge]

        fig = plt.figure(figsize=(9.6, 5.4))
        ax = plt.subplot(121)
        showimage(ax, image_2d)
        ax.set_title("Input", fontsize=12)
        ax = plt.subplot(122)
        showimage(ax, image_3d)
        ax.set_title("Reconstruction", fontsize=12)
        plt.savefig(output_dir_pose + '%04d_pose.png' % i, dpi=200, bbox_inches='tight')
        plt.close(fig)


def img2video(video_path, output_dir, video_name):
    """Stitch the combined images (pose/ folder) into an .mp4 video."""
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS)) + 5               # +5 to compensate for rendering time
    cap.release()

    names = sorted(glob.glob(os.path.join(output_dir + 'pose/', '*.png')))
    img = cv2.imread(names[0])
    size = (img.shape[1], img.shape[0])

    videoWrite = cv2.VideoWriter(output_dir + video_name + '.mp4', cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for name in names:
        videoWrite.write(cv2.imread(name))
    videoWrite.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=str, default='sample_video_TX.mp4', help='input video (in demo/video/)')
    parser.add_argument('--config', type=str, default='configs/pose3d/MB_ft_h36m_global_lite.yaml')
    parser.add_argument('--checkpoint', type=str,
                        default='checkpoint/pose3d/FT_MB_lite_MB_ft_h36m_global_lite/best_epoch.bin')
    parser.add_argument('--gpu', type=str, default='0')
    opts = parser.parse_args()

    # must be set before PyTorch initialises the GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = opts.gpu

    video_path = './demo/video/' + opts.video
    if not os.path.exists(video_path):
        raise FileNotFoundError(f'video not found: {video_path}')
    video_name = video_path.split('/')[-1].split('.')[0]
    output_dir = './demo/output/' + video_name + '/'

    get_pose2D(video_path, output_dir, opts.gpu)                            # 1. 2D keypoints + confidence
    get_pose3D(video_path, output_dir, opts.config, opts.checkpoint)        # 2. 3D + images
    img2video(video_path, output_dir, video_name)                           # 3. final video
    print('Generating demo successful!')
