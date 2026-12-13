"""Inference for Layout Meets Appearance (Knowledge-Based Systems).

Loads one of the two released checkpoints, segments a single equirectangular
panorama, and writes a colour-coded prediction.  If a ground truth class-index
map is supplied as well, the intersection over union of every class is printed.

Note on the ground truth: the benchmark label maps released with Stanford2D3D
and Structured3D encode the class in the green and blue channels.  This script
expects a map that is already decoded, that is, one where the pixel value is the
class index and 255 marks a pixel to ignore.

Example
-------
python infer.py --image demo/pano.png --dataset s2d3d --out pred.png
python infer.py --image demo/pano.png --dataset s2d3d --gt demo/pano_idx.png
"""
import argparse
import os

import cv2
import colorsys
import numpy as np
import torch
from torchvision import transforms

from networks import ConvNeXtUNet

HERE = os.path.dirname(os.path.abspath(__file__))

S2D3D_CLASSES = ['beam', 'board', 'bookcase', 'ceiling', 'chair', 'clutter', 'column',
                 'door', 'floor', 'sofa', 'table', 'wall', 'window']

STRUCT3D_CLASSES = [
    'wall', 'floor', 'cabinet', 'bed', 'chair', 'sofa', 'table', 'door', 'window',
    'bookshelf', 'picture', 'counter', 'blinds', 'desk', 'shelves', 'curtain',
    'dresser', 'pillow', 'mirror', 'floor mat', 'clothes', 'ceiling', 'books',
    'refridgerator', 'television', 'paper', 'towel', 'shower curtain', 'box',
    'whiteboard', 'person', 'night stand', 'toilet', 'sink', 'lamp', 'bathtub',
    'bag', 'otherstructure', 'otherfurniture', 'otherprop']

PRESETS = {
    's2d3d': {
        'classes': S2D3D_CLASSES,
        'prior': os.path.join(HERE, 'assets', 'distribution_s2d3d_fold1.npy'),
        'ckpt': 's2d3d_fold1.pth',
        'miou': 56.97,
    },
    'struct3d': {
        'classes': STRUCT3D_CLASSES,
        'prior': os.path.join(HERE, 'assets', 'distribution_struct3d.npy'),
        'ckpt': 'struct3d.pth',
        'miou': 68.77,
    },
}

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def palette(n):
    """Evenly spread hues, one per class, returned in BGR for OpenCV."""
    out = []
    for i in range(n):
        r, g, b = colorsys.hsv_to_rgb(i / max(n, 1), 0.65, 0.95)
        out.append((int(b * 255), int(g * 255), int(r * 255)))
    return out


def load_model(dataset, ckpt, device):
    preset = PRESETS[dataset]
    n_cls = len(preset['classes'])
    prior = np.load(preset['prior']).astype(np.float32)
    prior = torch.from_numpy(prior).float().to(device).permute(2, 0, 1).unsqueeze(0).contiguous()

    net = ConvNeXtUNet(prior, n_cls).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=True)
    net.load_state_dict(state)
    net.eval()
    return net, n_cls


def read_image(path, hw=(512, 1024)):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, dsize=(hw[1], hw[0]), interpolation=cv2.INTER_CUBIC)
    tensor = torch.FloatTensor(img / 255.0).permute(2, 0, 1)
    tensor = transforms.Normalize(mean=MEAN, std=STD)(tensor)
    return tensor.unsqueeze(0)


@torch.no_grad()
def predict(net, image, device):
    return net(image.to(device)).argmax(1)[0].cpu().numpy()


def class_iou(pred, gt_path, n_cls, hw=(512, 1024)):
    label = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    if label is None:
        raise FileNotFoundError(gt_path)
    label = cv2.resize(label, dsize=(hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)
    valid = label != 255

    ious = {}
    for c in range(n_cls):
        p = (pred == c) & valid
        g = (label == c) & valid
        union = np.logical_or(p, g).sum()
        if union:
            ious[c] = float(np.logical_and(p, g).sum()) / float(union) * 100
    return ious


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image', required=True, help='equirectangular panorama')
    ap.add_argument('--dataset', default='s2d3d', choices=list(PRESETS))
    ap.add_argument('--ckpt', default=None,
                    help='checkpoint path, defaults to ./s2d3d_fold1.pth or ./struct3d.pth')
    ap.add_argument('--gt', default=None, help='optional decoded ground truth, 255 means ignore')
    ap.add_argument('--out', default=None, help='where to write the coloured prediction')
    ap.add_argument('--dump', default=None, help='write the raw class index map as .npy')
    ap.add_argument('--hw', default='512,1024', help='input resolution, height,width')
    args = ap.parse_args()

    hw = tuple(int(v) for v in args.hw.split(','))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = args.ckpt or os.path.join(HERE, PRESETS[args.dataset]['ckpt'])
    net, n_cls = load_model(args.dataset, ckpt, device)

    image = read_image(args.image, hw)
    pred = predict(net, image, device)

    colours = palette(n_cls)
    vis = np.zeros((pred.shape[0], pred.shape[1], 3), np.uint8)
    for c in range(n_cls):
        vis[pred == c] = colours[c]

    out = args.out or os.path.splitext(args.image)[0] + '_pred.png'
    cv2.imwrite(out, vis)
    print('prediction written to %s' % out)

    if args.dump:
        np.save(args.dump, pred.astype(np.uint8))
        print('class indices written to %s' % args.dump)

    if args.gt:
        ious = class_iou(pred, args.gt, n_cls, hw)
        for c, v in sorted(ious.items(), key=lambda kv: -kv[1]):
            print('%-18s %6.2f' % (PRESETS[args.dataset]['classes'][c], v))
        print('mIoU %.2f' % (sum(ious.values()) / len(ious)))


if __name__ == '__main__':
    main()
