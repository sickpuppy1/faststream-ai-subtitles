#!/usr/bin/env python3
"""Converts the GTCRN speech-denoising checkpoint into the small weights file the
extension loads (chrome/player/transcription/denoise/gtcrn-dns3.weights) and writes
reference input/output for the unit test.

Source: https://github.com/Xiaobin-Rong/gtcrn (MIT), checkpoints/model_trained_on_dns3.tar.

Usage (needs torch, einops, numpy; run from a clone of that repository):
  python export-gtcrn-weights.py --repo /path/to/gtcrn --out gtcrn-dns3.weights --reference gtcrn-reference.bin

What it changes, so the JavaScript side stays simple (the maths is identical):
  * batch-norm layers are folded into the convolution before them;
  * transposed 1x1 convolutions become ordinary 1x1 convolutions (weights transposed);
  * the stride-1 transposed depthwise convolutions become ordinary depthwise convolutions
    with the kernel flipped in time and frequency.
File layout: uint32 header length, JSON header {name: [offset, shape]}, float32 data (little endian).
"""
import argparse
import json
import struct
import sys

import numpy as np
import torch


def fold(weight, bias, bn, prefix, sd, out_axis):
    """Folds BatchNorm (eval mode) into the weights of the convolution before it."""
    gamma = sd[prefix + '.weight'].numpy()
    beta = sd[prefix + '.bias'].numpy()
    mean = sd[prefix + '.running_mean'].numpy()
    var = sd[prefix + '.running_var'].numpy()
    scale = gamma / np.sqrt(var + bn)
    shape = [1] * weight.ndim
    shape[out_axis] = -1
    return weight * scale.reshape(shape), (bias - mean) * scale + beta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--reference', default='')
    args = ap.parse_args()
    sys.path.insert(0, args.repo)
    from gtcrn import GTCRN

    model = GTCRN().eval()
    ckpt = torch.load(args.repo + '/checkpoints/model_trained_on_dns3.tar', map_location='cpu')
    model.load_state_dict(ckpt['model'])
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    eps = 1e-5
    out = {}

    def put(name, arr):
        out[name] = np.ascontiguousarray(arr, dtype='<f4')

    put('erb', sd['erb.erb_fc.weight'].numpy())      # [64, 192]
    put('ierb', sd['erb.ierb_fc.weight'].numpy())    # [192, 64]

    def conv_block(src, dst, deconv, groups):
        w = sd[src + '.conv.weight'].numpy()[:, :, 0, :]  # conv: [out, in/g, k]; deconv: [in, out/g, k]
        b = sd[src + '.conv.bias'].numpy()
        if deconv:
            cin, per, k = w.shape
            w = w.reshape(groups, cin // groups, per, k)
            bn = sd[src + '.bn.weight'].numpy() / np.sqrt(sd[src + '.bn.running_var'].numpy() + eps)
            w = w * bn.reshape(groups, 1, per, 1)
            b = (b - sd[src + '.bn.running_mean'].numpy()) * bn + sd[src + '.bn.bias'].numpy()
            w = w.reshape(cin, per, k)
        else:
            w, b = fold(w, b, eps, src + '.bn', sd, 0)
        put(dst + '.w', w)
        put(dst + '.b', b)
        if src + '.act.weight' in sd:
            put(dst + '.a', sd[src + '.act.weight'].numpy())

    def gru(src, dst, suffix=''):
        put(dst + '.wih', sd[f'{src}.weight_ih_l0{suffix}'].numpy())
        put(dst + '.whh', sd[f'{src}.weight_hh_l0{suffix}'].numpy())
        put(dst + '.bih', sd[f'{src}.bias_ih_l0{suffix}'].numpy())
        put(dst + '.bhh', sd[f'{src}.bias_hh_l0{suffix}'].numpy())

    def gt_block(src, dst, deconv):
        w1 = sd[src + '.point_conv1.weight'].numpy()[:, :, 0, 0]
        w1 = w1.T if deconv else w1                         # -> [16, 24]
        w1, b1 = fold(w1, sd[src + '.point_conv1.bias'].numpy(), eps, src + '.point_bn1', sd, 0)
        put(dst + '.p1.w', w1)
        put(dst + '.p1.b', b1)
        put(dst + '.p1.a', sd[src + '.point_act.weight'].numpy())
        wd = sd[src + '.depth_conv.weight'].numpy()[:, 0]   # [16, 3, 3] (time, frequency)
        if deconv:
            wd = wd[:, ::-1, ::-1]
        wd, bd = fold(wd, sd[src + '.depth_conv.bias'].numpy(), eps, src + '.depth_bn', sd, 0)
        put(dst + '.d.w', wd)
        put(dst + '.d.b', bd)
        put(dst + '.d.a', sd[src + '.depth_act.weight'].numpy())
        w2 = sd[src + '.point_conv2.weight'].numpy()[:, :, 0, 0]
        w2 = w2.T if deconv else w2                         # -> [8, 16]
        w2, b2 = fold(w2, sd[src + '.point_conv2.bias'].numpy(), eps, src + '.point_bn2', sd, 0)
        put(dst + '.p2.w', w2)
        put(dst + '.p2.b', b2)
        gru(src + '.tra.att_gru', dst + '.tra.gru')
        put(dst + '.tra.fc.w', sd[src + '.tra.att_fc.weight'].numpy())
        put(dst + '.tra.fc.b', sd[src + '.tra.att_fc.bias'].numpy())

    conv_block('encoder.en_convs.0', 'en0', False, 1)
    conv_block('encoder.en_convs.1', 'en1', False, 2)
    for i in (2, 3, 4):
        gt_block(f'encoder.en_convs.{i}', f'en{i}', False)
    for n in (1, 2):
        src = f'dpgrnn{n}'
        dst = f'dp{n}'
        for g in (1, 2):
            gru(f'{src}.intra_rnn.rnn{g}', f'{dst}.intra{g}.f')
            gru(f'{src}.intra_rnn.rnn{g}', f'{dst}.intra{g}.r', '_reverse')
            gru(f'{src}.inter_rnn.rnn{g}', f'{dst}.inter{g}')
        for part in ('intra', 'inter'):
            put(f'{dst}.{part}.fc.w', sd[f'{src}.{part}_fc.weight'].numpy())
            put(f'{dst}.{part}.fc.b', sd[f'{src}.{part}_fc.bias'].numpy())
            put(f'{dst}.{part}.ln.w', sd[f'{src}.{part}_ln.weight'].numpy())
            put(f'{dst}.{part}.ln.b', sd[f'{src}.{part}_ln.bias'].numpy())
    for i in (0, 1, 2):
        gt_block(f'decoder.de_convs.{i}', f'de{i}', True)
    conv_block('decoder.de_convs.3', 'de3', True, 2)
    conv_block('decoder.de_convs.4', 'de4', True, 1)

    header = {}
    offset = 0
    for name, arr in out.items():
        header[name] = [offset, list(arr.shape)]
        offset += arr.size
    blob = json.dumps(header, separators=(',', ':')).encode('ascii')
    blob += b' ' * (-len(blob) % 4)  # keep the float data 4-byte aligned
    with open(args.out, 'wb') as f:
        f.write(struct.pack('<I', len(blob)))
        f.write(blob)
        for arr in out.values():
            f.write(arr.tobytes())
    print(f'wrote {args.out}: {len(out)} tensors, {offset} floats')

    if args.reference:
        # 24 frames of a speech-like spectrum plus noise; output of the original PyTorch model.
        rng = np.random.default_rng(7)
        t = np.arange(16000 // 2) / 16000
        wave = 0.3 * np.sin(2 * np.pi * 180 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t)) + 0.1 * np.sin(2 * np.pi * 1400 * t)
        wave = (wave + 0.08 * rng.standard_normal(t.size)).astype(np.float32)
        spec = torch.stft(torch.from_numpy(wave), 512, 256, 512, torch.hann_window(512).pow(0.5), return_complex=False)[:, :24]
        with torch.no_grad():
            enh = model(spec[None])[0]
        frames = spec.shape[1]
        ref = np.concatenate([
            spec[..., 0].T.numpy().ravel(), spec[..., 1].T.numpy().ravel(),
            enh[..., 0].T.numpy().ravel(), enh[..., 1].T.numpy().ravel(),
        ]).astype('<f4')
        with open(args.reference, 'wb') as f:
            f.write(struct.pack('<I', frames))
            f.write(ref.tobytes())
        print(f'wrote {args.reference}: {frames} frames (input re, im, output re, im; each frames x 257)')


if __name__ == '__main__':
    main()
