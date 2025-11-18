import argparse
import torch
from ultralytics import YOLO
from collections import OrderedDict
import traceback

def try_torch_load(path):
    try:
        # try to load weight-only dict first (safe)
        ckpt = torch.load(path, map_location='cpu', weights_only=True)
        if isinstance(ckpt, dict):
            return ckpt
        return ckpt
    except Exception as e:
        return None

def try_ultralytics_load(path):
    try:
        y = YOLO(path)
        m = y.model
        return m.state_dict()
    except Exception as e:
        print('Ultralytics fallback load failed:', e)
        return None

def load_src_model_dict(path):
    # 1) try safe torch.load(weights_only=True)
    sd = try_torch_load(path)
    if sd:
        # typical ultralytics file stores {'model': state_dict}
        if isinstance(sd, dict) and 'model' in sd:
            return sd['model']
        if isinstance(sd, dict) and 'state_dict' in sd:
            return sd['state_dict']
        return sd
    # 2) fallback: try using Ultralytics API to load the checkpoint and extract model.state_dict()
    print('Falling back to YOLO(...) loader for source checkpoint (this is safe for your own files).')
    sd2 = try_ultralytics_load(path)
    if sd2 is not None:
        return sd2
    # 3) last resort: try regular torch.load without weights_only (less safe)
    try:
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        if isinstance(ckpt, dict) and 'model' in ckpt:
            return ckpt['model']
        if isinstance(ckpt, dict) and 'state_dict' in ckpt:
            return ckpt['state_dict']
        return ckpt
    except Exception as e:
        print('Final torch.load attempt failed:')
        traceback.print_exc()
        raise RuntimeError('Could not load source checkpoint. Stop.') from e

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', required=True, help='source trained checkpoint (your best.pt or last.pt)')
    parser.add_argument('--template', required=True, help='template .pt to build target model (e.g. yolov8m.pt)')
    parser.add_argument('--dst', required=True, help='destination init .pt path to write (init_sumas.pt)')
    args = parser.parse_args()

    print('Building target model from template checkpoint:', args.template)
    tgt_wrapper = YOLO(args.template)
    tgt = tgt_wrapper.model
    tgt_sd = tgt.state_dict()
    print('Target model keys:', len(tgt_sd))

    print('Loading source trained checkpoint:', args.src)
    src_sd = load_src_model_dict(args.src)
    print('Source keys:', len(src_sd))

    out_sd = OrderedDict()
    copied = []
    skipped = []

    for k, v in tgt_sd.items():
        if k in src_sd and hasattr(src_sd[k], 'shape') and src_sd[k].shape == v.shape:
            out_sd[k] = src_sd[k].clone()
            copied.append(k)
        else:
            out_sd[k] = v
            skipped.append(k)

    torch.save({'model': out_sd}, args.dst)
    print(f'Wrote init weights to: {args.dst}')
    print(f'Copied keys: {len(copied)}  Skipped keys: {len(skipped)}')
    if len(skipped) > 0:
        print('Example skipped keys (first 20):', skipped[:20])

if __name__ == '__main__':
    main()
