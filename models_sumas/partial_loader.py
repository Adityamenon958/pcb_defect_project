# models_sumas/partial_loader.py
import torch
import argparse
from collections import OrderedDict

def load_state_dict_from_pt(path):
    ckpt = torch.load(path, map_location='cpu')
    if isinstance(ckpt, dict) and 'model' in ckpt:
        model_dict = ckpt['model']
    elif isinstance(ckpt, dict) and 'state_dict' in ckpt:
        model_dict = ckpt['state_dict']
    else:
        model_dict = ckpt
    return model_dict

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', required=True, help='source yolov8 .pt')
    parser.add_argument('--dst', required=True, help='destination init .pt')
    args = parser.parse_args()

    src = load_state_dict_from_pt(args.src)
    print(f'Loaded source weights: {args.src} keys={len(src)}')

    out = OrderedDict()
    copied = 0
    for k, v in src.items():
        out[k] = v
        copied += 1

    torch.save({'model': out}, args.dst)
    print(f'Wrote {copied} keys to {args.dst}')
    print('Note: This is a best-effort dump. For strict shape-matching copying we can enhance this script once you provide the target model.state_dict().')

if __name__ == '__main__':
    main()
