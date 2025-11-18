import argparse
import torch
from ultralytics import YOLO
from collections import OrderedDict

def load_src(path):
    ckpt = torch.load(path, map_location='cpu')
    if isinstance(ckpt, dict) and "model" in ckpt:
        return ckpt["model"]
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    return ckpt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="source .pt (trained checkpoint)")
    parser.add_argument("--yaml", required=True, help="target model yaml path")
    parser.add_argument("--dst", required=True, help="destination init .pt to write")
    args = parser.parse_args()

    print("Building target model from yaml:", args.yaml)
    tgt = YOLO(args.yaml).model
    tgt_sd = tgt.state_dict()
    print("Target model keys:", len(tgt_sd))

    print("Loading source weights:", args.src)
    src_sd = load_src(args.src)
    print("Source keys:", len(src_sd))

    out_sd = OrderedDict()
    copied = []
    skipped = []

    for k, v in tgt_sd.items():
        if k in src_sd and hasattr(src_sd[k], "shape") and src_sd[k].shape == v.shape:
            out_sd[k] = src_sd[k].clone()
            copied.append(k)
        else:
            out_sd[k] = v
            skipped.append(k)

    torch.save({"model": out_sd}, args.dst)
    print(f"Wrote init weights to: {args.dst}")
    print(f"Copied keys: {len(copied)}  Skipped keys: {len(skipped)}")
    if len(skipped) > 0:
        print("Example skipped keys:", skipped[:20])

if __name__ == "__main__":
    main()
