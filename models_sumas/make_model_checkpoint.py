import argparse
import torch
from ultralytics import YOLO
import traceback

def load_state_dict_from_pt(path):
    ckpt = torch.load(path, map_location='cpu')
    if isinstance(ckpt, dict) and 'model' in ckpt:
        return ckpt['model']
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        return ckpt['state_dict']
    return ckpt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--template', required=True, help='template .pt to build model structure (e.g. yolov8m.pt)')
    parser.add_argument('--init', required=True, help='init state_dict .pt (init_sumas.pt)')
    parser.add_argument('--out', required=True, help='output pickled model checkpoint (init_sumas_model.pt)')
    args = parser.parse_args()

    print('Building model object from template:', args.template)
    template = YOLO(args.template)
    model = template.model  # nn.Module
    model_cpu = model.to('cpu')
    model_cpu.eval()

    print('Loading init state dict:', args.init)
    sd = load_state_dict_from_pt(args.init)
    if sd is None:
        raise RuntimeError('Could not load state dict from ' + args.init)

    # load with strict=False to tolerate small mismatches
    try:
        model_cpu.load_state_dict(sd, strict=False)
        print('Loaded state_dict into model (strict=False).')
    except Exception as e:
        print('load_state_dict strict=False raised exception:')
        traceback.print_exc()
        # still try to load partial keys manually
        # fallback: iterate keys and copy if shapes match
        print('Falling back to manual copy of matching keys...')
        target_sd = model_cpu.state_dict()
        copied = 0
        for k, v in target_sd.items():
            if k in sd and hasattr(sd[k], 'shape') and sd[k].shape == v.shape:
                target_sd[k] = sd[k]
                copied += 1
        model_cpu.load_state_dict(target_sd)
        print(f'Manually copied {copied} matching keys.')

    # ensure float32
    model_cpu = model_cpu.float()

    print('Saving pickled model checkpoint to:', args.out)
    torch.save({'model': model_cpu}, args.out)
    print('Saved. You can now run: yolo train model=' + args.out + ' ...')

if __name__ == '__main__':
    main()
