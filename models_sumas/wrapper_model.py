# models_sumas/wrapper_model.py
# Robust wrapper that works with ultralytics 8.3.x
import torch
import traceback
from ultralytics import YOLO
from models_sumas.neck_sumas import ASFSDINeck

def _maybe_collect_tensors(out, out_list):
    """Append any 4D tensors found in out (Tensor, list, tuple, dict)."""
    if isinstance(out, torch.Tensor):
        if out.dim() == 4:
            out_list.append(out.detach())
    elif isinstance(out, (list, tuple)):
        for o in out:
            _maybe_collect_tensors(o, out_list)
    elif isinstance(out, dict):
        for o in out.values():
            _maybe_collect_tensors(o, out_list)

def capture_features(model, img):
    """
    Try multiple safe ways to run the model and capture intermediate 4D tensors
    from internal modules. Returns list of chosen 3 feature tensors.
    """
    feats = []
    hooks = []

    # Try to pick the most internal module sequence often named `model.model`
    mm = getattr(model, 'model', model)  # YOLO object -> .model
    seq = None
    if hasattr(mm, 'model'):  # ultralytics.Model has .model (nn.Sequential of layers)
        seq = mm.model

    # register hooks on modules inside seq if available; otherwise register on mm.backbone if present
    target_modules = []
    if seq is not None:
        target_modules = list(seq.named_modules())
    elif hasattr(mm, 'backbone'):
        target_modules = list(mm.backbone.named_modules())
    else:
        target_modules = list(mm.named_modules())

    def hook_fn(module, inp, out):
        try:
            _maybe_collect_tensors(out, feats)
        except Exception:
            pass

    # attach many hooks (will remove later)
    for name, m in target_modules:
        try:
            hooks.append(m.register_forward_hook(hook_fn))
        except Exception:
            pass

    # run forward in a few different safe ways (try most-direct first)
    run_excs = []
    succeeded = False
    try:
        # most direct: if we have inner sequential, call seq(img)
        if seq is not None:
            _ = seq(img)
            succeeded = True
        else:
            # try mm(img) (mm might accept tensors)
            _ = mm(img)
            succeeded = True
    except Exception as e:
        run_excs.append(('mm/img', e, traceback.format_exc()))
        # fallback: try high-level YOLO predict (no verbose kw)
        try:
            _ = model.predict(img)
            succeeded = True
        except Exception as e2:
            run_excs.append(('predict', e2, traceback.format_exc()))

    # remove hooks
    for h in hooks:
        try:
            h.remove()
        except Exception:
            pass

    if not succeeded:
        # Provide helpful debug info
        msg = "All forward attempts failed. Details:\n"
        for tag, ex, tb in run_excs:
            msg += f"--- Attempt {tag} exception: {ex}\n{tb}\n"
        raise RuntimeError(msg)

    # Filter unique shapes keeping order
    unique = []
    seen = set()
    for f in feats:
        s = tuple(f.shape)
        if s not in seen:
            unique.append(f)
            seen.add(s)

    # If we found <3, try to also collect from model.predict() outputs directly
    if len(unique) < 3:
        # try model.predict return values (it returns Results object); dig inside
        try:
            res = model.predict(img)
            # explore attributes of results
            _maybe_collect_tensors(res, unique)
        except Exception:
            pass

    if len(unique) < 3:
        raise RuntimeError(f'Found fewer than 3 backbone feature maps; found shapes: {[tuple(f.shape) for f in unique]}')

    # pick last 3 by spatial size (desc)
    chosen = unique[-3:]
    chosen = sorted(chosen, key=lambda t: t.shape[-1], reverse=True)
    return chosen

def run_debug(yolo_pt='yolov8m.pt', device='cpu'):
    print('Loading YOLO:', yolo_pt)
    yolo = YOLO(yolo_pt)
    model = yolo  # keep YOLO wrapper for predict fallback

    # ensure tensors on desired device
    device_t = torch.device(device if device != 'cuda' else 'cuda:0' if torch.cuda.is_available() else 'cpu')
    # choose a modest image size to reduce OOM risk
    img_size = 640
    img = torch.zeros((1,3,img_size,img_size), device=device_t)

    print('Attempting to capture backbone features (this may print nothing else until done)...')
    feats = capture_features(model, img)
    shapes = [tuple(f.shape) for f in feats]
    print('Captured feature shapes:', shapes)

    in_channels = tuple([f.shape[1] for f in feats])
    print('Using in_channels for neck:', in_channels)

    # move feature tensors to device (they may be on cpu)
    feats = [f.clone().to(device_t).requires_grad_(True) for f in feats]

    neck = ASFSDINeck(in_channels=in_channels, out_channels=256, use_attention=True).to(device_t)
    neck.train()

    fused = neck(feats)
    print('Neck outputs shapes:', [tuple(f.shape) for f in fused])

    # dummy loss to test backward
    loss = sum([o.mean() for o in fused])
    print('Dummy loss:', float(loss.item()))
    loss.backward()
    print('Backward OK.')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--pt', default='yolov8m.pt')
    parser.add_argument('--device', default='cpu')  # use 'cuda' or 'cpu'
    args = parser.parse_args()
    run_debug(yolo_pt=args.pt, device=args.device)
