"""Section 1 · the pipeline you optimise.

Contract with the frozen benchmark (lab/s1/bench.py) — names kept:
    build_model, make_optimizer, train_loader, infer_loader, train_one_epoch,
    prepare_for_inference, infer_step

Baseline problem (see submission/s1/OPTIMISE.md for the numbers):
    * every image was resized and normalised on the CPU, one at a time, in the main process
    * every training step called loss.item(), which makes the CPU wait for the GPU
    * fp32 everywhere, batch of 16 images at inference

Each switch below is ONE change. A tag in the benchmark = one more switch turned on.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 16          # training batch: unchanged, so the loss curve stays comparable to the baseline
NUM_WORKERS = 0          # kept for the benchmark snapshot; the in-memory loader needs no workers
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)

# ---- switches (one per tag) -------------------------------------------------------------------
NO_ITEM_SYNC = False      # tag no-item-sync     : keep losses on the GPU, read them once at the end
CHANNELS_LAST = False     # tag channels-last    : NHWC memory layout
AMP_FP16 = False          # tag amp-fp16         : autocast + GradScaler (train), half weights (inference)
INFER_BATCH = 16          # tag infer-batch256   : images per inference batch
PIN_MEMORY = False        # tag pin-memory       : page-locked host memory + non_blocking copies
CUDNN_BENCHMARK = False   # tag cudnn-benchmark  : let cuDNN time its algorithms once
COMPILE_INFER = False     # tag compile          : torch.compile for inference (cold start grows)

if CUDNN_BENCHMARK:
    torch.backends.cudnn.benchmark = True

_CUDA = torch.cuda.is_available()


# ---- data: uint8 tensors in memory, preprocessing on the GPU ----------------------------------
class _Sized:
    """The benchmark reads len(loader.dataset)."""

    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n


class UInt8Batches:
    """Yields (uint8 NCHW images at 32x32, int64 labels). No PIL, no float32 on the CPU.

    A uint8 batch is 4x smaller than float32 over PCIe; the GPU does the resize and normalisation.
    """

    def __init__(self, split: str, batch_size: int, shuffle: bool):
        d = np.load(DATA / "cifar10k.npz")
        self.x = torch.from_numpy(np.ascontiguousarray(d[f"x_{split}"])).permute(0, 3, 1, 2).contiguous()
        self.y = torch.from_numpy(d[f"y_{split}"].astype(np.int64))
        if PIN_MEMORY and _CUDA:
            self.x, self.y = self.x.pin_memory(), self.y.pin_memory()
        self.bs, self.shuffle = batch_size, shuffle
        self.dataset = _Sized(len(self.y))

    def __len__(self):
        return (len(self.y) + self.bs - 1) // self.bs

    def __iter__(self):
        x, y = self.x, self.y
        if self.shuffle:
            perm = torch.randperm(len(y))
            x, y = x[perm], y[perm]
            if PIN_MEMORY and _CUDA:      # one pinned copy per epoch; batches are views of it
                x, y = x.pin_memory(), y.pin_memory()
        for i in range(0, len(y), self.bs):
            yield x[i:i + self.bs], y[i:i + self.bs]


def _pil_matrix(n_in: int, n_out: int) -> np.ndarray:
    """Weights of PIL's BILINEAR resize along one axis (same algorithm as Pillow's Resample.c).

    Pillow centres each output pixel, uses a triangle filter, drops taps outside the image and
    renormalises. Doing the same with two small matmuls on the GPU reproduces the baseline's
    PIL resize almost exactly, so predictions keep agreeing with the fp32 reference.
    """
    scale = n_in / n_out
    filterscale = max(scale, 1.0)
    support = 1.0 * filterscale
    m = np.zeros((n_out, n_in), dtype=np.float64)
    for i in range(n_out):
        center = (i + 0.5) * scale
        lo = max(int(center - support + 0.5), 0)
        hi = min(int(center + support + 0.5), n_in)
        for x in range(lo, hi):
            t = (x - center + 0.5) / filterscale
            m[i, x] = max(0.0, 1.0 - abs(t))
        m[i] /= m[i].sum()
    return m.astype(np.float32)


_STATS: dict = {}


def prep(x: torch.Tensor) -> torch.Tensor:
    """uint8 NCHW (32x32) on the device -> normalised float NCHW at IMAGE_SIZE (same maths as the PIL path)."""
    key = (str(x.device), x.shape[-2], x.shape[-1])
    if key not in _STATS:
        _STATS[key] = (torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1),
                       torch.tensor(STD, device=x.device).view(1, 3, 1, 1),
                       torch.from_numpy(_pil_matrix(x.shape[-2], IMAGE_SIZE)).to(x.device),
                       torch.from_numpy(_pil_matrix(x.shape[-1], IMAGE_SIZE)).to(x.device))
    mean, std, wh, ww = _STATS[key]
    x = x.float()
    x = torch.matmul(x, ww.t()).round_().clamp_(0, 255)      # horizontal pass, uint8 grid like PIL
    x = torch.matmul(wh, x).round_().clamp_(0, 255)          # vertical pass
    x = (x / 255.0 - mean) / std
    if CHANNELS_LAST:
        x = x.contiguous(memory_format=torch.channels_last)
    return x


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    return UInt8Batches("train", BATCH_SIZE, shuffle=True)


def infer_loader():
    return UInt8Batches("test", INFER_BATCH, shuffle=False)


def _grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):          # older torch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    if CHANNELS_LAST:
        model.to(memory_format=torch.channels_last)
    amp = AMP_FP16 and device.type == "cuda"
    scaler = _grad_scaler(amp)
    non_blocking = PIN_MEMORY and device.type == "cuda"
    losses = []
    for step, (x, y) in enumerate(loader):
        x = x.to(device, non_blocking=non_blocking)
        y = y.to(device, non_blocking=non_blocking)
        x = prep(x)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if NO_ITEM_SYNC:
            losses.append(loss.detach())                     # no GPU->CPU wait inside the loop
        else:
            losses.append(loss.item())                       # waits for the GPU every step
        if step % 100 == 0:
            recent = torch.stack(losses[-100:]).mean().item() if NO_ITEM_SYNC else float(np.mean(losses[-100:]))
            print(f"  step {step:4d}  loss {recent:.3f}")
    if NO_ITEM_SYNC:
        losses = torch.stack(losses).float().cpu().tolist()  # one wait for the whole epoch
    return losses


def prepare_for_inference(model, device):
    model = model.to(device).eval()
    if CHANNELS_LAST:
        model = model.to(memory_format=torch.channels_last)
    if AMP_FP16 and device.type == "cuda":
        model = model.half()
    if COMPILE_INFER and device.type == "cuda":
        model = torch.compile(model)
    return model


@torch.no_grad()
def infer_step(model, x):
    x = prep(x)                       # x arrives as uint8 on the device
    if AMP_FP16 and x.device.type == "cuda":
        x = x.half()
    return model(x)
