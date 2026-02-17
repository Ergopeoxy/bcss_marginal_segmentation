#!/usr/bin/env python3
# bcss_train_compare_vis_infer.py

import os, glob, random, argparse
from dataclasses import dataclass
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import torchvision
from torchvision import transforms

import matplotlib.pyplot as plt


# ----------------------------
# Dataset
# ----------------------------
class SegDataset(Dataset):
    """
    Expects:
      img_dir: files like xxx.jpg/png/...
      mask_dir: corresponding xxx.png masks (same stem)
    Masks are integer label images (0..C-1).
    """
    def __init__(self, img_paths, mask_paths, img_size=256, augment=False):
        self.img_paths = img_paths
        self.mask_paths = mask_paths
        self.augment = augment
        self.img_size = img_size

        self.img_tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
        self.mask_resize = lambda m: m.resize((img_size, img_size), resample=Image.NEAREST)

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, i):
        img = Image.open(self.img_paths[i]).convert("RGB")
        mask = Image.open(self.mask_paths[i])

        img = self.img_tf(img)
        mask = self.mask_resize(mask)
        mask = torch.from_numpy(np.array(mask, dtype=np.int64))  # (H,W)

        # simple augmentation
        if self.augment and random.random() < 0.5:
            img = torch.flip(img, dims=[2])   # horizontal
            mask = torch.flip(mask, dims=[1])

        return img, mask, os.path.basename(self.img_paths[i])


def make_split(img_dir, mask_dir, seed=42, val_ratio=0.2):
    img_paths = sorted(glob.glob(os.path.join(img_dir, "*")))
    if len(img_paths) == 0:
        raise FileNotFoundError(f"No images found in {img_dir}")

    mask_paths = []
    for p in img_paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        mp = os.path.join(mask_dir, stem + ".png")
        if not os.path.exists(mp):
            raise FileNotFoundError(f"Missing mask for {p} -> {mp}")
        mask_paths.append(mp)

    idx = list(range(len(img_paths)))
    random.Random(seed).shuffle(idx)
    n_val = max(1, int(len(idx) * val_ratio))
    val_idx = idx[:n_val]
    tr_idx = idx[n_val:]

    tr_imgs = [img_paths[k] for k in tr_idx]
    tr_masks = [mask_paths[k] for k in tr_idx]
    va_imgs = [img_paths[k] for k in val_idx]
    va_masks = [mask_paths[k] for k in val_idx]
    return (tr_imgs, tr_masks), (va_imgs, va_masks)


# ----------------------------
# Model: ResNet encoder + U-Net-ish decoder with dropout
# ----------------------------
class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, p_drop=0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=p_drop),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ResNetUNetMC(nn.Module):
    def __init__(self, num_classes, dropout_p=0.2):
        super().__init__()
        base = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)

        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu)  # /2
        self.pool = base.maxpool                                    # /4
        self.enc1 = base.layer1                                     # /4
        self.enc2 = base.layer2                                     # /8
        self.enc3 = base.layer3                                     # /16
        self.enc4 = base.layer4                                     # /32

        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)        # /16
        self.dec4 = ConvBNReLU(256 + 256, 256, p_drop=dropout_p)

        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)        # /8
        self.dec3 = ConvBNReLU(128 + 128, 128, p_drop=dropout_p)

        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)         # /4
        self.dec2 = ConvBNReLU(64 + 64, 64, p_drop=dropout_p)

        self.up1 = nn.ConvTranspose2d(64, 64, 2, stride=2)          # /2
        self.dec1 = ConvBNReLU(64 + 64, 64, p_drop=dropout_p)

        self.up0 = nn.ConvTranspose2d(64, 32, 2, stride=2)          # /1
        self.dec0 = ConvBNReLU(32, 32, p_drop=dropout_p)

        self.head = nn.Conv2d(32, num_classes, 1)

    def forward(self, x):
        s0 = self.stem(x)     # 64, /2
        s1 = self.pool(s0)    # 64, /4
        e1 = self.enc1(s1)    # 64, /4
        e2 = self.enc2(e1)    # 128,/8
        e3 = self.enc3(e2)    # 256,/16
        e4 = self.enc4(e3)    # 512,/32

        d4 = self.up4(e4)
        d4 = self.dec4(torch.cat([d4, e3], dim=1))

        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, e2], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e1], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, s0], dim=1))

        d0 = self.up0(d1)
        d0 = self.dec0(d0)

        return self.head(d0)


# ----------------------------
# Boundary + margin helpers (Torch-only)
# ----------------------------
def binary_dilate(x: torch.Tensor, r: int) -> torch.Tensor:
    """
    x: (B,1,H,W) float/bool in {0,1}
    r: dilation radius in pixels
    """
    if r <= 0:
        return (x > 0).float()
    k = 2 * r + 1
    return (F.max_pool2d(x.float(), kernel_size=k, stride=1, padding=r) > 0).float()

def binary_erode(x: torch.Tensor, r: int) -> torch.Tensor:
    """
    erosion using dual of dilation: erode(x) = 1 - dilate(1-x)
    """
    if r <= 0:
        return (x > 0).float()
    return 1.0 - binary_dilate(1.0 - x.float(), r)

def margin_band(binary_mask: torch.Tensor, margin_px: int) -> torch.Tensor:
    """
    binary_mask: (B,1,H,W) {0,1} tumor mask
    margin band = dilated(mask) - eroded(mask)
    thickness controlled by margin_px
    """
    dil = binary_dilate(binary_mask, margin_px)
    ero = binary_erode(binary_mask, margin_px)
    band = torch.clamp(dil - ero, 0.0, 1.0)
    return band

def dice_binary(pred01: torch.Tensor, gt01: torch.Tensor, eps=1e-6) -> torch.Tensor:
    """
    pred01, gt01: (B,1,H,W) in {0,1}
    """
    pred = pred01.float()
    gt = gt01.float()
    inter = (pred * gt).sum(dim=(0,2,3))
    denom = pred.sum(dim=(0,2,3)) + gt.sum(dim=(0,2,3))
    return (2 * inter + eps) / (denom + eps)

def iou_binary(pred01: torch.Tensor, gt01: torch.Tensor, eps=1e-6) -> torch.Tensor:
    pred = pred01.float()
    gt = gt01.float()
    inter = (pred * gt).sum(dim=(0,2,3))
    union = torch.clamp(pred + gt, 0, 1).sum(dim=(0,2,3))
    return (inter + eps) / (union + eps)


# ----------------------------
# Loss options
# ----------------------------
def boundary_band_from_mask(mask: torch.Tensor, band: int = 3) -> torch.Tensor:
    """
    mask: (B,H,W) int64
    returns: (B,H,W) float {0,1} boundary band across ALL class boundaries
    """
    B, H, W = mask.shape
    m = mask.unsqueeze(1).float()  # (B,1,H,W)

    shifts = [
        F.pad(m[:, :, 1:, :], (0, 0, 0, 1)),  # up
        F.pad(m[:, :, :-1, :], (0, 0, 1, 0)), # down
        F.pad(m[:, :, :, 1:], (0, 1, 0, 0)),  # left
        F.pad(m[:, :, :, :-1], (1, 0, 0, 0)), # right
    ]

    boundary = torch.zeros((B, 1, H, W), device=mask.device, dtype=torch.bool)
    for s in shifts:
        boundary |= (s != m)

    boundary = boundary.float()

    if band > 0:
        k = 2 * band + 1
        boundary = (F.max_pool2d(boundary, kernel_size=k, stride=1, padding=band) > 0).float()

    return boundary.squeeze(1)


def soft_dice_loss(logits, target, num_classes, eps=1e-6):
    probs = torch.softmax(logits, dim=1)
    target_1h = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (probs * target_1h).sum(dims)
    union = (probs + target_1h).sum(dims)
    dice = (2 * inter + eps) / (union + eps)
    return 1 - dice.mean()


def boundary_weighted_ce(logits, target, alpha=4.0, band=3, class_weights=None):
    band_map = boundary_band_from_mask(target, band=band)         # (B,H,W)
    weight_map = 1.0 + alpha * band_map                           # (B,H,W)
    per_pix = F.cross_entropy(logits, target, weight=class_weights, reduction="none")
    return (per_pix * weight_map).sum() / (weight_map.sum() + 1e-8)


def boundary_bce_term(logits, target, band=0):
    """
    Explicit boundary loss:
      - GT boundary from target
      - Pred boundary from prob neighbor differences
    """
    gt_bnd = boundary_band_from_mask(target, band=band).unsqueeze(1)  # (B,1,H,W)

    probs = torch.softmax(logits, dim=1)  # (B,C,H,W)
    dx = torch.abs(probs[:, :, :, 1:] - probs[:, :, :, :-1]).mean(dim=1, keepdim=True)
    dy = torch.abs(probs[:, :, 1:, :] - probs[:, :, :-1, :]).mean(dim=1, keepdim=True)
    dx = F.pad(dx, (0, 1, 0, 0))
    dy = F.pad(dy, (0, 0, 0, 1))
    edge = torch.clamp(dx + dy, 0.0, 1.0)

    return F.binary_cross_entropy(edge, gt_bnd)


def build_loss_fn(loss_name, num_classes, alpha, band, lam_dice, lam_bnd, class_weights=None):
    def ce_only(logits, target):
        return F.cross_entropy(logits, target, weight=class_weights)

    def dice_only(logits, target):
        return soft_dice_loss(logits, target, num_classes=num_classes)

    def ce_dice(logits, target):
        return (1 - lam_dice) * ce_only(logits, target) + lam_dice * dice_only(logits, target)

    def bwce_only(logits, target):
        return boundary_weighted_ce(logits, target, alpha=alpha, band=band, class_weights=class_weights)

    def bwce_dice(logits, target):
        return (1 - lam_dice) * bwce_only(logits, target) + lam_dice * dice_only(logits, target)

    def bwce_dice_bnd(logits, target):
        return bwce_dice(logits, target) + lam_bnd * boundary_bce_term(logits, target, band=0)

    table = {
        "ce": ce_only,
        "dice": dice_only,
        "ce_dice": ce_dice,
        "bwce": bwce_only,
        "bwce_dice": bwce_dice,
        "bwce_dice_bnd": bwce_dice_bnd,
    }
    if loss_name not in table:
        raise ValueError(f"Unknown --loss {loss_name}. Choose from {list(table.keys())}")
    return table[loss_name]


# ----------------------------
# Metrics
# ----------------------------
@torch.no_grad()
def compute_batch_metrics(logits, target, tumor_class: int, margin_px: int):
    """
    logits: (B,C,H,W)
    target: (B,H,W)
    returns dict of floats
    """
    pred = logits.argmax(dim=1)  # (B,H,W)

    # pixel accuracy
    acc = (pred == target).float().mean().item()

    # tumor mask (binary)
    pred_t = (pred == tumor_class).unsqueeze(1).float()
    gt_t = (target == tumor_class).unsqueeze(1).float()

    dice_t = dice_binary(pred_t, gt_t).mean().item()
    iou_t = iou_binary(pred_t, gt_t).mean().item()

    # margin band around tumor boundary
    pred_margin = margin_band(pred_t, margin_px)
    gt_margin = margin_band(gt_t, margin_px)

    dice_m = dice_binary(pred_margin, gt_margin).mean().item()
    iou_m = iou_binary(pred_margin, gt_margin).mean().item()

    return {
        "acc": acc,
        "tumor_dice": dice_t,
        "tumor_iou": iou_t,
        "margin_dice": dice_m,
        "margin_iou": iou_m,
    }


# ----------------------------
# Train / Eval loops
# ----------------------------
def train_one_epoch(model, loader, opt, device, loss_fn, tumor_class, margin_px):
    model.train()
    loss_sum = 0.0
    metric_sums = {"acc": 0.0, "tumor_dice": 0.0, "tumor_iou": 0.0, "margin_dice": 0.0, "margin_iou": 0.0}
    n = 0

    for x, y, _name in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        opt.step()

        loss_sum += float(loss.item())
        m = compute_batch_metrics(logits, y, tumor_class=tumor_class, margin_px=margin_px)
        for k in metric_sums:
            metric_sums[k] += m[k]
        n += 1

    out = {"loss": loss_sum / max(1, n)}
    for k in metric_sums:
        out[k] = metric_sums[k] / max(1, n)
    return out


@torch.no_grad()
def eval_one_epoch(model, loader, device, loss_fn, tumor_class, margin_px):
    model.eval()
    loss_sum = 0.0
    metric_sums = {"acc": 0.0, "tumor_dice": 0.0, "tumor_iou": 0.0, "margin_dice": 0.0, "margin_iou": 0.0}
    n = 0

    for x, y, _name in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = loss_fn(logits, y)

        loss_sum += float(loss.item())
        m = compute_batch_metrics(logits, y, tumor_class=tumor_class, margin_px=margin_px)
        for k in metric_sums:
            metric_sums[k] += m[k]
        n += 1

    out = {"loss": loss_sum / max(1, n)}
    for k in metric_sums:
        out[k] = metric_sums[k] / max(1, n)
    return out


def save_curves(history, out_dir, tag):
    """
    history: dict of lists: train_loss, val_loss, train_acc, val_acc, ...
    """
    os.makedirs(out_dir, exist_ok=True)

    # Loss curve
    plt.figure()
    plt.plot(history["train_loss"])
    plt.plot(history["val_loss"])
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(["train", "val"])
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{tag}_loss.png"))
    plt.close()

    # Accuracy curve
    plt.figure()
    plt.plot(history["train_acc"])
    plt.plot(history["val_acc"])
    plt.title("Pixel Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend(["train", "val"])
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{tag}_acc.png"))
    plt.close()


# ----------------------------
# Inference + visualization
# ----------------------------
@torch.no_grad()
def infer_random_samples(model, img_dir, mask_dir, device, num_classes, tumor_class, img_size, margin_px,
                         num_samples=6, out_dir="runs/infer", seed=0):
    os.makedirs(out_dir, exist_ok=True)
    rnd = random.Random(seed)

    img_paths = sorted(glob.glob(os.path.join(img_dir, "*")))
    if len(img_paths) == 0:
        raise FileNotFoundError(f"No images found in {img_dir}")

    pick = rnd.sample(img_paths, k=min(num_samples, len(img_paths)))

    img_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    mask_resize = lambda m: m.resize((img_size, img_size), resample=Image.NEAREST)

    model.eval()

    for p in pick:
        stem = os.path.splitext(os.path.basename(p))[0]
        mp = os.path.join(mask_dir, stem + ".png")
        if not os.path.exists(mp):
            continue

        img_pil = Image.open(p).convert("RGB")
        mask_pil = Image.open(mp)

        x = img_tf(img_pil).unsqueeze(0).to(device)
        gt = torch.from_numpy(np.array(mask_resize(mask_pil), dtype=np.int64)).unsqueeze(0).to(device)

        logits = model(x)
        pred = logits.argmax(dim=1)  # (1,H,W)

        # tumor masks
        pred_t = (pred == tumor_class).unsqueeze(1).float()
        gt_t = (gt == tumor_class).unsqueeze(1).float()

        # margin bands
        pred_m = margin_band(pred_t, margin_px)
        gt_m = margin_band(gt_t, margin_px)

        # metrics
        dice_t = dice_binary(pred_t, gt_t).mean().item()
        dice_m = dice_binary(pred_m, gt_m).mean().item()
        iou_t = iou_binary(pred_t, gt_t).mean().item()
        iou_m = iou_binary(pred_m, gt_m).mean().item()

        # To numpy for visualization
        img_np = (x[0].permute(1,2,0).detach().cpu().numpy()).clip(0,1)
        gt_t_np = gt_t[0,0].detach().cpu().numpy()
        pred_t_np = pred_t[0,0].detach().cpu().numpy()
        gt_m_np = gt_m[0,0].detach().cpu().numpy()
        pred_m_np = pred_m[0,0].detach().cpu().numpy()

        # Plot grid (no explicit colors set; matplotlib defaults)
        fig = plt.figure(figsize=(12, 8))
        fig.suptitle(f"{stem} | tumor Dice={dice_t:.3f} IoU={iou_t:.3f} | margin Dice={dice_m:.3f} IoU={iou_m:.3f}")

        ax = plt.subplot(2, 3, 1); ax.set_title("Image"); ax.imshow(img_np); ax.axis("off")
        ax = plt.subplot(2, 3, 2); ax.set_title("GT tumor"); ax.imshow(gt_t_np); ax.axis("off")
        ax = plt.subplot(2, 3, 3); ax.set_title("Pred tumor"); ax.imshow(pred_t_np); ax.axis("off")

        ax = plt.subplot(2, 3, 4); ax.set_title("GT margin band"); ax.imshow(gt_m_np); ax.axis("off")
        ax = plt.subplot(2, 3, 5); ax.set_title("Pred margin band"); ax.imshow(pred_m_np); ax.axis("off")

        # Difference map (where margin disagrees)
        diff = np.abs(gt_m_np - pred_m_np)
        ax = plt.subplot(2, 3, 6); ax.set_title("Margin |GT-Pred|"); ax.imshow(diff); ax.axis("off")

        plt.tight_layout()
        out_path = os.path.join(out_dir, f"{stem}_infer.png")
        plt.savefig(out_path)
        plt.close()


# ----------------------------
# Main
# ----------------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=str, default="train", choices=["train", "infer"])

    ap.add_argument("--img_dir", type=str, required=True)
    ap.add_argument("--mask_dir", type=str, required=True)
    ap.add_argument("--num_classes", type=int, required=True)

    ap.add_argument("--tumor_class", type=int, required=True, help="class id that represents cancer/tumor")
    ap.add_argument("--margin_px", type=int, default=5, help="margin band thickness in pixels")

    ap.add_argument("--img_size", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_ratio", type=float, default=0.2)

    ap.add_argument("--dropout_p", type=float, default=0.2)

    ap.add_argument("--loss", type=str, default="bwce_dice",
                    choices=["ce", "dice", "ce_dice", "bwce", "bwce_dice", "bwce_dice_bnd"])

    # boundary-weighted CE params
    ap.add_argument("--band", type=int, default=3, help="boundary band thickness (pixels) for bwce")
    ap.add_argument("--alpha", type=float, default=4.0, help="boundary harshness multiplier for bwce")

    # mix weights
    ap.add_argument("--lam_dice", type=float, default=0.5, help="Dice mixing weight (for *_dice losses)")
    ap.add_argument("--lam_bnd", type=float, default=0.2, help="Boundary BCE weight (for *_bnd loss)")

    # optional class weights: e.g. "--class_weights 1 2 2 1 3"
    ap.add_argument("--class_weights", type=float, nargs="*", default=None)

    # output dirs / ckpt
    ap.add_argument("--run_dir", type=str, default="runs")
    ap.add_argument("--ckpt", type=str, default="", help="checkpoint path for infer mode (or to resume later)")

    # inference options
    ap.add_argument("--num_samples", type=int, default=6)

    return ap.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.run_dir, exist_ok=True)

    model = ResNetUNetMC(args.num_classes, dropout_p=args.dropout_p).to(device)

    if args.ckpt:
        ck = torch.load(args.ckpt, map_location=device)
        model.load_state_dict(ck["model"], strict=True)
        print(f"Loaded checkpoint: {args.ckpt}")

    # class weights
    class_w = None
    if args.class_weights is not None and len(args.class_weights) > 0:
        if len(args.class_weights) != args.num_classes:
            raise ValueError("--class_weights length must equal --num_classes")
        class_w = torch.tensor(args.class_weights, dtype=torch.float32, device=device)

    loss_fn = build_loss_fn(
        loss_name=args.loss,
        num_classes=args.num_classes,
        alpha=args.alpha,
        band=args.band,
        lam_dice=args.lam_dice,
        lam_bnd=args.lam_bnd,
        class_weights=class_w
    )

    if args.mode == "infer":
        infer_out = os.path.join(args.run_dir, "infer")
        infer_random_samples(
            model=model,
            img_dir=args.img_dir,
            mask_dir=args.mask_dir,
            device=device,
            num_classes=args.num_classes,
            tumor_class=args.tumor_class,
            img_size=args.img_size,
            margin_px=args.margin_px,
            num_samples=args.num_samples,
            out_dir=infer_out,
            seed=args.seed
        )
        print(f"Saved inference visualizations to: {infer_out}")
        return

    # TRAIN MODE
    (tr_imgs, tr_masks), (va_imgs, va_masks) = make_split(
        args.img_dir, args.mask_dir, seed=args.seed, val_ratio=args.val_ratio
    )

    tr_ds = SegDataset(tr_imgs, tr_masks, img_size=args.img_size, augment=True)
    va_ds = SegDataset(va_imgs, va_masks, img_size=args.img_size, augment=False)

    tr_ld = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    va_ld = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    tag = f"loss_{args.loss}_alpha{args.alpha}_band{args.band}_m{args.margin_px}"
    out_dir = os.path.join(args.run_dir, tag)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": [],
        "train_tumor_dice": [], "val_tumor_dice": [],
        "train_margin_dice": [], "val_margin_dice": [],
    }

    print(f"Device: {device}")
    print(f"Train: {len(tr_ds)} | Val: {len(va_ds)}")
    print(f"Loss: {args.loss} | tumor_class={args.tumor_class} | margin_px={args.margin_px}")
    print(f"bwce params: alpha={args.alpha} band={args.band} | mix: lam_dice={args.lam_dice} lam_bnd={args.lam_bnd}")
    print(f"Run dir: {out_dir}")

    for ep in range(1, args.epochs + 1):
        tr = train_one_epoch(model, tr_ld, opt, device, loss_fn, args.tumor_class, args.margin_px)
        va = eval_one_epoch(model, va_ld, device, loss_fn, args.tumor_class, args.margin_px)

        history["train_loss"].append(tr["loss"])
        history["val_loss"].append(va["loss"])
        history["train_acc"].append(tr["acc"])
        history["val_acc"].append(va["acc"])
        history["train_tumor_dice"].append(tr["tumor_dice"])
        history["val_tumor_dice"].append(va["tumor_dice"])
        history["train_margin_dice"].append(tr["margin_dice"])
        history["val_margin_dice"].append(va["margin_dice"])

        print(
            f"epoch {ep:02d} | "
            f"loss {tr['loss']:.4f}/{va['loss']:.4f} | "
            f"acc {tr['acc']:.3f}/{va['acc']:.3f} | "
            f"tumorDice {tr['tumor_dice']:.3f}/{va['tumor_dice']:.3f} | "
            f"marginDice {tr['margin_dice']:.3f}/{va['margin_dice']:.3f}"
        )

        # save checkpoint each epoch
        ckpt_path = os.path.join(out_dir, "checkpoints", f"epoch_{ep:02d}.pt")
        torch.save({"model": model.state_dict(), "args": vars(args), "epoch": ep}, ckpt_path)

        # update curves each epoch
        save_curves(history, out_dir=out_dir, tag="curves")

        # quick inference snapshots from val set (optional, but useful)
        infer_random_samples(
            model=model,
            img_dir=args.img_dir,
            mask_dir=args.mask_dir,
            device=device,
            num_classes=args.num_classes,
            tumor_class=args.tumor_class,
            img_size=args.img_size,
            margin_px=args.margin_px,
            num_samples=min(4, args.num_samples),
            out_dir=os.path.join(out_dir, "infer_epoch"),
            seed=args.seed + ep
        )

    print(f"Done. Curves saved to: {out_dir}")


if __name__ == "__main__":
    main()
