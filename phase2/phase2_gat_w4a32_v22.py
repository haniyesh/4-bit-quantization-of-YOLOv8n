#!/usr/bin/env python3
"""Phase-2 QAT engine v17 (ultralytics 8.4.183-compatible).

Built on engine v15/v16. Every change below has a legacy flag so old ledger
rows stay reproducible and attributable.

v17 changes
-----------
1. STE fix (--ste correct|legacy, default correct).
   v15 computed  round(x) + (x - round(x)).detach().  torch.round has ZERO
   gradient and the detached part has none either, so the quantized conv
   weights received gradient only through the per-channel scale (its max
   element). "correct" = standard STE:  x + (round(x) - x).detach(),
   with the clamp to the signed 4-bit range that the proposal describes.
   Consequence for mu: with a correct STE, mu cancels in the backward pass
   and gets gradient only from clipped weights. Because the scale is
   max|w|/7, no weight is ever clipped, so mu receives exactly zero gradient.
   mu is therefore off by default; --mu-learnable on is kept for ablation.
2. Teacher-BN fix. v15 called teacher.train() for train-format head outputs,
   which also switched the teacher's BatchNorm layers to batch statistics and
   updated their running stats every step (a drifting, noisy teacher). v17
   keeps the whole teacher in eval mode and flips ONLY the Detect module's own
   .training flag (not its children), so the head returns its train-format
   output while every BN uses frozen running stats.
3. Binary head KD (--head-kd binary|softmax, default binary). YOLOv8 class
   scores are independent sigmoids, so the head teacher is distilled with a
   per-class Bernoulli KL. --head-kd-anchor-reduce mean|sum (default mean)
   controls how the per-anchor KL is pooled per image.
4. Normalized gate (--gate normalized|legacy, default normalized). Both
   teachers' beliefs become distributions over the classes before comparison:
   head teacher = per-class max-over-anchors sigmoid, renormalized to sum 1;
   CLIP = its native softmax (T=1). legacy = v15 behaviour (softmax over
   classes for the head teacher, CLIP at the KD temperature).
5. Learnable loss weights (--learnable-weights off|shared|per_teacher).
     shared      : a*L_det - log a + b*(hw*T1 + vw*T2) - log b
     per_teacher : a*L_det - log a + b*hw*T1 - log b + c*vw*T2 - log c
   alpha = exp(a) etc., init 0, clamped to [-clamp, clamp] in both the weight
   and the -log term; registered in their own optimizer group with
   weight_decay = 0. shared keeps the gate's split between teachers;
   per_teacher normalizes each teacher's total to ~1 and undoes it (kept only
   to demonstrate that effect).
6. Instrumentation: every 500 steps prints det loss, T1, T2, alpha, beta,
   gamma, the CLIP share of the effective KD signal and the mean gate weight.
   The first step prints the ratio between the backpropagated detection loss
   and sum(loss_items) (Ultralytics may scale the former by batch size).

v18 changes (this file)
-----------------------
1. --vlm gdino: teacher 2 = Grounding DINO (open-vocabulary detector) served
   from an OFFLINE PRECOMPUTED CACHE (gdino_precache.py -> npz of per-image
   80-class logits). GDINO (Swin-T + BERT text encoder) is too heavy to run
   online next to the student + FP32 teacher inside 6 GB; being frozen and
   deterministic, cache serving is mathematically identical to online
   inference. Rows are looked up by batch["im_file"] (basename fallback;
   misses get floor logits and are printed). Gate + SDKL math is byte-for-byte
   the CLIP path: teacher 2 just delivers (B, 80) logits.
2. vlm_teacher.forward signature is now (images, batch=None); CLIP ignores
   batch. --vlm clip and --vlm none behave EXACTLY as in v17.

v19 changes
-----------
1. --kd-temperature (default 2.0 = v18 behaviour): exposes the KD temperature
   that v17/v18 hard-coded at 2.0 (head KD, image-level VLM KD, student image
   distribution; the T^2 gradient-scale correction is retained). Printed in
   CONFIG so every ledger row carries its temperature (provenance fix).
2. --kd-box-weight (default 0.0): LD-lite localization distillation (TBR
   variant of Zheng et al. CVPR'22): GIoU loss between teacher and student
   DECODED boxes on the foreground anchor region (kd_anchor_mask), i.e. the
   teacher's localization knowledge enters the gradient — the currency that
   score-only KD never touched. 8.4.183 head dicts expose decoded boxes only
   (no raw DFL logits), hence TBR rather than full distribution LD.
3. --scale-learnable off|lsq (default off): per-output-channel quantizer step
   size as an nn.Parameter (LSQ, Esser et al. ICLR'20). With the existing STE
   expression autograd yields the LSQ gradient for free:
   d w_hat / d s = round(clamped) - clamped (the rounding residual);
   gradient rescaled by 1/sqrt(N_per_out * qmax) per the LSQ heuristic.
   save_model quantizes with the LEARNED scale. mu stays dead
   (d w_hat / d mu = 0 in-range) and --mu-learnable keeps defaulting off.
4. --kd-warmup-epochs (default 0.0 = off): linear ramp
   lam = min(1, step / (warmup_epochs * steps_per_epoch)) multiplying every
   KD term, so early epochs spend their gradient budget on quantization
   repair before distillation enters (curriculum; the untested direction of
   KD scheduling in this saturated regime).
5. CONFIG prints kd_T, kd_box, scale_learnable, kd_warmup; [qat][kd] gains
   LD= and lam= fields; [qat] DONE reports scale-param count and mean drift.
v19.1: bugfix — argparse dest of --kd-box-weight is args.kd_box_weight; v19
read args.box_kd_weight in the CONFIG print and trainer call, crashing with
AttributeError before training (caught by SMOKE_v19 on the user machine,
md5 48eb2a71... = the broken artifact, withdrawn).
v19.2: bugfix — scale_init buffer was registered from a non-leaf tensor
(grad_fn attached), which made ModelEMA's deepcopy(model) raise
"Only Tensors created explicitly by the user (graph leaves) support the
deepcopy protocol". Fixed with .detach() at init. v19.1 artifact
(89376b87...) withdrawn.
v19.3: bugfix — LSQ scale parameters were invisible to ultralytics'
build_optimizer (it collects .weight/.bias/BN attrs, not custom-named
params), so scales never received optimizer updates (drift exactly 0 in
SMOKE_v19_LSQ). Scales now get their own param group (weight_decay=0),
same pattern as the Kendall loss weights. v19.2 artifact (a0ddddb3...)
withdrawn.
v19.4: diagnostic — backward hook printing |grad| of one LSQ scale on the
first 3 steps ([qat][lsq-probe]), because SMOKE_v19_LSQ2 (v19.3) still showed
drift exactly 0. Distinguishes broken grad path vs optimizer-group failure.
(Shipped WITHOUT its probe block - the edit had not landed; grep now verifies
every artifact before upload.)
v19.5: probe landed; result: scale grad = nan at steps 1-3, drift 0.
v19.6: quantizer math wrapped in torch.autocast(enabled=False) to kill an
assumed fp16 s^2 underflow. WRONG THEORY (math was fp32 all along - elementwise
ops are not autocast-cast) AND the nested island DISABLED the outer autocast ->
F.conv2d crashed (Half input vs Float weight). Withdrawn.
v19.7: island REMOVED; conv operands cast to input dtype at the boundary.
Leading nan theory: GradScaler deadlock at imgsz 320 (fp16 conv backward on
scaled grads overflows -> inf/nan -> every optimizer step skipped -> drift 0
and near-identical smoke mAPs across all smokes). --amp on|off flag added
(default on = v17-era regime) to discriminate; probes upgraded to print
nan-count for BOTH scale and weight grads (capped 20 steps) + scale stats.
v19.8: LD-lite box tensors cast to float() inside the loss (same fp32-loss-math
convention as the KD functions) - defensive fix for the earlier all-flags
Loss-NaN, suspecting fp16 GIoU division under autocast.
All defaults reproduce v18 exactly; old ledger rows stay reproducible.

Unchanged from v15: Phase-1 scheme parity (stem + entire Detect head FP32,
44 wrapped convs), fuse disabled, picklable hook/wrapper, SMOKE_* honesty rule.
"""
import argparse
import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import BaseModel as _NNBaseModel

# v20.1 — GATED KD (user's proposal, verbatim semantics: "follow the teacher ONLY
# when the probability it is right is high"). Per-image gate w in {0,1}: w = 1 iff
# map(top-1 teacher score) >= --kd-reliability-thr (default 0.5), else 0 — images
# where the teacher is likely wrong contribute NO KD loss at all. The map is fitted
# OFFLINE by fit_kd_reliability.py (teacher-vs-GT IoU 0.5/0.75 agreement on a
# held-out slice; low-param monotone knots; frozen; NO learnable weighting net).
# v20.0 WITHDRAWN (my design deviation: continuous weights + floor + renorm — not
# the registered gate semantics; corrected by user). No new parameters; flag off =
# v19.8 exactly. optimizer/EMA/save_model untouched.
ENGINE_VERSION = "v22.0"

# v22.0: QAT + SURGICAL SELF-KD at quantization-critical layers (user-registered goal,
# 2026-11-08; frozen design: v22_design.md). Distill a frozen FP32 twin ONLY at the
# damage-map layers (single-layer drop >= 0.010, layer_damage_one.csv): normalized feature
# matching (per-sample standardization over C,H,W), lambda_self=0.1 x warmup lam.
# Teacher is a FIXED artifact (G-house best.pt) = data, not a seed variable. --safety-layers
# damage puts the same 10 layers at W8 (v22-B comparison arm, user-approved 2026-11-08).
# Flag-off = plain QAT exactly (A house). Scope guard: no external teacher while self-KD on.
SELFKD_DAMAGE_LAYERS = (
    "model.1", "model.2.cv2", "model.2.m.0.cv1", "model.2.m.0.cv2", "model.3",
    "model.4.cv1", "model.4.cv2", "model.4.m.0.cv1", "model.4.m.1.cv1", "model.9.cv2",
)


class _SelfKDStasher:
    """Picklable forward hook (house rule: checkpoints pickle hooks; never register a closure)."""
    def __init__(self, store, name):
        self.store = store
        self.name = name

    def __call__(self, _mod, _inp, out):
        self.store[self.name] = out


class _FrozenDetectorTeacher(nn.Module):
    """Keep a registered detector teacher in eval mode when its student trains."""

    def __init__(self, detector):
        super().__init__()
        self.detector = detector
        self.detector.requires_grad_(False)
        self.detector.eval()

    @property
    def model(self):
        return self.detector.model

    def train(self, mode=True):
        self.training = False
        self.detector.eval()
        return self

    def forward(self, *args, **kwargs):
        return self.detector(*args, **kwargs)


def _selfkd_feat_loss(s, t):
    """v22 frozen norm: per-sample standardization over (C,H,W), then MSE."""
    s = s.float()
    t = t.float()
    sm = s.mean(dim=(1, 2, 3), keepdim=True)
    ss = s.std(dim=(1, 2, 3), keepdim=True).clamp_min(EPS)
    tm = t.mean(dim=(1, 2, 3), keepdim=True)
    ts = t.std(dim=(1, 2, 3), keepdim=True).clamp_min(EPS)
    return (((s - sm) / ss - (t - tm) / ts) ** 2).mean()
EPS = 1e-8


# ----------------------------------------------------------------------------
# Quantizer
# ----------------------------------------------------------------------------
def quantize_weights_to_4bit(weights, grid_shift, bits=4, ste="correct", scale=None):
    """Per-output-channel symmetric fake quantization with a straight-through gradient.

    scale  = max|w| per output channel / qmax
    scaled = w / scale + grid_shift
    forward  : round(clamp(scaled))       (true b-bit damage, levels -2^(b-1)..2^(b-1)-1)
    backward : identity inside the range  (standard STE)
    """
    qmax = 2 ** (bits - 1) - 1
    qmin = -(qmax + 1)
    if scale is None:
        scale = (weights.abs().amax(dim=(1, 2, 3), keepdim=True) / qmax).clamp_min(EPS)
    scaled = weights / scale + grid_shift
    if ste == "legacy":   # v15 expression: zero gradient through the rounding
        rounded = torch.round(scaled) + (scaled - torch.round(scaled)).detach()
        return (rounded - grid_shift) * scale
    clamped = scaled.clamp(qmin, qmax)
    rounded = clamped + (torch.round(clamped) - clamped).detach()
    return (rounded - grid_shift) * scale


class _ConvWithFakeQuantWeight(nn.Module):
    """Hold one original Conv2d; quantize its weight before every use."""

    def __init__(self, original_conv, bits=4, mu_init=0.0, mu_learnable=False, ste="correct",
                 scale_learnable=False):
        super().__init__()
        self.original_conv = original_conv
        self.bits = bits
        self.ste = ste
        grid_shift = torch.full((original_conv.weight.shape[0], 1, 1, 1), float(mu_init))
        if mu_learnable:
            self.grid_shift = nn.Parameter(grid_shift)
        else:   # buffer: invisible to the trainer's force-unfreeze and to the optimizer
            self.register_buffer("grid_shift", grid_shift)
        self._quantized_checkpoint = False
        if scale_learnable:
            qmax = 2 ** (bits - 1) - 1
            init = (original_conv.weight.abs().amax(dim=(1, 2, 3), keepdim=True)
                    / qmax).clamp_min(EPS).detach()   # leaf: buffers must survive EMA deepcopy
            self.scale = nn.Parameter(init.clone())
            self.register_buffer("scale_init", init.clone())
            n_per_out = original_conv.weight.numel() // original_conv.weight.shape[0]
            self.scale_grad_factor = 1.0 / math.sqrt(n_per_out * qmax)   # LSQ heuristic
        else:
            self.scale = None

    def forward(self, input_tensor):
        if getattr(self, "_quantized_checkpoint", False) and not self.training:
            quantized_weight = self.original_conv.weight
        else:
            # Quantize math runs on explicit float() operands (elementwise ops
            # are not autocast-managed => fp32 regardless of AMP). The conv
            # operands are then cast to the input dtype; disabling autocast here
            # also disables the trainer's outer AMP context.
            scale = self.scale
            if scale is not None:
                scale = _scale_gradient(scale, self.scale_grad_factor)
            quantized_weight = quantize_weights_to_4bit(
                self.original_conv.weight.float(), self.grid_shift.float(),
                self.bits, self.ste, scale=scale)
        conv_weight = quantized_weight.to(input_tensor.dtype)
        conv_bias = (self.original_conv.bias.to(input_tensor.dtype)
                     if self.original_conv.bias is not None else None)
        return F.conv2d(input_tensor, conv_weight, conv_bias,
                        self.original_conv.stride, self.original_conv.padding,
                        self.original_conv.dilation, self.original_conv.groups)


def wrap_convs_with_fake_quant(model, bits=4, mu_init=0.0, mu_learnable=False, ste="correct",
                               scale_learnable=False, safety_layers=frozenset(), safety_bits=8):
    """Phase-1 pilot scheme: stem (model.0) and the ENTIRE Detect head stay FP32.
    v22: layers in safety_layers are wrapped at safety_bits (default 8) instead of bits."""
    n_wrapped = 0
    head_prefix = f"model.{len(model.model) - 1}."
    for name, module in list(model.named_modules()):
        if type(module).__name__ != "Conv":
            continue
        if name == "model.0" or name.startswith(head_prefix):
            continue
        if isinstance(getattr(module, "conv", None), nn.Conv2d):
            use_bits = safety_bits if name in safety_layers else bits
            module.conv = _ConvWithFakeQuantWeight(module.conv, use_bits, mu_init, mu_learnable, ste,
                                                   scale_learnable)
            n_wrapped += 1
    print(f"[qat] wrapped {n_wrapped} conv layers @ {bits}-bit (stem + entire Detect head FP32; "
          f"ste={ste}, mu_learnable={mu_learnable}, scale_learnable={scale_learnable})")
    if scale_learnable:
        probe = {"n": 0, "w": 0}

        def _grad_probe(tag, counter, g):
            if probe[counter] < 20:
                probe[counter] += 1
                print(f"[qat][probe] {tag} grad: abs_mean = {float(g.abs().mean()):.6g} "
                      f"nan = {int(g.isnan().sum())}/{g.numel()}", flush=True)
            return g

        for _name, module in model.named_modules():
            if isinstance(module, _ConvWithFakeQuantWeight) and getattr(module, "scale", None) is not None:
                module.scale.register_hook(functools.partial(_grad_probe, "scale", "n"))
                module.original_conv.weight.register_hook(
                    functools.partial(_grad_probe, "weight", "w"))
                s0 = module.scale.detach()
                print(f"[qat] grad probes armed on first wrapped conv (scale stats: "
                      f"min |s| = {float(s0.abs().min()):.6g}, "
                      f"max |s| = {float(s0.abs().max()):.6g})", flush=True)
                break
    if mu_learnable and ste == "correct":
        print("[qat] NOTE: with ste=correct and scale=max|w|/qmax no weight is clipped, "
              "so mu receives zero gradient (expected; see engine docstring).")
    return n_wrapped


# ----------------------------------------------------------------------------
# Head outputs
# ----------------------------------------------------------------------------
def head_class_tensors(preds, n_classes):
    """Class logits (B, n_classes, anchors) from train-format head outputs (8.4 dict or list API)."""
    if isinstance(preds, dict):
        if "one2many" in preds:
            preds = preds["one2many"]
        return [preds["scores"]]
    return [s[:, -n_classes:].flatten(2) for s in preds]


def run_teacher_head(teacher, images):
    """Teacher forward with train-format head output and FROZEN BatchNorm.

    Only the Detect module's own flag is flipped (attribute, not .train()),
    so its children - and every BN in the network - stay in eval mode.
    """
    teacher.eval()
    head = teacher.model[-1]
    head.training = True
    try:
        return teacher(images)
    finally:
        head.training = False


# ----------------------------------------------------------------------------
# Distillation losses
# ----------------------------------------------------------------------------
def softmax_head_distillation_loss(student_preds, teacher_preds, n_classes=80, temperature=2.0):
    """v15 head KD: KL(teacher || student) with softmax over classes, summed over anchors. -> (B,)"""
    student_scales = head_class_tensors(student_preds, n_classes)
    teacher_scales = head_class_tensors(teacher_preds, n_classes)
    per_image_kl = 0.0
    for student_scores, teacher_scores in zip(student_scales, teacher_scales):
        student_log_probs = torch.log_softmax(student_scores.float() / temperature, dim=1)
        teacher_probs = torch.softmax(teacher_scores.float() / temperature, dim=1)
        per_image_kl = per_image_kl + F.kl_div(
            student_log_probs, teacher_probs, reduction="none").sum(dim=(1, 2))
    return per_image_kl * (temperature ** 2) / len(student_scales)


# --- v17b: anchor mask + KL direction for the head KD -----------------------
KD_OPTIONS = {"mask": "none", "direction": "forward", "thr": 0.25, "_reported": False}


def _anchor_centers(h, w, device, strides=(8, 16, 32)):
    """Anchor centres in pixels, same order as Ultralytics make_anchors (P3, P4, P5; row-major)."""
    points = []
    for stride in strides:
        ys = (torch.arange(h // stride, device=device, dtype=torch.float32) + 0.5) * stride
        xs = (torch.arange(w // stride, device=device, dtype=torch.float32) + 0.5) * stride
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        points.append(torch.stack((grid_x.reshape(-1), grid_y.reshape(-1)), dim=1))
    return torch.cat(points, dim=0)                                   # (A, 2)


def kd_anchor_mask(teacher_scores, batch, mode="foreground", thr=0.25):
    """(B, A) bool mask of anchors to distill, or None if it cannot be built.

    foreground: anchor centre inside a ground-truth box (plus the nearest stride-8
                anchor of every box, so tiny objects are never skipped).
    correct   : foreground AND the teacher is right there: its top class is the
                box's class with probability >= thr (sigmoid, T=1).
    """
    B, C, A = teacher_scores.shape
    device = teacher_scores.device
    H, W = batch["img"].shape[2:]
    centers = _anchor_centers(H, W, device)
    if centers.shape[0] != A:
        return None
    mask = torch.zeros(B, A, device=device)
    boxes = batch["bboxes"].to(device).float().view(-1, 4)             # normalized xywh
    if boxes.shape[0] == 0:
        return mask.bool()
    cls = batch["cls"].to(device).view(-1).long()
    image_of_box = batch["batch_idx"].to(device).view(-1).long()
    cx, cy = boxes[:, 0] * W, boxes[:, 1] * H
    bw, bh = boxes[:, 2] * W, boxes[:, 3] * H
    x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
    inside = ((centers[None, :, 0] >= x1[:, None]) & (centers[None, :, 0] <= x2[:, None]) &
              (centers[None, :, 1] >= y1[:, None]) & (centers[None, :, 1] <= y2[:, None]))  # (N, A)
    grid_w, grid_h = W // 8, H // 8
    nearest = (cy / 8).long().clamp(0, grid_h - 1) * grid_w + (cx / 8).long().clamp(0, grid_w - 1)
    inside[torch.arange(boxes.shape[0], device=device), nearest] = True
    if mode == "correct":
        with torch.no_grad():
            probs = torch.sigmoid(teacher_scores.float())              # (B, C, A)
            prob_true = probs[image_of_box, cls]                       # (N, A)
            prob_top = probs.amax(dim=1)[image_of_box]                 # (N, A)
        inside = inside & (prob_true >= thr) & (prob_true >= prob_top - 1e-6)
    mask.index_add_(0, image_of_box, inside.float())
    mask = mask > 0
    if not KD_OPTIONS["_reported"]:
        KD_OPTIONS["_reported"] = True
        print(f"[qat] KD mask={mode}: {mask.float().sum(dim=1).mean().item():.1f} of {A} anchors "
              f"per image on the first batch", flush=True)
    return mask


# --- v19: localization distillation (LD-lite / TBR variant) -----------------
def _giou_loss_pairs(b1, b2):
    """1 - GIoU for paired xyxy boxes (N, 4)."""
    ix1 = torch.maximum(b1[:, 0], b2[:, 0]); iy1 = torch.maximum(b1[:, 1], b2[:, 1])
    ix2 = torch.minimum(b1[:, 2], b2[:, 2]); iy2 = torch.minimum(b1[:, 3], b2[:, 3])
    inter = (ix2 - ix1).clamp_min(0.0) * (iy2 - iy1).clamp_min(0.0)
    a1 = (b1[:, 2] - b1[:, 0]).clamp_min(0.0) * (b1[:, 3] - b1[:, 1]).clamp_min(0.0)
    a2 = (b2[:, 2] - b2[:, 0]).clamp_min(0.0) * (b2[:, 3] - b2[:, 1]).clamp_min(0.0)
    union = (a1 + a2 - inter).clamp_min(EPS)
    iou = inter / union
    ex1 = torch.minimum(b1[:, 0], b2[:, 0]); ey1 = torch.minimum(b1[:, 1], b2[:, 1])
    ex2 = torch.maximum(b1[:, 2], b2[:, 2]); ey2 = torch.maximum(b1[:, 3], b2[:, 3])
    enclose = ((ex2 - ex1).clamp_min(0.0) * (ey2 - ey1).clamp_min(0.0)).clamp_min(EPS)
    return 1.0 - (iou - (enclose - union) / enclose)


def box_localization_distillation_loss(student_preds, teacher_preds, batch,
                                       mode="foreground", thr=0.25):
    """LD-lite (TBR variant of Zheng et al. CVPR'22): GIoU between teacher and
    student DECODED boxes on the foreground anchor region. -> (B,) or None.

    The 8.4.183 train-format head dict exposes decoded boxes only (no raw DFL
    logits), so this transfers the teacher's localization estimate per positive
    anchor instead of the full box distribution.
    """
    if not (isinstance(student_preds, dict) and isinstance(teacher_preds, dict)):
        return None
    sb, tb = student_preds.get("boxes"), teacher_preds.get("boxes")
    t_scores = teacher_preds.get("scores")
    if sb is None or tb is None or t_scores is None:
        return None
    mask = kd_anchor_mask(t_scores, batch, mode, thr)
    if mask is None:
        return None
    sb = sb.permute(0, 2, 1).float()          # (B, 4, A) -> (B, A, 4); fp32 loss math
    tb = tb.permute(0, 2, 1).float().detach()
    per_image = []
    for b in range(sb.shape[0]):
        idx = mask[b].nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            per_image.append(sb.new_zeros(()))
            continue
        per_image.append(_giou_loss_pairs(sb[b][idx], tb[b][idx]).mean())
    return torch.stack(per_image)


def binary_head_distillation_loss(student_preds, teacher_preds, n_classes=80,
                                  temperature=2.0, anchor_reduce="mean", batch=None):
    """Per-class Bernoulli KL(teacher || student) on sigmoid class scores. -> (B,)

    KL = t*(log t - log s) + (1-t)*(log(1-t) - log(1-s)), summed over classes,
    then mean (or sum) over anchors, averaged over scales, times T^2.
    """
    student_scales = head_class_tensors(student_preds, n_classes)
    teacher_scales = head_class_tensors(teacher_preds, n_classes)
    per_image_kl = 0.0
    for student_scores, teacher_scores in zip(student_scales, teacher_scales):
        zs = student_scores.float() / temperature
        zt = teacher_scores.float() / temperature
        log_t, log_1mt = F.logsigmoid(zt), F.logsigmoid(-zt)
        log_s, log_1ms = F.logsigmoid(zs), F.logsigmoid(-zs)
        if KD_OPTIONS["direction"] == "reverse":   # KL(student || teacher), mode-seeking
            s_prob = log_s.exp()
            kl = s_prob * (log_s - log_t) + (1.0 - s_prob) * (log_1ms - log_1mt)
        else:                                      # KL(teacher || student), mass-covering
            t = log_t.exp()
            kl = t * (log_t - log_s) + (1.0 - t) * (log_1mt - log_1ms)   # (B, C, A)
        kl = kl.sum(dim=1)                          # over classes -> (B, A)
        mask = None
        if KD_OPTIONS["mask"] != "none" and batch is not None:
            mask = kd_anchor_mask(teacher_scores, batch, KD_OPTIONS["mask"], KD_OPTIONS["thr"])
        if mask is not None:
            m = mask.float()
            kl = (kl * m).sum(dim=1) * (kl.shape[0] / m.sum().clamp_min(1.0))
        else:
            kl = kl.mean(dim=1) if anchor_reduce == "mean" else kl.sum(dim=1)
        per_image_kl = per_image_kl + kl
    return per_image_kl * (temperature ** 2) / len(student_scales)


def student_image_class_distribution(student_preds, n_classes=80, temperature=2.0):
    """One distribution per image: softmax over the per-class max logit across anchors and scales."""
    best = None
    for scores in head_class_tensors(student_preds, n_classes):
        per_class = scores.float().amax(dim=2)
        best = per_class if best is None else torch.maximum(best, per_class)
    return torch.softmax(best / temperature, dim=1)


def image_level_distillation_loss(student_dist, teacher_dist):
    """KL(VLM || student) on whole-image class distributions. -> (B,)"""
    student_log_probs = torch.log(student_dist.clamp_min(EPS))
    return F.kl_div(student_log_probs, teacher_dist, reduction="none").sum(dim=1)


# ----------------------------------------------------------------------------
# v20: reliability map (frozen, fitted offline — never learned)
# ----------------------------------------------------------------------------
def load_kd_reliability_map(path):
    """Frozen monotone knot table (xs, ys) from fit_kd_reliability.py -> (np, np)."""
    import numpy as np
    data = np.load(path)
    xs = np.asarray(data["xs"], dtype="float64").ravel()
    ys = np.asarray(data["ys"], dtype="float64").ravel()
    if xs.size < 2 or xs.size != ys.size:
        raise ValueError(f"bad reliability map {path}: xs/ys mismatch or too few knots")
    if not bool(np.all(np.diff(xs) > 0)):
        raise ValueError(f"bad reliability map {path}: xs must be strictly increasing")
    return xs, ys


def kd_reliability_gate(vlm_logits, xs, ys, thr):
    """Per-image KD gate w in {0, 1} = follow the teacher ONLY where the fitted map
    says P(teacher right) >= thr (the user's proposal semantics: no partial
    following). Map interp at the teacher's top-1 softmax score; fitted offline
    (teacher-vs-GT IoU 0.5/0.75 agreement on a held-out slice). Returns (gate,
    prob) — prob is diagnostic only, both detached by design."""
    with torch.no_grad():
        top1 = torch.softmax(vlm_logits.float(), dim=1).amax(dim=1)
        xs_t = torch.as_tensor(xs, device=top1.device, dtype=top1.dtype)
        ys_t = torch.as_tensor(ys, device=top1.device, dtype=top1.dtype)
        idx = torch.bucketize(top1.contiguous(), xs_t[1:-1])
        x0, x1 = xs_t[idx], xs_t[idx + 1]
        y0, y1 = ys_t[idx], ys_t[idx + 1]
        t = ((top1 - x0) / (x1 - x0).clamp_min(1e-12)).clamp(0.0, 1.0)
        prob = y0 + t * (y1 - y0)
        return (prob >= thr).to(prob.dtype), prob


# ----------------------------------------------------------------------------
# Gate
# ----------------------------------------------------------------------------
def teacher_beliefs_on_true_classes(teacher_preds, vlm_logits, batch, n_classes=80,
                                    gate="normalized", kd_temperature=2.0):
    """Each teacher's belief in the ground-truth classes, per image.

    normalized: head = per-class max-over-anchors sigmoid, renormalized to a
                distribution; CLIP = softmax at T=1. Same scale for both.
    legacy    : v15 (head softmax over classes at T=1; CLIP at the KD temperature).
    Returns (belief_head, belief_vlm, has_objects), each (B,).
    """
    with torch.no_grad():
        head_scales = head_class_tensors(teacher_preds, n_classes)
        per_class = 0.0
        for scores in head_scales:
            scores = scores.float()
            if gate == "legacy":
                per_class = per_class + torch.softmax(scores, dim=1).amax(dim=2)
            else:
                per_class = per_class + torch.sigmoid(scores).amax(dim=2)
        per_class = per_class / len(head_scales)                       # (B, C)
        if gate == "legacy":
            vlm_probs = torch.softmax(vlm_logits / kd_temperature, dim=1)
        else:
            per_class = per_class / per_class.sum(dim=1, keepdim=True).clamp_min(EPS)
            vlm_probs = torch.softmax(vlm_logits, dim=1)

        batch_size = vlm_logits.shape[0]
        true_classes = batch["cls"].long().view(-1)
        image_of_box = batch["batch_idx"].long().view(-1)
        # (B, C) indicator of which classes are present in each image
        present = torch.zeros(batch_size, n_classes, device=vlm_logits.device)
        present[image_of_box, true_classes] = 1.0
        n_present = present.sum(dim=1)
        has_objects = (n_present > 0).float()
        denom = n_present.clamp_min(1.0)
        belief_head = (per_class * present).sum(dim=1) / denom
        belief_vlm = (vlm_probs * present).sum(dim=1) / denom
    return belief_head, belief_vlm, has_objects


def teacher_weights_by_correctness(belief_head, belief_vlm):
    """Split weight 1 between teachers by who trusted the truth more on this image."""
    weight_head = belief_head / (belief_head + belief_vlm + EPS)
    return weight_head, 1.0 - weight_head


# ----------------------------------------------------------------------------
# Teachers and learnable weights
# ----------------------------------------------------------------------------
class _FrozenClipTeacher(nn.Module):
    """Frozen CLIP ViT-B/16, zero-shot over class prompts -> logits (B, n_classes)."""

    def __init__(self, class_names, model_name="ViT-B-16", pretrained="openai"):
        super().__init__()
        import open_clip
        from open_clip.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
        if not class_names:
            raise ValueError("VLM teacher needs class names (check --data yaml 'names')")
        clip_model, _, _ = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, force_quick_gelu=(pretrained == "openai"))
        tokenizer = open_clip.get_tokenizer(model_name)
        clip_model.eval()
        for param in clip_model.parameters():
            param.requires_grad_(False)
        self.clip_model = clip_model
        self.register_buffer("clip_mean", torch.tensor(OPENAI_DATASET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("clip_std", torch.tensor(OPENAI_DATASET_STD).view(1, 3, 1, 1))
        with torch.no_grad():
            prompts = tokenizer([f"a photo of a {name}." for name in class_names])
            text_features = clip_model.encode_text(prompts)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        self.register_buffer("text_features", text_features.float())
        # Memory: the 80 text features are now cached, so the text tower (~63M params,
        # ~250 MB) is never used again. Free it; encode_image needs only .visual.
        for _attr in ("transformer", "token_embedding", "ln_final", "text_projection",
                      "positional_embedding", "attn_mask", "text"):
            if hasattr(clip_model, _attr):
                delattr(clip_model, _attr)
        print("[qat] CLIP text tower freed after caching prompts (memory)")
        print(f"[qat] VLM teacher ready: {model_name}/{pretrained} "
              f"(quick_gelu={pretrained == 'openai'}), {len(class_names)} prompts")

    def forward(self, images, batch=None):
        self.eval()   # the trainer's model.train() would otherwise flip it
        with torch.no_grad():
            resized = F.interpolate(images, size=(224, 224), mode="bilinear", align_corners=False)
            normalized = (resized - self.clip_mean) / self.clip_std
            image_features = self.clip_model.encode_image(normalized)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            return (image_features.float() @ self.text_features.T
                    * self.clip_model.logit_scale.exp())


class _CachedGdinoTeacher(nn.Module):
    """Frozen Grounding DINO teacher 2, served from an offline cache (npz).

    Grounding DINO (open-vocabulary detector: Swin-T backbone + BERT text
    encoder) replaces CLIP as the semantic teacher. It is too heavy to run
    online next to the student + FP32 teacher inside 6 GB, and it is frozen
    and deterministic, so gdino_precache.py precomputes one (n_classes,)
    pseudo-logit vector per training image and this module serves rows by
    image path. For KD this is mathematically identical to online inference.

    Pseudo-logit per class = logit(max GDINO box score for that class);
    classes with no box carry the cache's floor logit (~ -6.9 = score 0.001).
    Output enters the SAME gate and SDKL formulas as the CLIP logits.
    """

    def __init__(self, cache_path, n_classes=80):
        super().__init__()
        import os
        import numpy as np
        data = np.load(cache_path, allow_pickle=False)
        logits = torch.from_numpy(np.asarray(data["logits"], dtype="float32"))
        if logits.shape[1] != n_classes:
            raise ValueError(
                f"GDINO cache has {logits.shape[1]} class columns, engine expects {n_classes}")
        paths = []
        for raw in data["paths"]:
            text = raw.decode() if isinstance(raw, bytes) else str(raw)
            paths.append(os.path.normpath(text))
        self.row_of_path = {p: i for i, p in enumerate(paths)}
        self.row_of_basename = {}
        for i, p in enumerate(paths):
            self.row_of_basename.setdefault(os.path.basename(p), i)
        self.register_buffer("logits", logits)
        self._keys_printed = False
        self._miss_count = 0
        print(f"[qat] GDINO cache teacher ready: {len(paths)} images x {n_classes} "
              f"classes from {cache_path}")

    def forward(self, images, batch=None):
        import os
        if batch is None or "im_file" not in batch:
            keys = sorted(batch.keys()) if batch is not None else "None"
            print(f"[qat][gdino] batch keys available: {keys}", flush=True)
            raise RuntimeError(
                "GDINO cache teacher needs batch['im_file'] to look rows up; "
                "this ultralytics build_batch does not carry image paths")
        if not self._keys_printed:
            self._keys_printed = True
            print(f"[qat][gdino] im_file lookup OK; batch keys: {sorted(batch.keys())}",
                  flush=True)
        rows, missed = [], []
        for position, file in enumerate(batch["im_file"]):
            if isinstance(file, bytes):
                file = file.decode()
            path = os.path.normpath(str(file))
            row = self.row_of_path.get(path)
            if row is None:
                row = self.row_of_basename.get(os.path.basename(path))
            if row is None:
                self._miss_count += 1
                if self._miss_count <= 3:
                    print(f"[qat][gdino] CACHE MISS: {path} -> floor logits", flush=True)
                missed.append(position)
                row = 0
            rows.append(row)
        out = self.logits[torch.tensor(rows, device=self.logits.device)].clone()
        for position in missed:
            out[position] = -6.9   # score floor 0.001: "GDINO saw nothing here"
        return out


def _scale_gradient(x, factor):
    """Forward value x, gradient multiplied by factor (picklable, no tensor hooks)."""
    return x * factor + (x - x * factor).detach()


class _KDLossWeights(nn.Module):
    """Learnable log-weights a, b (and c), Kendall form, clamped."""

    def __init__(self, mode="shared", clamp=3.0):
        super().__init__()
        assert mode in ("shared", "per_teacher")
        self.mode = mode
        self.clamp = clamp
        self.a = nn.Parameter(torch.zeros(()))
        self.b = nn.Parameter(torch.zeros(()))
        self.c = nn.Parameter(torch.zeros(())) if mode == "per_teacher" else None

    def weight(self, p):
        """Returns (exp(s), s) with the clamp applied to both terms."""
        s = _scale_gradient(p, getattr(self, "grad_scale", 1.0)).clamp(-self.clamp, self.clamp)
        return s.exp(), s


def _fuse_disabled(model, verbose=True):
    """No-op replacement for BaseModel.fuse (fusion must not touch fake-quant convs)."""
    return model


class _StudentHeadStasher:
    """Picklable forward hook: keep train-mode Detect-head outputs on the head."""

    def __call__(self, module, inputs, output):
        if module.training:
            module._kd_student_heads = output


# ----------------------------------------------------------------------------
# Loss wrapper
# ----------------------------------------------------------------------------
class _LossWithKD:
    """Picklable loss wrapper: detection loss + (gated) KD + optional learnable weights."""

    def __init__(self, model, n_classes, head_kd_weight, vlm_kd_weight,
                 head_kd="binary", anchor_reduce="mean", gate="normalized",
                 temperature=2.0, log_every=500, box_kd_weight=0.0,
                 kd_warmup_epochs=0.0, reliability_map=None, reliability_thr=0.5,
                 self_kd_weight=0.0, self_kd_layers=None):
        self.self_kd_weight = self_kd_weight
        self.self_kd_layers = list(self_kd_layers or [])
        self._selfkd_last = []
        self.model = model
        self.n_classes = n_classes
        self.head_kd_weight = head_kd_weight
        self.vlm_kd_weight = vlm_kd_weight
        self.head_kd = head_kd
        self.anchor_reduce = anchor_reduce
        self.gate = gate
        self.temperature = temperature
        self.log_every = log_every
        self.box_kd_weight = box_kd_weight
        self.kd_warmup_epochs = kd_warmup_epochs
        self.rel_xs, self.rel_ys = reliability_map if reliability_map else (None, None)
        self.rel_thr = reliability_thr
        self.steps_per_epoch = None
        self.call_count = 0
        self._reset_log()

    def _reset_log(self):
        self.log_sums = {k: 0.0 for k in
                         ("det", "T1", "T2", "alpha", "beta", "gamma", "clip_share", "w2",
                          "LD", "lam", "rel", "gate", "skd")}

    def _head_kl(self, student_heads, teacher_heads, batch=None):
        if self.head_kd == "softmax":
            return softmax_head_distillation_loss(
                student_heads, teacher_heads, self.n_classes, self.temperature)
        return binary_head_distillation_loss(
            student_heads, teacher_heads, self.n_classes, self.temperature, self.anchor_reduce, batch=batch)

    def _selfkd_loss(self, batch):
        """v22: normalized feature matching vs the frozen FP32 twin at damage layers."""
        feats_s = getattr(self.model, "_selfkd_feats", None)
        teacher_wrapper = getattr(self.model, "teacher_detector", None)
        teacher = getattr(teacher_wrapper, "detector", teacher_wrapper)
        feats_t = getattr(teacher, "_selfkd_feats", None) if teacher is not None else None
        if not feats_s or feats_t is None or not self.self_kd_layers:
            return None
        with torch.no_grad():
            teacher_wrapper(batch["img"])
        total = None
        per = []
        for name in self.self_kd_layers:
            s_feat = feats_s.get(name)
            t_feat = feats_t.get(name)
            if s_feat is None or t_feat is None:
                continue
            layer_loss = _selfkd_feat_loss(s_feat, t_feat)
            total = layer_loss if total is None else total + layer_loss
            per.append((name, float(layer_loss.detach())))
        feats_s.clear()
        feats_t.clear()
        self._selfkd_last = per
        if total is None:
            return None
        return self.self_kd_weight * (total / max(len(per), 1))

    def _lam(self):
        if self.kd_warmup_epochs > 0 and self.steps_per_epoch:
            return min(1.0, self.call_count / (self.kd_warmup_epochs * self.steps_per_epoch))
        return 1.0

    def __call__(self, batch, preds=None):
        det_loss, loss_items = _NNBaseModel.loss(self.model, batch, preds)
        head = self.model.model[-1]
        student_heads = getattr(head, "_kd_student_heads", None)
        if not self.model.training:
            teacher = getattr(self.model, "teacher_detector", None)
            teacher = getattr(teacher, "detector", teacher)
            for _store in (getattr(self.model, "_selfkd_feats", None),
                           getattr(teacher, "_selfkd_feats", None)):
                if _store:
                    _store.clear()
            return det_loss, loss_items
        self_kd_active = self.self_kd_weight > 0 and \
            getattr(self.model, "_selfkd_feats", None) is not None
        if student_heads is None:
            if not self_kd_active:
                return det_loss, loss_items
            batch_size = batch["img"].shape[0]
            det_per_image = det_loss.sum() / batch_size
            skd = self._selfkd_loss(batch)
            skd = self._lam() * skd if skd is not None else det_loss.new_zeros(())
            self.call_count += 1
            s = self.log_sums
            s["det"] += float(det_per_image.detach())
            s["skd"] += float(skd.detach())
            if self.call_count % self.log_every == 0:
                n = self.log_every
                print(f"[qat][selfkd] step={self.call_count}: det={s['det'] / n:.4f} "
                      f"skd={s['skd'] / n:.5f} lam={self._lam():.2f}", flush=True)
                self._reset_log()
            if self.steps_per_epoch and self.call_count % self.steps_per_epoch == 0:
                parts = " ".join(f"{nm}={v:.4f}" for nm, v in self._selfkd_last)
                print(f"[qat][selfkd] epoch={self.call_count // self.steps_per_epoch} "
                      f"per-layer mse: {parts}", flush=True)
            return batch_size * (det_per_image + skd), loss_items
        head._kd_student_heads = None
        # 8.4.183 returns the detection loss as a per-component vector (box, cls, dfl),
        # summed later by the trainer. Collapse it to a scalar before adding KD terms,
        # otherwise every scalar term (KD, -log a, ...) is broadcast and counted 3 times.
        det_total = det_loss.sum()
        # The trainer's det loss is batch-SUMMED (x batch size, confirmed by the
        # [qat][scale] line = 8.00 at batch 8) while KD terms are per-image means.
        # Put every term on the per-image scale, combine, then multiply the total by
        # the batch size to keep the trainer's gradient scale. This (i) gives KD its
        # intended weight relative to detection and (ii) keeps alpha* = 1/L_det inside
        # the clamp (a batch-summed L_det ~ 40 would need a ~ -3.7, past the -3 clamp).
        batch_size = batch["img"].shape[0]
        det_per_image = det_total / batch_size
        if self.kd_warmup_epochs > 0 and self.steps_per_epoch:
            lam = min(1.0, self.call_count / (self.kd_warmup_epochs * self.steps_per_epoch))
        else:
            lam = 1.0

        with torch.no_grad():
            teacher_heads = run_teacher_head(self.model.teacher_detector, batch["img"])
            vlm_logits = self.model.vlm_teacher(batch["img"], batch) \
                if hasattr(self.model, "vlm_teacher") else None

        # v20.1: frozen GATE — follow the teacher ONLY where P(right) >= thr.
        rel = None
        rel_prob_mean = 1.0
        gate_pass = 1.0
        if self.rel_xs is not None:
            if vlm_logits is None:
                if self.call_count == 0:
                    print("[qat][kd] reliability map set but no vlm teacher — map ignored",
                          flush=True)
            else:
                rel, rel_prob = kd_reliability_gate(
                    vlm_logits, self.rel_xs, self.rel_ys, self.rel_thr)
                rel_prob_mean = float(rel_prob.mean())
                gate_pass = float(rel.mean())

        head_kl = self._head_kl(student_heads, teacher_heads, batch)            # (B,)
        if rel is not None:
            head_kl = head_kl * rel
        if vlm_logits is None:
            t1 = head_kl.mean()
            t2 = head_kl.new_zeros(())
            w2_mean = 0.0
        else:
            belief_head, belief_vlm, has_objects = teacher_beliefs_on_true_classes(
                teacher_heads, vlm_logits, batch, self.n_classes, self.gate, self.temperature)
            w1, w2 = teacher_weights_by_correctness(belief_head, belief_vlm)
            w1, w2 = (w1 * has_objects).detach(), (w2 * has_objects).detach()
            vlm_dist = torch.softmax(vlm_logits / self.temperature, dim=1)
            image_kl = image_level_distillation_loss(
                student_image_class_distribution(student_heads, self.n_classes, self.temperature),
                vlm_dist)
            if rel is not None:
                image_kl = image_kl * rel
            n_with_objects = has_objects.sum().clamp_min(1.0)
            t1 = (w1 * head_kl).sum() / n_with_objects
            t2 = (w2 * image_kl).sum() / n_with_objects
            w2_mean = float(w2.sum() / n_with_objects)

        if self.box_kd_weight > 0:
            ld_per_image = box_localization_distillation_loss(student_heads, teacher_heads, batch)
            if ld_per_image is None:
                ld_per_image = head_kl.new_zeros(head_kl.shape[0])
            if rel is not None:
                ld_per_image = ld_per_image * rel
            kd3 = self.box_kd_weight * ld_per_image.mean()
        else:
            kd3 = head_kl.new_zeros(())
        skd = self._selfkd_loss(batch) if self_kd_active else None
        skd = lam * skd if skd is not None else head_kl.new_zeros(())
        kd1 = lam * self.head_kd_weight * t1
        kd2 = lam * self.vlm_kd_weight * t2
        kd3 = lam * kd3
        weights = getattr(self.model, "kd_loss_weights", None)
        if weights is None:
            alpha = beta = gamma = 1.0
            loss = batch_size * (det_per_image + kd1 + kd2 + kd3 + skd)
            e1, e2 = float(kd1.detach()), float(kd2.detach())
        else:
            alpha_t, sa = weights.weight(weights.a)
            beta_t, sb = weights.weight(weights.b)
            if weights.mode == "per_teacher":
                gamma_t, sc = weights.weight(weights.c)
                loss = batch_size * (alpha_t * det_per_image - sa
                                     + beta_t * (kd1 + kd3 + skd) - sb + gamma_t * kd2 - sc)
            else:
                gamma_t = beta_t
                loss = batch_size * (alpha_t * det_per_image - sa
                                     + beta_t * (kd1 + kd2 + kd3 + skd) - sb)
            alpha, beta, gamma = (float(alpha_t.detach()), float(beta_t.detach()),
                                  float(gamma_t.detach()))
            e1, e2 = beta * float(kd1.detach()), gamma * float(kd2.detach())

        self.call_count += 1
        if self.call_count == 1:
            items_sum = float(loss_items.sum()) if torch.is_tensor(loss_items) \
                else sum(float(v) for v in loss_items.values())
            print(f"[qat][scale] backpropagated det loss / sum(loss_items) = "
                  f"{float(det_total.detach()) / max(items_sum, EPS):.2f} "
                  f"(≈ batch size: det loss is batch-summed; v17 rescales all terms per image, then x batch)", flush=True)
        s = self.log_sums
        s["det"] += float(det_per_image.detach())
        s["T1"] += float(t1.detach())
        s["T2"] += float(t2.detach())
        s["alpha"] += alpha
        s["beta"] += beta
        s["gamma"] += gamma
        s["clip_share"] += e2 / (e1 + e2 + EPS)
        s["w2"] += w2_mean
        s["LD"] += float(kd3.detach())
        s["skd"] += float(skd.detach())
        s["lam"] += lam
        s["rel"] += rel_prob_mean
        s["gate"] += gate_pass
        if self.call_count % self.log_every == 0:
            n = self.log_every
            print(f"[qat][kd] step={self.call_count}: det={s['det'] / n:.4f} "
                  f"T1={s['T1'] / n:.5f} T2={s['T2'] / n:.5f} LD={s['LD'] / n:.5f} | "
                  f"alpha={s['alpha'] / n:.3f} beta={s['beta'] / n:.3f} gamma={s['gamma'] / n:.3f} | "
                  f"clip_share={s['clip_share'] / n:.3f} w2_mean={s['w2'] / n:.3f} "
                  f"lam={s['lam'] / n:.2f} rel_p={s['rel'] / n:.3f} gate={s['gate'] / n:.3f} "
                  f"skd={s['skd'] / n:.5f}", flush=True)
            self._reset_log()
        if self.steps_per_epoch and self.call_count % self.steps_per_epoch == 0 and self._selfkd_last:
            parts = " ".join(f"{nm}={v:.4f}" for nm, v in self._selfkd_last)
            print(f"[qat][selfkd] epoch={self.call_count // self.steps_per_epoch} "
                  f"per-layer mse: {parts}", flush=True)
        return loss, loss_items


# ----------------------------------------------------------------------------
# Trainer
# ----------------------------------------------------------------------------
def _strip_teachers_from_ema(trainer):
    """Remove frozen teachers from the EMA copy (idempotent)."""
    ema = getattr(trainer, "ema", None)
    ema_model = getattr(ema, "ema", None) if ema is not None else None
    removed = []
    if ema_model is not None:
        for n in ("teacher_detector", "vlm_teacher"):
            if hasattr(ema_model, n):
                delattr(ema_model, n)
                removed.append(n)
    return removed


class TwoTeacherQuantTrainer(DetectionTrainer):
    """Ultralytics trainer + W4A32 fake-quant student + gated two-teacher KD."""

    def __init__(self, teacher_weights=None, head_kd_weight=1.0, vlm_kd_weight=1.0,
                 vlm="none", vlm_names=None, vlm_model="ViT-B-16", vlm_pretrained="openai",
                 bits=4, mu_init=0.0, mu_learnable=False, ste="correct",
                 head_kd="binary", anchor_reduce="mean", gate="normalized",
                 learnable_weights="off", lw_clamp=3.0, gdino_cache=None,
                 kd_temperature=2.0, box_kd_weight=0.0, scale_learnable="off",
                 kd_warmup_epochs=0.0, kd_reliability="off", kd_reliability_map="",
                 kd_reliability_thr=0.5, self_kd="off", self_kd_teacher="",
                 self_kd_weight=0.1, self_kd_layers="damage",
                 safety_layers="", safety_bits=8, **kwargs):
        self._teacher_weights = teacher_weights
        self._head_kd_weight = head_kd_weight
        self._vlm_kd_weight = vlm_kd_weight
        self._vlm = vlm
        self._vlm_names = vlm_names
        self._vlm_model = vlm_model
        self._vlm_pretrained = vlm_pretrained
        self._bits = bits
        self._mu_init = mu_init
        self._mu_learnable = mu_learnable
        self._ste = ste
        self._head_kd = head_kd
        self._anchor_reduce = anchor_reduce
        self._gate = gate
        self._learnable_weights = learnable_weights
        self._lw_clamp = lw_clamp
        self._gdino_cache = gdino_cache
        self._kd_temperature = kd_temperature
        self._box_kd_weight = box_kd_weight
        self._scale_learnable = scale_learnable
        self._kd_warmup_epochs = kd_warmup_epochs
        self._rel_map = None
        self._kd_reliability_thr = kd_reliability_thr
        self._self_kd = self_kd
        self._self_kd_teacher = self_kd_teacher
        self._self_kd_weight = self_kd_weight
        self._self_kd_layers = self_kd_layers
        self._safety_layers = safety_layers
        self._safety_bits = safety_bits
        if kd_reliability == "on":
            if not kd_reliability_map:
                raise ValueError("--kd-reliability on requires --kd-reliability-map <npz>")
            self._rel_map = load_kd_reliability_map(kd_reliability_map)
            print(f"[qat] KD reliability GATE: {kd_reliability_map} "
                  f"({self._rel_map[0].size} knots, thr={kd_reliability_thr} — "
                  f"follow teacher ONLY where P(right) >= thr)", flush=True)
        super().__init__(**kwargs)

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Resume-safe: a v17 checkpoint holds WRAPPED convs (original_conv.*) that the
        plain Ultralytics loader would silently skip. Build + wrap first, then load."""
        resumed_state = None
        if weights is not None and hasattr(weights, "state_dict"):
            state = weights.float().state_dict()
            if any(".original_conv." in k for k in state):
                resumed_state, weights = state, None
        model = self._build_model(cfg, weights, verbose)
        if resumed_state is not None:
            own = model.state_dict()
            loadable = {k: v for k, v in resumed_state.items()
                        if k in own and own[k].shape == v.shape}
            model.load_state_dict(loadable, strict=False)
            missing = [k for k in own if k not in loadable
                       and not k.startswith(("teacher_detector.", "vlm_teacher."))]
            print(f"[qat] RESUME: loaded {len(loadable)} tensors from checkpoint; "
                  f"missing student tensors = {len(missing)} {missing[:5]}")
            if missing:
                raise RuntimeError("resume would start from a partly untrained model; aborting")
        return model

    def _build_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, weights, verbose)
        model.args = self.args
        if self._safety_layers.strip() == "damage":
            _safety = frozenset(SELFKD_DAMAGE_LAYERS)
        elif self._safety_layers.strip() in ("", "off"):
            _safety = frozenset()
        else:
            _safety = frozenset(n.strip() for n in self._safety_layers.split(",") if n.strip())
        wrap_convs_with_fake_quant(model, self._bits, self._mu_init, self._mu_learnable,
                                   self._ste, scale_learnable=self._scale_learnable == "lsq",
                                   safety_layers=_safety, safety_bits=self._safety_bits)
        if _safety:
            print(f"[qat] SAFETY SET (v22-B): {len(_safety)} layers at {self._safety_bits}-bit: "
                  f"{sorted(_safety)}", flush=True)
        model.fuse = functools.partial(_fuse_disabled, model)

        kd_enabled = self._head_kd_weight > 0 or \
            (self._vlm in ("clip", "gdino") and self._vlm_kd_weight > 0)
        if self._self_kd == "on" and kd_enabled:
            raise RuntimeError("v22 scope: --self-kd on requires external KD off "
                               "(--head-kd-weight 0 --vlm-kd-weight 0)")
        if not kd_enabled:
            if self._learnable_weights != "off":
                print("[qat] WARNING: --learnable-weights ignored (KD disabled)")
            if self._self_kd == "on":
                self._setup_self_kd(model)
                return model
            print("[qat] KD disabled (weights=0): plain QAT, no teacher loaded")
            return model

        teacher_detector = YOLO(self._teacher_weights).model
        model.teacher_detector = _FrozenDetectorTeacher(teacher_detector)
        n_classes = int(self.data.get("nc", 80)) if isinstance(self.data, dict) else 80
        if self._vlm == "clip":
            model.vlm_teacher = _FrozenClipTeacher(
                self._vlm_names, self._vlm_model, self._vlm_pretrained)
        elif self._vlm == "gdino":
            model.vlm_teacher = _CachedGdinoTeacher(self._gdino_cache, n_classes)
        if self._learnable_weights != "off":
            mode = self._learnable_weights
            if mode == "per_teacher" and self._vlm == "none":
                mode = "shared"   # one teacher: per_teacher reduces to shared
            model.kd_loss_weights = _KDLossWeights(mode, self._lw_clamp)
            model.kd_loss_weights.grad_scale = 1.0 / int(getattr(self.args, 'nbs', 64) or 64)
            print(f"[qat] loss-weight grad_scale = {model.kd_loss_weights.grad_scale:.5f}")
            print(f"[qat] learnable loss weights: {mode} (clamp ±{self._lw_clamp})")

        model.model[-1].register_forward_hook(_StudentHeadStasher())
        model.loss = _LossWithKD(model, n_classes, self._head_kd_weight, self._vlm_kd_weight,
                                 self._head_kd, self._anchor_reduce, self._gate,
                                 temperature=self._kd_temperature,
                                 box_kd_weight=self._box_kd_weight,
                                 kd_warmup_epochs=self._kd_warmup_epochs,
                                 reliability_map=self._rel_map,
                                 reliability_thr=self._kd_reliability_thr)
        return model

    def _setup_self_kd(self, model):
        """v22: frozen FP32 twin + hooks at the damage layers + self-KD loss wrapper."""
        teacher_path = self._self_kd_teacher or self._teacher_weights or "yolov8n.pt"
        teacher = YOLO(teacher_path).model
        model.teacher_detector = _FrozenDetectorTeacher(teacher)
        layers = list(SELFKD_DAMAGE_LAYERS) if self._self_kd_layers.strip() == "damage" \
            else [n.strip() for n in self._self_kd_layers.split(",") if n.strip()]
        model._selfkd_feats = {}
        teacher._selfkd_feats = {}

        named_s = dict(model.named_modules())
        named_t = dict(teacher.named_modules())
        n_reg = 0
        for name in layers:
            if name in named_s and name in named_t:
                named_s[name].register_forward_hook(
                    _SelfKDStasher(model._selfkd_feats, name))
                named_t[name].register_forward_hook(
                    _SelfKDStasher(teacher._selfkd_feats, name))
                n_reg += 1
        n_classes = int(self.data.get("nc", 80)) if isinstance(self.data, dict) else 80
        model.loss = _LossWithKD(model, n_classes, 0.0, 0.0,
                                 self._head_kd, self._anchor_reduce, self._gate,
                                 temperature=self._kd_temperature,
                                 box_kd_weight=0.0,
                                 kd_warmup_epochs=self._kd_warmup_epochs,
                                 self_kd_weight=self._self_kd_weight,
                                 self_kd_layers=layers)
        print(f"[qat] SELF-KD (v22): teacher={teacher_path} target layers={n_reg}/{len(layers)} "
              f"weight={self._self_kd_weight} warmup_epochs={self._kd_warmup_epochs}", flush=True)

    def resume_training(self, ckpt):
        """The saved EMA has no teachers; strip them before its state is restored."""
        _strip_teachers_from_ema(self)
        return super().resume_training(ckpt)

    def _setup_train(self, *args, **kwargs):
        """After the trainer builds its EMA copy, remove the frozen teachers from it.

        The EMA copy is what gets validated and saved. Without this, every
        checkpoint carries CLIP + the teacher detector (~312 MB instead of a few MB)
        and the EMA update loops over ~150M frozen teacher parameters every step.
        EMA only reads its own state_dict keys, so removing the teachers is safe.
        """
        result = super()._setup_train(*args, **kwargs)
        ema = getattr(self, "ema", None)
        ema_model = getattr(ema, "ema", None) if ema is not None else None
        if ema_model is not None:
            removed = [n for n in ("teacher_detector", "vlm_teacher") if hasattr(ema_model, n)]
            for n in removed:
                delattr(ema_model, n)
            if removed:
                print(f"[qat] removed {removed} from the EMA copy (not saved in checkpoints)")
        wrapper = getattr(getattr(self, "model", None), "loss", None)
        if isinstance(wrapper, _LossWithKD):
            wrapper.steps_per_epoch = len(self.train_loader)
        return result

    def save_model(self):
        """Store materialized fake-quant weights and skip a second quantization at inference."""
        ema_model = getattr(getattr(self, "ema", None), "ema", None)
        saved = []
        if ema_model is not None:
            with torch.no_grad():
                for module in ema_model.modules():
                    if isinstance(module, _ConvWithFakeQuantWeight):
                        weight = module.original_conv.weight
                        saved.append((module, weight.detach().clone(),
                                      getattr(module, "_quantized_checkpoint", False)))
                        learned_scale = getattr(module, "scale", None)
                        weight.copy_(quantize_weights_to_4bit(
                            weight.float(), module.grid_shift.float(), module.bits,
                            getattr(module, "ste", "correct"),
                            scale=(learned_scale.detach().float()
                                   if learned_scale is not None else None)).to(weight.dtype))
                        module._quantized_checkpoint = True
        try:
            return super().save_model()
        finally:
            with torch.no_grad():
                for module, original, was_quantized_checkpoint in saved:
                    weight = module.original_conv.weight
                    weight.copy_(original)
                    module._quantized_checkpoint = was_quantized_checkpoint

    def build_optimizer(self, model, *args, **kwargs):
        """Move the learnable loss weights into their own group with weight_decay = 0."""
        optimizer = super().build_optimizer(model, *args, **kwargs)
        loss_weights = getattr(model, "kd_loss_weights", None)
        if loss_weights is not None:
            ids = {id(p) for p in loss_weights.parameters()}
            for group in optimizer.param_groups:
                group["params"] = [p for p in group["params"] if id(p) not in ids]
            optimizer.add_param_group({"params": list(loss_weights.parameters()),
                                       "weight_decay": 0.0,
                                       **({"lr": self._lw_lr} if getattr(self, "_lw_lr", None) else {})})
            print(f"[qat] loss weights in their own optimizer group "
                  f"({sum(p.numel() for p in loss_weights.parameters())} params, weight_decay=0)")
        scale_params = [m.scale for m in model.modules()
                        if isinstance(m, _ConvWithFakeQuantWeight)
                        and getattr(m, "scale", None) is not None]
        if scale_params:
            ids = {id(p) for p in scale_params}
            for group in optimizer.param_groups:
                group["params"] = [p for p in group["params"] if id(p) not in ids]
            optimizer.add_param_group({"params": scale_params, "weight_decay": 0.0})
            print(f"[qat] LSQ scales in their own optimizer group "
                  f"({sum(p.numel() for p in scale_params)} params, weight_decay=0)")
        return optimizer


def main():
    parser = argparse.ArgumentParser(
        description="Phase-2 W4A32 QAT + gated two-teacher KD, engine v18")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--teacher", default=None, help="FP32 teacher weights (default: --model)")
    parser.add_argument("--data", default="coco_smoke.yaml")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default="SMOKE_qat")
    parser.add_argument("--head-kd-weight", type=float, default=1.0)
    parser.add_argument("--vlm-kd-weight", type=float, default=1.0)
    parser.add_argument("--vlm", choices=["none", "clip", "gdino"], default="none",
                        help="teacher 2: none | clip (online CLIP) | gdino (cached Grounding DINO)")
    parser.add_argument("--gdino-cache", default="gdino_cache_train.npz",
                        help="npz produced by gdino_precache.py; required for --vlm gdino")
    parser.add_argument("--vlm-model", default="ViT-B-16")
    parser.add_argument("--vlm-pretrained", default="openai")
    parser.add_argument("--mu-init", type=float, default=0.0)
    parser.add_argument("--mu-learnable", choices=["on", "off"], default="off",
                        help="off by default in v17: with a correct STE mu gets zero gradient")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--bits", type=int, default=4)
    # v17
    parser.add_argument("--ste", choices=["correct", "legacy"], default="correct",
                        help="legacy = v15 rounding expression (reproduces old ledger rows)")
    parser.add_argument("--head-kd", choices=["binary", "softmax"], default="binary")
    parser.add_argument("--head-kd-anchor-reduce", choices=["mean", "sum"], default="mean")
    parser.add_argument("--gate", choices=["normalized", "legacy"], default="normalized")
    parser.add_argument("--learnable-weights", choices=["off", "shared", "per_teacher"],
                        default="off")
    parser.add_argument("--lw-clamp", type=float, default=3.0)
    parser.add_argument("--workers", type=int, default=4,
                        help="dataloader workers (fewer = less system RAM)")
    parser.add_argument("--resume", default="",
                        help="path to last.pt of an interrupted run (pass the same flags as the original run)")
    parser.add_argument("--optimizer", default=None,
                        help="e.g. SGD; default = Ultralytics auto (picks MuSGD on long runs)")
    parser.add_argument("--lr0", type=float, default=None, help="initial learning rate")
    parser.add_argument("--warmup-epochs", type=float, default=None)
    parser.add_argument("--lw-lr", type=float, default=None,
                        help="own learning rate for the learnable loss weights (default: same as lr0)")
    parser.add_argument("--kd-mask", choices=["none", "foreground", "correct"], default="none",
                        help="which anchors the head KD uses (none = all anchors, as before)")
    parser.add_argument("--kd-direction", choices=["forward", "reverse"], default="forward",
                        help="forward = KL(teacher||student); reverse = KL(student||teacher)")
    parser.add_argument("--kd-correct-thr", type=float, default=0.25,
                        help="teacher probability needed for an anchor to count as correct")
    # v19
    parser.add_argument("--kd-temperature", type=float, default=2.0,
                        help="KD temperature (v17/v18 hard-coded 2.0; T^2 correction retained)")
    parser.add_argument("--kd-box-weight", type=float, default=0.0,
                        help="LD-lite: GIoU teacher-vs-student decoded boxes on foreground anchors")
    parser.add_argument("--scale-learnable", choices=["off", "lsq"], default="off",
                        help="lsq = per-channel quantizer step size as a learnable parameter")
    parser.add_argument("--kd-warmup-epochs", type=float, default=0.0,
                        help="linear ramp of all KD terms over this many epochs (0 = off)")
    parser.add_argument("--amp", choices=["on", "off"], default="on",
                        help="off = pure fp32 (diagnostic); on = mixed precision "
                             "(same regime as the v17-era ledger rows)")
    # v20 — reliability-weighted KD (frozen offline map; no learnable weights)
    parser.add_argument("--kd-reliability", choices=["on", "off"], default="off",
                        help="weight KD terms by the offline-fitted teacher reliability map")
    parser.add_argument("--kd-reliability-map", default="",
                        help="npz from fit_kd_reliability.py (xs/ys knots); required when on")
    parser.add_argument("--kd-reliability-thr", type=float, default=0.5,
                        help="gate threshold: follow the teacher ONLY where the map "
                             "gives P(right) >= this (0.5 = more likely right than wrong)")
    # v22 — surgical self-KD at quantization-critical layers (v22_design.md, frozen)
    parser.add_argument("--self-kd", choices=["on", "off"], default="off",
                        help="v22: normalized feature matching vs a frozen FP32 twin, "
                             "ONLY at the damage-map layers")
    parser.add_argument("--self-kd-teacher", default="",
                        help="FP32 twin best.pt (fixed artifact; e10lr4_G_s1)")
    parser.add_argument("--self-kd-weight", type=float, default=0.1,
                        help="lambda_self (frozen 0.1)")
    parser.add_argument("--self-kd-layers", default="damage",
                        help="'damage' = the frozen drop>=0.010 list, or comma names")
    parser.add_argument("--safety-layers", default="",
                        help="'damage' = the same 10 layers at --safety-bits (v22-B arm)")
    parser.add_argument("--safety-bits", type=int, default=8)
    args = parser.parse_args()

    vlm_names = None
    if args.vlm == "clip":
        import yaml
        with open(args.data) as yaml_file:
            names = yaml.safe_load(yaml_file).get("names")
        vlm_names = list(names.values()) if isinstance(names, dict) else list(names or [])

    print(f"[qat] CONFIG engine={ENGINE_VERSION} name={args.name} seed={args.seed} "
          f"ste={args.ste} mu_learnable={args.mu_learnable} vlm={args.vlm} "
          f"head_kd={args.head_kd}/{args.head_kd_anchor_reduce} gate={args.gate} "
          f"learnable_weights={args.learnable_weights} lw_clamp={args.lw_clamp} "
          f"head_kd_weight={args.head_kd_weight} vlm_kd_weight={args.vlm_kd_weight} "
          f"kd_T={args.kd_temperature} kd_box={args.kd_box_weight} "
          f"scale_learnable={args.scale_learnable} kd_warmup={args.kd_warmup_epochs} "
          f"amp={args.amp} kd_rel={args.kd_reliability} "
          f"kd_rel_thr={args.kd_reliability_thr} "
          f"kd_rel_map={(args.kd_reliability_map.replace(chr(92), '/').rsplit('/', 1)[-1]) if args.kd_reliability_map else '-'} "
          f"self_kd={args.self_kd} skd_w={args.self_kd_weight} "
          f"skd_T={(args.self_kd_teacher.replace(chr(92), '/').rsplit('/', 1)[-1]) if args.self_kd_teacher else '-'} "
          f"safety={(args.safety_layers or '-')}/{args.safety_bits}",
          flush=True)

    overrides = dict(
        model=args.model, data=args.data, epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, device=args.device, project=args.project, name=args.name,
        seed=args.seed, fraction=args.fraction, workers=args.workers,
        resume=args.resume if args.resume else False,
        plots=False, patience=args.patience, verbose=False,
        amp=args.amp == "on",
    )
    for _key, _value in (("optimizer", args.optimizer), ("lr0", args.lr0),
                         ("warmup_epochs", args.warmup_epochs)):
        if _value is not None:
            overrides[_key] = _value
    print(f"[qat] OPTIM optimizer={overrides.get('optimizer', 'auto')} "
          f"lr0={overrides.get('lr0', 'default')} "
          f"warmup_epochs={overrides.get('warmup_epochs', 'default')}", flush=True)
    trainer = TwoTeacherQuantTrainer(
        teacher_weights=args.teacher or args.model,
        head_kd_weight=args.head_kd_weight, vlm_kd_weight=args.vlm_kd_weight,
        vlm=args.vlm, vlm_names=vlm_names,
        vlm_model=args.vlm_model, vlm_pretrained=args.vlm_pretrained,
        mu_init=args.mu_init, mu_learnable=args.mu_learnable == "on",
        bits=args.bits, ste=args.ste,
        head_kd=args.head_kd, anchor_reduce=args.head_kd_anchor_reduce, gate=args.gate,
        learnable_weights=args.learnable_weights, lw_clamp=args.lw_clamp,
        gdino_cache=args.gdino_cache,
        kd_temperature=args.kd_temperature, box_kd_weight=args.kd_box_weight,
        scale_learnable=args.scale_learnable, kd_warmup_epochs=args.kd_warmup_epochs,
        kd_reliability=args.kd_reliability,
        kd_reliability_map=args.kd_reliability_map,
        kd_reliability_thr=args.kd_reliability_thr,
        self_kd=args.self_kd, self_kd_teacher=args.self_kd_teacher,
        self_kd_weight=args.self_kd_weight, self_kd_layers=args.self_kd_layers,
        safety_layers=args.safety_layers, safety_bits=args.safety_bits,
        overrides=overrides,
    )
    trainer._lw_lr = args.lw_lr
    print(f"[qat] loss-weight lr = {args.lw_lr if args.lw_lr else 'same as lr0'}", flush=True)
    KD_OPTIONS.update(mask=args.kd_mask, direction=args.kd_direction, thr=args.kd_correct_thr)
    print(f"[qat] HEAD-KD mask={args.kd_mask} direction={args.kd_direction} thr={args.kd_correct_thr}", flush=True)
    trainer.train()

    grid_shifts = [t for n, t in trainer.model.named_parameters() if n.endswith(".grid_shift")]
    grid_shifts += [t for n, t in trainer.model.named_buffers() if n.endswith(".grid_shift")]
    n_grid_shift = sum(t.numel() for t in grid_shifts)
    n_learnable = sum(t.numel() for t in grid_shifts if t.requires_grad)
    max_abs_mu = max((float(t.detach().abs().max()) for t in grid_shifts), default=0.0)
    scale_params = [t for n, t in trainer.model.named_parameters() if n.endswith(".scale")]
    n_scale = sum(t.numel() for t in scale_params)
    n_scale_learn = sum(t.numel() for t in scale_params if t.requires_grad)
    drifts = []
    for module in trainer.model.modules():
        if isinstance(module, _ConvWithFakeQuantWeight) and getattr(module, "scale", None) is not None:
            s0 = module.scale_init.clamp_min(EPS)
            drifts.append(float(((module.scale.detach() - s0).abs() / s0).mean()))
    mean_drift = sum(drifts) / len(drifts) if drifts else 0.0
    print(f"\n[qat] DONE {args.name} ({ENGINE_VERSION}): grid-shift (mu) params = {n_grid_shift} "
          f"(learnable = {n_learnable}, max |mu| after training = {max_abs_mu:.4g}) | "
          f"scale params = {n_scale} (learnable = {n_scale_learn}, "
          f"mean |ds|/s0 = {mean_drift:.4g})")
    loss_weights = getattr(trainer.model, "kd_loss_weights", None)
    if loss_weights is not None:
        learned = {k: (f"raw={float(p.detach()):+.6f}",
                       f"weight={float(torch.exp(p.detach().clamp(-loss_weights.clamp, loss_weights.clamp))):.6f}")
                   for k, p in loss_weights.named_parameters()}
        print(f"[qat] learned loss weights: {learned}")
    if args.name.startswith("SMOKE"):
        print("[qat] SMOKE RUN: numbers are pipeline proof only — DISCARD, never report.")


if __name__ == "__main__":
    main()
