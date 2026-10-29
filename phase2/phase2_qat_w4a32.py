#!/usr/bin/env python3
"""Phase-2 QAT engine v3 (ultralytics 8.4.183-compatible, readable names).

What it trains: a W4A32 fake-quant student (4-bit weights, FP32 activations)
with two frozen teachers and a correctness gate:
  Teacher 1 (head teacher)  = FP32 copy of the same detector architecture.
                              Gives per-grid-cell 80-class scores, so the KL
                              distillation loss can sit on the Detect heads.
  Teacher 2 (VLM teacher)   = frozen CLIP ViT-B/16 (dual-encoder vision-language
                              model), zero-shot over the 80 COCO class names.
                              Gives one 80-class distribution per whole image.
  Gate (the user's design)  = per image, each teacher's probability of the
                              ground-truth class; the teacher that trusted the
                              truth more gets the larger weight on that image.

--vlm none (default) reproduces engine v1 exactly: one teacher, scalar head KL.

8.4.183 integration notes (why hooks, not a criterion override):
  * The trainer computes the loss by calling the MODEL: self.model(batch) ->
    BaseModel.loss -> model.criterion. trainer.criterion is never called, so
    KD is injected by wrapping model.loss: the student's train-mode head
    output arrives via a forward hook on the Detect head, and the teacher
    outputs are computed inside the wrapper from batch["img"].
  * Hooks check module.training, so EMA copies and the validator (eval mode)
    never trigger teacher runs or KD terms.
  * The hook and the loss wrapper are module-level classes (picklable): the
    end-of-epoch checkpoint must survive torch.save with hooks attached.
  * The teacher is forced back to eval around every use, because the trainer's
    model.train() would otherwise flip it into train mode (and a train-mode
    checkpoint model crashes inside v8DetectionLoss with dict args).

Honesty labels:
  * Runs launched with --name SMOKE_* are pipeline proofs only: 200-image
    slice of val2017, 1 epoch; their numbers are DISCARDED, never reported.
  * Real Phase-2 runs = 3 seeds, train-subset decision recorded per run.
  * VLM instance = CLIP ViT-B/16 via open-clip-torch; stated as such in the paper.
  * Scheme parity with Phase 1: per-output-channel symmetric 4-bit, stem conv
    (model.0) and Detect cv2 heads kept FP32, 44 convs wrapped on v8n/v8s.
"""
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import BaseModel as _NNBaseModel


def quantize_weights_to_4bit(weights, grid_shift, bits=4):
    """Round weights to 4-bit levels, with a gradient that ignores the rounding.

    scale = max|w| per output channel / 7  (7 = largest signed 4-bit level).
    scaled = w / scale + grid_shift        (grid_shift = mu of SQAKD Eq.3, learnable).
    Forward value  = round(scaled)         (true 4-bit damage).
    Backward value = gradient of scaled    (straight-through: round looks like identity).
    Return to original units: (rounded - grid_shift) * scale.
    """
    qmax = 2 ** (bits - 1) - 1
    scale = (weights.abs().amax(dim=(1, 2, 3), keepdim=True) / qmax).clamp_min(1e-8)
    scaled = weights / scale + grid_shift
    rounded_with_ste = torch.round(scaled) + (scaled - torch.round(scaled)).detach()
    return (rounded_with_ste - grid_shift) * scale


def head_class_tensors(preds, n_classes):
    """Per-scale (B, n_classes, H*W) class logits from train-mode head outputs.

    Accepts the 8.4 train output dict (uses preds['feats']) or a plain list of
    per-scale tensors (older API), so the science functions stay version-safe.
    """
    scales = preds["feats"] if isinstance(preds, dict) else preds
    return [s[:, -n_classes:].flatten(2) for s in scales]


def class_head_distillation_loss(student_preds, teacher_preds,
                                 n_classes=80, temperature=2.0, reduction="batchmean"):
    """KL(teacher || student) on the Detect-head class scores, averaged over scales.

    temperature softens both sides; the temperature^2 factor keeps the loss
    scale stable. reduction='batchmean' -> scalar; 'perimage' -> (B,) vector
    used by the gated path.
    """
    student_scales = head_class_tensors(student_preds, n_classes)
    teacher_scales = head_class_tensors(teacher_preds, n_classes)
    per_image_kl = None
    for student_scores, teacher_scores in zip(student_scales, teacher_scales):
        student_log_probs = torch.log_softmax(student_scores / temperature, dim=1)
        teacher_probs = torch.softmax(teacher_scores / temperature, dim=1)
        scale_kl = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=(1, 2))
        per_image_kl = scale_kl if per_image_kl is None else per_image_kl + scale_kl
    per_image_kl = per_image_kl * (temperature * temperature) / len(student_scales)
    return per_image_kl.mean() if reduction == "batchmean" else per_image_kl


def student_image_class_distribution(student_preds, n_classes=80, temperature=2.0):
    """One 80-class distribution per image: best score per class over cells and scales."""
    best_score_per_class = None
    for scores in head_class_tensors(student_preds, n_classes):
        per_class = scores.amax(dim=2)
        best_score_per_class = per_class if best_score_per_class is None \
            else torch.maximum(best_score_per_class, per_class)
    return torch.softmax(best_score_per_class / temperature, dim=1)


def teacher_probs_on_true_classes(teacher_preds, vlm_class_dist, batch, n_classes=80):
    """How much each teacher believed the ground-truth classes, per image.

    Head teacher: mean over scales of the max-over-cells softmax prob (T=1).
    VLM teacher:  its image-level probability of the same classes.
    Returns (prob_true_head_teacher, prob_true_vlm, has_objects).
    """
    true_classes = batch["cls"].long().view(-1)
    image_of_box = batch["batch_idx"].long().view(-1)
    batch_size = vlm_class_dist.shape[0]
    device = vlm_class_dist.device
    prob_true_head_teacher = torch.zeros(batch_size, device=device)
    prob_true_vlm = torch.zeros(batch_size, device=device)
    has_objects = torch.zeros(batch_size, device=device)
    with torch.no_grad():
        mean_scale_probs = None
        for scores in head_class_tensors(teacher_preds, n_classes):
            scale_probs = torch.softmax(scores, dim=1).amax(dim=2)
            mean_scale_probs = scale_probs if mean_scale_probs is None \
                else mean_scale_probs + scale_probs
        mean_scale_probs = mean_scale_probs / len(head_class_tensors(teacher_preds, n_classes))
        for image_index in range(batch_size):
            classes_here = true_classes[image_of_box == image_index]
            if classes_here.numel() == 0:
                continue
            prob_true_head_teacher[image_index] = mean_scale_probs[image_index][classes_here].mean()
            prob_true_vlm[image_index] = vlm_class_dist[image_index][classes_here].mean()
            has_objects[image_index] = 1.0
    return prob_true_head_teacher, prob_true_vlm, has_objects


def teacher_weights_by_correctness(prob_true_head_teacher, prob_true_vlm, eps=1e-8):
    """Split weight 1 between teachers by who trusted the truth more on this image."""
    weight_head_teacher = prob_true_head_teacher / (prob_true_head_teacher + prob_true_vlm + eps)
    return weight_head_teacher, 1.0 - weight_head_teacher


def image_level_distillation_loss(student_dist, teacher_dist, reduction="batchmean"):
    """KL(VLM || student) on whole-image 80-class distributions."""
    student_log_probs = torch.log(student_dist.clamp_min(1e-8))
    per_image_kl = F.kl_div(student_log_probs, teacher_dist, reduction="none").sum(dim=1)
    return per_image_kl.mean() if reduction == "batchmean" else per_image_kl


class _ConvWithFakeQuantWeight(nn.Module):
    """Hold one original Conv2d; quantize its weight to 4 bit before every use."""

    def __init__(self, original_conv, bits=4, mu_init=0.0):
        super().__init__()
        self.original_conv = original_conv
        self.bits = bits
        # one learnable grid shift per output channel (mu of SQAKD Eq.3)
        self.grid_shift = nn.Parameter(
            torch.full((original_conv.weight.shape[0], 1, 1, 1), float(mu_init)))

    def forward(self, input_tensor):
        quantized_weight = quantize_weights_to_4bit(
            self.original_conv.weight, self.grid_shift, self.bits)
        return F.conv2d(input_tensor, quantized_weight, self.original_conv.bias,
                        self.original_conv.stride, self.original_conv.padding,
                        self.original_conv.dilation, self.original_conv.groups)


def wrap_convs_with_fake_quant(model, bits=4, mu_init=0.0):
    """Wrap the pilot's 44 conv layers; stem (model.0) + Detect cv2 stay FP32."""
    n_wrapped = 0
    for name, module in list(model.named_modules()):
        if type(module).__name__ != "Conv":
            continue
        if name == "model.0" or name.startswith("model.22.cv2"):
            continue
        if isinstance(getattr(module, "conv", None), nn.Conv2d):
            module.conv = _ConvWithFakeQuantWeight(module.conv, bits, mu_init)
            n_wrapped += 1
    print(f"[qat] wrapped {n_wrapped} conv layers (stem + Detect cv2 kept FP32, pilot scheme)")
    return n_wrapped


class _FrozenClipTeacher(nn.Module):
    """Frozen CLIP ViT-B/16, zero-shot over COCO class prompts -> (B, n_classes)."""

    def __init__(self, class_names, model_name="ViT-B-16", pretrained="openai", temperature=2.0):
        super().__init__()
        import open_clip
        if not class_names:
            raise ValueError("VLM teacher needs class names (check --data yaml 'names')")
        clip_model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained)
        tokenizer = open_clip.get_tokenizer(model_name)
        clip_model.eval()
        for param in clip_model.parameters():
            param.requires_grad_(False)
        self.clip_model = clip_model
        self.temperature = temperature
        self.register_buffer("clip_mean", torch.tensor(preprocess.mean).view(1, 3, 1, 1))
        self.register_buffer("clip_std", torch.tensor(preprocess.std).view(1, 3, 1, 1))
        with torch.no_grad():
            prompts = tokenizer([f"a photo of a {name}." for name in class_names])
            text_features = clip_model.encode_text(prompts)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        self.register_buffer("text_features", text_features.float())
        print(f"[qat] VLM teacher ready: {model_name}/{pretrained}, {len(class_names)} prompts")

    def forward(self, images):
        with torch.no_grad():
            resized = F.interpolate(images, size=(224, 224), mode="bilinear", align_corners=False)
            normalized = (resized - self.clip_mean) / self.clip_std
            image_features = self.clip_model.encode_image(normalized)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            logits = (image_features.float() @ self.text_features.T
                      * self.clip_model.logit_scale.exp())
        return torch.softmax(logits / self.temperature, dim=1)


class _StudentHeadStasher:
    """Picklable forward hook: remember train-mode Detect-head outputs on the head.

    Module-level class (not a local closure) so torch.save can pickle the model
    together with its registered hooks. Eval-mode calls (EMA, validator) store
    nothing.
    """

    def __call__(self, module, inputs, output):
        if module.training:
            module._kd_student_heads = output


class _LossWithKD:
    """Picklable loss wrapper: base detection loss + gated two-teacher KD.

    Instance attributes are all pickle-safe (model reference, ints, floats and
    the unbound BaseModel.loss function), so checkpoints save and reload.
    """

    def __init__(self, model, n_classes, head_kd_weight, vlm_kd_weight):
        self.model = model
        self.n_classes = n_classes
        self.head_kd_weight = head_kd_weight
        self.vlm_kd_weight = vlm_kd_weight

    def __call__(self, batch, preds=None):
        loss, loss_items = _NNBaseModel.loss(self.model, batch, preds)
        head = self.model.model[-1]
        student_heads = getattr(head, "_kd_student_heads", None)
        if student_heads is not None and self.model.training:
            with torch.no_grad():
                teacher = self.model.teacher_detector
                teacher.train()               # train-mode head outputs for KD
                teacher_heads = teacher(batch["img"])
                teacher.eval()                # never left in train mode
                vlm_dist = self.model.vlm_teacher(batch["img"]) \
                    if hasattr(self.model, "vlm_teacher") else None
            if vlm_dist is None:
                loss = loss + self.head_kd_weight * class_head_distillation_loss(
                    student_heads, teacher_heads, n_classes=self.n_classes)
            else:
                kl_heads_per_image = class_head_distillation_loss(
                    student_heads, teacher_heads, n_classes=self.n_classes, reduction="perimage")
                prob_true_head, prob_true_vlm, has_objects = teacher_probs_on_true_classes(
                    teacher_heads, vlm_dist, batch, n_classes=self.n_classes)
                weight_head_teacher, weight_vlm = teacher_weights_by_correctness(
                    prob_true_head, prob_true_vlm)
                kl_image_per_image = image_level_distillation_loss(
                    student_image_class_distribution(student_heads, n_classes=self.n_classes),
                    vlm_dist, reduction="perimage")
                n_images_with_objects = has_objects.sum().clamp_min(1.0)
                loss = loss \
                    + self.head_kd_weight * (weight_head_teacher * kl_heads_per_image).sum() / n_images_with_objects \
                    + self.vlm_kd_weight * (weight_vlm * kl_image_per_image).sum() / n_images_with_objects
            head._kd_student_heads = None
        return loss, loss_items


class TwoTeacherQuantTrainer(DetectionTrainer):
    """Ultralytics trainer + W4A32 fake-quant student + gated two-teacher KD."""

    def __init__(self, teacher_weights=None, head_kd_weight=1.0, vlm_kd_weight=1.0,
                 vlm="none", vlm_names=None, vlm_model="ViT-B-16", vlm_pretrained="openai",
                 bits=4, mu_init=0.0, **kwargs):
        self._teacher_weights = teacher_weights
        self._head_kd_weight = head_kd_weight
        self._vlm_kd_weight = vlm_kd_weight
        self._vlm = vlm
        self._vlm_names = vlm_names
        self._vlm_model = vlm_model
        self._vlm_pretrained = vlm_pretrained
        self._bits = bits
        self._mu_init = mu_init
        super().__init__(**kwargs)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, weights, verbose)
        # v8DetectionLoss reads model.args and needs namespace attribute access
        # (.box/.cls/.dfl gains); keep it pinned to the trainer's namespace.
        model.args = self.args
        wrap_convs_with_fake_quant(model, self._bits, self._mu_init)

        teacher_detector = YOLO(self._teacher_weights).model.eval()
        teacher_detector.requires_grad_(False)
        model.teacher_detector = teacher_detector   # submodule => moves with .to()
        if self._vlm == "clip":
            model.vlm_teacher = _FrozenClipTeacher(
                self._vlm_names, self._vlm_model, self._vlm_pretrained)
        model._head_kd_weight = self._head_kd_weight
        model._vlm_kd_weight = self._vlm_kd_weight

        # Picklable hook + picklable loss wrapper: checkpoints must survive
        # torch.save, so no local closures may sit on the model.
        model.model[-1].register_forward_hook(_StudentHeadStasher())
        n_classes = int(self.data.get("nc", 80)) if isinstance(self.data, dict) else 80
        model.loss = _LossWithKD(model, n_classes, self._head_kd_weight, self._vlm_kd_weight)
        return model


def main():
    parser = argparse.ArgumentParser(
        description="Phase-2 W4A32 QAT + gated two-teacher KD (smoke or real)")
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
    parser.add_argument("--vlm", choices=["none", "clip"], default="none",
                        help="none = engine v1 (single teacher); clip = VLM teacher 2 + gate")
    parser.add_argument("--vlm-model", default="ViT-B-16")
    parser.add_argument("--vlm-pretrained", default="openai")
    parser.add_argument("--mu-init", type=float, default=0.0)
    args = parser.parse_args()

    vlm_names = None
    if args.vlm == "clip":
        import yaml
        with open(args.data) as yaml_file:
            names = yaml.safe_load(yaml_file).get("names")
        vlm_names = list(names.values()) if isinstance(names, dict) else list(names or [])

    # Ultralytics trainers take their run config as ONE overrides dict,
    # not as raw kwargs (DetectionTrainer(cfg, overrides, _callbacks)).
    overrides = dict(
        model=args.model, data=args.data, epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, device=args.device, project=args.project, name=args.name,
        plots=False, patience=1, verbose=False,
    )
    trainer = TwoTeacherQuantTrainer(
        teacher_weights=args.teacher or args.model,
        head_kd_weight=args.head_kd_weight, vlm_kd_weight=args.vlm_kd_weight,
        vlm=args.vlm, vlm_names=vlm_names,
        vlm_model=args.vlm_model, vlm_pretrained=args.vlm_pretrained,
        mu_init=args.mu_init,
        overrides=overrides,
    )
    trainer.train()
    n_grid_shift_params = sum(p.numel() for n, p in trainer.model.named_parameters()
                              if n.endswith(".grid_shift"))
    print(f"\n[qat] DONE {args.name}: learnable grid-shift (mu) params = {n_grid_shift_params}")
    if args.name.startswith("SMOKE"):
        print("[qat] SMOKE RUN: numbers are pipeline proof only — DISCARD, never report.")


if __name__ == "__main__":
    main()
