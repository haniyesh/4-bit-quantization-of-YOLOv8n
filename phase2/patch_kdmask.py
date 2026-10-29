import re, sys
p = sys.argv[1] if len(sys.argv) > 1 else "qat_engine_v17.py"
s = open(p).read()
if "def kd_anchor_mask(" in s:
    print("already patched"); sys.exit(0)

def sub_once(pattern, repl, s, flags=re.M):
    new, n = re.subn(pattern, lambda m: m.expand(repl), s, count=1, flags=flags)
    assert n == 1, f"anchor not found: {pattern[:70]}"
    return new

helpers = r'''# --- v17b: anchor mask + KL direction for the head KD -----------------------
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


'''
s = sub_once(r"^(def binary_head_distillation_loss\()", helpers + r"\1", s)
s = sub_once(r'(def binary_head_distillation_loss\(student_preds, teacher_preds, n_classes=80,\s*\n\s*temperature=2\.0, anchor_reduce="mean")\)',
             r"\1, batch=None)", s)
s = sub_once(r'^([ \t]*)t = log_t\.exp\(\)\n[^\n]*\n[^\n]*\n[ \t]*kl = kl\.mean\(dim=1\) if anchor_reduce == "mean" else kl\.sum\(dim=1\)\n',
r'''\1if KD_OPTIONS["direction"] == "reverse":   # KL(student || teacher), mode-seeking
\1    s_prob = log_s.exp()
\1    kl = s_prob * (log_s - log_t) + (1.0 - s_prob) * (log_1ms - log_1mt)
\1else:                                      # KL(teacher || student), mass-covering
\1    t = log_t.exp()
\1    kl = t * (log_t - log_s) + (1.0 - t) * (log_1mt - log_1ms)   # (B, C, A)
\1kl = kl.sum(dim=1)                          # over classes -> (B, A)
\1mask = None
\1if KD_OPTIONS["mask"] != "none" and batch is not None:
\1    mask = kd_anchor_mask(teacher_scores, batch, KD_OPTIONS["mask"], KD_OPTIONS["thr"])
\1if mask is not None:
\1    m = mask.float()
\1    kl = (kl * m).sum(dim=1) * (kl.shape[0] / m.sum().clamp_min(1.0))
\1else:
\1    kl = kl.mean(dim=1) if anchor_reduce == "mean" else kl.sum(dim=1)
''', s)
s = sub_once(r"def _head_kl\(self, student_heads, teacher_heads\):", r"def _head_kl(self, student_heads, teacher_heads, batch=None):", s)
s = sub_once(r"self\.temperature, self\.anchor_reduce\)", r"self.temperature, self.anchor_reduce, batch=batch)", s)
s = sub_once(r"head_kl = self\._head_kl\(student_heads, teacher_heads\)", r"head_kl = self._head_kl(student_heads, teacher_heads, batch)", s)
s = sub_once(r"^([ \t]*)args = parser\.parse_args\(\)",
r'''\1parser.add_argument("--kd-mask", choices=["none", "foreground", "correct"], default="none",
\1                    help="which anchors the head KD uses (none = all anchors, as before)")
\1parser.add_argument("--kd-direction", choices=["forward", "reverse"], default="forward",
\1                    help="forward = KL(teacher||student); reverse = KL(student||teacher)")
\1parser.add_argument("--kd-correct-thr", type=float, default=0.25,
\1                    help="teacher probability needed for an anchor to count as correct")
\1args = parser.parse_args()''', s)
s = sub_once(r"^([ \t]*)trainer\.train\(\)",
r'''\1KD_OPTIONS.update(mask=args.kd_mask, direction=args.kd_direction, thr=args.kd_correct_thr)
\1print(f"[qat] HEAD-KD mask={args.kd_mask} direction={args.kd_direction} thr={args.kd_correct_thr}", flush=True)
\1trainer.train()''', s)

open(p, "w").write(s)
print("patched OK")
