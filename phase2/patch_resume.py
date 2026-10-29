import re, sys
p = sys.argv[1] if len(sys.argv) > 1 else "qat_engine_v17.py"
s = open(p).read()
if "_strip_teachers_from_ema" in s:
    print("already patched"); sys.exit(0)

def sub_once(pattern, repl, s, flags=re.M):
    new, n = re.subn(pattern, repl, s, count=1, flags=flags)
    assert n == 1, f"anchor not found: {pattern[:60]}"
    return new

s = sub_once(r"^class TwoTeacherQuantTrainer\(DetectionTrainer\):",
'''def _strip_teachers_from_ema(trainer):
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


class TwoTeacherQuantTrainer(DetectionTrainer):''', s)

s = sub_once(r"^([ \t]*)def get_model\(self, cfg=None, weights=None, verbose=True\):\n([ \t]*)model = super\(\)\.get_model\(cfg, weights, verbose\)",
r'''\1def get_model(self, cfg=None, weights=None, verbose=True):
\2"""Resume-safe: a v17 checkpoint holds WRAPPED convs (original_conv.*) that the
\2plain Ultralytics loader would silently skip. Build + wrap first, then load."""
\2resumed_state = None
\2if weights is not None and hasattr(weights, "state_dict"):
\2    state = weights.float().state_dict()
\2    if any(".original_conv." in k for k in state):
\2        resumed_state, weights = state, None
\2model = self._build_model(cfg, weights, verbose)
\2if resumed_state is not None:
\2    own = model.state_dict()
\2    loadable = {k: v for k, v in resumed_state.items()
\2                if k in own and own[k].shape == v.shape}
\2    model.load_state_dict(loadable, strict=False)
\2    missing = [k for k in own if k not in loadable
\2               and not k.startswith(("teacher_detector.", "vlm_teacher."))]
\2    print(f"[qat] RESUME: loaded {len(loadable)} tensors from checkpoint; "
\2          f"missing student tensors = {len(missing)} {missing[:5]}")
\2    if missing:
\2        raise RuntimeError("resume would start from a partly untrained model; aborting")
\2return model

\1def _build_model(self, cfg=None, weights=None, verbose=True):
\2model = super().get_model(cfg, weights, verbose)''', s)

s = sub_once(r"^([ \t]*)def _setup_train\(self, \*args, \*\*kwargs\):",
r'''\1def resume_training(self, ckpt):
\1    """The saved EMA has no teachers; strip them before its state is restored."""
\1    _strip_teachers_from_ema(self)
\1    return super().resume_training(ckpt)

\1def _setup_train(self, *args, **kwargs):''', s)

s = sub_once(r'^([ \t]*)parser\.add_argument\("--lw-clamp", type=float, default=3\.0\)',
r'''\1parser.add_argument("--lw-clamp", type=float, default=3.0)
\1parser.add_argument("--workers", type=int, default=4,
\1                    help="dataloader workers (fewer = less system RAM)")
\1parser.add_argument("--resume", default="",
\1                    help="path to last.pt of an interrupted run (pass the same flags as the original run)")''', s)
s = sub_once(r"^([ \t]*)seed=args\.seed, fraction=args\.fraction,",
r'''\1seed=args.seed, fraction=args.fraction, workers=args.workers,
\1resume=args.resume if args.resume else False,''', s)

open(p, "w").write(s)
print("patched OK")
