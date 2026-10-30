import re, sys
p = sys.argv[1] if len(sys.argv) > 1 else "phase1/w4a32_quant.py"
s = open(p).read()
if "def mse_scale(" in s:
    print("already patched"); sys.exit(0)

def sub_once(pattern, repl, s, flags=re.M):
    new, n = re.subn(pattern, lambda m: m.expand(repl), s, count=1, flags=flags)
    assert n == 1, f"anchor not found: {pattern[:70]}"
    return new

s = sub_once(r"^def qdq_weight\(w: torch\.Tensor, bits: int = 4\):",
r'''def mse_scale(flat, scale_max, lowest, highest, n_grid=71, low=0.3):
    """Per-channel scale that minimises the mean squared quantization error.

    Tries scale_max * f for f in [low, 1.0] (f = 1.0 is the max|w|/7 baseline, so the
    result is never worse than it on weight MSE) and keeps the best f per channel.
    Smaller f = shorter 'ruler': less rounding error for most weights, a few outliers clipped.
    """
    best_scale = scale_max.clone()
    best_err = torch.full_like(scale_max, float("inf"))
    for f in torch.linspace(low, 1.0, n_grid).tolist():
        s = (scale_max * f).clamp_min(EPS)
        q = torch.round(flat / s).clamp(lowest, highest) * s
        err = ((flat - q) ** 2).mean(dim=1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, s, best_scale)
    return best_scale


def qdq_weight(w: torch.Tensor, bits: int = 4, scale_mode: str = "max"):''', s)
s = sub_once(r"^([ \t]*)scale = \(amax / highest\)\.clamp_min\(EPS\)([^\n]*)\n",
r'''\1scale = (amax / highest).clamp_min(EPS)\2
\1if scale_mode == "mse":
\1    scale = mse_scale(flat, scale, lowest, highest)
''', s)
s = sub_once(r"qdq_weight\(module\.weight, bits=args\.bits\)", r"qdq_weight(module.weight, bits=args.bits, scale_mode=args.scale)", s)
s = sub_once(r'^([ \t]*)ap\.add_argument\("--out",',
r'''\1ap.add_argument("--scale", choices=["max", "mse"], default="max",
\1                help="max = max|w|/7 per channel (pilot); mse = per-channel MSE-optimal scale")
\1ap.add_argument("--out",''', s)
s = sub_once(r'^([ \t]*)"scheme": args\.scheme,', r'''\1"scheme": args.scheme,
\1"scale": args.scale,''', s)
s = sub_once(r'with_suffix\(f"\.w\{args\.bits\}a32_\{args\.scheme\}\.pt"\)', r'with_suffix(f".w{args.bits}a32_{args.scheme}_{args.scale}.pt")', s)
open(p, "w").write(s)
print("patched OK")
