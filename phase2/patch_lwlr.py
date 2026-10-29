import re, sys
p = sys.argv[1] if len(sys.argv) > 1 else "qat_engine_v17.py"
s = open(p).read()
if '"--lw-lr"' in s:
    print("already patched"); sys.exit(0)
old = '"weight_decay": 0.0})'
assert s.count(old) == 1, "anchor 1 not found"
s = s.replace(old, '"weight_decay": 0.0,\n'
              '                                       **({"lr": self._lw_lr} if getattr(self, "_lw_lr", None) else {})})')
m = re.search(r"^([ \t]*)args = parser\.parse_args\(\)", s, re.M)
assert m, "anchor 2 not found"
i = m.group(1)
s = s[:m.start()] + (
    f'{i}parser.add_argument("--lw-lr", type=float, default=None,\n'
    f'{i}                    help="own learning rate for the learnable loss weights (default: same as lr0)")\n') + s[m.start():]
m = re.search(r"^([ \t]*)trainer\.train\(\)", s, re.M)
assert m, "anchor 3 not found"
i = m.group(1)
s = s[:m.start()] + (
    f'{i}trainer._lw_lr = args.lw_lr\n'
    f'{i}print(f"[qat] loss-weight lr = {{args.lw_lr if args.lw_lr else \'same as lr0\'}}", flush=True)\n') + s[m.start():]
open(p, "w").write(s)
print("patched OK")
