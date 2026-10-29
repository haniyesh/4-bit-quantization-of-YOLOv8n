import re, sys
p = sys.argv[1] if len(sys.argv) > 1 else "qat_engine_v17.py"
s = open(p).read()
if '"--lr0"' in s:
    print("already patched"); sys.exit(0)
m = re.search(r"^([ \t]*)args = parser\.parse_args\(\)", s, re.M)
assert m, "anchor 1 not found"
i = m.group(1)
s = s[:m.start()] + (
    f'{i}parser.add_argument("--optimizer", default=None,\n'
    f'{i}                    help="e.g. SGD; default = Ultralytics auto (picks MuSGD on long runs)")\n'
    f'{i}parser.add_argument("--lr0", type=float, default=None, help="initial learning rate")\n'
    f'{i}parser.add_argument("--warmup-epochs", type=float, default=None)\n') + s[m.start():]
m = re.search(r"^([ \t]*)trainer = TwoTeacherQuantTrainer\(", s, re.M)
assert m, "anchor 2 not found"
i = m.group(1)
s = s[:m.start()] + (
    f'{i}for _key, _value in (("optimizer", args.optimizer), ("lr0", args.lr0),\n'
    f'{i}                     ("warmup_epochs", args.warmup_epochs)):\n'
    f'{i}    if _value is not None:\n'
    f'{i}        overrides[_key] = _value\n'
    f'{i}print(f"[qat] OPTIM optimizer={{overrides.get(\'optimizer\', \'auto\')}} "\n'
    f'{i}      f"lr0={{overrides.get(\'lr0\', \'default\')}} "\n'
    f'{i}      f"warmup_epochs={{overrides.get(\'warmup_epochs\', \'default\')}}", flush=True)\n') + s[m.start():]
open(p, "w").write(s)
print("patched OK")
