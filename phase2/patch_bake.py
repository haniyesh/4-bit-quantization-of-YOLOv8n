import re, sys
p = sys.argv[1] if len(sys.argv) > 1 else "qat_engine_v17.py"
s = open(p).read()
if "def save_model(self" in s:
    print("already patched"); sys.exit(0)
m = re.search(r"^([ \t]*)def build_optimizer\(self, model, \*args, \*\*kwargs\):", s, re.M)
assert m, "anchor not found"
i = m.group(1)
method = f'''{i}def save_model(self):
{i}    """Save the already-quantized 4-bit weights (fp16 checkpoints would otherwise
{i}    flip latent weights near rounding boundaries). Training weights are restored
{i}    right after saving, so training itself is unchanged."""
{i}    ema_model = getattr(getattr(self, "ema", None), "ema", None)
{i}    saved = []
{i}    if ema_model is not None:
{i}        with torch.no_grad():
{i}            for module in ema_model.modules():
{i}                if isinstance(module, _ConvWithFakeQuantWeight):
{i}                    weight = module.original_conv.weight
{i}                    saved.append((weight, weight.detach().clone()))
{i}                    weight.copy_(quantize_weights_to_4bit(
{i}                        weight.float(), module.grid_shift.float(), module.bits,
{i}                        getattr(module, "ste", "correct")).to(weight.dtype))
{i}    try:
{i}        return super().save_model()
{i}    finally:
{i}        with torch.no_grad():
{i}            for weight, original in saved:
{i}                weight.copy_(original)

'''
s = s[:m.start()] + method + s[m.start():]
open(p, "w").write(s)
print("patched OK")
