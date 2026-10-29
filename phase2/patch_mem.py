import re, sys
p = sys.argv[1] if len(sys.argv) > 1 else "qat_engine_v17.py"
s = open(p).read()
if "text tower freed" in s:
    print("already patched"); sys.exit(0)
pat = r'^([ \t]*)self\.register_buffer\("text_features", text_features\.float\(\)\)\n'
m = re.search(pat, s, re.M)
assert m, "anchor not found"
ind = m.group(1)
add = (f"{ind}# Memory: the 80 text features are now cached, so the text tower (~63M params,\n"
       f"{ind}# ~250 MB) is never used again. Free it; encode_image needs only .visual.\n"
       f"{ind}for _attr in (\"transformer\", \"token_embedding\", \"ln_final\", \"text_projection\",\n"
       f"{ind}              \"positional_embedding\", \"attn_mask\", \"text\"):\n"
       f"{ind}    if hasattr(clip_model, _attr):\n"
       f"{ind}        delattr(clip_model, _attr)\n"
       f"{ind}print(\"[qat] CLIP text tower freed after caching prompts (memory)\")\n")
s = s[:m.end()] + add + s[m.end():]
open(p, "w").write(s)
print("patched OK")
