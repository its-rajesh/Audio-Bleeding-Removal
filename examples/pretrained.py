"""Clean ordered close-mic recordings with a pretrained model.

    python examples/pretrained.py vocals.wav drums.wav bass.wav other.wav -o cleaned.wav
"""
import argparse
import cleanbleed as cb

p = argparse.ArgumentParser()
p.add_argument("inputs", nargs="+")
p.add_argument("--model", default="girnet")
p.add_argument("-o", "--output", default="cleaned.wav")
a = p.parse_args()

x, sr = cb.load(a.inputs if len(a.inputs) > 1 else a.inputs[0])
model = cb.from_pretrained(a.model if a.model != "girnet" or len(x) == 4 else f"girnet-{len(x)}ch")
print(model)
result = model.process(x, sr)              # CleanBleed post-filter applied by default
result.save(a.output)
cb.save(a.output.replace(".wav", "-raw.wav"), result.raw_estimate, sr)
if result.bleed_A is not None:
    print("Predicted bleed graph A[receiver, source]:\n", result.bleed_A.round(3))
