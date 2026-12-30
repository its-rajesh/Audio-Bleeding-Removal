"""Fine-tune a pretrained model on clean multitracks with simulated bleed.

    python examples/finetune.py clean_take1.wav clean_take2.wav ... --model girnet-3ch -o my-girnet.pt

Each input is one multichannel WAV of clean, ordered sources. Replace the
simulation with real (bleeding, clean) pairs when you have them.
"""
import argparse
import cleanbleed as cb

p = argparse.ArgumentParser()
p.add_argument("clean", nargs="+")
p.add_argument("--model", default="girnet-3ch")
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--device")
p.add_argument("-o", "--output", default="finetuned.pt")
a = p.parse_args()

mixtures, targets, matrices = [], [], []
for i, path in enumerate(a.clean):
    s, sr = cb.load(path)
    x, A = cb.simulate_bleed(s, sr, level_db=(-30, -6), max_delay_ms=3, seed=i)
    mixtures.append(x); targets.append(s); matrices.append(A)

model = cb.from_pretrained(a.model, device=a.device)
extra = {"bleed_matrices": matrices} if model.architecture == "girnet" else {}
history = model.finetune(mixtures, targets, sr, epochs=a.epochs, save_best=a.output, **extra)
model.save_pretrained(a.output)
print(f"best validation SI-SDR improvement: {max(h['val_si_sdr_improvement'] for h in history):+.2f} dB")
