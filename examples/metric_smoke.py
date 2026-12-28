"""Synthetic numerical smoke example; not a scientific performance benchmark."""
import numpy as np
import cleanbleed as cb


def main():
    rng = np.random.default_rng(4)
    reference = rng.normal(0, 0.05, (3, 4096)).astype(np.float32)
    mixture = reference + 0.3 * np.roll(reference, 1, axis=0)
    model = cb.Separator("kamir", model_options={"n_fft": 256, "iterations": 2})
    result = model.process(mixture, 16000)
    scores = cb.evaluate(reference, result.audio, mixture=mixture,
                         bleed_options={"filter_length": 4})
    for name in ("si_sdr", "sir", "sir_b", "sar"):
        print(name, "before:", scores["before"][name], "after:", scores["after"][name])


if __name__ == "__main__":
    main()
