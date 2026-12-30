"""Pretrained models, post-filter, fine-tuning. Needs torch; weight tests need the
released weights (cached, or CLEANBLEED_WEIGHTS_DIR) and are skipped otherwise."""
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

import cleanbleed as cb
from cleanbleed.hub import list_pretrained, cache_dir


def _have_weights(name):
    info = {i.name: i for i in list_pretrained()}[name]
    local = os.environ.get("CLEANBLEED_WEIGHTS_DIR")
    return (Path(local) / info.file).exists() if local else (cache_dir() / info.file).exists()


def _tiny(arch, channels=2):
    from cleanbleed.pretrained import PretrainedModel, _build
    if arch == "girnet":
        meta = {"config": {"channels": channels, "base_channels": 4, "depth": 2, "bottleneck_blocks": 1,
                           "edge_hidden": 8, "kernel_size": 3}, "sample_rate": 8000, "segment_samples": 1024}
    elif arch == "ldwt":
        meta = {"config": {"channels": channels, "levels": 2, "filter_length": 5, "unet_depth": 2,
                           "base_filters": 4}, "sample_rate": 8000, "segment_samples": 1024}
    elif arch == "cganir":
        meta = {"config": {"base_ch": 4, "sample_rate": 8000, "n_fft": 255, "hop": 63},
                "sample_rate": 8000, "segment_samples": 4000}
        channels = None
    else:
        meta = {"config": {"base_ch": 4, "sample_rate": 8000, "n_fft": 256, "hop": 64},
                "sample_rate": 8000, "segment_samples": 2048, "stems": ["a", "b"][:channels]}
    meta.update(name=f"tiny-{arch}", architecture=arch, channels=channels, stems=meta.get("stems"))
    torch.manual_seed(0)
    return PretrainedModel(_build(meta), meta, device="cpu")


@unittest.skipIf(torch is None, "torch not installed")
class ArchitectureTests(unittest.TestCase):
    def test_ldwt_filterbank_matches_original_alignment(self):
        # Regression for the original Keras PRDWT1D/PRIDWT1D (TF 'SAME' padding):
        # with odd-length filters synthesis is offset by one sample from analysis,
        # so a Haar bank is not perfectly reconstructing (+-0.5 alias taps).
        # The port must reproduce this, not "fix" it (see tools/export_pretrained.py).
        from cleanbleed.nn.ldwt import PRDWT1D
        dwt = PRDWT1D(3).double()
        with torch.no_grad():
            dwt.h0_raw.copy_(torch.tensor([0.0, 1.0, 1.0]))
        self.assertLess(float(dwt.pr_penalty(2, 0, 0)), 1e-12)
        for pos, expected in ((10, [.5, 1., -.5, 0.]), (11, [0., -.5, 1., .5])):
            x = torch.zeros(1, 1, 32, dtype=torch.float64)
            x[0, 0, pos] = 1
            y = dwt.inverse(*dwt(x))[0, 0, 8:12]
            torch.testing.assert_close(y, torch.tensor(expected, dtype=torch.float64))

    def test_shapes_and_odd_lengths(self):
        for arch in ("girnet", "ldwt", "cae", "cganir"):
            m = _tiny(arch)
            x = np.random.default_rng(0).normal(0, .1, (2, 3001)).astype(np.float32)
            y = m.predict(x, 16000)
            self.assertEqual(y.shape, x.shape)
            self.assertTrue(np.isfinite(y).all())

    def test_cganir_any_track_count_and_identity_stft(self):
        m = _tiny("cganir")
        self.assertIsNone(m.channels)
        for c in (1, 3, 5):
            x = np.random.default_rng(c).normal(0, .1, (c, 5000)).astype(np.float32)
            self.assertEqual(m.predict(x, 8000).shape, x.shape)
        net = m.net
        x = torch.randn(2, 3000)
        spec = net.stft(x)  # STFT/iSTFT with the bleeding phase reconstructs the input
        y = torch.istft(spec, net.config.n_fft, net.config.hop, net.config.n_fft, window=net.window,
                        center=True, length=3000)
        torch.testing.assert_close(y, x, atol=1e-5, rtol=1e-4)

    def test_girnet_graph_and_save_load(self):
        m = _tiny("girnet")
        x = np.random.default_rng(1).normal(0, .1, (2, 9000)).astype(np.float32)
        r = cb.clean(x, 8000, model=m, postprocess="none")
        self.assertEqual(r.bleed_A.shape, (2, 2))
        self.assertEqual(np.diag(r.bleed_A).tolist(), [0, 0])
        with tempfile.TemporaryDirectory() as d:
            p = m.save_pretrained(Path(d) / "m.pt")
            m2 = cb.from_pretrained(p, device="cpu")
            np.testing.assert_allclose(m2.predict(x, 8000), m.predict(x, 8000), atol=1e-6)

    def test_postfilter_default_on_pretrained(self):
        m = _tiny("ldwt")
        x = np.random.default_rng(2).normal(0, .1, (2, 9000)).astype(np.float32)
        r = m.process(x, 8000, postprocess_options={"n_fft": 512, "block_seconds": 1.0, "overlap_seconds": .1})
        self.assertEqual(r.postprocess, "cleanbleed")
        self.assertEqual(r.audio.shape, x.shape)
        np.testing.assert_array_equal(m(x, 8000, postprocess="none"), r.raw_estimate)


@unittest.skipIf(torch is None, "torch not installed")
class FinetuneTests(unittest.TestCase):
    def test_finetune_improves_on_simulated_bleed(self):
        rng = np.random.default_rng(3)
        clean = [rng.normal(0, .1, (2, 8000)).astype(np.float32) for _ in range(6)]
        pairs = [cb.simulate_bleed(c, 8000, level_db=(-8, -4), seed=i) for i, c in enumerate(clean)]
        mixtures = [p[0] for p in pairs]
        for arch in ("girnet", "ldwt", "cae", "cganir"):
            m = _tiny(arch)
            kw = {"bleed_matrices": [p[1] for p in pairs]} if arch == "girnet" else {}
            hist = m.finetune(mixtures, clean, 8000, epochs=3, steps_per_epoch=15, batch_size=2, lr=3e-3,
                              patience=5, verbose=False, **kw)
            self.assertLessEqual(min(h["val_loss"] for h in hist[1:]), hist[0]["val_loss"] + 1e-9, arch)
            self.assertIn("finetune", m.meta)

    def test_freeze_and_errors(self):
        m = _tiny("ldwt")
        before = m.net.dwt[0].h0_raw.detach().clone()
        x = np.random.default_rng(4).normal(0, .1, (2, 4000)).astype(np.float32)
        m.finetune(x, x * .5, 8000, epochs=1, steps_per_epoch=3, freeze=("dwt",), verbose=False, lr=1e-2)
        torch.testing.assert_close(m.net.dwt[0].h0_raw, before)
        with self.assertRaises(ValueError):
            m.finetune(x, x[:, :10], 8000, verbose=False)
        with self.assertRaises(ValueError):
            m.finetune(x[:1], x[:1], 8000, verbose=False)

    def test_simulate_bleed(self):
        s = np.eye(3, 100, dtype=np.float32)
        x, A = cb.simulate_bleed(s, matrix=np.full((3, 3), .5))
        self.assertEqual(np.diag(A).tolist(), [0, 0, 0])
        np.testing.assert_allclose(x[:, :3], [[1, .5, .5], [.5, 1, .5], [.5, .5, 1]])


@unittest.skipIf(torch is None, "torch not installed")
class ReleasedWeightTests(unittest.TestCase):
    """End-to-end on released weights with a synthetic bleed example."""

    def _check(self, name, **kw):
        if not _have_weights(name):
            self.skipTest(f"{name} weights not available")
        m = cb.from_pretrained(name, device="cpu", progress=False, **kw)
        sr = m.sample_rate
        t = np.arange(2 * sr) / sr
        rng = np.random.default_rng(0)
        src = np.stack([np.sin(2 * np.pi * (110 * (i + 1)) * t) * (rng.random(t.size) > .5)
                        for i in range(m.channels)]).astype(np.float32) * .3
        x = src if m.channels == 1 else cb.simulate_bleed(src, level_db=(-12, -12))[0]
        y = m(x, sr)
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(np.isfinite(y).all())
        return m

    def test_girnet(self):
        self._check("girnet")

    def test_girnet_2ch(self):
        self._check("girnet-2ch")

    def test_ldwt(self):
        self._check("ldwt")

    def test_cganir(self):
        if not _have_weights("cganir"):
            self.skipTest("cganir weights not available")
        m = cb.from_pretrained("cganir", device="cpu", progress=False)
        x = cb.simulate_bleed(np.random.default_rng(0).normal(0, .1, (2, 22050)).astype(np.float32),
                              level_db=(-12, -12))[0]
        self.assertEqual(m(x, 22050).shape, x.shape)
        self.assertEqual(m(x[:1], 22050).shape, (1, 22050))

    def test_cae_single_and_multi(self):
        self.assertEqual(self._check("cae", stems=["vocals"]).channels, 1)
        self.assertEqual(self._check("cae").stems, ["vocals", "bass", "drums"])


if __name__ == "__main__":
    unittest.main()
