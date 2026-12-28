import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from scipy.signal import fftconvolve
from cleanbleed import Separator, debleed, load, save, clean, evaluate, si_sdr, sir_sar, sir_b, postprocess_audio, load_audio, save_audio, list_models
from cleanbleed.models import _segments, _rate_wrapper, load_model
from cleanbleed.metrics import _fit_fir


class CleanBleedTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        self.ref = rng.normal(0, .1, (3, 2048)).astype(np.float32)
        self.mixture = self.ref + .3*np.roll(self.ref, 1, axis=0)

    def test_wave_io_and_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"in.wav"
            save_audio(path, self.mixture, 16000)
            x, sr = load_audio(path)
            np.testing.assert_array_equal(x, self.mixture)
            result = clean(path, model="kamir", model_options={"n_fft": 128, "iterations": 2})
            self.assertEqual(result.audio.shape, x.shape)
            self.assertEqual(result.sample_rate, 16000)
            self.assertTrue(np.isfinite(result.audio).all())
            self.assertFalse(np.allclose(result.audio, x))
            result.save(Path(directory)/"out.wav")
            self.assertEqual(load_audio(Path(directory)/"out.wav")[0].shape, x.shape)

    def test_kamir_silence_and_chunking(self):
        y = clean(np.zeros((2, 24), np.float32), 1000, model_options={"n_fft": 64, "iterations": 2})
        np.testing.assert_array_equal(y.audio, 0)
        y = clean(self.mixture, 16000, model_options={"n_fft": 128, "iterations": 2, "chunk_seconds": .04})
        self.assertEqual(y.audio.shape, self.mixture.shape)
        self.assertTrue(np.isfinite(y.audio).all())

    def test_postprocessing_and_custom_model(self):
        result = clean(self.mixture, 16000, model=lambda x,sr: self.ref,
                       postprocess="residual", postprocess_options={"strength": 0, "n_fft": 128})
        np.testing.assert_array_equal(result.audio, self.ref)
        y = postprocess_audio(self.mixture, self.ref, method="residual", n_fft=128)
        self.assertEqual(y.shape, self.ref.shape)
        self.assertTrue(np.isfinite(y).all())
        self.assertLessEqual(np.sum(y*y), np.sum(self.ref*self.ref)*1.01)

    def test_chunk_overlap_identity(self):
        np.testing.assert_allclose(_segments(self.ref, 512, lambda x:x), self.ref, atol=1e-7)
        y = _rate_wrapper(self.ref, 16000, 22050, 512, lambda x:x, .25)
        self.assertEqual(y.shape, self.ref.shape)

    def test_si_sdr(self):
        self.assertGreater(si_sdr(self.ref[0], 2*self.ref[0]), 80)
        self.assertTrue(np.isnan(si_sdr(np.zeros(10), np.ones(10))))

    def test_sir_sar_known_ratio(self):
        r = np.linalg.qr(self.ref.T)[0].T
        y = r[0] + .1*r[1]
        sir, sar = sir_sar(r, y, 0)
        self.assertAlmostEqual(sir, 20, places=5)
        self.assertGreater(sar, 80)

    def test_fir_energy_ratio(self):
        n = self.ref.shape[1]
        # Exact finite FIR observations; use whole padded convolution internally.
        t = self.ref.copy()
        t[:, -4:] = 0
        y = t.copy()
        y[0] += .2*fftconvolve(t[1], [0, 1, 0.5])[:n]
        b = sir_b(t, y, filter_length=4, regularization=1e-9, max_iter=150)
        expected = 10*np.log10(np.sum(t[0]**2)/np.sum((y[0]-t[0])**2))
        self.assertAlmostEqual(b.sir_db[0], expected, places=2)
        np.testing.assert_allclose(b.B.sum(axis=1), 1, atol=1e-6)
        self.assertTrue(b.converged.all())
        self.assertGreater(b.explained_percent[0], 99.9)

    def test_evaluate_improvement(self):
        scores = evaluate(self.ref, self.ref, mixture=self.mixture,
                          bleed_options={"filter_length": 4})
        self.assertTrue(np.all(scores["improvement"]["si_sdr"] > 0))
        self.assertTrue(np.all(scores["improvement"]["sir_b"] > 0))

    def test_cganir_waveform_adapter_contract(self):
        class FakeGenerator:
            input_shape = output_shape = (None, 3, 256, 1)
            def __call__(self, x, training=False):
                assert x.shape == (1, 3, 256, 1)
                return x
        fake = SimpleNamespace(keras=SimpleNamespace(models=SimpleNamespace(
            load_model=lambda *a, **kw: FakeGenerator())))
        with tempfile.TemporaryDirectory() as directory:
            ckpt = Path(directory)/"mock.keras"
            ckpt.touch()
            with patch.dict("sys.modules", {"tensorflow": fake}):
                fn = load_model("cganir", checkpoint=ckpt, native_sr=16000)
                np.testing.assert_allclose(fn(self.ref, 16000), self.ref, atol=1e-7)

    def test_public_array_api(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"input.wav"
            save(path, self.mixture, sr=16000)
            x, sr = load(path)
            options = {"n_fft": 128, "iterations": 2}
            y = debleed(x, sr=sr, model="kamir", model_options=options)
            result = clean(x, sr, model="kamir", model_options=options)
            np.testing.assert_array_equal(y, result.audio)
            self.assertEqual(y.shape, x.shape)

    def test_reusable_separator_loads_once(self):
        with patch("cleanbleed.pipeline.load_model", return_value=lambda x, sr: .5*x) as loader:
            separator = Separator("test", model_options={"checkpoint": "test.pt"})
            a = separator(self.mixture, 16000)
            b = separator.process(self.ref, 16000)
            np.testing.assert_array_equal(a, .5*self.mixture)
            np.testing.assert_array_equal(b.audio, .5*self.ref)
            self.assertEqual(b.model, "test")
            self.assertEqual(b.sample_rate, 16000)
            loader.assert_called_once_with("test", checkpoint="test.pt")

    def test_missing_weights_and_invalid_input(self):
        self.assertIn("cganir", [m.name for m in list_models()])
        with self.assertRaises(ValueError):
            load_model("girnet")
        with self.assertRaises(ValueError):
            load_model("cganir")
        with self.assertRaises(ValueError):
            clean(np.ones((1, 100)), 16000)
        with self.assertRaises(ValueError):
            clean(self.mixture, 16000, model=lambda x,sr: x[:, :-1])


if __name__ == "__main__":
    unittest.main()
