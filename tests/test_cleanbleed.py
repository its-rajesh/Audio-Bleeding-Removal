import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from scipy.signal import fftconvolve
from cleanbleed import Separator, debleed, load, save, clean, evaluate, si_sdr, sdr, sir_sar, sir_b, postprocess_audio, load_audio, save_audio, list_models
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

    def test_default_postfilter(self):
        identity = lambda x, sr: x.copy()
        auto = clean(self.mixture, 16000, model=identity)
        self.assertEqual(auto.postprocess, "cleanbleed")
        np.testing.assert_array_equal(auto.raw_estimate, self.mixture)
        self.assertFalse(np.allclose(auto.audio, self.mixture))
        off = clean(self.mixture, 16000, model=identity, postprocess="none")
        np.testing.assert_array_equal(off.audio, self.mixture)
        mono = clean(self.mixture[:1], 16000, model=identity)
        self.assertEqual(mono.postprocess, "none")
        with self.assertRaises(ValueError):
            postprocess_audio(self.mixture[:1], self.mixture[:1], method="cleanbleed", sample_rate=16000)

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

    def test_bss_eval_and_evaluate_keys(self):
        from cleanbleed.metrics import bss_eval
        m = bss_eval(self.ref, self.ref + 1e-4*np.random.default_rng(5).normal(size=self.ref.shape))
        self.assertTrue(np.all(m["sdr"] > 30))
        mixed = self.ref + .5*np.roll(self.ref, 1, axis=0)
        m2 = bss_eval(self.ref, mixed)
        self.assertTrue(np.all(m2["sir"] < m["sir"]))
        framed = bss_eval(self.ref, mixed, filter_length=64, window=1024, hop=512)
        self.assertEqual(framed["sdr"].shape, (3,))
        scores = evaluate(self.ref, self.ref, mixture=self.mixture, bleed_options={"filter_length": 16})
        for key in ("bss_sdr", "bss_sir", "bss_sar", "sir_b", "si_sdr"):
            self.assertIn(key, scores["improvement"])
        mono = evaluate(self.ref[0], self.ref[0])
        self.assertIn("bss_sdr", mono["after"])
        self.assertNotIn("bss_sir", mono["after"])

    def test_kamir_leakage_matrix(self):
        rng = np.random.default_rng(6)
        s = rng.normal(0, .1, (3, 16000)) * np.repeat(rng.random((3, 8)) > .4, 2000, axis=1)
        M = np.eye(3) + .1*(1-np.eye(3))
        x = (M@s).astype(np.float32)
        r = clean(x, 16000, model="kamir", postprocess="none", model_options={"n_fft": 512, "chunk_seconds": None})
        self.assertEqual(r.bleed_A_kind, "kamir_energy_share")
        np.testing.assert_allclose(r.bleed_A.sum(axis=1), 1, atol=1e-6)
        self.assertTrue(np.all(np.diag(r.bleed_A) > .7))
        chunked = clean(x, 16000, model="kamir", postprocess="none", model_options={"n_fft": 512, "chunk_seconds": .4})
        self.assertGreater(len(chunked.bleed_A_windows), 1)
        self.assertEqual(len(chunked.bleed_A_times), len(chunked.bleed_A_windows))
        self.assertEqual(r.bleed_info["leakage_per_frequency"].shape, (3, 3, 257))
        self.assertEqual(len(r.bleed_info["frequencies_hz"]), 257)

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
                fn = load_model("cganir-keras", checkpoint=ckpt, native_sr=16000)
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
            separator = Separator("test", model_options={"checkpoint": "test.pt"}, postprocess="none")
            a = separator(self.mixture, 16000)
            b = separator.process(self.ref, 16000)
            np.testing.assert_array_equal(a, .5*self.mixture)
            np.testing.assert_array_equal(b.audio, .5*self.ref)
            self.assertEqual(b.model, "test")
            self.assertEqual(b.sample_rate, 16000)
            loader.assert_called_once_with("test", checkpoint="test.pt")

    def test_model_modes(self):
        solo = {m.name for m in list_models(channels=1)}
        multi = {m.name for m in list_models(channels=3)}
        self.assertEqual(solo, {"cae", "cae-keras", "cganir", "cganir_solo", "spectral_subtraction"})
        self.assertIn("girnet-3ch", multi)
        self.assertIn("ldwt", multi)
        self.assertIn("cae", multi)  # one CAE per stem, stems=[...]
        self.assertNotIn("girnet", multi)  # 4-mic model
        with self.assertRaises(ValueError):
            clean(self.mixture, 16000, model="cae-keras", model_options={"predictor": lambda x,sr:x})

    def test_mono_metrics_and_io(self):
        target = self.ref[0]
        self.assertAlmostEqual(sdr(target, 2*target), 0., places=6)
        self.assertGreater(si_sdr(target, 2*target), 80)
        scores = evaluate(target, target, mixture=self.mixture[0])
        self.assertEqual(set(scores["after"]), {"sdr","si_sdr","bss_sdr","bss_sar"})
        sources = self.ref[:2][None]
        self.assertIn("sir", evaluate(target, self.mixture[0], contributions=sources)["after"])
        with self.assertRaises(ValueError):
            sir_b(target, target)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"mono.wav"
            save(path,target,16000)
            x,sr=load(path)
            np.testing.assert_array_equal(x,target[None])
            y = debleed(path,model="cae",model_options={"predictor":lambda x,sr:x})
            np.testing.assert_array_equal(y,x)

    def test_dsp_baselines(self):
        M = np.eye(3)+.2*np.roll(np.eye(3),1,axis=0)
        mixed = M@self.ref
        recovered = debleed(mixed,16000,model="linear_unmix",model_options={"mixing_matrix":M},
                            postprocess="none")
        np.testing.assert_allclose(recovered,self.ref,atol=1e-7)
        y=debleed(self.mixture,16000,model="ratio_mask",model_options={"n_fft":128})
        self.assertEqual(y.shape,self.mixture.shape)
        self.assertTrue(np.isfinite(y).all())
        y=debleed(self.mixture[0],16000,model="spectral_subtraction",
                  model_options={"noise_interval":[0,.04],"n_fft":128})
        self.assertEqual(y.shape,(1,2048))
        self.assertTrue(np.isfinite(y).all())

    def test_reference_free_graph_contract(self):
        A=np.array([[[0,.2,.3],[.1,0,.4],[.5,.6,0]],
                    [[0,.4,.5],[.3,0,.6],[.7,.8,0]]])
        intervals=np.array([[0,.08],[.04,.128]])
        def predict(x,sr):return x
        predict.predict_with_graph=lambda x,sr:(x,A,intervals)
        result=clean(self.mixture,16000,model="girnet",model_options={"predictor":predict})
        np.testing.assert_allclose(result.bleed_A,A.mean(axis=0))
        np.testing.assert_array_equal(result.bleed_A_windows,A)
        np.testing.assert_array_equal(result.bleed_A_times,intervals)
        self.assertIsNone(clean(self.mixture,16000,model=lambda x,sr:x).bleed_A)

    def test_segment_time_indices(self):
        intervals=[]
        _segments(self.ref,512,lambda x:x,on_window=lambda a,b:intervals.append((a,b)))
        self.assertEqual(intervals[0],(0,512))
        self.assertEqual(intervals[-1][1],self.ref.shape[-1])

    def test_missing_weights_and_invalid_input(self):
        self.assertIn("cganir-keras", [m.name for m in list_models()])
        with self.assertRaises(ValueError):
            load_model("cganir-keras")
        from cleanbleed.hub import download
        with self.assertRaises(ValueError):
            download("no-such-model")
        with self.assertRaises(ValueError):
            clean(np.ones((1, 100)), 16000)
        with self.assertRaises(ValueError):
            clean(self.mixture, 16000, model=lambda x,sr: x[:, :-1])


if __name__ == "__main__":
    unittest.main()
