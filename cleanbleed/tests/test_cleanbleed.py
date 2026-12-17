import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft
from cleanbleed import clean, estimates_from_masks
from cleanbleed.cli import main

class Tests(unittest.TestCase):
    def setUp(self):
        self.fs=8000
        rng=np.random.default_rng(42)
        self.s=rng.normal(0,.05,(2,3200))
        self.x=np.stack([self.s[0]+.3*self.s[1],self.s[1]+.2*self.s[0]])
        self.y=self.s+.04*np.flip(self.s,axis=0)
    def test_waveforms(self):
        z=clean(self.x,self.y,sample_rate=self.fs,n_fft=256)
        self.assertEqual(z.shape,self.x.shape)
        self.assertTrue(np.isfinite(z).all())
        self.assertFalse(np.array_equal(z,self.y))
    def test_mask_identity(self):
        m=np.ones_like(stft(self.x,nperseg=256,noverlap=192,axis=-1)[2].real)
        y=estimates_from_masks(self.x,m,sample_rate=self.fs,n_fft=256,hop_length=64)
        np.testing.assert_allclose(y,self.x,atol=1e-10)
        z=clean(self.x,masks=m,sample_rate=self.fs,mask_n_fft=256,mask_hop_length=64,n_fft=256)
        self.assertTrue(np.isfinite(z).all())
    def test_blocked_and_silent(self):
        z=clean(self.x,self.y,sample_rate=self.fs,n_fft=256,block_seconds=.15,overlap_seconds=.025)
        self.assertEqual(z.shape,self.x.shape);self.assertTrue(np.isfinite(z).all())
        z=clean(self.x*0,self.y*0,sample_rate=self.fs,n_fft=256)
        np.testing.assert_array_equal(z,0)
    def test_invalid(self):
        for x,y in [(self.x[:1],self.y[:1]),(self.x,self.y[:,:-1]),(self.x,np.full_like(self.y,np.nan))]:
            with self.assertRaises(ValueError):clean(x,y,sample_rate=self.fs,n_fft=256)
        with self.assertRaises(ValueError):clean(self.x,self.y,sample_rate=self.fs,alpha=-1,n_fft=256)
        with self.assertRaises(ValueError):clean(self.x,masks=np.ones((2,3,4)),sample_rate=self.fs,mask_n_fft=256,mask_hop_length=64,n_fft=256)
    def test_refine(self):
        x=np.tile(self.x,(1,2)); y=np.tile(self.y,(1,2))
        z=clean(x,y,sample_rate=self.fs,n_fft=256,refine_targets=(0,))
        base=clean(x,y,sample_rate=self.fs,n_fft=256)
        np.testing.assert_array_equal(z[1],base[1])
        self.assertTrue(np.isfinite(z).all())
    def test_cli_folder_masks(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for i,name in enumerate(["a","b"]):
                wavfile.write(p/f"{name}_input.wav",self.fs,self.x[i].astype(np.float32))
            m=np.ones_like(stft(self.x,nperseg=256,noverlap=192,axis=-1)[2].real)
            np.save(p/"mask.npy",m)
            args=["--mixture",str(p),"--masks",str(p/"mask.npy"),"--mask-n-fft","256","--mask-hop","64","--output",str(p/"out"),"--n-fft","256"]
            self.assertEqual(main(args),0)
            for name in ["a","b"]:
                fs,z=wavfile.read(p/"out"/f"{name}_postprocessed.wav")
                self.assertEqual(fs,self.fs);self.assertEqual(z.shape,(self.x.shape[1],))
    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            wavfile.write(p/"x.wav",self.fs,self.x.T.astype(np.float32))
            wavfile.write(p/"y.wav",self.fs,self.y.T.astype(np.float32))
            self.assertEqual(main(["--mixture",str(p/"x.wav"),"--estimates",str(p/"y.wav"),"--output",str(p/"out"),"--n-fft","256"]),0)
            fs,z=wavfile.read(p/"out"/"cleaned.wav")
            self.assertEqual(fs,self.fs);self.assertEqual(z.shape,self.x.T.shape)
            with self.assertRaises(SystemExit):main(["--mixture",str(p/"x.wav"),"--estimates",str(p/"y.wav"),"--output",str(p/"out"),"--n-fft","256"])
if __name__=="__main__":unittest.main()
