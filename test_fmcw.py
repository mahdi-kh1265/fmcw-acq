import unittest, tempfile, warnings, types
from pathlib import Path
from dataclasses import replace
import numpy as np
import h5py
from fmcw import *

class FakeSCPI:
    last=None
    def __init__(self,host):self.commands=[]; self.settings={}; FakeSCPI.last=self
    def __enter__(self):return self
    def __exit__(self,*a):pass
    def write(self,s):self.commands.append(s)
    def set(self,k,v,query=None):self.settings[k]=v; self.write(f'{k} {v}')
    def query(self,s):
        if s=='*IDN?':return 'MOCK'
        if s=='ACQ:BUF:SIZE?':return '16384'
        if s=='ACQ:AXI:START?':return str(16*1024*1024)
        if s=='ACQ:AXI:SIZE?':return str(32*1024*1024)
        if s=='ACQ:TPOS?':return '5'
        if s.endswith('TRIG:POS?'):return '3'
        raise ValueError(s)
    def wait(self,*a):self.commands.append(a[0])
    def array(self,cmd,n):
        self.commands.append(cmd); pos,count=map(int,cmd.split()[-1].split(',')); assert n==count
        return np.arange(pos,pos+n,dtype=np.float32)*1e-7

class FakeCallback:
    def __disown__(self):return self
class FakeClient:
    lost=0; gap=False
    def setReceiveDataCallback(self,cb):self.cb=cb;self.conf={}
    def connect(self,hosts):return hosts==['mock']
    def sendConfig(self,host,key,val):self.conf[key]=val;return True
    def getConfig(self,host,key):return self.conf[key]
    def startStreaming(self):
        for k in (1, 3 if self.gap else 2):
            pack=types.SimpleNamespace(**{f'channel{i}':types.SimpleNamespace(samples=8,fpgaLost=self.lost,baseRate=125000000,adcBaseBits=14,bitsBySample=16,attenuator_1_20=False,packId=k,raw=[i]*8) for i in range(1,5)})
            self.cb.receivePack(self,pack)
        return True
    def notifyStop(self):pass
    def stopStreaming(self):pass
    def wait(self):pass
    def removeReceiveDataCallback(self):pass
SDK=types.SimpleNamespace(ADCCallback=FakeCallback,ADCStreamClient=FakeClient)

class Tests(unittest.TestCase):
    def setUp(self):self.c=Config('mock',500e3,analog_filter_verified=True);warnings.simplefilter('ignore')
    def test_plan(self):
        p=plan(self.c);self.assertEqual(p.decimation,50);self.assertEqual(p.fs,2.5e6);self.assertEqual(p.mode,'scpi')
        self.assertEqual(plan(replace(self.c,duration_s=.1)).mode,'dma')
        self.assertEqual(plan(replace(self.c,duration_s=None)).mode,'stream')
        for c in (replace(self.c,decimation=128),replace(self.c,mode='stream',max_if_hz=10e6),replace(self.c,mode='stream',trigger='EXT_PE'),replace(self.c,mode='scpi',duration_s=1)):
            with self.assertRaises(ValueError):plan(c)
    def test_filter(self):
        with self.assertRaises(ValueError):acquire(replace(self.c,analog_filter_verified=False),FakeSCPI)
    def test_scpi_wrap(self):
        c=replace(self.c,pretrigger_s=4e-6,trigger='EXT_PE');d=acquire(c,FakeSCPI)
        self.assertEqual(d.data.shape,(2500,4));self.assertEqual(d.trigger_index,10)
        self.assertAlmostEqual(float(d.data[0,0]),16379e-7,places=7);self.assertAlmostEqual(float(d.data[5,0]),0,places=7)
    def test_dma(self):
        d=acquire(replace(self.c,mode='dma',duration_s=.01,pretrigger_s=4e-6),FakeSCPI)
        self.assertEqual(d.data.shape,(25000,4));self.assertEqual(d.trigger_index,10)
        slots=[s for s in FakeSCPI.last.commands if ':SET:BUFFER' in s];self.assertEqual(len(slots),4)
        addr=[int(s.split()[-1].split(',')[0]) for s in slots]; self.assertTrue(all(b-a>=25000*4 for a,b in zip(addr,addr[1:])))
        self.assertTrue(all(f'ACQ:AXI:SOUR{i}:ENABLE OFF' in FakeSCPI.last.commands for i in range(1,5)))
    def test_dma_limit(self):
        with self.assertRaises(ValueError):acquire(replace(self.c,mode='dma',duration_s=10),FakeSCPI)
    def test_stream(self):
        c=replace(self.c,mode='stream',duration_s=12/2.5e6)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'a.h5';stream_to_h5(c,p,sdk=SDK);d=load_h5(p);self.assertEqual(d.data.shape,(12,4));self.assertEqual(d.units,'transport_counts');self.assertEqual(d.ch('CH3')[0],3)
            with self.assertRaises(ValueError):load_h5(p,volts=True)
            self.assertAlmostEqual(load_h5(p,3,5).t[0],3/d.fs)
    def test_stream_loss(self):
        c=replace(self.c,mode='stream',duration_s=12/2.5e6)
        with tempfile.TemporaryDirectory() as tmp:
            for attr,val in [('lost',1),('gap',True)]:
                setattr(FakeClient,attr,val);p=Path(tmp)/(attr+'.h5')
                try:
                    with self.assertRaises(RuntimeError):stream_to_h5(c,p,sdk=SDK)
                    with h5py.File(p) as f:self.assertFalse(f.attrs['complete'])
                finally:setattr(FakeClient,attr,0 if attr=='lost' else False)
    def test_processing_export(self):
        fs=10000; t=np.arange(1000)/fs; x=np.sin(2*np.pi*1000*t); f,a=spectrum(x,fs);self.assertEqual(f[a.argmax()],1000); self.assertAlmostEqual(a.max(),1,places=3)
        e=chirp_edges([0,0,1,1,0,1],.8,.2);np.testing.assert_array_equal(e,[2,5]);self.assertEqual(chirp_matrix(np.arange(6),e,2).shape,(1,2))
        d=Capture(np.column_stack((x,x)),fs,('I','Q'),0,{'config':{'max_if_hz':500}});self.assertTrue(spectral_guard(d)['I']['flag'])
        with tempfile.TemporaryDirectory() as tmp:
            stem=Path(tmp)/'test'; d.save(stem);np.testing.assert_allclose(load_h5(str(stem)+'.h5').data,d.data)
            from scipy.io import loadmat
            np.testing.assert_allclose(loadmat(str(stem)+'.mat')['data'],d.data)
if __name__=='__main__':unittest.main(verbosity=2)
