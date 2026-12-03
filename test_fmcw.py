import unittest, tempfile, warnings, types, time, threading
from pathlib import Path
from dataclasses import replace
import numpy as np
try:
    import h5py
except ImportError:
    h5py = None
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
        buffers = [tuple(map(int, s.split()[-1].split(','))) for s in slots]
        self.assertTrue(all(size == 50016 and address % 4096 == 0 for address, size in buffers))
        self.assertTrue(all(b >= a + size for (a, size), (b, _) in zip(buffers, buffers[1:])))
        for i in range(1, 5):
            self.assertEqual(FakeSCPI.last.settings[f'ACQ:AXI:SOUR{i}:TRIG:DLY'], 24990)
        self.assertIn('ACQ:AXI:SOUR1:DATA:START:N? 25001,7', FakeSCPI.last.commands)
        self.assertTrue(all(f'ACQ:AXI:SOUR{i}:ENABLE OFF' in FakeSCPI.last.commands for i in range(1,5)))
    def test_dma_limit(self):
        with self.assertRaises(ValueError):acquire(replace(self.c,mode='dma',duration_s=10),FakeSCPI)
    @unittest.skipIf(h5py is None, 'h5py unavailable')
    def test_stream(self):
        c=replace(self.c,mode='stream',duration_s=12/2.5e6)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'a.h5';stream_to_h5(c,p,sdk=SDK);d=load_h5(p);self.assertEqual(d.data.shape,(12,4));self.assertEqual(d.units,'transport_counts');self.assertEqual(d.ch('CH3')[0],3)
            with self.assertRaises(ValueError):load_h5(p,volts=True)
            self.assertAlmostEqual(load_h5(p,3,5).t[0],3/d.fs)
    @unittest.skipIf(h5py is None, 'h5py unavailable')
    def test_stream_loss(self):
        c=replace(self.c,mode='stream',duration_s=12/2.5e6)
        with tempfile.TemporaryDirectory() as tmp:
            for attr,val in [('lost',1),('gap',True)]:
                setattr(FakeClient,attr,val);p=Path(tmp)/(attr+'.h5')
                try:
                    with self.assertRaises(RuntimeError):stream_to_h5(c,p,sdk=SDK)
                    with h5py.File(p) as f:self.assertFalse(f.attrs['complete'])
                finally:setattr(FakeClient,attr,0 if attr=='lost' else False)
    @unittest.skipIf(h5py is None, 'h5py unavailable')
    def test_host_queue_overflow(self):
        class BurstingClient(FakeClient):
            def startStreaming(self):
                for seq in range(40):
                    channels = {f'channel{i}': types.SimpleNamespace(
                        samples=8, fpgaLost=0, baseRate=125000000, adcBaseBits=14,
                        bitsBySample=16, attenuator_1_20=False, packId=seq, raw=[i]*8)
                        for i in range(1, 5)}
                    self.cb.receivePack(self, types.SimpleNamespace(**channels))
                return True

        sdk = types.SimpleNamespace(ADCStreamClient=BurstingClient, ADCCallback=FakeCallback)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'overflow.h5'
            with self.assertRaisesRegex(RuntimeError, 'Host streaming queue overflow'):
                stream_to_h5(replace(self.c, mode='stream', duration_s=None), path, sdk=sdk)
            with h5py.File(path) as h5:
                self.assertFalse(h5.attrs['complete'])
                self.assertIn('Host streaming queue overflow', h5.attrs['error'])

    @unittest.skipIf(h5py is None, 'h5py unavailable')
    def test_stream_idle_timeout_ignores_slow_setup(self):
        class SlowSetupClient(FakeClient):
            def connect(self, hosts):
                time.sleep(0.35)
                return super().connect(hosts)

            def startStreaming(self):
                def deliver():
                    for seq in (1, 2):
                        channels = {f'channel{i}': types.SimpleNamespace(
                            samples=8, fpgaLost=0, baseRate=125000000, adcBaseBits=14,
                            bitsBySample=16, attenuator_1_20=False, packId=seq, raw=[i]*8)
                            for i in range(1, 5)}
                        self.cb.receivePack(self, types.SimpleNamespace(**channels))

                self.timer = threading.Timer(0.27, deliver)
                self.timer.start()
                return True

            def stopStreaming(self):
                if hasattr(self, 'timer'):
                    self.timer.join()

        class SilentClient(FakeClient):
            def startStreaming(self):
                return True

        config = replace(self.c, mode='stream', duration_s=12/2.5e6)
        with tempfile.TemporaryDirectory() as tmp:
            ok_path = Path(tmp)/'slow_setup.h5'
            stream_to_h5(config, ok_path, idle_timeout=0.30,
                         sdk=types.SimpleNamespace(ADCStreamClient=SlowSetupClient, ADCCallback=FakeCallback))
            self.assertEqual(load_h5(ok_path).data.shape, (12, 4))

            timeout_path = Path(tmp)/'idle_timeout.h5'
            with self.assertRaisesRegex(TimeoutError, 'No streaming packets'):
                stream_to_h5(config, timeout_path, idle_timeout=0.05,
                             sdk=types.SimpleNamespace(ADCStreamClient=SilentClient, ADCCallback=FakeCallback))
            with h5py.File(timeout_path) as h5:
                self.assertFalse(h5.attrs['complete'])

    @unittest.skipIf(h5py is None, 'h5py unavailable')
    def test_stream_callback_cleanup_failure_marks_incomplete(self):
        class LegacyCleanupFailClient(FakeClient):
            def removeReceiveDataCallback(self):
                raise RuntimeError('cleanup boom')

        class SplitConfigClient(FakeClient):
            def __init__(self):
                self.conf = {}

        class SplitCleanupFailClient(FakeClient):
            def __init__(self, settings):
                self.settings = settings

            def setCallback(self, callback):
                self.cb = callback

            def removeCallback(self):
                raise RuntimeError('cleanup boom')

            def startStreaming(self):
                for seq in (1, 2):
                    ch = types.SimpleNamespace(samples=8, fpgaLost=0, baseRate=125000000,
                                               adcBaseBits=14, bitsPerSample=16, attenuator_1_20=False,
                                               packId=seq, raw=[1]*8)
                    self.cb.receivePack(self, types.SimpleNamespace(**{f'channel{i}': ch for i in range(1, 5)}))
                return True

        config = replace(self.c, mode='stream', duration_s=12/2.5e6)
        variants = [
            ('legacy', types.SimpleNamespace(ADCStreamClient=LegacyCleanupFailClient, ADCCallback=FakeCallback)),
            ('split', types.SimpleNamespace(ConfigStreamClient=SplitConfigClient, ADCStreamClient=SplitCleanupFailClient, ADCCallback=FakeCallback)),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for label, sdk in variants:
                with self.subTest(api=label):
                    path = Path(tmp)/f'{label}.h5'
                    with self.assertRaisesRegex(RuntimeError, 'cleanup boom'):
                        stream_to_h5(config, path, sdk=sdk)
                    with h5py.File(path) as h5:
                        self.assertFalse(bool(h5.attrs['complete']))
                        self.assertIn('cleanup boom', h5.attrs['error'])
                        self.assertEqual(int(h5.attrs['samples_written']), 12)
                        self.assertEqual(h5.attrs['stop_reason'], 'target_reached')

    def test_processing(self):
        fs=10000; t=np.arange(1000)/fs; x=np.sin(2*np.pi*1000*t); f,a=spectrum(x,fs);self.assertEqual(f[a.argmax()],1000); self.assertAlmostEqual(a.max(),1,places=3)
        e=chirp_edges([0,0,1,1,0,1],.8,.2);np.testing.assert_array_equal(e,[2,5]);self.assertEqual(chirp_matrix(np.arange(6),e,2).shape,(1,2))
        d=Capture(np.column_stack((x,x)),fs,('I','Q'),0,{'config':{'max_if_hz':500}});self.assertTrue(spectral_guard(d)['I']['flag'])
    @unittest.skipIf(h5py is None, 'h5py unavailable')
    def test_export(self):
        x = np.arange(100, dtype=float)
        d = Capture(np.column_stack((x, x)), 100, ('I','Q'), 0, {})
        with tempfile.TemporaryDirectory() as tmp:
            stem=Path(tmp)/'test'; d.save(stem);np.testing.assert_allclose(load_h5(str(stem)+'.h5').data,d.data)
            from scipy.io import loadmat
            np.testing.assert_allclose(loadmat(str(stem)+'.mat')['data'],d.data)
    def test_board_capabilities(self):
        from fmcw import _validate_board
        board = {"name": "STEMlab 125-14 4-Input v1.3", "os_version": "2.07-43"}
        _validate_board(board, replace(self.c, binary=True))
        for rejected in ({**board, "os_version": "2.04-35"}, {**board, "name": "STEMlab 125-14 v1.0"}):
            with self.assertRaises(RuntimeError):
                _validate_board(rejected, self.c)

    def test_calibration_preserves_codes(self):
        raw = np.array([[-10, 12], [0, 2]], dtype=np.int16)
        capture = Capture(raw, 100, ('I', 'Q'), None, {}, 'adc_counts')
        calibration = VoltageCalibration('adc_counts', 'bench reference serial and date',
                                         {'I': (.01, .2), 'Q': (.02, -.04)})
        calibrated = calibration.apply(capture)
        np.testing.assert_allclose(calibrated.data, [[.1, .20], [.2, 0.]])
        np.testing.assert_array_equal(capture.data, [[-10, 12], [0, 2]])
        self.assertEqual(calibrated.meta['corrections'][0]['source_units'], 'adc_counts')

    def test_chirp_processing(self):
        from fmcw_processing import (beat_frequency, channel_phase, chirp_linearity,
                                     coherent_average, correct_iq, segment_periodic_chirps)
        fs = 4096
        t = np.arange(1024) / fs
        z = np.exp(2j*np.pi*(200*t + .5*800*t**2))
        fit = chirp_linearity(z, fs)
        self.assertAlmostEqual(fit['slope_hz_s'], 800, places=8)
        self.assertLess(fit['rms_error_hz'], 1e-8)
        tone = np.exp(-2j*np.pi*201.25*t)
        self.assertAlmostEqual(beat_frequency(tone, fs), -201.25, delta=.08)
        transform = np.array([[1.2, .12], [.2, .8]])
        i, q = transform @ np.stack((z.real, z.imag)) + [[.15], [-.18]]
        np.testing.assert_allclose(correct_iq(i, q, transform, (.15, -.18)), z)
        self.assertAlmostEqual(channel_phase(np.cos(2*np.pi*201*t),
                                             1.3*np.cos(2*np.pi*201*t+.4)+.2, fs, 201), .4)
        delta = np.array([0., .4, 1.1])
        chirps = z[None, :] * np.exp(1j*delta[:, None])
        segments = segment_periodic_chirps(chirps.ravel(), np.array([0, 1024, 2048]), 1024, 1024)
        np.testing.assert_allclose(coherent_average(segments, delta), z)
        with self.assertRaises(ValueError):
            segment_periodic_chirps(chirps.ravel(), np.array([0, 2048]), 1024, 1024)

    def test_decimation_response(self):
        from fmcw_processing import decimation_response
        factor, clock = 50, 125e6
        f = np.array([0, clock/factor/5, clock/factor])
        h = decimation_response(f, clock, factor)
        expected = np.mean(np.exp(-2j*np.pi*f[:, None]*np.arange(factor)/clock), axis=1)
        np.testing.assert_allclose(h, expected, atol=1e-14)
        np.testing.assert_array_equal(decimation_response(f, clock, factor, averaging=False), 1.)

    @unittest.skipIf(h5py is None, 'h5py unavailable')
    def test_split_streaming_api(self):
        class ConfigClient(FakeClient):
            def __init__(self):
                self.conf = {}

        class ADCClient(FakeClient):
            def __init__(self, settings):
                self.settings = settings

            def setCallback(self, callback):
                self.cb = callback

            def removeCallback(self):
                self.cb = None

            def startStreaming(self):
                for seq in (1, 2):
                    ch = types.SimpleNamespace(samples=8, fpgaLost=0, baseRate=125000000,
                          adcBaseBits=14, bitsPerSample=16, attenuator_1_20=False,
                          packId=seq, raw=[-3]*8)
                    self.cb.receivePack(self, types.SimpleNamespace(**{f'channel{i}':ch for i in range(1,5)}))
                return True

        sdk = types.SimpleNamespace(ConfigStreamClient=ConfigClient, ADCStreamClient=ADCClient,
                                    ADCCallback=FakeCallback)
        config = replace(self.c, mode='stream', duration_s=12/2.5e6)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'native.h5'
            stream_to_h5(config, path, sdk=sdk)
            np.testing.assert_array_equal(load_h5(path).data, np.full((12,4), -3))

    def test_binary_volts(self):
        from io import BytesIO
        transport = SCPI.__new__(SCPI)
        transport.write = lambda command: None
        raw = np.array([1.0, -0.5], dtype='<f4').tobytes()
        transport.reader = BytesIO(b'#18' + raw + b'\r\n#18' + raw + b'\r\n')
        for _ in range(2):
            np.testing.assert_array_equal(transport._binary_array('read?', 2), [1.0, -0.5])
        for malformed in (b'#x', b'#14', b'#18' + raw, b'#18abc'):
            transport.reader = BytesIO(malformed)
            with self.assertRaises(RuntimeError):
                transport._binary_array('read?', 2)

    def test_periodogram_and_range_doppler(self):
        fs = 8192
        t = np.arange(1024) / fs
        f, psd = power_spectral_density(np.cos(2*np.pi*800*t), fs)
        self.assertEqual(f[np.argmax(psd)], 800)
        self.assertAlmostEqual(float(np.sum(psd) * (f[1] - f[0])), .5, places=6)
        chirps, samples = 16, 128
        z = np.exp(2j*np.pi*(3*np.arange(chirps)[:, None]/chirps - 8*np.arange(samples)/samples))
        r, v, rd = range_doppler(z, fs, .02, 1e9, 24e9)
        i, j = np.unravel_index(np.argmax(np.abs(rd)), rd.shape)
        self.assertAlmostEqual(r[j], -8*fs/samples*299792458/(2e9))
        self.assertAlmostEqual(v[i], 3/(chirps*.02)*299792458/(2*24e9))
        self.assertAlmostEqual(abs(rd[i,j]), 1)

if __name__=='__main__':unittest.main(verbosity=2)
