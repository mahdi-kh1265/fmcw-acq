"""STEMlab 125-14 4-Input acquisition prototype; see docs/bench-notes.md before connecting.
SCPI/DMA use calibrated volts as reported by board. Streaming preserves int16
transport samples; conversion requires verified scale and offset. No FPGA changes.
"""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import json, math, time, socket, threading, queue, warnings, shutil
from datetime import datetime, timezone
import numpy as np
import h5py

BASE = 125_000_000
VALID = (1, 2, 4, 8, *range(16, 65537))

@dataclass(frozen=True)
class Channel:
    name: str
    gain: str = 'LV'
    role: str = 'signal'  # signal, I, Q, sync, ramp, reference
    enabled: bool = True
    # Volts = stream transport count * scale + offset, determined on bench.
    stream_scale: float | None = None
    stream_offset: float = 0.0

@dataclass(frozen=True)
class Config:
    host: str
    max_if_hz: float
    duration_s: float | None = .001
    mode: str = 'auto'  # auto, scpi, dma, stream
    decimation: int | None = None
    oversample: float = 5.0
    channels: tuple = tuple(Channel(f'CH{i}') for i in range(1,5))
    trigger: str = 'NOW'
    trigger_level_v: float = .1
    pretrigger_s: float = 0.0
    debounce_us: float = 1.0
    trigger_timeout_s: float = 15.0
    stream_budget_Bps: float = 40e6
    analog_filter_verified: bool = False
    require_filter: bool = True
    averaging: bool = True
    notes: str = ''

@dataclass(frozen=True)
class Plan:
    mode: str
    decimation: int
    fs: float
    samples: int | None
    pretrigger: int
    channels: tuple
    payload_Bps: float
    warnings: tuple


def plan(c: Config) -> Plan:
    if len(c.channels)!=4 or len({x.name for x in c.channels})!=4: raise ValueError('Four uniquely named physical channels required')
    if any(x.gain not in ('LV','HV') for x in c.channels): raise ValueError('Gain must be LV or HV')
    for x in c.channels:
        if x.stream_scale is not None and (not math.isfinite(x.stream_scale) or x.stream_scale == 0): raise ValueError('Invalid stream_scale')
        if not math.isfinite(x.stream_offset): raise ValueError('Invalid stream_offset')
    ids=tuple(i+1 for i,x in enumerate(c.channels) if x.enabled)
    if not ids: raise ValueError('Enable at least one channel')
    if not 0<c.max_if_hz<=60e6 or not 2<c.oversample<=100: raise ValueError('Invalid IF bandwidth or oversampling factor')
    if c.mode not in ('auto','scpi','dma','stream'): raise ValueError('Unknown mode')
    if c.duration_s is not None and (not math.isfinite(c.duration_s) or c.duration_s<=0): raise ValueError('Invalid duration')
    if not math.isfinite(c.pretrigger_s) or c.pretrigger_s<0 or (c.duration_s is not None and c.pretrigger_s>=c.duration_s): raise ValueError('Invalid pretrigger')
    if not 0<c.stream_budget_Bps<=62.5e6: raise ValueError('Streaming budget must be <= 62.5 MB/s')
    if not math.isfinite(c.trigger_level_v) or not math.isfinite(c.debounce_us) or c.debounce_us<=0 or not math.isfinite(c.trigger_timeout_s) or c.trigger_timeout_s<=0: raise ValueError('Invalid trigger settings')
    if c.trigger not in ('NOW','EXT_PE','EXT_NE',*(f'CH{i}_{e}' for i in ids for e in ('PE','NE'))): raise ValueError('Invalid or disabled trigger source')
    if c.trigger.startswith('CH') and abs(c.trigger_level_v)> (1 if c.channels[int(c.trigger[2])-1].gain=='LV' else 20): raise ValueError('Trigger level outside selected range')
    max_d=BASE/(c.max_if_hz*c.oversample)
    if c.decimation is not None and (type(c.decimation) is not int or c.decimation not in VALID): raise ValueError('Unsupported decimation')
    d=c.decimation if c.decimation is not None else max((v for v in VALID if v<=max_d),default=0)
    if not d or d>max_d: raise ValueError('Sample rate violates requested IF guard band; lower oversample or IF only if justified')
    fs=BASE/d
    n=None if c.duration_s is None else math.ceil(c.duration_s*fs)
    pre=math.ceil(c.pretrigger_s*fs)
    mode=c.mode if c.mode!='auto' else ('stream' if n is None else 'scpi' if n<=16384 else 'dma')
    if mode!='stream' and n is None: raise ValueError('Finite capture needs duration')
    if n is not None and pre>=n: raise ValueError('Pretrigger consumes entire record')
    if mode=='scpi' and n>16384: raise ValueError('SCPI buffer too short; choose DMA')
    if mode=='stream' and (c.trigger!='NOW' or pre): raise ValueError('Stock streaming has no hardware trigger; record a sync channel instead')
    rate=fs*len(ids)*2
    if mode=='stream' and rate>c.stream_budget_Bps: raise ValueError(f'Stream rate {rate/1e6:.2f} MB/s exceeds budget; use DMA, reduce channels or IF bandwidth')
    msgs=[]
    if not c.analog_filter_verified: msgs.append('Anti-alias filter not verified. Software cannot detect all aliases.')
    if d>1 and c.averaging and mode=='scpi': msgs.append('Averaging is not a substitute for anti-alias filtering; amplitude/phase response needs calibration.')
    if mode=='stream': msgs.append('Streaming timing starts at first received sample; no hardware trigger timestamp.')
    if mode!='scpi': msgs.append('Averaging setting is only applied in the SCPI backend; DMA/stream filter response must be measured.')
    return Plan(mode,d,fs,n,pre,ids,rate,tuple(msgs))


def check_filter(c,p):
    if c.require_filter and not c.analog_filter_verified: raise ValueError('Verify physical anti-alias bandwidth before acquisition; for controlled bench tests explicitly use require_filter=False')
    for msg in p.warnings: warnings.warn(msg, stacklevel=2)

class SCPI:
    def __init__(self,host,port=5000,timeout=15):
        self.sock=socket.create_connection((host,port),timeout=timeout); self.reader=self.sock.makefile('rb')
    def __enter__(self): return self
    def __exit__(self,*args): self.reader.close(); self.sock.close()
    def write(self,s): self.sock.sendall((s+'\r\n').encode('ascii'))
    def query(self,s):
        self.write(s); line=self.reader.readline()
        if not line or not line.strip(): raise RuntimeError(f'Empty response to {s}')
        return line.decode('ascii').strip()
    def set(self,cmd,value,query=None):
        self.write(f'{cmd} {value}')
        got=self.query(query or cmd+'?')
        try: ok=math.isclose(float(got),float(value),rel_tol=1e-6,abs_tol=1e-9)
        except ValueError: ok=got.upper()==str(value).upper() or (str(value).upper() in ('ON','OFF') and got==('1' if value=='ON' else '0'))
        if not ok: raise RuntimeError(f'{cmd}: wanted {value}, got {got}')
    def wait(self,cmd,expected,deadline):
        while time.monotonic()<deadline:
            if self.query(cmd)==expected:return
            time.sleep(.005)
        raise TimeoutError(f'{cmd} timed out')
    def array(self,cmd,n):
        s=self.query(cmd)
        if not(s.startswith('{') and s.endswith('}')): raise RuntimeError(f'Invalid data: {s[:100]}')
        fields=s[1:-1].split(',')
        if len(fields)!=n: raise RuntimeError(f'{cmd}: expected {n}, got {len(fields)}')
        a=np.asarray(fields,dtype=np.float32)
        if not np.isfinite(a).all(): raise RuntimeError('Nonfinite ADC data')
        return a


def metadata(c,p,**kw):
    return dict(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(),config=asdict(c),plan=asdict(p),**kw)

@dataclass
class Capture:
    data: np.ndarray
    fs: float
    names: tuple
    trigger_index: int | None
    meta: dict
    units: str='V'
    @property
    def t(self): return (np.arange(len(self.data))-(self.trigger_index or 0))/self.fs
    def ch(self,name): return self.data[:,self.names.index(name)]
    def save(self,stem):
        from scipy.io import savemat
        stem=Path(stem); stem.parent.mkdir(parents=True,exist_ok=True)
        if any(Path(str(stem)+ext).exists() for ext in ('.npz','.mat','.h5')): raise FileExistsError(stem)
        d=dict(data=self.data,t=self.t,fs=self.fs,names=np.asarray(self.names),units=self.units,metadata_json=json.dumps(self.meta))
        np.savez(str(stem)+'.npz',**d); savemat(str(stem)+'.mat',d,oned_as='column')
        with h5py.File(str(stem)+'.h5','x') as f:
            f.create_dataset('data',data=self.data); f.attrs['metadata_json']=d['metadata_json']; f.attrs['fs']=self.fs; f.attrs['units']=self.units; f.attrs['names_json']=json.dumps(self.names); f.attrs['trigger_index']=-1 if self.trigger_index is None else self.trigger_index; f.attrs['complete']=True


def _setup(s,c,p):
    identity=s.query('*IDN?'); s.write('ACQ:RST'); s.set('ACQ:SPLIT:TRIG','OFF')
    for i in p.channels:s.set(f'ACQ:SOUR{i}:GAIN',c.channels[i-1].gain)
    s.set('ACQ:DATA:FORMAT','ASCII'); s.set('ACQ:DATA:UNITS','VOLTS')
    if c.trigger.startswith('CH'):s.set('ACQ:TRIG:LEV',c.trigger_level_v)
    if c.trigger.startswith('EXT'):s.set('ACQ:TRIG:EXT:DEBOUNCER:US',c.debounce_us)
    return identity


def _ring(s,prefix,pos,count,capacity,chunk=16384):
    out=np.empty(count,np.float32); k=0
    while k<count:
        take=min(chunk,count-k,capacity-pos)
        out[k:k+take]=s.array(f'{prefix}:DATA:START:N? {pos},{take}',take)
        pos=(pos+take)%capacity; k+=take
    return out


def acquire(c: Config, transport=SCPI):
    p=plan(c); check_filter(c,p)
    if p.mode=='stream':raise ValueError('Use stream_to_h5 for continuous data')
    enabled=[]; pointers={}; dma_capacity=None
    with transport(c.host) as s:
        identity=_setup(s,c,p)
        try:
            if p.mode=='scpi':
                s.set('ACQ:DEC:FACTOR',p.decimation)
                s.set('ACQ:AVG','ON' if c.averaging else 'OFF')
                capacity=int(s.query('ACQ:BUF:SIZE?'))
                if p.samples>capacity: raise ValueError('Actual buffer too short')
                # Place trigger at requested pretrigger index in full buffer.
                pre=p.pretrigger
                s.set('ACQ:TRIG:DLY',capacity//2-pre)
                s.write('ACQ:START'); time.sleep(capacity/p.fs+.01); s.write('ACQ:TRIG '+c.trigger)
                deadline=time.monotonic()+c.trigger_timeout_s
                s.wait('ACQ:TRIG:STAT?','TD',deadline); s.wait('ACQ:TRIG:FILL?','1',deadline+capacity/p.fs)
                s.write('ACQ:STOP'); ptr=int(s.query('ACQ:TPOS?')); pointers['common']=ptr
                if not 0<=ptr<capacity:raise RuntimeError('Invalid trigger pointer')
                start=(ptr-p.pretrigger)%capacity
                actual_pre=p.pretrigger
                data=np.column_stack([_ring(s,f'ACQ:SOUR{i}',start,p.samples,capacity) for i in p.channels])
            else:
                base=int(s.query('ACQ:AXI:START?')); size=int(s.query('ACQ:AXI:SIZE?'))
                # Reserve four bytes/sample conservatively (vendor guide describes 32-bit chunks).
                # Page-aligned channel slots prevent overlap even if firmware packs 16-bit samples.
                capacity=max(64,math.ceil(p.samples/32)*32); stride=math.ceil(capacity*4/4096)*4096; first=(base+4095)//4096*4096
                dma_capacity=(base+size-first)//(4*len(p.channels))
                if first+stride*len(p.channels)>base+size:raise ValueError(f'DMA memory insufficient: {p.samples} requested, approx {dma_capacity} per channel')
                s.set('ACQ:AXI:DEC',p.decimation); s.set('ACQ:AXI:DATA:UNITS','VOLTS')
                for i in range(1,5):s.write(f'ACQ:AXI:SOUR{i}:ENABLE OFF')
                for k,i in enumerate(p.channels):
                    prefix=f'ACQ:AXI:SOUR{i}'
                    s.write(f'{prefix}:SET:BUFFER {first+k*stride},{capacity}')
                    s.set(prefix+':TRIG:DLY',capacity-p.pretrigger)
                    s.write(prefix+':ENABLE ON'); enabled.append(i)
                s.write('ACQ:START'); time.sleep(p.pretrigger/p.fs+.01); s.write('ACQ:TRIG '+c.trigger)
                deadline=time.monotonic()+c.trigger_timeout_s
                s.wait('ACQ:TRIG:STAT?','TD',deadline)
                for i in p.channels:s.wait(f'ACQ:AXI:SOUR{i}:TRIG:FILL?','1',deadline+capacity/p.fs)
                s.write('ACQ:STOP'); cols=[]
                for i in p.channels:
                    prefix=f'ACQ:AXI:SOUR{i}'; ptr=int(s.query(prefix+':TRIG:POS?')); pointers[str(i)]=ptr
                    if not 0<=ptr<capacity:raise RuntimeError('Invalid DMA trigger pointer')
                    cols.append(_ring(s,prefix,(ptr-p.pretrigger)%capacity,p.samples,capacity))
                data=np.column_stack(cols); actual_pre=p.pretrigger
        finally:
            try:s.write('ACQ:STOP')
            finally:
                for i in enabled:s.write(f'ACQ:AXI:SOUR{i}:ENABLE OFF')
    names=tuple(c.channels[i-1].name for i in p.channels)
    peaks=np.max(np.abs(data),axis=0); full=np.array([1 if c.channels[i-1].gain=='LV' else 20 for i in p.channels])
    flags=(peaks>=.98*full).tolist()
    if any(flags):warnings.warn('Near full scale / possible clipping')
    return Capture(data,p.fs,names,actual_pre,metadata(c,p,identity=identity,trigger_pointers=pointers,trigger_alignment='nominal; verify +/- sample and skew on bench',dma_capacity=dma_capacity,near_full_scale=flags,peaks_v=peaks.tolist(),units='V'))


def stream_to_h5(c: Config, path, *, stop_event=None, idle_timeout=15, sdk=None):
    """Stream to disk, with bounded queue and fail-closed loss checks.
    For indefinite acquisition, pass threading.Event or Ctrl-C to stop.
    Returns path; incomplete files remain marked complete=False on error.
    """
    p=plan(c); check_filter(c,p)
    if p.mode!='stream': raise ValueError('Set mode=stream or duration_s=None')
    if sdk is None:
        try: import rp_stream as sdk
        except ImportError as e: raise ImportError('Install matching Red Pitaya streaming SDK from Data Stream Control app') from e
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if p.samples is not None and shutil.disk_usage(path.parent).free < p.samples*len(p.channels)*2 + 128*1024**2: raise OSError('Insufficient disk space for requested stream and reserve')
    names=tuple(c.channels[i-1].name for i in p.channels)
    packets=queue.Queue(maxsize=32); failure=[]; prior={}; lock=threading.Lock()
    stop_event=stop_event or threading.Event()
    class Callback(sdk.ADCCallback):
        def __init__(self):super().__init__()
        def receivePack(self,client,pack):
            with lock:
                if failure:return
                try:
                    cols=[]; seq=[]
                    for i in p.channels:
                        ch=getattr(pack,f'channel{i}'); n=int(ch.samples)
                        if int(ch.fpgaLost):raise RuntimeError(f'FPGA lost samples CH{i}: {ch.fpgaLost}')
                        if int(ch.baseRate)!=BASE or int(ch.adcBaseBits)!=14 or int(ch.bitsBySample) not in (14,16):raise RuntimeError(f'Unexpected ADC metadata CH{i}')
                        if bool(ch.attenuator_1_20)!=(c.channels[i-1].gain=='HV'):raise RuntimeError(f'Attenuator mismatch CH{i}')
                        k=int(ch.packId)
                        if i in prior and k!=prior[i]+1:raise RuntimeError(f'Packet sequence discontinuity CH{i}: {prior[i]} -> {k}')
                        prior[i]=k; seq.append(k)
                        a=np.asarray(ch.raw,dtype=np.int16).copy()
                        if n<=0 or len(a)!=n:raise RuntimeError(f'Empty/short packet CH{i}')
                        cols.append(a)
                    if len(set(map(len,cols)))!=1 or len(set(seq))!=1:raise RuntimeError('Channel packet alignment mismatch')
                    packets.put_nowait((np.column_stack(cols),seq[0]))
                except Exception as e:
                    failure.append(str(e)); client.notifyStop()
    client=sdk.ADCStreamClient(); callback=Callback(); registered=False; started=False
    with h5py.File(path,'x') as f:
        f.attrs.update({'complete':False,'fs':p.fs,'units':'transport_counts','names_json':json.dumps(names),'trigger_index':-1,'metadata_json':json.dumps(metadata(c,p,stream_alignment='packet-aligned; bench validation required'))})
        ds=f.create_dataset('data',shape=(0,len(names)),maxshape=(None,len(names)),dtype='i2',chunks=(16384,len(names)))
        log=f.create_dataset('packets',shape=(0,3),maxshape=(None,3),dtype='i8',chunks=True)
        total=0; error=''; reason='';
        try:
            client.setReceiveDataCallback(callback.__disown__()); registered=True
            if not client.connect([c.host]):raise RuntimeError('Streaming connection failed; start Data Stream Control, use correct SDK')
            settings={'adc_decimation':str(p.decimation),'adc_pass_mode':'NET','resolution':'BIT_16','use_calib':'ON','block_size':'131072','adc_size':str(4*1024*1024)}
            for i,ch in enumerate(c.channels,1):
                settings[f'channel_state_{i}']='ON' if ch.enabled else 'OFF'
                settings[f'channel_attenuator_{i}']='A_1_20' if ch.gain=='HV' else 'A_1_1'
            for key,val in settings.items():
                if not client.sendConfig(c.host,key,val):raise RuntimeError(f'SDK rejected {key}={val}')
                if str(client.getConfig(c.host,key))!=val:raise RuntimeError(f'SDK readback mismatch: {key}')
            f.attrs['stream_config_json']=json.dumps(settings)
            if not client.startStreaming():raise RuntimeError('Streaming start failed')
            started=True
            while True:
                if failure:raise RuntimeError(failure[0])
                if stop_event.is_set():reason='user_stop';break
                if p.samples is not None and total>=p.samples:reason='target_reached';break
                try:a,seq=packets.get(timeout=min(idle_timeout,.25))
                except queue.Empty:
                    now=time.monotonic()
                    if 'last_data' not in locals():last_data=now
                    if now-last_data>=idle_timeout:raise TimeoutError('No streaming packets')
                    continue
                last_data=time.monotonic()
                if p.samples is not None:a=a[:p.samples-total]
                n=len(a)
                if total==0 or total//1_000_000!=(total+n)//1_000_000:
                    if shutil.disk_usage(path.parent).free<128*1024**2: raise OSError('Disk free space below 128 MiB reserve')
                ds.resize(total+n,axis=0); ds[total:total+n]=a
                log.resize(len(log)+1,axis=0); log[-1]=(seq,total,n); total+=n
            # Stop and check callback errors before marking successful.
        except KeyboardInterrupt:reason='user_interrupt'
        except Exception as e:error=str(e);raise
        finally:
            try:
                if started:client.stopStreaming(); client.wait()
            except Exception as e:error=error or f'Stream stop: {e}';raise
            finally:
                try:
                    if registered:client.removeReceiveDataCallback()
                finally:
                    if failure:error=error or failure[0]
                    f.attrs['samples_written']=total; f.attrs['stop_reason']=reason; f.attrs['error']=error
                    f.attrs['complete']=bool(reason and total>0 and not error and (p.samples is None or total==p.samples))
                    f.flush()
        if error:raise RuntimeError(error)
    return path


def load_h5(path,start=0,stop=None,*,allow_incomplete=False,volts=False):
    with h5py.File(path,'r') as f:
        if not f.attrs['complete'] and not allow_incomplete:raise RuntimeError('Capture incomplete; inspect file attributes')
        ds=f['data']; stop=len(ds) if stop is None else stop
        if not 0<=start<stop<=len(ds):raise ValueError('Invalid sample slice')
        data=ds[start:stop]; fs=float(f.attrs['fs']); names=tuple(json.loads(f.attrs['names_json'])); meta=json.loads(f.attrs['metadata_json']); units=f.attrs['units']; trig=int(f.attrs['trigger_index'])
    meta['slice_start_sample']=start; meta['slice_stop_sample']=stop
    if volts and units=='transport_counts':
        cfg=meta['config']; ids=meta['plan']['channels']; scales=[cfg['channels'][i-1]['stream_scale'] for i in ids]; offsets=[cfg['channels'][i-1]['stream_offset'] for i in ids]
        if any(s is None for s in scales):raise ValueError('Bench-verified stream_scale required for each enabled channel')
        data=data*np.array(scales)+np.array(offsets); units='V'
    # Preserve nominal trigger-relative times even when trigger lies outside slice.
    return Capture(data,fs,names,(trig-start if trig>=0 else (-start if start else None)),meta,units)


def spectrum(data,fs):
    """Windowed amplitude FFT: real one-sided, complex two-sided. Linear units."""
    x=np.asarray(data); n=len(x)
    if x.ndim!=1 or n<4:raise ValueError('Need a 1D record of at least four samples')
    w=np.hanning(n); x=(x-x.mean())*w
    if np.iscomplexobj(x):return np.fft.fftshift(np.fft.fftfreq(n,1/fs)),np.abs(np.fft.fftshift(np.fft.fft(x)))/w.sum()
    a=np.abs(np.fft.rfft(x))/w.sum(); a[1:-1 if n%2==0 else None]*=2
    return np.fft.rfftfreq(n,1/fs),a


def spectral_guard(cap: Capture, max_if_hz=None, threshold_db=-35):
    """Heuristic energy outside declared IF, NOT proof of no aliasing."""
    max_if_hz=cap.meta['config']['max_if_hz'] if max_if_hz is None else max_if_hz
    result={}
    roles={x['name']:x.get('role','signal') for x in cap.meta.get('config',{}).get('channels',[])}
    for name in cap.names:
        if roles.get(name) in ('sync','ramp'):continue
        f,a=spectrum(cap.ch(name),cap.fs); mask=f>max_if_hz
        peak=float(a.max()); outside=float(a[mask].max()) if np.any(mask) else 0.
        db=20*np.log10(max(outside,1e-30)/max(peak,1e-30)) if peak else -np.inf
        result[name]={'out_of_band_dBc':float(db),'flag':bool(peak and db>threshold_db),'peak_hz':float(f[a.argmax()])}
    return result


def compare_rates(a: Capture,b: Capture,tolerance_hz):
    """Compare strongest spectral lines from separate stationary test captures."""
    if a.names!=b.names or a.fs==b.fs:raise ValueError('Matching channel names and distinct rates required')
    return {name: {'peak_a_hz':float(fa),'peak_b_hz':float(fb),'flag':bool(abs(fa-fb)>tolerance_hz)} for name in a.names for fa in [spectrum(a.ch(name),a.fs)[0][np.argmax(spectrum(a.ch(name),a.fs)[1])]] for fb in [spectrum(b.ch(name),b.fs)[0][np.argmax(spectrum(b.ch(name),b.fs)[1])]]}


def iq(cap,i='I',q='Q',remove_dc=False):
    z=cap.ch(i)+1j*cap.ch(q)
    return z-z.mean() if remove_dc else z


def chirp_edges(x,high,low,*,min_spacing=1):
    """Hysteretic rising-edge detector; requires a recorded low before edge."""
    if not high>low or min_spacing<1:raise ValueError('Invalid hysteresis')
    armed=False; edges=[]
    for k,v in enumerate(x):
        if v<=low:armed=True
        elif armed and v>=high:
            if not edges or k-edges[-1]>=min_spacing:edges.append(k)
            armed=False
    return np.asarray(edges,dtype=int)


def chirp_matrix(x,edges,n):
    x=np.asarray(x); valid=[int(k) for k in edges if 0<=k<=len(x)-n]
    if n<1 or not valid:raise ValueError('No complete chirps')
    return np.stack([x[k:k+n] for k in valid])


def range_doppler(z,fs,chirp_period_s,slope_hz_s,carrier_hz):
    """Complex I/Q, repeated linear same-slope chirps, shape (chirps,samples).
    Range axis ignores range-Doppler coupling; sign convention is mixer-dependent.
    """
    z=np.asarray(z)
    if z.ndim!=2 or min(z.shape)<4 or not np.iscomplexobj(z) or min(fs,chirp_period_s,slope_hz_s,carrier_hz)<=0:raise ValueError('Invalid chirp matrix or radar parameters')
    m,n=z.shape; c=299792458.; w=np.hanning(m)[:,None]*np.hanning(n)[None,:]
    rd=np.fft.fftshift(np.fft.fft2(z*w),axes=(0,1))/w.sum()
    r=c*np.fft.fftshift(np.fft.fftfreq(n,1/fs))/(2*slope_hz_s)
    v=c*np.fft.fftshift(np.fft.fftfreq(m,chirp_period_s))/(2*carrier_hz)
    return r,v,rd


def isolated_captures(c, count, directory, interval_s=0):
    """Yield and save individual records. NOT contiguous or deterministic timing."""
    if count<1 or interval_s<0:raise ValueError('Invalid repeat settings')
    if plan(c).mode=='stream':raise ValueError('Use finite capture mode')
    for k in range(count):
        d=acquire(c); d.meta['repeat_index']=k
        d.save(Path(directory)/f'capture_{k:05d}')
        yield d
        if k+1<count:time.sleep(interval_s)
