import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app, numpy as np, pretty_midi, soundfile as sf, tempfile, os

def mk(notes, path):
    pm=pretty_midi.PrettyMIDI(); inst=pretty_midi.Instrument(program=0)
    for st,p,du in notes:
        inst.notes.append(pretty_midi.Note(velocity=110,pitch=p,start=st,end=st+du))
    pm.instruments.append(inst); pm.write(path)

def peaks(path, t0, t1, sr=44100):
    x, r = sf.read(path, dtype='float32')
    if x.ndim>1: x = x.mean(1)
    a=int(t0*sr); b=int(t1*sr); seg=x[a:b]*np.hanning(b-a)
    S=np.abs(np.fft.rfft(seg, 1<<18)); f=np.fft.rfftfreq(1<<18, 1/sr)
    idx=np.argsort(S)[::-1][:6]
    out=[]
    for i in sorted(idx):
        if S[i] > S.max()*0.05: out.append(round(float(f[i]),1))
    # 去重相邻
    keep=[]
    for v in out:
        if not keep or v-keep[-1]>5: keep.append(v)
    return keep

d=tempfile.mkdtemp()
m1=os.path.join(d,'a.mid'); mk([(0.0,69,2.0),(2.2,76,2.0)], m1)   # A4, E5
for name,tem in (("纯律","just"),("平均律","tet")):
    p=os.path.join(d, 'a_%s.wav'%tem)
    cfg=app.Config(wave_type='sine', temperament=tem, use_chord_just=True, use_reverb=False,
                   use_soft_hf=False, use_velocity_timbre=False, use_legato=False, use_lufs=False)
    app.convert_bytes(open(m1,'rb').read(), p, cfg)
    print(name, "A4段:", peaks(p,0.3,1.6), " E5段:", peaks(p,2.5,3.8))
print("理论 A4: 纯律 %.2f / 平均律 %.2f ; E5: 纯律 660.00 / 平均律 %.2f"
      % (app.just_freq(69,9,'major'), app.tet_freq(69), app.tet_freq(76)))

# 负和声：C 大三和弦 -> 应为 G3 / Eb4 / C5
m2=os.path.join(d,'b.mid'); mk([(0.0,60,2.0),(0.0,64,2.0),(0.0,67,2.0)], m2)
p=os.path.join(d,'b_neg.wav')
cfg=app.Config(wave_type='sine', negative_harmony=True, use_reverb=False, use_soft_hf=False,
               use_velocity_timbre=False, use_legato=False, use_lufs=False)
st=app.convert_bytes(open(m2,'rb').read(), p, cfg)
print("负和声 key=%s axis=%s 峰值=%s  期望 196/311/523" % (st['key'], st['negative'], peaks(p,0.3,1.8)))
p2=os.path.join(d,'b_orig.wav')
cfg2=app.Config(wave_type='sine', use_reverb=False, use_soft_hf=False, use_velocity_timbre=False,
                use_legato=False, use_lufs=False)
app.convert_bytes(open(m2,'rb').read(), p2, cfg2)
print("原样          峰值=%s  期望 261/327/392" % (peaks(p2,0.3,1.8),))
