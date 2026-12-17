# -*- coding: utf-8 -*-
import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import app as A
assert A._FAST is not None, "C 内核未加载"
rng = np.random.default_rng(3)
sr = 44100
worst = 0.0
for wtype in ('sine', 'triangle', 'square', 'saw'):
    for bl in (False, True):
        for vt in (False, True):
            for legato in (False, True):
                for fam in (None, 0, 5, 14):
                    for shape in ('const', 'curve'):
                        n = 12345
                        if shape == 'const':
                            f = 261.6256
                        else:
                            f = 261.6256 * 2 ** (np.cumsum(rng.normal(0, 0.0005, n)) / 12)
                        amp = np.float32(0.4) if rng.random() < 0.5 else (0.3 + 0.1 * np.sin(np.linspace(0, 20, n))).astype(np.float32)
                        sp = 1.2345
                        vel = 96
                        w1, e1 = A._synth_py(wtype, f, sr, amp, vel, bl=bl, start_phase=sp, legato=legato, vt=vt, family=fam, pitch=60, length=n)
                        w2, e2 = A.synth(wtype, f, sr, amp, vel, bl=bl, start_phase=sp, legato=legato, vt=vt, family=fam, pitch=60, length=n)
                        d = float(np.max(np.abs(w1.astype(np.float64) - w2.astype(np.float64))))
                        de = abs(float(e1) - float(e2))
                        worst = max(worst, d)
                        assert d < 5e-4, (wtype, bl, vt, legato, fam, shape, d)
                        assert de < 1e-9, (wtype, e1, e2)
print("synth 等价性: 4波形×bl×vt×legato×4音色族×常频/弯音 = 128 组全部通过, max|Δ|=%.2e" % worst)

# 混音等价
for stereo in (True, False):
    N = 50000
    a1 = np.zeros((N, 2), dtype=np.float32) if stereo else np.zeros(N, dtype=np.float32)
    a2 = a1.copy()
    w = rng.normal(0, 0.2, 30000).astype(np.float32)
    s0 = 1000
    gl, gr = np.float32(0.7071), np.float32(0.7071)
    s1 = min(s0 + len(w), N); seg = w[:s1 - s0]
    if stereo:
        a1[s0:s1, 0] += seg * gl; a1[s0:s1, 1] += seg * gr
        A._FAST.mix_note(a2.ctypes.data, 1, N, s0, seg.ctypes.data, len(seg), float(gl), float(gr), None, 0)
    else:
        a1[s0:s1] += seg
        A._FAST.mix_note(a2.ctypes.data, 0, N, s0, seg.ctypes.data, len(seg), 0.0, 0.0, None, 0)
    assert np.max(np.abs(a1 - a2)) < 1e-6
print("mix_note 等价性: 通过")

# 混响等价（用较小长度验证）
n = 50000
audio0 = rng.normal(0, 0.1, (n, 2)).astype(np.float32)
for stereo in (True, False):
    x = audio0 if stereo else np.ascontiguousarray(audio0[:, 0])
    a1 = x.copy(); a2 = x.copy()
    t0 = time.time(); b1 = A._apply_reverb_py(a1, 44100, wet=0.12); t1 = time.time()
    b2 = A.apply_reverb(a2, 44100, wet=0.12); t2 = time.time()
    d = float(np.max(np.abs(b1.astype(np.float64) - b2.astype(np.float64))))
    print("混响等价 stereo=%s max|Δ|=%.2e  py %.2fs → C %.3fs" % (stereo, d, t1 - t0, t2 - t1))
    assert d < 5e-5, d
print("全部等价性测试通过")
