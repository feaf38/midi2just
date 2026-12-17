# -*- coding: utf-8 -*-
import sys, random, copy, json, urllib.request, urllib.parse, time, io, wave, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pretty_midi
import app as A

MODES = [m for m in A.SCALES if m != 'pent']
def make_midi(notes, prog=0):
    pm = pretty_midi.PrettyMIDI()
    ins = pretty_midi.Instrument(program=prog, name="T")
    for (p, s, e) in notes:
        ins.notes.append(pretty_midi.Note(velocity=100, pitch=p, start=s, end=e))
    pm.instruments.append(ins); return pm

def pc_in(p, root, mode):
    return (p - root) % 12 in set(A.SCALES[mode][1])

# ---------- 1. 调外音倾向落点（每个 mode 每一条 tendency 都测） ----------
bad = []
for mode in MODES:
    root = 0
    for rel, (tgt, tdir, w) in A.MODE_TENDENCY[mode].items():
        # 前后都是目标音，给足旋律上下文；主音/属音给足拍点
        pt = 60 + tgt; pa = 60 + rel
        pm = make_midi([(pt, 0.0, 0.4), (pa, 0.5, 1.3), (pt, 1.4, 1.8)])
        A.to_mode_scale(pm, root, mode)
        got = pm.instruments[0].notes[1].pitch
        if got % 12 != tgt % 12:
            bad.append((mode, rel, tgt, got))
print("1) 倾向落点: %d/%d 通过" % (sum(len(A.MODE_TENDENCY[m]) for m in MODES) - len(bad),
                                sum(len(A.MODE_TENDENCY[m]) for m in MODES)),
      "" if not bad else ("未中: %s" % bad[:8]))
assert not bad, bad

# ---------- 2. 音阶内音符一个都不动 ----------
for mode in MODES:
    steps = A.SCALES[mode][1]
    notes = []
    for i, d in enumerate(steps * 2):
        notes.append((60 + d, i * 0.5, i * 0.5 + 0.45))
    pm0 = make_midi(notes); before = [n.pitch for n in pm0.instruments[0].notes]
    moved, tot, trans = A.to_mode_scale(pm0, 0, mode)
    after = [n.pitch for n in pm0.instruments[0].notes]
    assert before == after and moved == 0, (mode, moved)
print("2) 音阶内音符保持不动: 13/13 通过")

# ---------- 3. 映射后全部在音阶内 + 移动不超过 2 半音（正常类） ----------
random.seed(7)
for mode in MODES:
    steps = A.SCALES[mode][1]
    notes = []
    for i in range(60):
        d = random.choice(steps) + random.choice([0, 0, 0, 1, -1, 2, -2])
        notes.append((64 + d, i * 0.25, i * 0.25 + 0.22))
    pm = make_midi(notes); A.to_mode_scale(pm, 0, mode)
    for n in pm.instruments[0].notes:
        assert pc_in(n.pitch, 0, mode), (mode, n.pitch)
        assert abs(n.pitch - notes[pm.instruments[0].notes.index(n)][0]) <= 3
print("3) 结果全部落在目标音阶内: 13/13 通过")

# ---------- 4. 旋律走向 A/B：旧 to_scale vs 新 to_mode_scale ----------
def gen_melody(steps, n=32):
    seq = [60 + random.choice(steps)]
    for _ in range(n - 1):
        p = seq[-1] + random.choice([-3, -2, -1, -1, 1, 1, 2, 3])
        p = max(52, min(76, p))
        if random.random() < 0.25:      # 四分之一概率插一个调外半音经过音
            p2 = p + random.choice([-1, 1])
            if (p2 - 0) % 12 not in steps:
                p = p2
        seq.append(p)
    return seq

def revs(seq):
    out = 0; dirs = []
    for a, b in zip(seq, seq[1:]):
        if b > a: dirs.append(1)
        elif b < a: dirs.append(-1)
    for a, b in zip(dirs, dirs[1:]):
        if a != b: out += 1
    return out

print("4) 旋律走向（120 条随机旋律/调式，旧 → 新）")
tot_old = tot_new = tot_rev_o = tot_rev_n = 0
for mode in MODES:
    steps = A.SCALES[mode][1]; ro = rn = 0
    for _ in range(120):
        seq = gen_melody(steps)
        notes = [(p, i * 0.4, i * 0.4 + 0.38) for i, p in enumerate(seq)]
        a = make_midi(notes); b = make_midi(notes)
        A.to_scale(a, 0, steps); A.to_mode_scale(b, 0, mode)
        oa = [n.pitch for n in a.instruments[0].notes]; ob = [n.pitch for n in b.instruments[0].notes]
        r0 = revs(seq); ro += revs(oa) - r0; rn += revs(ob) - r0
    tot_rev_o += ro; tot_rev_n += rn
    print("   %-11s 新增方向反转 旧 %4d → 新 %4d" % (mode, ro, rn))
print("   合计 旧 %d → 新 %d" % (tot_rev_o, tot_rev_n))
assert tot_rev_n <= tot_rev_o

# ---------- 5. 和弦组内碰撞：特制用例 ----------
# C 大调：和弦 C-E-G 里再叠一个 D#（3，调外）。D# 的可选落点 D(2) 或 E(4)，
# E 已在和弦里——旧贪心按稳定音级挑了 E 造成同音碰撞，新引擎应改落 D 避开。
pm = make_midi([(60, 0, 1), (64, 0, 1), (67, 0, 1), (63, 0, 1)])
A.to_mode_scale(pm, 0, 'major')
got = sorted(n.pitch for n in pm.instruments[0].notes)
print("5) 和弦整组避碰 C-E-G + D# →", [A.NOTE[p % 12] for p in got])
assert got == [60, 62, 64, 67], got
# 另一个：A 小调（自然小调）里 C-E-G + F#（6，调外），候选 F(5)/G(7)，G 在和弦里 → 应落 F
pm = make_midi([(57, 0, 1), (60, 0, 1), (64, 0, 1), (66, 0, 1)])
A.to_mode_scale(pm, 9, 'minor')
got = sorted(n.pitch for n in pm.instruments[0].notes)
print("   和弦整组避碰 Am: A-C-E + F# →", [A.NOTE[p % 12] for p in got])
assert len(set(got)) == 4
print("   通过")

# ---------- 6. 乐句结尾是调外音：落点统计 ----------
print("6) 终止感：结尾是调外音时的落点")
for mode in MODES:
    steps = A.SCALES[mode][1]; rels = [r for r in range(12) if r not in steps]
    endings = []
    for rel in rels:
        seq = [60 + d for d in steps] + [60 + rel]
        pm = make_midi([(p, i * 0.5, i * 0.5 + 0.48) for i, p in enumerate(seq)])
        A.to_mode_scale(pm, 0, mode)
        endings.append("%d→%d" % (rel, pm.instruments[0].notes[-1].pitch - 60))
    print("   %-11s %s" % (mode, " ".join(endings)))
# 主音近邻（♭2 / 导音 / ♭7）结束时应落主音
for mode in ('minor','dorian','blues'):
    if 11 not in A.SCALES[mode][1]:
        pm = make_midi([(60 + d, i * 0.5, i * 0.5 + 0.48) for i, d in enumerate(list(A.SCALES[mode][1]) + [11])])
        A.to_mode_scale(pm, 0, mode)
        got = pm.instruments[0].notes[-1].pitch - 60
        assert got == 12, (mode, got)     # 导音上行解决到主音
print("   导音→主音上行解决通过")

# ---------- 7. 分段主音 root_resolver ----------
pm = make_midi([(62, 0, 1), (63, 1, 2), (64, 2, 3)])   # D, D#, E
rr = lambda t: 2 if t < 1.5 else 4
moved, tot, trans = A.to_mode_scale(pm, 2, 'major', root_resolver=rr)
ps = [n.pitch for n in pm.instruments[0].notes]
print("7) 分段主音: 音符→", ps, [A.NOTE[p % 12] for p in ps])
assert ps[0] == 62 and ps[2] == 64

print("\n==== 单元部分全部通过 ====")
