#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MIDI → 纯律波形 在线转换服务
算法来自用户脚本（调式识别 / 和弦感知纯律 / legato / 相位连续 / CC10 CC7 / LUFS / FLAC），
外层加：异步任务 + 进度轮询 + WAV/FLAC 下载。

相比于原脚本修掉的两个问题：
  1) 原脚本在“未启用分段识别”时，会在每个音符里重新调用 estimate_key(md)（整曲扫一遍 + 12×7 相关系数），
     一首 3000 音符的曲子等于扫 3000 遍，实测直接卡死。这里改成整曲只算一次，结果复用。
  2) 主缓冲区用 float32（原来 float64 在 8 分钟立体声下要 400MB 以上，1.7G 小机器会 OOM）。
"""
import io
import os
import math
import bisect
import itertools
import re
import json
import time
import uuid
import shutil
import threading
import traceback
import urllib.parse
from dataclasses import dataclass, asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt
import pretty_midi

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "out")
MAX_MIDI_BYTES = 8 * 1024 * 1024

# ================= C 热路径内核（libfastsynth.so） =================
# 波形合成 / 混音 / 混响用 C 实现，接口与原 numpy 版逐条对应；
# 编译失败或 .so 缺失时自动退回纯 Python/numpy 路径。
_FAST = None
def _load_fast():
    try:
        import ctypes
        p = os.path.join(HERE, "libfastsynth.so")
        if not os.path.isfile(p):
            return None
        lib = ctypes.CDLL(p)
        lib.synth_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int,
            ctypes.c_double, ctypes.c_void_p, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.synth_c.restype = ctypes.c_int
        lib.mix_note.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong,
            ctypes.c_void_p, ctypes.c_longlong, ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_int]
        lib.mix_note.restype = None
        lib.reverb_c.argtypes = [ctypes.c_void_p, ctypes.c_longlong, ctypes.c_int,
                                 ctypes.c_double, ctypes.c_double]
        lib.reverb_c.restype = ctypes.c_int
        return lib
    except Exception:
        return None
_FAST = _load_fast()

MAX_DURATION = 600.0          # 秒，超过直接拒绝（1.7G 内存 + 单核跑不动）
MAX_NOTES = 40000
MAX_SAMPLES = 27000000       # 单声道采样数上限：600 秒 @44.1k ≈ 2646 万，再多就吃不住内存

# ================= 数据表 =================
NOTE = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
BASE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_J = lambda *p: {i: p[i] for i in range(12)}
MAJ = _J(1, 16 / 15, 9 / 8, 6 / 5, 5 / 4, 4 / 3, 45 / 32, 3 / 2, 8 / 5, 5 / 3, 9 / 5, 15 / 8)
MIN = {**MAJ, 6: 64 / 45}
# 每个调式用自己的音阶 profile：把“音级重要度”铺到该调式的实际音高上。
# 原来所有调式共用一张大调 profile 只做旋转，而 dorian/phrygian/mixolydian 本来就是大调的旋转，
# 转完高度相关，判出来永远是大调（或小调），七个调式白列。
DEG_W = [5.0, 2.2, 3.6, 2.0, 4.4, 2.2, 2.0]      # 1 2 3 4 5 6 7 的相对权重
MODE_STEPS = {
    'major':      [0, 2, 4, 5, 7, 9, 11],
    'minor':      [0, 2, 3, 5, 7, 8, 10],
    'dorian':     [0, 2, 3, 5, 7, 9, 10],
    'phrygian':   [0, 1, 3, 5, 7, 8, 10],
    'mixolydian': [0, 2, 4, 5, 7, 9, 10],
    'pent_major': [0, 2, 4, 7, 9],
    'pent_minor': [0, 3, 5, 7, 10],
}


def _profile(steps, floor=0.5):
    p = np.full(12, floor, dtype=float)
    w = DEG_W if len(steps) == 7 else [5.0, 2.6, 3.8, 4.4, 2.6]
    for st, ww in zip(steps, w):
        p[st % 12] = ww
    return p


# 五声的“音高→比例”仍用完整纯律表：不在五声里的音也该按纯律走，不该被硬拽到邻近音
PENT_M = MAJ
MODES = {
    'major':      (_profile(MODE_STEPS['major']), '大调', MAJ),
    'minor':      (_profile(MODE_STEPS['minor']), '小调', MIN),
    'dorian':     (_profile(MODE_STEPS['dorian']), '多利亚', MAJ),
    'phrygian':   (_profile(MODE_STEPS['phrygian']), '弗里几亚', MAJ),
    'mixolydian': (_profile(MODE_STEPS['mixolydian']), '混合利底亚', MAJ),
    'pent_major': (_profile(MODE_STEPS['pent_major'], 0.3), '大调五声', PENT_M),
    'pent_minor': (_profile(MODE_STEPS['pent_minor'], 0.3), '小调五声',
                   {**PENT_M, 3: 6 / 5, 5: 4 / 3, 10: 9 / 5}),
}
CHORD_JUST = {
    'major': {0: 1, 4: 5 / 4, 7: 3 / 2},     # 4:5:6
    'minor': {0: 1, 3: 6 / 5, 7: 3 / 2},     # 10:12:15
    'dim':   {0: 1, 3: 6 / 5, 6: 64 / 45},
    'aug':   {0: 1, 4: 5 / 4, 8: 8 / 5},
}
WAVES = {'1': ('sine', '正弦波'), '2': ('square', '方波'),
         '3': ('triangle', '三角波'), '4': ('sawtooth', '锯齿波')}
WAVE_CN = {v[0]: v[1] for v in WAVES.values()}

# ================= 波形自动分配 =================
# 多轨文件选「自动分配」(wave=auto) 时，按每条音轨的 GM 音色族 + 音区 + 复音密度
# 从四种波形里挑听感最合适的：正弦最纯净（笛、铺底、贝斯），三角柔和带少量奇次
# 谐波（钢琴、弦乐、吉他、色彩打击乐），方波空心（风琴、簧管、打击乐），
# 锯齿最明亮（铜管、吉他、合成主音、音效）。
AUTO_WAVE_BY_FAMILY = {
    0: 'triangle',    # 钢琴
    1: 'triangle',    # 色彩打击乐
    2: 'square',      # 风琴
    3: 'triangle',    # 吉他（纯律和弦里锯齿容易毛）
    4: 'sine',        # 贝斯
    5: 'triangle',    # 弦乐
    6: 'triangle',    # 合奏
    7: 'sawtooth',    # 铜管
    8: 'square',      # 簧管
    9: 'sine',        # 管乐
    10: 'sawtooth',   # 合成主音
    11: 'sine',       # 合成铺底
    12: 'sawtooth',   # 合成音效
    13: 'triangle',   # 民族乐器
    14: 'square',     # 打击乐
    15: 'sawtooth',   # 音效
}


def auto_wave(family, notes):
    """按音色族 + 音区 + 复音密度，为一条音轨挑听感最合适的波形。"""
    w = AUTO_WAVE_BY_FAMILY.get(int(family) % 16, 'triangle')
    if not notes:
        return w
    # 按音长加权的平均音高：整条轨偏高的，别用最亮的锯齿/方波，刺耳
    tot = sum(max(0.001, n.end - n.start) for n in notes)
    mean_pitch = sum(n.pitch * max(0.001, n.end - n.start) for n in notes) / tot if tot else 60.0
    if mean_pitch >= 80:                 # G#5 以上
        if w == 'sawtooth':
            w = 'triangle'
        elif w == 'square' and mean_pitch >= 84:
            w = 'triangle'
    if mean_pitch >= 88 and w == 'triangle':   # E6 以上改用最干净的正弦
        w = 'sine'
    # 低音区：锯齿泛音太密会发浑，退到三角
    if mean_pitch <= 40 and w == 'sawtooth':
        w = 'triangle'
    # 复音密度：同轨常同时 3 个音以上（和弦轨）时，锯齿容易糊，退到三角
    ev = []
    for n in notes:
        ev.append((n.start, 1))
        ev.append((n.end, -1))
    ev.sort(key=lambda e: (e[0], e[1]))      # 同刻先松后按，避免把首尾相接算成叠音
    cur = mx = 0
    for _, dlt in ev:
        cur += dlt
        if cur > mx:
            mx = cur
    if mx >= 3 and w == 'sawtooth':
        w = 'triangle'
    if mx >= 5 and w == 'square':            # 五音以上大和弦：方波的奇次谐波会打架
        w = 'triangle'
    return w


# ================= 配置 =================
@dataclass
class Config:
    wave_type: str = 'sine'
    sample_rate: int = 44100
    a4: float = 440.0
    bandlimited: bool = False
    stereo: bool = True
    segment_key: bool = False
    segment_window: float = 8.0
    use_chord_just: bool = True
    use_legato: bool = True
    use_phase_continuity: bool = True
    use_cc10_pan: bool = True
    use_cc7_volume: bool = True
    use_lufs: bool = True
    use_flac: bool = False
    use_velocity_timbre: bool = True   # 力度→音色（重音更亮）
    use_instrument_decay: bool = True  # 乐器响度衰减（按 GM 16 音色族还原）
    use_soft_hf: bool = True           # 高频柔化（混音后整体滚降）
    use_reverb: bool = True            # 小型房间混响
    temperament: str = 'just'          # 'just' 纯律 / 'tet' 十二平均律
    negative_harmony: bool = False      # 负和声：沿主音-属音轴镜像音高
    scale_mode: str = 'off'             # 音阶调式（见 SCALES），'off' = 不改音
    scale_root: int = -1                # 主音/宫音音级 0..11，-1 = 自动
    reverse: bool = False               # 倒放（逆行）：整条时间轴镜像后再走律制/调式


def _int_arg(v, default):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def validate_config(cfg):
    """接口和直接调用共用参数校验，避免非法值卡死任务或生成无声文件。"""
    if cfg.wave_type not in WAVE_CN and cfg.wave_type != 'auto':
        raise ValueError("未知波形")
    if not isinstance(cfg.sample_rate, int) or not (8000 <= cfg.sample_rate <= 192000):
        raise ValueError("采样率需在 8000–192000 Hz 之间")
    if not math.isfinite(cfg.a4) or not (220.0 <= cfg.a4 <= 880.0):
        raise ValueError("A4 基准需在 220–880 Hz 之间，且必须是有限数字")
    if cfg.segment_key and (not math.isfinite(cfg.segment_window)
                            or not (1.0 <= cfg.segment_window <= 60.0)):
        raise ValueError("分段调式窗口需在 1–60 秒之间，不能为 0 或负数")


# ================= 调式识别 =================
def estimate_key(md, window=None):
    def hist(notes):
        h = np.zeros(12)
        for n in notes:
            d = n.end - n.start
            if d > 0:
                h[n.pitch % 12] += np.log1p(d) * (n.velocity / 127 + 0.2)
        return h

    all_notes = [n for i in md.instruments if not i.is_drum for n in i.notes]
    if not all_notes:
        return (0, 'major', 'C 大调') if window is None else []

    def best(h):
        if h.sum() == 0:
            return 0, 'major'
        sc, t, m = -np.inf, 0, 'major'
        for tn in range(12):
            sh = np.roll(h, -tn)
            for mode, (prof, _, _) in MODES.items():
                if np.std(sh) < 1e-9 or np.std(prof) < 1e-9:
                    continue
                c = np.corrcoef(sh, prof)[0, 1]
                if c > sc:
                    sc, t, m = c, tn, mode
        return t, m

    if window is None:
        t, m = best(hist(all_notes))
        return t, m, "%s %s" % (NOTE[t], MODES[m][1])

    end = md.get_end_time()
    segs = []
    t0 = 0.0
    while t0 < end:
        t1 = t0 + window
        notes = [n for n in all_notes if n.start < t1 and n.end > t0]
        if notes:
            t, m = best(hist(notes))
            segs.append((t0, t1, t, m))
        t0 += window / 2
    if len(segs) >= 3:
        for i in range(1, len(segs) - 1):
            if segs[i - 1][2] == segs[i + 1][2] != segs[i][2]:
                segs[i] = (segs[i][0], segs[i][1], segs[i - 1][2], segs[i - 1][3])
    return segs


def mode_at(segs, t):
    """段是按时间递增的，二分找，别每个音符都从头扫"""
    if not segs:
        return 0, 'major'
    i = bisect.bisect_right(_seg_starts(segs), t) - 1
    if i < 0:
        return segs[0][2], segs[0][3]
    t0, t1, tn, m = segs[i]
    if t0 <= t < t1:
        return tn, m
    return segs[-1][2], segs[-1][3]


_SEG_CACHE = {}


def _seg_starts(segs):
    key = id(segs)
    got = _SEG_CACHE.get(key)
    if got is None or got[0] is not segs:
        got = ([s[0] for s in segs], segs)
        _SEG_CACHE.clear()      # 只留一份，避免 id 复用出错
        _SEG_CACHE[key] = got
    return got[0]


# ================= 和弦检测 =================
TRIADS = (('major', (0, 4, 7)), ('minor', (0, 3, 7)), ('dim', (0, 3, 6)), ('aug', (0, 4, 8)))


def detect_chords(md, grid=0.1, min_cover=0.5):
    """按网格统计发声音级，给 24 个三和弦打分取最高。

    原来的写法每个网格点都重扫全部音符（3 分钟 4000 音符 ≈ 720 万次 Python 循环），
    这里改成差分数组：每个音符只在“进入、离开”两个位置打标记，再前缀和，O(N + 网格)。
    打分也比“第一个命中就 break”稳：允许和弦外加音（七音、九音），按覆盖率排序，
    同样覆盖率时优先大三和弦，避免同一堆音随机判成增三。
    """
    end = md.get_end_time()
    notes = [(n.start, n.end, n.pitch % 12)
             for i in md.instruments if not i.is_drum for n in i.notes]
    chords = {}
    if not notes or end <= 0:
        return chords, grid

    G = int(end / grid) + 2
    cnt = np.zeros((G, 12), dtype=np.int32)
    for s0, e0, pc in notes:
        a = max(0, int(np.ceil(s0 / grid)) - 1)          # s <= (gi+1)*grid
        b = min(G - 1, int(np.ceil(e0 / grid)) - 1)      # e > gi*grid
        if b < a:
            continue
        cnt[a:b + 1, pc] += 1

    for gi in range(G):
        row = cnt[gi]
        total = int(row.sum())
        if total < 2:
            continue
        rel = [(pc, int(row[pc])) for pc in np.nonzero(row)[0]]
        pcs = {pc for pc, _ in rel}
        best, best_score = None, -1e9
        for root in pcs:
            for qual, tmpl in TRIADS:
                tones = [(root + t) % 12 for t in tmpl]
                covered = sum(row[t] for t in tones)
                if covered < 2:
                    continue
                cover = covered / total
                if cover < min_cover:
                    continue
                extra = total - covered
                score = cover - 0.35 * (extra / total)
                if qual in ('dim', 'aug'):
                    score -= 0.18                        # 三和弦里增三、减三更少见
                if score > best_score:
                    best, best_score = (int(root), qual), score
        if best:
            chords[gi] = best
    return chords, grid


def chord_at(chords, grid, t):
    return chords.get(int(t / grid))


# ================= 踏板 / 合并 =================
def extend_pedal(inst):
    ccs = sorted([c for c in (inst.control_changes or []) if c.number == 64], key=lambda c: c.time)
    if not ccs:
        return
    ivs, down = [], None
    for c in ccs:
        if c.value >= 64 and down is None:
            down = c.time
        elif c.value < 64 and down is not None:
            ivs.append((down, c.time)); down = None
    if down is not None:
        ivs.append((down, float('inf')))
    if not ivs:
        return
    ivs.sort()
    j = 0
    for n in sorted(inst.notes, key=lambda x: x.start):
        # 音符按时间递增，踏板区间也递增：只往前推指针，不用每个音符都从 0 开始扫
        while j < len(ivs) and ivs[j][1] <= n.start:
            j += 1
        if j < len(ivs) and ivs[j][0] <= n.start < ivs[j][1]:
            d, u = ivs[j]
            if u > 1e9:
                # 踩到底没松（或曲子结尾没写 CC64 off）：给一段自然余韵
                n.end = max(n.end, n.end + 1.2)
            else:
                # 延到松踏板那一刻；再兜个 8 秒上限，防止脏数据把音符拉到几分钟
                n.end = max(n.end, min(u, n.start + 8.0))


def merge_same_pitch(notes, gap=0.005):
    """同音高的音符真正重叠/几乎零间隔时合并成一个（延音、重复触发），
    间隔 5ms 以内的才算同一长音；更远的快速重复音保留，别把两个音吃成一个。"""
    by = {}
    for n in notes:
        by.setdefault(n.pitch, []).append(n)
    out = []
    for ns in by.values():
        ns.sort(key=lambda x: x.start)
        cur = ns[0]
        for n in ns[1:]:
            if n.start <= cur.end + gap:
                cur.end = max(cur.end, n.end)
                cur.velocity = max(cur.velocity, n.velocity)
            else:
                out.append(cur); cur = n
        out.append(cur)
    out.sort(key=lambda n: n.start)
    return out


# ================= 曲线 =================
def pitch_curve(note, bends, sr, n):
    """弯音按时间插值；音符开始前沿用最近的弯音，首个事件前默认为 0。

    np.interp 内部二分定位，不用为每个音符 Python 遍历整条音轨。旧版手切窗口时，
    若上一事件早于 note.start-20ms、下一事件落在音符内，会把下一事件的值错误地
    套到整个音头。
    """
    if bends is None:
        return np.zeros(n)
    ts, vs = bends
    if not len(ts):
        return np.zeros(n)
    t = note.start + np.arange(n) / sr
    return np.interp(t, ts, vs, left=0.0, right=vs[-1])


def automation_curve(note, events, sr, n, default):
    """通用 CC 自动化：首个事件前用默认值，事件之间线性插值，末尾保持最后值。"""
    if events is None:
        return default
    ts, vs = events
    if not len(ts):
        return default
    # 音符区间内没有事件拐点时直接返回标量常数（绝大多数 CC 是整轨常值），
    # 免掉每个音符一次 np.interp 和一整条数组乘法。
    i0 = int(np.searchsorted(ts, note.start, side='right'))
    i1 = int(np.searchsorted(ts, note.end, side='left'))
    if i0 == i1:
        return float(default if i0 == 0 else vs[i0 - 1])
    t = note.start + np.arange(n) / sr
    return np.interp(t, ts, vs, left=default, right=vs[-1])


def expr_curve(note, cc11, sr, n):
    """CC11 表情按时间插值；第一个事件前用 MIDI 默认值 127（即 1.0）。"""
    return automation_curve(note, cc11, sr, n, 1.0)


def track_pan(inst, fallback=0.0):
    ccs = [c for c in (inst.control_changes or []) if c.number == 10]
    if not ccs:
        return fallback
    ccs.sort(key=lambda c: c.time)
    return (ccs[0].value - 64) / 64.0


def track_volume(inst):
    ccs = [c for c in (inst.control_changes or []) if c.number == 7]
    if not ccs:
        return 1.0
    ccs.sort(key=lambda c: c.time)
    return ccs[0].value / 127.0


# ================= 频率 =================
def just_freq(pitch, tonic, mode, a4=440.0):
    pitch, tonic = int(pitch), int(tonic)      # 别让 numpy 整数进来：2**负数 会抛错
    diff = pitch - (tonic + 48)
    return a4 * 2 ** ((tonic + 48 - 69) / 12) * MODES[mode][2][diff % 12] * 2 ** (diff // 12)


# 和弦外的延伸音也按和弦根音算，否则属七的七音按主音算成 9/5，
# 跟根音的 3/2 之间会明显打拍。4:5:6:7 的七音就是 7/4。
TENSIONS = {10: 7 / 4, 2: 9 / 8, 5: 4 / 3, 9: 5 / 3, 1: 16 / 15, 6: 45 / 32, 8: 8 / 5, 11: 15 / 8}


def chord_freq(pitch, root, quality, tonic, mode, a4=440.0):
    pitch, root = int(pitch), int(root)
    pc_rel_root = (pitch - root) % 12
    ratio = CHORD_JUST[quality].get(pc_rel_root)
    if ratio is None:
        ratio = TENSIONS.get(pc_rel_root)
    if ratio is not None:
        root_midi = root + 48
        base = a4 * 2 ** ((root_midi - 69) / 12)
        diff = pitch - root_midi
        return base * ratio * 2 ** (diff // 12)
    return just_freq(pitch, tonic, mode, a4)


# ================= 律制 / 负和声 =================
# 负和声镜像后调式要跟着翻：大调 ↔ 小调（同主音），五声同理；
# 其他调式没有严格的对称对应，按明暗各自归到最接近的一侧。
NEG_MODE = {'major': 'minor', 'minor': 'major', 'dorian': 'minor', 'phrygian': 'major',
            'mixolydian': 'major', 'pent_major': 'pent_minor', 'pent_minor': 'pent_major'}


def tet_freq(pitch, a4=440.0):
    """十二平均律：每半音严格 ×2^(1/12)，不加任何纯律修正。"""
    return a4 * 2.0 ** ((int(pitch) - 69) / 12.0)


def negative_mirror(md, tonic):
    """负和声：把音高沿「主音–属音」中线镜像。

    轴取主音与属音的正中（主音 + 3.5 半音），映射 p -> 2*轴 - p，
    再按八度拉回原音区（不改变旋律走向的远近，只翻上下）。
    返回轴名，例如 C 大调返回 "C–G"。
    """
    axis = int(tonic) + 3.5
    for inst in md.instruments:
        if inst.is_drum:
            continue
        for nt in inst.notes:
            v = 2.0 * axis - nt.pitch
            v += 12.0 * round((nt.pitch - v) / 12.0)
            nt.pitch = int(max(0, min(127, round(v))))
    return "%s–%s" % (NOTE[int(tonic) % 12], NOTE[(int(tonic) + 7) % 12])


# ================= 音阶调式（把音阶外的音挪进来） =================
# 每个音阶 = 相对主音的半音台阶；宫商角徵羽单独标注。顺序即页面下拉的顺序。
SCALES = {
    'pent':       ('中国五声', (0, 2, 4, 7, 9), ('宫', '商', '角', '徵', '羽')),
    'major':      ('自然大调', (0, 2, 4, 5, 7, 9, 11), None),
    'minor':      ('自然小调', (0, 2, 3, 5, 7, 8, 10), None),
    'dorian':     ('多利亚', (0, 2, 3, 5, 7, 9, 10), None),
    'phrygian':   ('弗里几亚', (0, 1, 3, 5, 7, 8, 10), None),
    'lydian':     ('利底亚', (0, 2, 4, 6, 7, 9, 11), None),
    'mixolydian': ('混合利底亚', (0, 2, 4, 5, 7, 9, 10), None),
    'locrian':    ('洛克里亚', (0, 1, 3, 5, 6, 8, 10), None),
    'harm_minor': ('和声小调', (0, 2, 3, 5, 7, 8, 11), None),
    'mel_minor':  ('旋律小调', (0, 2, 3, 5, 7, 9, 11), None),
    'in_scale':   ('日本都节', (0, 1, 5, 7, 10), None),
    'hijaz':      ('阿拉伯 Hijaz', (0, 1, 4, 5, 7, 8, 10), None),
    'blues':      ('布鲁斯', (0, 3, 5, 6, 7, 10), None),
    'whole':      ('全音阶', (0, 2, 4, 6, 8, 10), None),
}
# 调式 → 相对大调主音（宫）的偏移：小调类以关系大调为宫（只用于五声，按五声调式判断宫音）
REL_MAJOR = {'major': 0, 'mixolydian': 5, 'dorian': 10,
             'minor': 3, 'phrygian': 8, 'pent_minor': 3, 'pent_major': 0}


def to_scale(md, root, steps):
    """调式化：把音阶外的音移到最近的音阶音上，按"最佳听感"挑落点。

    每个音阶外的音在 ±2 半音内有 1~2 个音阶音可去（全音阶/五声恰好两个）。
    打分三件事：
      1) 移动距离（半音）越大越差；
      2) 保持旋律走向：原音是朝下一个音去的（或顺着上一个音来的），
         就选同一侧的音，别把平顺的旋律掰成折线；
      3) 仍平手时，主音 / 属音 / 三音这些稳的音级略微优先。
    返回 (移动数, 总音符数, {"原→新": 次数})。
    """
    steps = tuple(steps)
    pcset = {(root + d) % 12 for d in steps}
    # 稳定音级加分：主音 0.03、属音 0.02、三音 0.01、二级/五级音 0.005（不在音阶里的忽略）
    prefer = {}
    for d, w in ((0, 0.03), (7, 0.02), (4, 0.01), (3, 0.01), (2, 0.005), (5, 0.005), (9, 0.005)):
        pc = (root + d) % 12
        if d in steps and pc not in prefer:
            prefer[pc] = w
    # 兜底：太小的音阶（比如五声）把每个音阶音都给一点，避免完全平手时抖动
    for pc in pcset:
        prefer.setdefault(pc, 0.001)
    total = moved = 0
    trans = {}
    for inst in md.instruments:
        if inst.is_drum:
            continue
        notes = sorted(inst.notes, key=lambda n: (n.start, n.pitch))
        total += len(notes)
        for i, nt in enumerate(notes):
            if nt.pitch % 12 in pcset:
                continue
            prev_p = next_p = None
            for j in range(i - 1, -1, -1):
                if notes[j].start < nt.start - 1e-6:
                    prev_p = notes[j].pitch
                    break
            for j in range(i + 1, len(notes)):
                if notes[j].start >= nt.end - 1e-6:
                    next_p = notes[j].pitch
                    break
            cands = [p for p in range(nt.pitch - 2, nt.pitch + 3) if p % 12 in pcset]
            if not cands:      # 音阶里相邻两音间隔 >2 的极端情况，再放宽到 ±3
                cands = [p for p in range(nt.pitch - 3, nt.pitch + 4) if p % 12 in pcset]
            if not cands:
                continue
            best = None
            for p in cands:
                side = p - nt.pitch
                c = abs(side)
                if next_p is not None:
                    d = next_p - nt.pitch
                    if d and side * d < 0:          # 往下一个音的反方向去了
                        c += 1.1
                if prev_p is not None:
                    d = nt.pitch - prev_p
                    if d and side * d < 0:          # 把来时的走向掰回去了
                        c += 1.1
                c -= prefer.get(p % 12, 0.0)
                if best is None or c < best[0]:
                    best = (c, p)
            if best is None:
                continue
            oldp = nt.pitch
            nt.pitch = best[1]
            moved += 1
            k = "%s→%s" % (NOTE[oldp % 12], NOTE[nt.pitch % 12])
            trans[k] = trans.get(k, 0) + 1
    return moved, total, trans


def to_pentatonic(md, gong, root_resolver=None):
    """中国五声专用映射：不是单纯“就近吸到五声”，而是按乐理上下文选落点。

    规则按重要度排列：
      1) 保留旋律走向，避免把上行/下行掰成折线；
      2) 偏音按倾向解决（4→3、7→1，升号类偏音倾向向上）；
      3) 强拍、长音、乐句结尾更偏好宫/徵，低音声部优先保住宫/徵；
      4) 同一个和弦整体选组合，避免两个不同声部被挤成同音或八度重叠；
      5) 开启分段调式时，自动宫音可以随段落改变。

    返回与 to_scale 相同：(移动数, 总音符数, {"原→新": 次数})。
    """
    steps = tuple(SCALES['pent'][1])
    # 相对宫音的偏音 → 倾向移动方向。五声之外的 4(F) 向下到 3(E)，
    # 7(B) 向上到 1(C)；C#/D#/F#/G# 这些“升高”的偏音默认继续向上解决。
    tendency = {1: 1, 3: 1, 5: -1, 6: 1, 8: 1, 10: -1, 11: 1}
    stable = {0: .040, 7: .030, 2: .012, 9: .012, 4: .008}
    onbeat = {0: .100, 7: .060, 2: .025, 9: .020, 4: .015}
    cadence = {0: .300, 7: .160, 9: .060, 2: .050, 4: .030}
    bass = {0: .160, 7: .100, 2: .020, 9: .020, 4: .015}

    try:
        beats = [float(x) for x in md.get_beats()]
        downbeats = [float(x) for x in md.get_downbeats()]
    except Exception:
        beats, downbeats = [], []
    gaps = np.diff(beats) if len(beats) > 1 else []
    beat_tol = max(.035, min(.09, float(np.median(gaps)) * .18)) if len(gaps) else .09

    def near(times, t, tol):
        if not times:
            return False
        i = bisect.bisect_left(times, t)
        return ((i < len(times) and abs(times[i] - t) <= tol)
                or (i > 0 and abs(times[i - 1] - t) <= tol))

    def beat_strength(t):
        if near(downbeats, t, beat_tol * 1.2):
            return 1.0
        if near(beats, t, beat_tol):
            return .55
        return 0.0

    entries = []
    groups = {}
    for inst in md.instruments:
        if inst.is_drum:
            continue
        notes = sorted(inst.notes, key=lambda n: (n.start, n.pitch))
        recs = []
        for nt in notes:
            root = int(root_resolver(nt.start)) % 12 if root_resolver else int(gong) % 12
            rec = {'note': nt, 'orig': nt.pitch, 'pitch': nt.pitch, 'root': root,
                   'prev': None, 'next': None, 'phrase': False, 'bass': False,
                   'strength': beat_strength(nt.start)}
            recs.append(rec)
            entries.append(rec)
            groups.setdefault(round(nt.start, 6), []).append(rec)

        # 复音音轨也按音高找前后声部，而不是简单拿和弦里的上一个/下一个音。
        starts = [r['note'].start for r in recs]

        def closest_at(idx, pitch):
            t0 = starts[idx]
            group = []
            j = idx
            while j < len(recs) and abs(starts[j] - t0) <= 1e-6:
                group.append(recs[j]); j += 1
            j = idx - 1
            while j >= 0 and abs(starts[j] - t0) <= 1e-6:
                group.append(recs[j]); j -= 1
            return min(group, key=lambda r: (abs(r['orig'] - pitch), r['orig']))

        for rec in recs:
            nt = rec['note']
            i = bisect.bisect_left(starts, nt.start - 1e-6) - 1
            if i >= 0:
                rec['prev'] = closest_at(i, rec['orig'])
            j = bisect.bisect_left(starts, nt.end - 1e-6)
            if j < len(recs):
                rec['next'] = closest_at(j, rec['orig'])
            rec['phrase'] = rec['next'] is None or rec['next']['note'].start - nt.end > .28

    def candidates(rec):
        root, orig = rec['root'], rec['orig']
        pcset = {(root + d) % 12 for d in steps}
        if orig % 12 in pcset:
            return []
        for radius in (2, 3):
            out = [p for p in range(max(0, orig - radius), min(127, orig + radius) + 1)
                   if p % 12 in pcset]
            if out:
                return out
        return []

    def melodic_cost(rec, p):
        orig, root, nt = rec['orig'], rec['root'], rec['note']
        side = p - orig
        dur = nt.end - nt.start
        short = dur < .22
        c = float(abs(side))

        tend = tendency.get((orig - root) % 12)
        if tend is not None:
            if side == tend:
                c -= .16
            elif side * tend < 0:
                c += .05

        # 强拍/长音更强调稳定音级；短经过音以旋律方向为主。
        rel = (p - root) % 12
        stable_factor = .65 if short else (1.25 if dur > .55 else 1.0)
        c -= stable.get(rel, 0.0) * stable_factor
        c -= rec['strength'] * onbeat.get(rel, 0.0) * (.6 if short else 1.0)
        if rec['phrase']:
            c -= cadence.get(rel, 0.0) * (.45 if short else 1.0)
        if rec['bass']:
            c -= bass.get(rel, 0.0)

        direction_weight = (.32 if rec['bass'] else .90) * (1.15 if short else 1.0)
        prev, nxt = rec['prev'], rec['next']
        if nxt is not None:
            d = nxt['orig'] - orig
            if d and side * d < 0:
                c += direction_weight
            c += .025 * max(0, abs(nxt['orig'] - p) - 7)
        if prev is not None:
            d = orig - prev['orig']
            if d and side * d < 0:
                c += direction_weight * .85
            c += .020 * max(0, abs(prev['pitch'] - p) - 7)
            if prev['pitch'] == p and prev['orig'] != orig:
                c += .07 if short else .03       # 避免把两个不同音抹成连续同音
        return c

    def collision(rec, p, other):
        q = other['pitch']
        # 原曲本来就有的同音/八度 doubling 是有意编排，不惩罚。
        if rec['orig'] % 12 == other['orig'] % 12:
            return 0.0
        if p == q:
            return 1.65                # 两个不同声部被挤成完全同音，优先避免
        if p % 12 == q % 12:
            return .24                 # 新生成的八度重叠也适度避免
        return 0.0

    # 按时间处理和弦组：前一组已定型，后一组仍看原音，旋律与和声都有上下文。
    for _, group in sorted(groups.items(), key=lambda kv: kv[0]):
        lowest = min(r['orig'] for r in group)
        for rec in group:
            rec['bass'] = rec['orig'] == lowest and rec['orig'] < 60
        variables = []
        for rec in group:
            cands = candidates(rec)
            rec['cands'] = cands
            if cands:
                rec['base'] = {p: melodic_cost(rec, p) for p in cands}
                rec['pitch'] = min(cands, key=lambda p: (rec['base'][p], p))
                variables.append(rec)
        if not variables or len(group) > 80:
            continue

        # 常见和弦（<=5 个待移动声部）枚举所有组合，选整体最优，而非逐个贪心。
        if len(variables) <= 5:
            vids = {id(r) for r in variables}
            best_cost, best_combo = float('inf'), None
            for combo in itertools.product(*(r['cands'] for r in variables)):
                for rec, p in zip(variables, combo):
                    rec['pitch'] = p
                cost = sum(rec['base'][p] for rec, p in zip(variables, combo))
                for i, rec in enumerate(variables):
                    p = rec['pitch']
                    for other in group:
                        if id(other) not in vids:
                            cost += collision(rec, p, other)
                    for other in variables[i + 1:]:
                        cost += collision(rec, p, other)
                if cost < best_cost - 1e-9:
                    best_cost, best_combo = cost, combo
            for rec, p in zip(variables, best_combo):
                rec['pitch'] = p
        else:
            # 异常大的密集音簇不做指数枚举，两轮贪心即可，且限制计算量。
            for _ in range(2):
                for rec in variables:
                    rec['pitch'] = min(rec['cands'], key=lambda p: (
                        rec['base'][p] + sum(collision(rec, p, o) for o in group if o is not rec), p))

    moved, trans = 0, {}
    for rec in entries:
        oldp, newp = rec['orig'], rec['pitch']
        rec['note'].pitch = int(newp)
        if oldp != newp:
            moved += 1
            k = "%s→%s" % (NOTE[oldp % 12], NOTE[newp % 12])
            trans[k] = trans.get(k, 0) + 1
    return moved, len(entries), trans



# ================= 调式（五声之外的 13 种音阶）乐理优化 =================
# 调外音 → 倾向落点：rel_pc: (目标相对音级, 方向 ±1, 权重)
# 权重大的条目是"调式特征音吸引"：把 alien 音拽向本调式的招牌音，
# 例如洛克里亚的 ♮5→♭5、混合利底的 ♮7→♭7、多利亚的 ♭6→♮6、
# 利底亚的 ♮4→♯4、和声小调的 ♮6→♯7。
MODE_TENDENCY = {
    'major':      {1: (0, -1, .30), 3: (2, -1, .28), 6: (7, +1, .75),
                   8: (7, -1, .35), 10: (9, -1, .30)},
    'minor':      {1: (0, -1, .30), 4: (3, -1, .70), 6: (7, +1, .35),
                   9: (8, -1, .70), 11: (0, +1, .80)},
    'dorian':     {1: (0, -1, .30), 4: (3, -1, .75), 6: (5, -1, .35),
                   8: (9, +1, .75), 11: (10, -1, .80)},
    'phrygian':   {2: (1, -1, .80), 4: (3, -1, .75), 6: (5, -1, .35),
                   9: (8, -1, .65), 11: (10, -1, .70)},
    'lydian':     {1: (0, -1, .30), 3: (4, +1, .70), 5: (6, +1, .85),
                   8: (9, +1, .60), 10: (11, +1, .75)},
    'mixolydian': {1: (0, -1, .30), 3: (4, +1, .65), 6: (5, -1, .35),
                   8: (9, +1, .60), 11: (10, -1, .85)},
    'locrian':    {2: (1, -1, .75), 4: (3, -1, .70), 7: (6, -1, .85),
                   9: (8, -1, .60), 11: (10, -1, .65)},
    'harm_minor': {1: (0, -1, .30), 4: (3, -1, .70), 6: (7, +1, .35),
                   9: (11, +1, 1.15), 10: (11, +1, .85)},
    'mel_minor':  {1: (0, -1, .30), 4: (3, -1, .70), 6: (7, +1, .40),
                   8: (9, +1, .65), 10: (11, +1, .85)},
    'in_scale':   {2: (1, -1, .35), 3: (5, +1, .35), 4: (5, +1, .45),
                   6: (5, -1, .40), 8: (7, -1, .45), 9: (10, +1, .55),
                   11: (0, +1, .55)},
    'hijaz':      {2: (1, -1, .70), 3: (4, +1, .65), 6: (5, -1, .40),
                   9: (8, -1, .60), 11: (10, -1, .70)},
    'blues':      {1: (0, -1, .30), 2: (3, +1, .50), 4: (3, -1, .65),
                   8: (7, -1, .55), 9: (10, +1, .55), 11: (10, -1, .75)},
    'whole':      {1: (0, -1, .10), 3: (2, -1, .10), 5: (4, -1, .10),
                   7: (6, -1, .10), 9: (8, -1, .10), 11: (10, -1, .10)},
}
# 各调式的"招牌音"（相对主音）：落点选到这些音时略微加分，强化调式色彩
MODE_COLOR = {
    'major': {4, 11}, 'minor': {3, 8}, 'dorian': {9}, 'phrygian': {1},
    'lydian': {6}, 'mixolydian': {10}, 'locrian': {1, 6},
    'harm_minor': {11, 8}, 'mel_minor': {9, 11}, 'in_scale': {1, 5},
    'hijaz': {1, 4}, 'blues': {6, 3, 10}, 'whole': set(),
}


def _mode_degree_weights(steps):
    """按调式自身音阶生成 稳定/强拍/终止/低音 的音级加分表。"""
    s = set(steps)
    third = 4 if 4 in s else 3
    st = {d: .008 for d in s}
    ob = {d: .012 for d in s}
    cd = {d: .020 for d in s}
    bb = {d: .015 for d in s}
    st.update({0: .040, third: .024})
    ob.update({0: .100, third: .035})
    cd.update({0: .300, third: .060})
    bb.update({0: .160, third: .045})
    if 7 in s:
        st[7] = .030; ob[7] = .060; cd[7] = .160; bb[7] = .100
    return st, ob, cd, bb


def to_mode_scale(md, root, mode, root_resolver=None):
    """大调/小调/教会调式/和声旋律小调/民族/布鲁斯/全音阶的调式化引擎。

    与五声版同一套框架，但换成各调式自己的乐理：
      1) 调外音按 MODE_TENDENCY 解决——特征音吸引（如混合利底 ♮7→♭7）；
      2) 旋律走向优先（级进不被掰成折线），短经过音更让位给走向；
      3) 强拍/长音/乐句结尾偏主音、属音、三音；落点落在招牌音略微加分；
      4) 低声部优先保住主音/属音；
      5) 同 onset 和弦组整体枚举，避免不同声部被挤成同音/八度；
      6) 分段调式时主音可随段落改变（root_resolver）。

    返回 (移动数, 总音符数, {"原→新": 次数})。"""
    sname, steps, _ = SCALES[mode]
    steps = tuple(steps)
    tend_table = MODE_TENDENCY.get(mode, {})
    color = MODE_COLOR.get(mode, set())
    stable, onbeat, cadence, bassw = _mode_degree_weights(steps)

    try:
        beats = [float(x) for x in md.get_beats()]
        downbeats = [float(x) for x in md.get_downbeats()]
    except Exception:
        beats, downbeats = [], []
    gaps = np.diff(beats) if len(beats) > 1 else []
    beat_tol = max(.035, min(.09, float(np.median(gaps)) * .18)) if len(gaps) else .09

    def near(times, t, tol):
        if not times:
            return False
        i = bisect.bisect_left(times, t)
        return ((i < len(times) and abs(times[i] - t) <= tol)
                or (i > 0 and abs(times[i - 1] - t) <= tol))

    def beat_strength(t):
        if near(downbeats, t, beat_tol * 1.2):
            return 1.0
        if near(beats, t, beat_tol):
            return .55
        return 0.0

    entries = []
    groups = {}
    for inst in md.instruments:
        if inst.is_drum:
            continue
        notes = sorted(inst.notes, key=lambda n: (n.start, n.pitch))
        recs = []
        for nt in notes:
            r0 = int(root_resolver(nt.start)) % 12 if root_resolver else int(root) % 12
            rec = {'note': nt, 'orig': nt.pitch, 'pitch': nt.pitch, 'root': r0,
                   'prev': None, 'next': None, 'phrase': False, 'bass': False,
                   'strength': beat_strength(nt.start)}
            recs.append(rec)
            entries.append(rec)
            groups.setdefault(round(nt.start, 6), []).append(rec)

        starts = [r['note'].start for r in recs]

        def closest_at(idx, pitch):
            t0 = starts[idx]
            group = []
            j = idx
            while j < len(recs) and abs(starts[j] - t0) <= 1e-6:
                group.append(recs[j]); j += 1
            j = idx - 1
            while j >= 0 and abs(starts[j] - t0) <= 1e-6:
                group.append(recs[j]); j -= 1
            return min(group, key=lambda r: (abs(r['orig'] - pitch), r['orig']))

        for rec in recs:
            nt = rec['note']
            i = bisect.bisect_left(starts, nt.start - 1e-6) - 1
            if i >= 0:
                rec['prev'] = closest_at(i, rec['orig'])
            j = bisect.bisect_left(starts, nt.end - 1e-6)
            if j < len(recs):
                rec['next'] = closest_at(j, rec['orig'])
            rec['phrase'] = rec['next'] is None or rec['next']['note'].start - nt.end > .28

    def candidates(rec):
        r0, orig = rec['root'], rec['orig']
        pcset = {(r0 + d) % 12 for d in steps}
        if orig % 12 in pcset:
            return []
        for radius in (2, 3):
            out = [p for p in range(max(0, orig - radius), min(127, orig + radius) + 1)
                   if p % 12 in pcset]
            if out:
                return out
        return []

    def melodic_cost(rec, p):
        orig, r0, nt = rec['orig'], rec['root'], rec['note']
        side = p - orig
        dur = nt.end - nt.start
        short = dur < .22
        c = float(abs(side))

        tend = tend_table.get((orig - r0) % 12)
        if tend is not None:
            tgt, tdir, tw = tend
            if (p - r0) % 12 == tgt % 12:
                c -= tw
            if tdir and side:
                if side * tdir < 0:
                    c += tw * .25
                else:
                    c -= min(.10, tw * .15)

        rel = (p - r0) % 12
        stable_factor = .65 if short else (1.25 if dur > .55 else 1.0)
        c -= stable.get(rel, 0.0) * stable_factor
        c -= rec['strength'] * onbeat.get(rel, 0.0) * (.6 if short else 1.0)
        if rec['phrase']:
            c -= cadence.get(rel, 0.0) * (.45 if short else 1.0)
        if rec['bass']:
            c -= bassw.get(rel, 0.0)
        if rel in color:
            c -= .032 * (.7 if short else 1.0)

        direction_weight = (.32 if rec['bass'] else .90) * (1.15 if short else 1.0)
        prev, nxt = rec['prev'], rec['next']
        if nxt is not None:
            d = nxt['orig'] - orig
            if d and side * d < 0:
                c += direction_weight
            c += .025 * max(0, abs(nxt['orig'] - p) - 7)
        if prev is not None:
            d = orig - prev['orig']
            if d and side * d < 0:
                c += direction_weight * .85
            c += .020 * max(0, abs(prev['pitch'] - p) - 7)
            if prev['pitch'] == p and prev['orig'] != orig:
                c += .07 if short else .03
        return c

    def collision(rec, p, other):
        q = other['pitch']
        if rec['orig'] % 12 == other['orig'] % 12:
            return 0.0
        if p == q:
            return 1.65
        if p % 12 == q % 12:
            return .24
        return 0.0

    for _, group in sorted(groups.items(), key=lambda kv: kv[0]):
        lowest = min(r['orig'] for r in group)
        for rec in group:
            rec['bass'] = rec['orig'] == lowest and rec['orig'] < 60
        variables = []
        for rec in group:
            cands = candidates(rec)
            rec['cands'] = cands
            if cands:
                rec['base'] = {p: melodic_cost(rec, p) for p in cands}
                rec['pitch'] = min(cands, key=lambda p: (rec['base'][p], p))
                variables.append(rec)
        if not variables or len(group) > 80:
            continue
        if len(variables) <= 5:
            vids = {id(r) for r in variables}
            best_cost, best_combo = float('inf'), None
            for combo in itertools.product(*(r['cands'] for r in variables)):
                for rec, p in zip(variables, combo):
                    rec['pitch'] = p
                cost = sum(rec['base'][p] for rec, p in zip(variables, combo))
                for i, rec in enumerate(variables):
                    p = rec['pitch']
                    for other in group:
                        if id(other) not in vids:
                            cost += collision(rec, p, other)
                    for other in variables[i + 1:]:
                        cost += collision(rec, p, other)
                if cost < best_cost - 1e-9:
                    best_cost, best_combo = cost, combo
            for rec, p in zip(variables, best_combo):
                rec['pitch'] = p
        else:
            for _ in range(2):
                for rec in variables:
                    rec['pitch'] = min(rec['cands'], key=lambda p: (
                        rec['base'][p] + sum(collision(rec, p, o) for o in group if o is not rec), p))

    moved, trans = 0, {}
    for rec in entries:
        oldp, newp = rec['orig'], rec['pitch']
        rec['note'].pitch = int(newp)
        if oldp != newp:
            moved += 1
            k = "%s→%s" % (NOTE[oldp % 12], NOTE[newp % 12])
            trans[k] = trans.get(k, 0) + 1
    return moved, len(entries), trans


# ================= 波形 =================
def adsr(n, sr, dur, vel=100, a=0.01, d=0.08, r=0.08, no_attack=False):
    """包络的起音/衰减/止音都用余弦坡度拼：幅度和一阶导数都连续，
    不再用直线段，起止点的斜率突变（噼啪声来源之一）就没了。
    no_attack 保留兼容，正常由 a 控制音头时长。"""
    s = 0.5 + 0.4 * (vel / 127)
    na = 0 if no_attack else int(min(a, dur * 0.2) * sr)
    nd = int(min(d, dur * 0.2) * sr)
    nr = int(min(r, dur * 0.3) * sr)
    ns = max(0, n - na - nd - nr)
    p = []
    if na:
        t = np.arange(na, dtype=float) / max(1, na - 1) * np.pi
        p.append(0.5 * (1.0 - np.cos(t)))                    # 0 → 1
    if nd:
        t = np.arange(nd, dtype=float) / max(1, nd - 1) * np.pi
        p.append(s + (1.0 - s) * 0.5 * (1.0 + np.cos(t)))   # 1 → s
    if ns:
        p.append(np.full(ns, s))
    if nr:
        t = np.arange(nr, dtype=float) / max(1, nr - 1) * np.pi
        p.append(s * 0.5 * (1.0 + np.cos(t)))                # s → 0
    env = np.concatenate(p) if p else np.ones(n)
    return env[:n] if len(env) >= n else np.pad(env, (0, n - len(env)))


# ================= 乐器响度衰减（GM 16 音色族） =================
# GM 把 128 个音色按 program // 8 分成 16 族。每族一套响度衰减模型：
#   kind='decay'  ：起音后按指数自然衰减（钢琴、拨弦、打击、马林巴…）
#   kind='sustain'：起音 → 衰减到延音电平 → 保持 → 音尾释放（弦乐、管乐、风琴…）
# 参数：
#   a   起音时间（秒）
#   tau decay 型 = 衰减时间常数（秒）；sustain 型 = 从峰值回落到延音电平的时间
#   s   延音电平（decay 型 = 衰减地板，避免无限趋近 0）
#   r   释放时间（秒）
#   pk  decay 型的音高系数：音越低弦越长、衰减越慢，tau ×= 1 + (60 - pitch) * pk
INST_FAMILIES = {
    0:  ("钢琴",       "decay",   dict(a=0.003, tau=2.60, s=0.30, r=0.12, pk=0.008)),
    1:  ("色彩打击乐", "decay",   dict(a=0.002, tau=1.10, s=0.20, r=0.15, pk=0.004)),
    2:  ("风琴",       "sustain", dict(a=0.006, tau=0.03, s=0.95, r=0.04, pk=0.0)),
    3:  ("吉他",       "decay",   dict(a=0.003, tau=2.00, s=0.28, r=0.08, pk=0.006)),
    4:  ("贝斯",       "decay",   dict(a=0.004, tau=1.80, s=0.32, r=0.05, pk=0.004)),
    5:  ("弦乐",       "sustain", dict(a=0.035, tau=0.12, s=0.85, r=0.16, pk=0.0)),
    6:  ("合奏",       "sustain", dict(a=0.050, tau=0.15, s=0.85, r=0.20, pk=0.0)),
    7:  ("铜管",       "sustain", dict(a=0.020, tau=0.10, s=0.88, r=0.08, pk=0.0)),
    8:  ("簧管",       "sustain", dict(a=0.020, tau=0.10, s=0.88, r=0.07, pk=0.0)),
    9:  ("管乐",       "sustain", dict(a=0.025, tau=0.10, s=0.88, r=0.09, pk=0.0)),
    10: ("合成主音",   "sustain", dict(a=0.008, tau=0.12, s=0.80, r=0.08, pk=0.0)),
    11: ("合成铺底",   "sustain", dict(a=0.090, tau=0.20, s=0.85, r=0.30, pk=0.0)),
    12: ("合成音效",   "decay",   dict(a=0.010, tau=1.50, s=0.25, r=0.20, pk=0.0)),
    13: ("民族乐器",   "decay",   dict(a=0.004, tau=1.80, s=0.28, r=0.10, pk=0.004)),
    14: ("打击乐",     "decay",   dict(a=0.002, tau=0.80, s=0.22, r=0.10, pk=0.003)),
    15: ("音效",       "decay",   dict(a=0.005, tau=1.20, s=0.22, r=0.12, pk=0.0)),
}


def inst_family(program):
    """GM program(0~127) → (音色族号, 中文名, kind)。"""
    fam = int(program) // 8 if program is not None else 0
    fam = min(15, max(0, fam))
    name, kind, _ = INST_FAMILIES[fam]
    return fam, name, kind


def instrument_env(n, sr, dur, vel, family, pitch=None, legato=False):
    """按 GM 音色族生成响度包络，返回长度 n 的 float32 数组。

    decay 型：起音后指数衰减；力度越大余振越长（0.7×~1.3×），
              音越高衰减越快（低音弦长、高音弦短）。
    sustain 型：起音 → 峰值回落到延音电平 → 保持，音尾才释放；
              力度越大延音电平略高（重音更饱满）。
    legato（连奏）时把起音压到 4ms 以内，避免音头出现明显再起。"""
    fam = min(15, max(0, int(family)))
    name, kind, P = INST_FAMILIES[fam]
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    v = max(0.0, min(1.0, vel / 127.0))
    a = min(P["a"], 0.004) if legato else P["a"]
    na = int(min(a, dur * 0.5) * sr)
    na = max(0, min(na, n - 1))
    nr = int(min(P["r"], dur * 0.35) * sr)
    nr = max(0, min(nr, n - 1))
    idx = None

    if kind == "decay":
        tau = P["tau"] * (0.70 + 0.60 * v)          # 力度联动：重击衰减更慢
        if pitch is not None and P.get("pk"):
            tau *= min(1.6, max(0.5, 1.0 + (60.0 - float(pitch)) * P["pk"]))
        env = np.arange(n, dtype=np.float64)
        env -= na
        np.maximum(env, 0.0, out=env)
        env *= -1.0 / (sr * max(tau, 1e-3))
        np.exp(env, out=env)
        env *= (1.0 - P["s"])
        env += P["s"]
        if na:
            env[:na] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(na) / max(1, na - 1)))
    else:
        env = np.empty(n, dtype=np.float64)
        s = P["s"] * (0.82 + 0.18 * v)               # 力度联动：重音延音更饱满
        nd = int(min(P["tau"], dur * 0.4) * sr)
        nd = max(0, min(nd, n - na))
        env[:] = s
        if na:
            env[:na] = 0.5 * (1.0 - np.cos(np.pi * np.arange(na) / max(1, na - 1)))
        if nd:
            t = np.arange(nd) / max(1, nd - 1) * np.pi
            env[na:na + nd] = s + (1.0 - s) * 0.5 * (1.0 + np.cos(t))

    if nr:
        t = np.arange(nr) / max(1, nr - 1) * np.pi
        env[n - nr:] *= 0.5 * (1.0 + np.cos(t))
    return env.astype(np.float32)


def _blep(t, dt):
    """polyBLEP 修正项：把边沿的瞬间跳变摊成一小段多项式，谐波自然衰减，不产生混叠。
    t: 相位 [0,1)，dt: 每采样相位增量（f/sr）"""
    y = np.zeros_like(t)
    m = t < dt
    if m.any():
        x = t[m] / dt[m]
        y[m] = 2 * x - x * x - 1
    m2 = t > 1.0 - dt
    if m2.any():
        x = (t[m2] - 1.0) / dt[m2]
        y[m2] = x * x + 2 * x + 1
    return y


def blep_saw(p01, dt):
    return 2 * p01 - 1 - _blep(p01, dt)


def blep_square(p01, dt):
    y = np.where(p01 < 0.5, np.float32(1.0), np.float32(-1.0))
    y = y + _blep(p01, dt) - _blep((p01 + 0.5) % 1.0, dt)
    return y


# ================= 听感处理（三个开关） =================
# 设计约束：这台机器只有 1.7G 内存，一首 10 分钟立体声 44.1k 的混音缓冲就有 212MB。
# 所以这里所有长数组处理都必须分块做，绝不能整首再 astype(float64) 复制一份
# （之前那样 600 秒的曲子会直接被 OOM killer 杀掉，实测 RSS 冲到 1.3G）。
_REV_BLOCK = 192          # 分块长度，要小于最短延迟，反馈才一定落在历史里


def _peak(x):
    """峰值的绝对值。np.max(np.abs(x)) 会先复制一份同样大的数组，
    600 秒就是白白多占 106MB，这里用 max/min 避免复制。"""
    if x.size == 0:
        return 0.0
    return max(float(np.max(x)), -float(np.min(x)))


def _onepole_lp(x, fc, sr, zi=None):
    """一阶低通 y[n]=(1-a)x[n]+a·y[n-1]。逐音符收高次谐波用，长度最多几秒。"""
    from scipy import signal as sps
    fc = max(20.0, min(fc, sr * 0.45))
    a = float(np.exp(-2 * np.pi * fc / sr))
    b = np.array([1 - a], dtype=np.float32)
    a_ = np.array([1.0, -a], dtype=np.float32)
    x = np.asarray(x, dtype=np.float32)
    if zi is None:                       # 不带状态时 lfilter 只返回 y，别按两个值接
        return sps.lfilter(b, a_, x)
    y, zo = sps.lfilter(b, a_, x, zi=zi)
    return y, zo


def _soft_hf(audio, sr, block=1 << 20):
    """整体高频柔化：11.5kHz 二阶巴特沃斯。分块 + 带状态，峰值内存只多一个块。"""
    from scipy import signal as sps
    fc = min(11500.0, sr * 0.45)
    sos = sps.butter(2, fc, btype="low", fs=sr, output="sos")
    n = audio.shape[0]
    if n <= block:
        return sps.sosfilt(sos, audio.astype(np.float64), axis=0).astype(np.float32)
    # sosfilt 沿 axis=0 的初始状态形状是 (段数, 2, 通道数)
    zi = np.zeros((sos.shape[0], 2) if audio.ndim == 1 else (sos.shape[0], 2, audio.shape[1]),
                  dtype=np.float64)
    for a in range(0, n, block):                     # 原地写回，不再额外开一份整首缓冲
        b = min(a + block, n)
        audio[a:b], zi = sps.sosfilt(sos, audio[a:b].astype(np.float64), axis=0, zi=zi)
    return audio


class _Comb:
    """反馈梳状 y[n]=x[n]+g·y[n-D]。历史用定长环形数组，原地移位，不分配新内存。"""
    __slots__ = ("D", "g", "prev")

    def __init__(self, D, g):
        self.D, self.g = D, g
        self.prev = np.zeros(D, dtype=np.float32)      # 最近 D 个输出，按时间正序

    def step(self, x):
        B = len(x)
        if B >= self.D:                                # 块比延迟还长，退化成逐块递归
            y = np.empty(B, dtype=np.float32)
            for i in range(0, B, self.D):
                j = min(i + self.D, B)
                seg = x[i:j] + self.g * self.prev[:j - i]
                y[i:j] = seg
                self.prev[:] = np.concatenate((self.prev, seg))[-self.D:]
            return y
        fb = self.prev[:B]
        y = x + self.g * fb
        self.prev[:-B] = self.prev[B:]                 # 原地左移
        self.prev[-B:] = y
        return y


class _Allpass:
    """全通 y[n] = -g·x[n] + x[n-D] + g·y[n-D]。同样定长环形数组、原地移位。"""
    __slots__ = ("D", "g", "xin", "yout")

    def __init__(self, D, g):
        self.D, self.g = D, g
        self.xin = np.zeros(D, dtype=np.float32)
        self.yout = np.zeros(D, dtype=np.float32)

    def step(self, x):
        B = len(x)
        y = -self.g * x + self.xin[:B] + self.g * self.yout[:B]
        self.xin[:-B] = self.xin[B:]
        self.xin[-B:] = x
        self.yout[:-B] = self.yout[B:]
        self.yout[-B:] = y
        return y


def _onepole_whole(x, fc, sr, block=1 << 20):
    """整段一阶低通。分块 + 带状态、原地写回：
    一次 lfilter 整段会生成 float64 中间数组（600 秒就是 212MB），没必要。"""
    from scipy import signal as sps
    fc = max(20.0, min(fc, sr * 0.45))
    a = np.exp(-2 * np.pi * fc / sr)
    b, a_ = [1 - a], [1, -a]
    zi = np.zeros(1)
    for s0 in range(0, len(x), block):
        s1 = min(s0 + block, len(x))
        x[s0:s1], zi = sps.lfilter(b, a_, x[s0:s1].astype(np.float64), zi=zi)
    return x


def _reverb_wet(audio, sr):
    """算出整段混响湿声（单声道 float32），内存只多一首单声道的量。
    梳状/全通都用定长历史窗口做反馈，块长取最短延迟，
    保证 y[n-D] 一定落在“已算完”的部分里，不用逐样本 python 循环。"""
    n = audio.shape[0]
    stereo = audio.ndim == 2
    t = sr / 44100.0
    combs = [_Comb(max(1, int(D * t)), g) for D, g in
             ((1557, 0.84), (1617, 0.83), (1491, 0.82), (1422, 0.81))]
    aps = [_Allpass(max(1, int(D * t)), 0.5) for D in (556, 1051)]
    lo = min(c.D for c in combs)
    B = max(1, min(lo, min(p.D for p in aps)))
    wet = np.empty(n, dtype=np.float32)
    for a0 in range(0, n, B):
        b0 = min(a0 + B, n)
        seg = audio[a0:b0]
        mono = seg.mean(axis=1) if stereo else seg
        y = combs[0].step(mono)
        for c in combs[1:]:
            y = y + c.step(mono)
        y = y * 0.25
        for ap in aps:
            y = ap.step(y)
        wet[a0:b0] = y
    return _onepole_whole(wet, 6500.0, sr)      # 湿声压高频，去金属味


def _apply_reverb_py(audio, sr, wet=0.12):
    """极简 Schroeder 混响：4 并联梳状 + 2 串联全通，湿声 12%，干声为主。
    峰值内存只多一首单声道（600 秒约 106MB），不会像整首 astype(float64) 那样把 1.7G 机器打爆。"""
    if audio.size == 0:
        return audio
    dry_peak = _peak(audio)
    w = _reverb_wet(audio, sr)
    peak = _peak(w)
    if peak < 1e-9:
        return audio
    w *= (dry_peak * 0.5 / peak) * wet          # 湿声和干声同量级，再按 wet 混

    if audio.ndim == 2:
        sh = 23                                  # 右声道错开 23 采样，制造宽度
        audio[:, 0] += w
        audio[sh:, 1] += w[:-sh]
        return audio
    audio += w
    return audio


def apply_reverb(audio, sr, wet=0.12):
    """C 内核优先；不可用时退回 _apply_reverb_py。"""
    if _FAST is not None and audio.size:
        try:
            if not (audio.flags['C_CONTIGUOUS'] and audio.dtype == np.float32):
                audio = np.ascontiguousarray(audio, dtype=np.float32)
            n = audio.shape[0]
            stereo = 1 if audio.ndim == 2 else 0
            rc = _FAST.reverb_c(audio.ctypes.data, n, stereo, float(sr), float(wet))
            if rc == 0:
                return audio
        except Exception:
            pass
    return _apply_reverb_py(audio, sr, wet=wet)


def _synth_py(wtype, freq_curve, sr, amp, vel, bl=False, start_phase=0.0, legato=False, vt=False,
          family=None, pitch=None, length=None):
    n = int(length) if length is not None else len(freq_curve)
    if n == 0:
        return np.array([]), start_phase
    # 相位先用 float64 累加保住音准，再转 float32 做波形运算：numpy 的 float32
    # sin/cos 走 SIMD，实测比 float64 快约 20 倍（400 万点 5ms vs 109ms）。
    const_f = None
    if np.ndim(freq_curve) == 0:                 # 无弯音的音符：常频率，免 cumsum
        const_f = float(freq_curve)
        idx = np.arange(1, n + 1, dtype=np.float64)
        idx *= (2 * np.pi * const_f / sr)
        ph64 = idx + start_phase
    else:
        dphi = (2 * np.pi / sr) * np.cumsum(freq_curve, dtype=np.float64)
        ph64 = start_phase + dphi
    end_phase = ph64[-1] % (2 * np.pi)
    phase = ph64.astype(np.float32)
    inv2pi = np.float32(1.0 / (2 * np.pi))

    if wtype == 'sine':
        w = np.sin(phase)
    elif wtype == 'triangle':
        # 与 (2/π)·arcsin(sin φ) 形状、相位完全一致的解析式，省掉一次反三角
        p01 = (phase * inv2pi) % np.float32(1.0)
        w = 4.0 * np.abs(((p01 + 0.75) % 1.0) - 0.5) - 1.0
    elif wtype == 'square':
        p01 = (phase * inv2pi) % np.float32(1.0)
        if bl:
            dt = np.full(n, np.float32(const_f / sr), dtype=np.float32) if const_f is not None \
                 else np.clip(freq_curve.astype(np.float32) / sr, 1e-6, 0.5)
            w = blep_square(p01, dt)
        else:
            w = np.where(p01 < 0.5, np.float32(1.0), np.float32(-1.0))
    else:
        p01 = (phase * inv2pi) % np.float32(1.0)
        if bl:
            dt = np.full(n, np.float32(const_f / sr), dtype=np.float32) if const_f is not None \
                 else np.clip(freq_curve.astype(np.float32) / sr, 1e-6, 0.5)
            w = blep_saw(p01, dt)
        else:
            w = 2 * p01 - 1

    # 力度→音色：真实乐器用力越大高频越多。正弦靠加二次三次谐波（仍是整数倍，
    # 不破坏纯律）；方波/锯齿/三角按力度收低通，轻奏自然变柔。
    if vt:
        v = max(0.0, min(1.0, vel / 127.0))
        if wtype == 'sine':
            # sin2x=2·sinx·cosx，sin3x=sinx·(3-4·sin²x)：一次 cos 顶替两次额外 sin
            s1 = w
            c1 = np.cos(phase)
            k2 = np.float32(0.32 * v * v)      # 0.16·v² × 2
            k3 = np.float32(0.06 * v * v)
            w = s1 + k2 * (s1 * c1) + k3 * (s1 * (3.0 - 4.0 * (s1 * s1)))
        else:
            f0 = const_f if const_f is not None else (float(np.median(freq_curve)) if n else 440.0)
            w = _onepole_lp(w, f0 * (3.0 + 14.0 * v), sr)

    atk = 0.004 if legato else 0.010
    if family is not None:
        env = instrument_env(n, sr, n / sr, vel, family, pitch=pitch, legato=legato)
    else:
        env = adsr(n, sr, n / sr, vel, a=atk)
    w = np.asarray(w, dtype=np.float32) * np.asarray(env, dtype=np.float32)
    if isinstance(amp, np.ndarray):
        w *= amp.astype(np.float32, copy=False)
    else:
        w *= np.float32(amp)
    return w, end_phase


_WCODE = {'sine': 0, 'triangle': 1, 'square': 2, 'saw': 3, 'sawtooth': 3}

def synth(wtype, freq_curve, sr, amp, vel, bl=False, start_phase=0.0, legato=False, vt=False,
          family=None, pitch=None, length=None):
    """C 内核优先；不可用或异常时退回 _synth_py。"""
    if _FAST is not None:
        try:
            import ctypes
            n = int(length) if length is not None else (len(freq_curve) if np.ndim(freq_curve) else 0)
            if n == 0:
                return np.array([]), start_phase
            out = np.empty(n, dtype=np.float32)
            is_const = (np.ndim(freq_curve) == 0)
            if is_const:
                const_f = float(freq_curve)
                fptr = None
                fmed = const_f
                farr = None
            else:
                farr = np.ascontiguousarray(freq_curve, dtype=np.float64)
                const_f = 0.0
                fptr = farr.ctypes.data
                fmed = float(np.median(farr)) if (vt and wtype != 'sine') else 0.0
            if isinstance(amp, np.ndarray):
                aarr = np.ascontiguousarray(amp, dtype=np.float32)
                aptr = aarr.ctypes.data
                ascalar = 0.0
            else:
                aptr = None
                ascalar = float(amp)
            ep = ctypes.c_double(start_phase)
            rc = _FAST.synth_c(out.ctypes.data, n, _WCODE.get(wtype, 0), 1 if bl else 0,
                               1 if vt else 0, float(sr), fptr, const_f, 1 if is_const else 0,
                               float(start_phase), float(vel),
                               1 if family is not None else 0, int(family) if family is not None else 0,
                               1 if pitch is not None else 0, float(pitch) if pitch is not None else 0.0,
                               1 if legato else 0, ascalar, aptr, fmed, ctypes.byref(ep))
            if rc == 0:
                return out, ep.value
        except Exception:
            pass
    return _synth_py(wtype, freq_curve, sr, amp, vel, bl=bl, start_phase=start_phase, legato=legato,
                     vt=vt, family=family, pitch=pitch, length=length)


# ================= LUFS =================
def integrated_lufs(audio, sr):
    """按 BS.1770-4 流式算积分响度，返回 LUFS（安静到没法算时返回 None）。

    为什么不用 pyloudnorm 现成的 integrated_loudness：它内部 data.copy() 成 float64，
    600 秒立体声要再吃 424MB，1.7G 的机器直接 OOM（实测被打死过）。
    这里复用它的 K 加权系数，分 100ms 块过滤波、只留每块的平方和，内存恒定。"""
    try:
        import pyloudnorm as pyln
        from scipy import signal as sps
    except ImportError:
        return None
    try:
        meter = pyln.Meter(sr)
        stages = [(np.asarray(f.b, dtype=float), np.asarray(f.a, dtype=float))
                  for f in meter._filters.values()]
    except Exception:
        return None

    ch = 1 if audio.ndim == 1 else audio.shape[1]
    gains = [1.0, 1.0, 1.41, 1.41, 1.41][:ch]
    zi = [[np.zeros(max(len(b), len(a)) - 1) for (b, a) in stages] for _ in range(ch)]
    hop = max(1, int(round(meter.block_size * (1 - meter.overlap) * sr)))
    win = max(hop, int(round(meter.block_size * sr)))
    n = audio.shape[0]
    if n < win:
        return None

    sums = []
    for a0 in range(0, n - hop + 1, hop):
        seg = audio[a0:a0 + hop]
        e = np.zeros(ch)
        for c in range(ch):
            x = (seg[:, c] if audio.ndim == 2 else seg).astype(np.float64)
            for si, (b, a) in enumerate(stages):
                x, zi[c][si] = sps.lfilter(b, a, x, zi=zi[c][si])
            e[c] = float(np.dot(x, x))
        sums.append(e)
    if len(sums) < 4:
        return None

    zs = []
    for j in range(len(sums) - 3):                     # 4 个 hop = 400ms，75% 重叠
        tot = np.sum(sums[j:j + 4], axis=0) / win
        zs.append(float(sum(gains[c] * tot[c] for c in range(ch))))
    zs = np.asarray(zs)
    l = -0.691 + 10.0 * np.log10(np.maximum(zs, 1e-12))
    keep = l > -70.0                                   # 绝对门限
    if not keep.any():
        return None
    rel = -0.691 + 10.0 * np.log10(zs[keep].mean()) - 10.0   # 相对门限
    keep2 = keep & (l > rel)
    if not keep2.any():
        return None
    return float(-0.691 + 10.0 * np.log10(zs[keep2].mean()))


def lufs_normalize(audio, sr, target=-14.0, log=None):
    """增益对齐到目标响度。全程 float32 原地乘，不再生成 float64 副本。"""
    loudness = integrated_lufs(audio, sr)
    if loudness is None or loudness <= -70:
        if log:
            log("响度算不出来或低于 -70 LUFS，跳过归一化")
        return audio
    gain = 10.0 ** ((target - loudness) / 20.0)
    audio *= np.float32(gain)
    if log:
        log("响度 %.1f LUFS → %.1f LUFS（增益 %+.1f dB）" % (loudness, target, 20 * np.log10(gain)))
    return audio


# ================= 读文件：能修的先修 =================
def unwrap_riff(data):
    """Windows 的 .rmi 是 RIFF 容器里包着 MIDI，把 data 块掏出来。"""
    if not (data[:4] == b'RIFF' and data[8:12] == b'RMID'):
        return data, ""
    i = 12
    while i + 8 <= len(data):
        cid = data[i:i + 4]
        size = int.from_bytes(data[i + 4:i + 8], "little")
        if cid == b'data':
            return data[i + 8:i + 8 + size], "去掉了 RIFF/RMID 外壳"
        i += 8 + size + (size & 1)
    raise ValueError("这是 RIFF/RMID 文件，但里面找不到 data 块")


def clip_midi(data):
    """用 mido 的 clip 模式把越界的数据字节裁到 0..127，再写回标准 MIDI。

    报错 “data byte must be in range 0..127” 就是某个数据字节 > 127，
    多来自老软件、手改过的 .mid、以及拼接过的文件。
    """
    import mido
    mf = mido.MidiFile(file=io.BytesIO(data), clip=True)
    out = io.BytesIO()
    mf.save(file=out)
    return out.getvalue()


def load_midi(data):
    """解析 MIDI 字节：能自己修的就修，修不了给中文原因。返回 (PrettyMIDI, 修了什么)"""
    if not data:
        raise ValueError("上传的文件是空的（0 字节）")
    if data[:2] == b'PK':
        raise ValueError("这是 zip 压缩包，不是 MIDI（有些下载站把 .mid 打包成 zip），先解压再传")
    head = data[:400].lstrip().lower()
    if head.startswith(b'<?xml') or head.startswith(b'<html') or head.startswith(b'<!doctype') or b'<html' in head:
        raise ValueError("这是网页/XML 文本，不是 MIDI（多半下到了错误页面），检查一下来源")
    if data[:4] == b'fLaC' or data[:3] == b'ID3' or data[:4] == b'RIFF' and data[8:12] == b'WAVE':
        raise ValueError("这是音频文件，不是 MIDI")

    data, note = unwrap_riff(data)
    try:
        return pretty_midi.PrettyMIDI(io.BytesIO(data)), note
    except Exception as e:
        msg = (str(e) + " " + type(e).__name__).lower()
        if "data byte must be in range" in msg or "invalid data byte" in msg:
            try:
                fixed = clip_midi(data)
                md = pretty_midi.PrettyMIDI(io.BytesIO(fixed))
                return md, (note + "；" if note else "") + "修掉了越界的数据字节（已裁到 0..127）"
            except Exception as e2:
                raise ValueError("这个 MIDI 里有超过 0..127 的非法数据字节，自动修复后还是读不了：%s"
                                 % str(e2)[:100])
        if "mthd not found" in msg or "not a midi" in msg:
            raise ValueError("这不是有效的 MIDI（缺 MThd 头），确认是 .mid 而不是改了后缀的音频或文本")
        if "eof" in msg or "not enough data" in msg or "index out of range" in msg or "unpack" in msg:
            raise ValueError("MIDI 文件不完整（读到一半就结束了），多半是没下载完或被截断，重新下一份再试")
        if "no track" in msg or "no notes" in msg:
            raise ValueError("MIDI 里没有音轨或没有音符")
        raise ValueError("MIDI 解析失败：%s" % ((str(e).strip() or type(e).__name__)[:120]))


def reverse_midi(md, total):
    """倒放（逆行）：把整条时间轴倒过来，直接在 md 上改。
    音符、弯音、CC 自动化一起镜像；CC64 踏板按“踩下→松开”的区间镜像后成对写回，
    否则只镜像时间会把踏板开合反过来。total 用倒放前的曲长，倒放后总时长不变。
    """
    for inst in md.instruments:
        inst.control_changes = list(inst.control_changes or [])
        for n in inst.notes:
            s, e = n.start, n.end
            n.start = max(0.0, total - e)
            n.end = max(n.start, total - s)
        inst.notes.sort(key=lambda n: n.start)

        bends = list(inst.pitch_bends or [])
        if bends:
            bends.sort(key=lambda b: b.time)
            first_t, last_t, last_v = bends[0].time, bends[-1].time, bends[-1].pitch
            for b in bends:
                b.time = max(0.0, total - b.time)
            # 原曲里弯音事件只在中途：末尾保持值 → 倒放后的开头要补上；开头前的 0 → 倒放后的结尾补上
            if last_t < total - 1e-9:
                bends.append(pretty_midi.PitchBend(last_v, 0.0))
            if first_t > 1e-9:
                bends.append(pretty_midi.PitchBend(0, total))
            bends.sort(key=lambda b: b.time)
            inst.pitch_bends = bends

        ccs = inst.control_changes
        for c in ccs:
            if c.number != 64:
                c.time = max(0.0, total - c.time)
        # 连续 CC：原曲最后一个事件的值会一直保持到曲尾，倒放后就是开头的值，补个锚点
        for num in (7, 10, 11):
            evs = [c for c in ccs if c.number == num]
            if evs:
                earliest = min(evs, key=lambda c: c.time)
                if earliest.time > 1e-9:
                    ccs.append(pretty_midi.ControlChange(number=num, value=earliest.value, time=0.0))

        pedal = sorted([c for c in ccs if c.number == 64], key=lambda c: c.time)
        if pedal:
            ivs, down = [], None
            for c in pedal:
                if c.value >= 64 and down is None:
                    down = c.time
                elif c.value < 64 and down is not None:
                    ivs.append((down, c.time)); down = None
            if down is not None:
                ivs.append((down, None))         # 踩住没松：一直算到曲尾
            ccs = [c for c in ccs if c.number != 64]
            for a, b in ivs:
                ma = 0.0 if b is None else max(0.0, total - b)
                mb = max(0.0, total - a)
                if mb <= ma + 1e-6:
                    continue
                ccs.append(pretty_midi.ControlChange(number=64, value=127, time=ma))
                ccs.append(pretty_midi.ControlChange(number=64, value=0, time=mb))
        ccs.sort(key=lambda c: c.time)
        inst.control_changes = ccs
    return total


# ================= 主转换 =================
def convert_bytes(midi_bytes, out_path, cfg, progress=None, log=None):
    """midi_bytes -> 写 out_path。progress(pct, msg) 回调。返回统计 dict"""
    progress = progress or (lambda p, m: None)
    log = log or (lambda m: None)
    t_start = time.time()
    validate_config(cfg)

    md, fix_note = load_midi(midi_bytes)
    if fix_note:
        log("文件已修：" + fix_note)
    total = md.get_end_time()
    if total <= 0:
        raise ValueError("MIDI 里没有可用的音符（时长 0）")
    if total > MAX_DURATION:
        raise ValueError("曲子时长 %.1f 秒，超过上限 %d 秒，先剪短或分段转" % (total, MAX_DURATION))
    if total * cfg.sample_rate > MAX_SAMPLES:
        raise ValueError("%d Hz 下这首 %.0f 秒的曲子太长（采样数超上限），"
                         "请降到 44100 或剪到 %d 秒以内"
                         % (cfg.sample_rate, total, MAX_SAMPLES // cfg.sample_rate))

    if cfg.reverse:
        reverse_midi(md, total)
        log("倒放：整条时间轴已反转（音符、弯音、控制器一起逆行），后续律制/调式按倒放后的旋律处理")

    progress(4, "分析调式")
    segs = estimate_key(md, cfg.segment_window) if cfg.segment_key else None
    if segs:
        key_name = "分段识别 %d 段" % len(segs)
        key_tn, key_mode = (segs[0][2], segs[0][3])
        log("分段调式识别：%d 段，首段 %s %s" % (len(segs), NOTE[key_tn], MODES[key_mode][1]))
    else:
        key_tn, key_mode, key_name = estimate_key(md)
        log("调式：%s" % key_name)

    # 负和声：必须在检测和弦之前把音高改掉，否则和弦还是旧和声的
    neg_axis = ""
    if cfg.negative_harmony:
        progress(6, "负和声镜像")
        neg_axis = negative_mirror(md, key_tn)
        key_mode = NEG_MODE.get(key_mode, 'minor')
        key_name = "%s %s（负和声）" % (NOTE[key_tn % 12], MODES[key_mode][1])
        if segs:
            segs = None
            log("负和声按整曲单一轴线处理，分段识别已停用")
        log("负和声：轴 %s → 镜像后按 %s %s 处理"
            % (neg_axis, NOTE[key_tn % 12], MODES[key_mode][1]))

    # 音阶调式：也在检测和弦之前改音高，让纯律/和弦按新音阶来算
    scale_info = ""
    smode = cfg.scale_mode if cfg.scale_mode in SCALES else 'off'
    if smode != 'off' and cfg.negative_harmony:
        log("负和声与调式化互斥，这次只做负和声，%s 已忽略" % SCALES[smode][0])
    elif smode != 'off':
        sname, ssteps, sdeg = SCALES[smode]
        progress(7, "调式化")
        if 0 <= cfg.scale_root <= 11:
            root, rsrc = int(cfg.scale_root), "手动指定"
        elif smode == 'pent':
            root = (key_tn + REL_MAJOR.get(key_mode, 0)) % 12   # 五声按关系大调定宫
            rsrc = "按调式推断"
        else:
            root, rsrc = key_tn % 12, "按调式推断"               # 其余用主音当根
        root_resolver = None
        if cfg.scale_root < 0 and segs:
            # 开启分段调式时，主音/宫音也跟着局部调式走，不再整曲锁死首段。
            if smode == 'pent':
                def root_resolver(t):
                    tn, mode = mode_at(segs, t)
                    return (tn + REL_MAJOR.get(mode, 0)) % 12
            else:
                def root_resolver(t):
                    tn, mode = mode_at(segs, t)
                    return tn % 12

        if smode == 'pent':
            moved, tot, trans = to_pentatonic(md, root, root_resolver=root_resolver)
        else:
            moved, tot, trans = to_mode_scale(md, root, smode, root_resolver=root_resolver)
        names = " ".join(NOTE[(root + d) % 12] for d in ssteps)
        top = "、".join("%s×%d" % (k, v) for k, v in
                        sorted(trans.items(), key=lambda kv: -kv[1])[:4])
        root_txt = ("%s 宫" % NOTE[root]) if smode == 'pent' else NOTE[root]
        if root_resolver is not None:
            roots = []
            for seg in segs:
                r = (seg[2] + REL_MAJOR.get(seg[3], 0)) % 12 if smode == 'pent' else seg[2] % 12
                if r not in roots:
                    roots.append(r)
            root_txt = ("分段宫音 " if smode == 'pent' else "分段主音 ") + "→".join(NOTE[r] for r in roots[:5])
            if len(roots) > 5:
                root_txt += "…"
            names = "宫商角徵羽随段落调整" if smode == 'pent' else "主音随段落调整"
        log("调式化：%s %s（%s），%s；%d/%d 个音挪入音阶%s"
            % (root_txt, sname, names, rsrc, moved, tot,
               ("（" + top + "）") if top else ""))
        scale_info = "%s %s · 移 %d/%d 音" % (root_txt, sname, moved, tot)

    tet = (cfg.temperament == 'tet')
    if tet:
        log("律制：十二平均律（每半音 ×2^(1/12)，不做纯律修正）")

    progress(10, "检测和弦")
    chords, grid = (detect_chords(md) if (cfg.use_chord_just and not tet) else ({}, 0.1))
    if cfg.use_chord_just and not tet:
        log("识别到 %d 个和弦拍点" % len(chords))

    inst_data = []
    for inst in md.instruments:
        if inst.is_drum:
            continue
        extend_pedal(inst)
        notes = merge_same_pitch(inst.notes)
        if not notes:
            continue
        bends = sorted(inst.pitch_bends or [], key=lambda b: b.time)
        cc11 = sorted([c for c in (inst.control_changes or []) if c.number == 11],
                      key=lambda c: c.time)
        cc7 = sorted([c for c in (inst.control_changes or []) if c.number == 7],
                     key=lambda c: c.time)
        cc10 = sorted([c for c in (inst.control_changes or []) if c.number == 10],
                      key=lambda c: c.time)
        try:
            prog = int(getattr(inst, 'program', 0) or 0)
        except (TypeError, ValueError):
            prog = 0
        inst_data.append({
            'name': inst.name or '未命名音轨',
            'program': prog,
            'family': inst_family(prog)[0],
            'notes': notes,
            # 弯音/表情整条音轨只展开一次，逐个音符 bisect 取窗口
            'bends': (np.array([b.time for b in bends]),
                      np.array([b.pitch / 8192 * 2.0 for b in bends])) if bends else None,
            'cc11': (np.array([c.time for c in cc11]),
                     np.array([c.value / 127.0 for c in cc11])) if cc11 else None,
            'cc7': (np.array([c.time for c in cc7]),
                    np.array([c.value / 127.0 for c in cc7])) if cc7 else None,
            'cc10': (np.array([c.time for c in cc10]),
                     np.array([(c.value - 64) / 64.0 for c in cc10])) if cc10 else None,
        })

    if cfg.use_instrument_decay and inst_data:
        from collections import Counter as _Counter
        fam_cnt = _Counter(INST_FAMILIES[d['family']][0] for d in inst_data)
        log("乐器响度衰减：按 GM 音色族还原（%s）"
            % "、".join("%s×%d" % (k, v) for k, v in fam_cnt.most_common()))
        for d in inst_data[:8]:
            log("  %s → %s家族（GM %d）" % (d['name'], INST_FAMILIES[d['family']][0], d['program']))

    auto_waves = {}
    for d in inst_data:
        if cfg.wave_type == 'auto':
            d['wave'] = auto_wave(d['family'], d['notes'])
        else:
            d['wave'] = cfg.wave_type
        auto_waves[d['wave']] = auto_waves.get(d['wave'], 0) + 1
    if cfg.wave_type == 'auto' and inst_data:
        from collections import Counter as _Counter2
        wcnt = _Counter2(WAVE_CN.get(d['wave'], d['wave']) for d in inst_data)
        log("波形自动分配：%s" % "、".join("%s×%d" % (k, v) for k, v in wcnt.most_common()))
        for d in inst_data[:8]:
            log("  %s → %s（%s家族，GM %d）"
                % (d['name'], WAVE_CN.get(d['wave'], d['wave']),
                   INST_FAMILIES[d['family']][0], d['program']))

    total_notes = sum(len(d['notes']) for d in inst_data)
    if total_notes == 0:
        raise ValueError("没有非鼓音轨的音符可转换")
    if total_notes > MAX_NOTES:
        raise ValueError("音符数 %d 超过上限 %d，先拆分音轨" % (total_notes, MAX_NOTES))

    # 踏板可能把最后的音符延长到原 MIDI 结束之后。先处理踏板再分配缓冲，
    # 否则旧写法固定只留“原曲末尾 + 1 秒”，未松踏板或晚松踏板会被硬截断。
    render_end = max(total, max((n.end for d in inst_data for n in d['notes']), default=total))
    N = int(render_end * cfg.sample_rate) + cfg.sample_rate
    if N > MAX_SAMPLES:
        raise ValueError("踏板延音后的曲子太长，采样数超上限；请降低采样率或剪短")
    if render_end > total + 0.01:
        log("踏板延音：结尾由 %.2f 秒延长到 %.2f 秒" % (total, render_end))
    audio = np.zeros((N, 2), dtype=np.float32) if cfg.stereo else np.zeros(N, dtype=np.float32)

    count = 0
    for idx, d in enumerate(inst_data):
        notes = d['notes']
        last_phase = {}          # pitch -> 上一次结束相位（同音高连续）
        for ni, note in enumerate(notes):
            dur = note.end - note.start
            if dur <= 0.001:
                continue
            n = int(dur * cfg.sample_rate)
            if n <= 0:
                continue
            tb = d['bends']
            if tb is not None:                       # 只有带弯音的音轨才需要整条插值曲线
                pcurve = pitch_curve(note, tb, cfg.sample_rate, n)
                eff = note.pitch + pcurve[0]
            else:
                pcurve = None
                eff = float(note.pitch)
            base_p = int(np.floor(eff))
            frac = eff - base_p

            tn, md_mode = mode_at(segs, note.start) if segs else (key_tn, key_mode)
            if tet:
                f0 = tet_freq(base_p, cfg.a4)
            elif cfg.use_chord_just:
                ch = chord_at(chords, grid, note.start)
                f0 = chord_freq(base_p, ch[0], ch[1], tn, md_mode, cfg.a4) if ch \
                    else just_freq(base_p, tn, md_mode, cfg.a4)
            else:
                f0 = just_freq(base_p, tn, md_mode, cfg.a4)
            f0 *= 2 ** (frac / 12)
            if pcurve is not None:
                # pcurve[0] 已经算进 eff/frac 了，这里只补“相对起点的偏移”，否则起始弯音走两倍
                fcurve = f0 * 2 ** ((pcurve - pcurve[0]) / 12)
            else:
                fcurve = f0                          # 常频率标量，synth 走免 cumsum 快路径

            # 力度→音量：原来是 10**((v-127)/40)，v=64 只有 -31 dB，弱奏等于没声。
            # 换成 1.6 次幂，v=64 ≈ -7 dB，符合“中弱”该有的音量。
            amp = (note.velocity / 127.0) ** 1.6 * 0.8
            if cfg.use_cc7_volume:
                amp = amp * automation_curve(note, d['cc7'], cfg.sample_rate, n, 1.0)
            amp *= expr_curve(note, d['cc11'], cfg.sample_rate, n)

            legato = False
            if cfg.use_legato and ni > 0:
                prev = notes[ni - 1]
                # 只有真正重叠（前一个音还没结束、下一个音头已经进来）才算连奏。
                # 之前是“间隔 20ms 内就算连奏”，快速音阶/重复音全被抹成一片；
                # 现在间隔再短只要没重叠，都各自起音，听得出是两个音。
                if note.start < prev.end - 0.004 and abs(prev.pitch - note.pitch) <= 2:
                    legato = True

            start_phase = 0.0
            if cfg.use_phase_continuity and note.pitch in last_phase:
                start_phase = last_phase[note.pitch]

            wave, end_phase = synth(d.get('wave') or cfg.wave_type, fcurve, cfg.sample_rate, amp,
                                    note.velocity, cfg.bandlimited,
                                    start_phase=start_phase, legato=legato,
                                    vt=cfg.use_velocity_timbre,
                                    family=(d['family'] if cfg.use_instrument_decay else None),
                                    pitch=note.pitch, length=n)
            if cfg.use_phase_continuity:
                last_phase[note.pitch] = end_phase

            s0 = int(note.start * cfg.sample_rate)
            if s0 >= N:
                continue
            s1 = min(s0 + len(wave), N)
            seg = wave[:s1 - s0]
            if cfg.stereo:
                if cfg.use_cc10_pan:
                    pan = automation_curve(note, d['cc10'], cfg.sample_rate, n, 0.0)
                else:
                    pan = ((ni % 5) - 2) / 4
            else:
                pan = 0.0
            if _FAST is not None:
                import ctypes
                if cfg.stereo and np.ndim(pan):
                    parr = np.ascontiguousarray(np.asarray(pan[:s1 - s0], dtype=np.float32))
                    _FAST.mix_note(audio.ctypes.data, 1, N, s0, seg.ctypes.data, len(seg),
                                   0.0, 0.0, parr.ctypes.data, 1)
                elif cfg.stereo:
                    gl = float(np.sqrt((1 - float(pan)) * 0.5))
                    gr = float(np.sqrt((1 + float(pan)) * 0.5))
                    _FAST.mix_note(audio.ctypes.data, 1, N, s0, seg.ctypes.data, len(seg),
                                   gl, gr, None, 0)
                else:
                    _FAST.mix_note(audio.ctypes.data, 0, N, s0, seg.ctypes.data, len(seg),
                                   0.0, 0.0, None, 0)
            elif cfg.stereo:
                if np.ndim(pan):
                    pan = np.asarray(pan[:s1 - s0], dtype=np.float32)
                    audio[s0:s1, 0] += seg * np.sqrt((1 - pan) * 0.5)
                    audio[s0:s1, 1] += seg * np.sqrt((1 + pan) * 0.5)
                else:
                    # 常值声像直接算好两个 float32 增益，避免 float64 临时数组
                    gl = np.float32(np.sqrt((1 - float(pan)) * 0.5))
                    gr = np.float32(np.sqrt((1 + float(pan)) * 0.5))
                    audio[s0:s1, 0] += seg * gl
                    audio[s0:s1, 1] += seg * gr
            else:
                audio[s0:s1] += seg
            count += 1
            if count % 24 == 0:
                progress(12 + int(72 * count / total_notes),
                         "%d / %d 音符" % (count, total_notes))

    if cfg.use_soft_hf:
        progress(80, "柔化高频")
        audio = _soft_hf(audio, cfg.sample_rate)
        log("高频柔化：%.1f kHz 二阶滚降" % (min(11500.0, cfg.sample_rate * 0.45) / 1000))
    if cfg.use_reverb:
        progress(83, "加混响")
        audio = apply_reverb(audio, cfg.sample_rate, wet=0.12)
        log("混响：Schroeder 4 梳状 + 2 全通，湿声 12%")

    progress(86, "归一化响度")
    # 顺序很重要：原来先 LUFS 归一化、再整段过 tanh 软削波，
    # 等于归一化完又改响度，还给每个音加一层谐波——纯律的卖点就是频率干净，这一削全糊了。
    # 现在：先做纯增益的峰值保护，再 LUFS，最后再检查一次峰值。
    audio = np.nan_to_num(audio, copy=False)
    peak0 = _peak(audio)
    if peak0 > 0.99:
        audio *= 0.99 / peak0
    if cfg.use_lufs:
        audio = lufs_normalize(audio, cfg.sample_rate, -14.0, log=log)
        peak1 = _peak(audio)
        if peak1 > 0.99:
            audio *= 0.99 / peak1

    progress(92, "抖动")

    # 抖动噪声分块加：np.random.rand(shape) 是 float64，600 秒立体声一次要 424MB，
    # 直接把 1.7G 的机器打死（实测就是这么 OOM 的）。改成 float32 分块就地加。
    rng = np.random.default_rng()
    dstep = 1 << 20
    for a0 in range(0, audio.shape[0], dstep):
        b0 = min(a0 + dstep, audio.shape[0])
        shape = (b0 - a0, audio.shape[1]) if audio.ndim == 2 else (b0 - a0,)
        audio[a0:b0] += (rng.random(shape, dtype=np.float32) - 0.5) / 32768

    progress(96, "写文件")
    # 先写 .part 再原子改名：否则转换过程中 /api/history 会列出半成品，
    # 用户点播放就是一段残缺音频。写入也改成原地量化，少一份 float 副本。
    tmp_path = out_path + ".part"
    peak_final = _peak(audio)
    try:
        if cfg.use_flac:
            import soundfile as sf
            # 文件名是 xxx.flac.part，soundfile 猜不出格式，必须显式指定 FLAC
            sf.write(tmp_path, audio, cfg.sample_rate, subtype='PCM_16', format='FLAC')
        else:
            np.clip(audio, -1.0, 1.0, out=audio)
            audio *= 32767.0
            wavfile.write(tmp_path, cfg.sample_rate, audio.astype(np.int16))
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            if os.path.isfile(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise

    elapsed = time.time() - t_start
    progress(100, "完成")
    return {
        "notes": count,
        "duration": round(render_end, 2),
        "key": key_name,
        "wave": ("自动分配（%s）" % "、".join("%s×%d" % (WAVE_CN.get(k, k), v) for k, v in auto_waves.items()))
                if cfg.wave_type == 'auto' else WAVE_CN.get(cfg.wave_type, cfg.wave_type),
        "sr": cfg.sample_rate,
        "elapsed": round(elapsed, 1),
        "size": os.path.getsize(out_path),
        "peak": round(peak_final, 3),
        "chords": len(chords) if (cfg.use_chord_just and not tet) else 0,
        "tracks": len(inst_data),
        "temperament": "平均律" if tet else "纯律",
        "negative": neg_axis,
        "scale": scale_info,
        "reverse": "已倒放（逆行）" if cfg.reverse else "",
        "fx": [n for n, on in (("乐器衰减", cfg.use_instrument_decay),
                               ("力度音色", cfg.use_velocity_timbre),
                               ("高频柔化", cfg.use_soft_hf),
                               ("混响", cfg.use_reverb)) if on],
    }


# ================= 任务队列 =================
JOBS = {}
JOB_LOCK = threading.Lock()
RUN_LOCK = threading.Lock()      # 同时只跑一个转换（1 核机器）
JOB_TTL = 3600


def _prune():
    now = time.time()
    with JOB_LOCK:
        for k in [k for k, v in JOBS.items() if now - v.get("ts", now) > JOB_TTL]:
            JOBS.pop(k, None)
    # 清 24 小时前的输出
    try:
        for f in os.listdir(OUT_DIR):
            p = os.path.join(OUT_DIR, f)
            if os.path.isfile(p) and now - os.path.getmtime(p) > 86400:
                os.remove(p)
    except OSError:
        pass


def _media_seconds(path):
    """读时长：wav/flac 都走 soundfile 的头信息，不解码整首"""
    try:
        import soundfile as sf
        return round(float(sf.info(path).duration), 2)
    except Exception:
        return None


def _write_meta(out_path, fname, cfg, stats):
    """成品旁边放一份 json，历史列表靠它显示原文件名、调式、音符数"""
    meta = {"orig": fname, "wave": cfg.wave_type, "ts": time.time(), "stats": stats}
    try:
        with open(out_path + ".json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)
    except OSError:
        pass


def list_history(limit=60):
    items = []
    try:
        names = os.listdir(OUT_DIR)
    except OSError:
        return items
    for f in names:
        if not f.lower().endswith((".wav", ".flac")):
            continue
        p = os.path.join(OUT_DIR, f)
        try:
            st = os.stat(p)
        except OSError:
            continue
        meta = {}
        side = p + ".json"
        if os.path.isfile(side):
            try:
                with open(side, encoding="utf-8") as fh:
                    meta = json.load(fh)
            except (OSError, ValueError):
                meta = {}
        items.append({
            "file": f,
            "orig": meta.get("orig") or f,
            "wave": meta.get("wave") or "",
            "stats": meta.get("stats"),
            "ts": st.st_mtime,
            "size": st.st_size,
            "dur": _media_seconds(p),
        })
    items.sort(key=lambda x: x["ts"], reverse=True)
    return items[:limit]


def start_job(midi_bytes, fname, cfg):
    if not RUN_LOCK.acquire(blocking=False):
        raise RuntimeError("正在转换另一首，等它跑完再来（单核机器只能一首一首转）")
    jid = uuid.uuid4().hex[:12]
    # 保留中文等 unicode 字母（\w 在 str 上就是 unicode 语义），只把路径分隔符和
    # 空白换成下划线，否则《不潮不用花钱.mid》会变成 _______square_xxx.flac
    safe = re.sub(r'[\\/:*?"<>|\s]+', '_', os.path.splitext(fname)[0]).strip('._')[:40] or 'song'
    ext = '.flac' if cfg.use_flac else '.wav'
    out_name = "%s_%s_%s%s" % (safe, cfg.wave_type, jid[:6], ext)
    out_path = os.path.join(OUT_DIR, out_name)
    job = {"id": jid, "state": "running", "pct": 0, "msg": "排队中", "ts": time.time(),
           "file": out_name if False else out_name, "stats": None, "error": None,
           "name": fname, "log": []}
    with JOB_LOCK:
        JOBS[jid] = job

    def progress(p, m):
        with JOB_LOCK:
            job["pct"] = p
            job["msg"] = m

    def logline(m):
        with JOB_LOCK:
            job["log"].append(m)

    def worker():
        try:
            stats = convert_bytes(midi_bytes, out_path, cfg, progress=progress, log=logline)
            _write_meta(out_path, fname, cfg, stats)
            with JOB_LOCK:
                job.update(state="done", pct=100, msg="完成", stats=stats,
                           file=out_name, ts=time.time())
        except Exception as e:
            traceback.print_exc()
            with JOB_LOCK:
                job.update(state="error", msg="失败", error=str(e), ts=time.time())
        finally:
            RUN_LOCK.release()

    threading.Thread(target=worker, daemon=True).start()
    return job


# ================= HTTP =================
class Handler(BaseHTTPRequestHandler):
    server_version = "midi2just/1.0"
    token = ""

    def log_message(self, fmt, *args):
        print("[%s] %s %s" % (time.strftime("%H:%M:%S"), self.address_string(),
                              fmt % args), flush=True)

    # ---------- 工具 ----------
    def _qs(self):
        q = urllib.parse.urlparse(self.path).query
        return {k: v[0] for k, v in urllib.parse.parse_qs(q).items()}

    def _authed(self, qs):
        t = qs.get("token") or self.headers.get("X-Panel-Token") or ""
        return self.token and t == self.token

    def _send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_audio(self, fp, name):
        """发音频文件。支持 Range（浏览器拖动进度条、iOS 播放都依赖它），
        分块读文件，100MB 的成品也不会一次性读进内存。"""
        size = os.path.getsize(fp)
        ctype = "audio/flac" if name.lower().endswith(".flac") else "audio/wav"
        ext = os.path.splitext(name)[1] or ".wav"
        fallback = re.sub(r"[^\x20-\x7e]", "", name).strip() or ("audio" + ext)
        # 中文文件名必须用 RFC 5987 的 filename*，否则 send_header 编码成 latin-1 会抛 UnicodeEncodeError
        disp = 'attachment; filename="%s"; filename*=UTF-8\'\'%s' % (
            fallback.replace('"', ""), urllib.parse.quote(name))

        start, end, partial = 0, size - 1, False
        m = re.match(r"bytes=(\d*)-(\d*)$", (self.headers.get("Range") or "").strip())
        if m and size > 0:
            g1, g2 = m.group(1), m.group(2)
            if not g1 and g2:                       # bytes=-N 表示最后 N 字节
                start = max(0, size - int(g2))
            else:
                start = int(g1 or 0)
                if g2:
                    end = min(int(g2), size - 1)
            if start >= size or start > end:
                self.send_response(416)
                self.send_header("Content-Range", "bytes */%d" % size)
                self.end_headers()
                return
            partial = True

        self.send_response(206 if partial else 200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if partial:
            self.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, size))
        self.send_header("Content-Disposition", disp)
        # 音频是私有内容，允许浏览器短时间缓存：同一首重复播放不用整首重下
        self.send_header("Cache-Control", "private, max-age=3600")
        self.end_headers()
        left = end - start + 1
        try:
            with open(fp, "rb") as f:
                f.seek(start)
                while left > 0:
                    chunk = f.read(min(262144, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False))

    # ---------- GET ----------
    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        qs = self._qs()
        if path in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if path == "/api/ping":
            return self._json(200, {"ok": True, "jobs": len(JOBS), "busy": RUN_LOCK.locked()})
        if path == "/api/job":
            if not self._authed(qs):
                return self._json(401, {"ok": False, "error": "口令不对"})
            with JOB_LOCK:
                job = JOBS.get(qs.get("id", ""))
                if not job:
                    return self._json(404, {"ok": False, "error": "任务不存在或已过期"})
                out = {k: job[k] for k in ("id", "state", "pct", "msg", "stats", "error", "name", "log")}
                out["log"] = list(job["log"])       # 序列化时 worker 可能还在追加，先快照
                out["url"] = ("out/" + job["file"]) if job["state"] == "done" else None
            return self._json(200, {"ok": True, "job": out})
        if path == "/api/history":
            if not self._authed(qs):
                return self._json(401, {"ok": False, "error": "口令不对"})
            _prune()
            return self._json(200, {"ok": True, "items": list_history()})
        if path.startswith("/out/"):
            if not self._authed(qs):
                return self._send(401, "口令不对", "text/plain; charset=utf-8")
            # 路径是百分号编码的，中文文件名必须先解出来，否则 404
            name = os.path.basename(urllib.parse.unquote(path[len("/out/"):]))
            if not name.lower().endswith((".wav", ".flac")):
                return self._send(404, "Not Found", "text/plain; charset=utf-8")
            fp = os.path.join(OUT_DIR, name)
            if not os.path.isfile(fp):
                return self._send(404, "文件不存在或已清理", "text/plain; charset=utf-8")
            return self._send_audio(fp, name)
        return self._send(404, "Not Found", "text/plain; charset=utf-8")

    # ---------- POST ----------
    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        qs = self._qs()
        if path == "/api/delete":
            if not self._authed(qs):
                return self._json(401, {"ok": False, "error": "口令不对"})
            name = os.path.basename(qs.get("name", ""))
            p = os.path.join(OUT_DIR, name)
            if not name or not os.path.isfile(p):
                return self._json(404, {"ok": False, "error": "文件不存在"})
            for f in (p, p + ".json"):
                try:
                    if os.path.isfile(f):
                        os.remove(f)
                except OSError as e:
                    return self._json(500, {"ok": False, "error": str(e)})
            return self._json(200, {"ok": True})
        if path != "/api/convert":
            return self._json(404, {"ok": False, "error": "Not Found"})
        if not self._authed(qs):
            return self._json(401, {"ok": False, "error": "口令不对"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return self._json(400, {"ok": False, "error": "长度非法"})
        if n <= 0:
            return self._json(400, {"ok": False, "error": "没有收到文件"})
        if n > MAX_MIDI_BYTES:
            return self._json(413, {"ok": False, "error": "MIDI 超过 8MB，先精简轨道"})
        data = self.rfile.read(n)
        fname = urllib.parse.unquote(self.headers.get("X-Filename") or "song.mid")

        try:
            sample_rate = int(qs.get("sr", 44100))
            a4 = float(qs.get("a4", 440))
            segment_window = float(qs.get("win", 8))
        except (TypeError, ValueError):
            return self._json(400, {"ok": False, "error": "采样率、A4 或分段窗口不是有效数字"})

        scale_mode = qs.get("scale") or ("pent" if qs.get("pent") == "1" else "off")
        if scale_mode not in SCALES:
            scale_mode = "off"
        cfg = Config(
            wave_type=qs.get("wave", "sine"),
            sample_rate=sample_rate,
            a4=a4,
            bandlimited=qs.get("bl") == "1",
            stereo=qs.get("stereo", "1") == "1",
            segment_key=qs.get("seg") == "1",
            segment_window=segment_window,
            use_chord_just=qs.get("chord", "1") == "1",
            use_legato=qs.get("legato", "1") == "1",
            use_phase_continuity=qs.get("phase", "1") == "1",
            use_cc10_pan=qs.get("pan", "1") == "1",
            use_cc7_volume=qs.get("vol", "1") == "1",
            use_lufs=qs.get("lufs", "1") == "1",
            use_flac=qs.get("flac") == "1",
            use_velocity_timbre=qs.get("vel", "1") == "1",
            use_instrument_decay=qs.get("decay", "1") == "1",
            use_soft_hf=qs.get("soft", "1") == "1",
            use_reverb=qs.get("rev", "1") == "1",
            temperament=("tet" if qs.get("tem") == "tet" else "just"),
            negative_harmony=qs.get("neg") == "1",
            scale_mode=scale_mode,
            scale_root=(sroot_val if 0 <= (sroot_val := _int_arg(qs.get("root", qs.get("gong")), -1)) <= 11 else -1),
            reverse=qs.get("rvs") == "1",
        )
        if cfg.wave_type not in WAVE_CN and cfg.wave_type != "auto":
            cfg.wave_type = "sine"
        if not (8000 <= cfg.sample_rate <= 192000):
            cfg.sample_rate = 44100
        try:
            validate_config(cfg)
        except ValueError as e:
            return self._json(400, {"ok": False, "error": str(e)})
        _prune()
        try:
            job = start_job(data, fname, cfg)
        except RuntimeError as e:
            return self._json(429, {"ok": False, "error": str(e)})
        return self._json(200, {"ok": True, "id": job["id"]})


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--token", default=os.environ.get("MIDI_TOKEN", ""))
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    Handler.token = a.token
    srv = ThreadingHTTPServer((a.bind, a.port), Handler)
    print("midi2just 监听 http://%s:%d/ 口令:%s" % (a.bind, a.port, "已设置" if a.token else "无"), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()