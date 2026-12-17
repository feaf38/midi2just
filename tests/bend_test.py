import sys, os, tempfile, numpy as np, pretty_midi; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app
_td = tempfile.mkdtemp(); pt = os.path.join(_td, "bend.mid"); wt = os.path.join(_td, "bend.wav")
pm=pretty_midi.PrettyMIDI(); ins=pretty_midi.Instrument(program=0)
ins.notes.append(pretty_midi.Note(velocity=100,pitch=69,start=0.0,end=2.0))
ins.pitch_bends.append(pretty_midi.PitchBend(pitch=0,time=0.0))
ins.pitch_bends.append(pretty_midi.PitchBend(pitch=8191,time=1.0))   # 上推满 2 个半音
ins.control_changes.append(pretty_midi.ControlChange(number=11,value=127,time=0.0))
ins.control_changes.append(pretty_midi.ControlChange(number=11,value=32,time=1.0))
ins.control_changes.append(pretty_midi.ControlChange(number=64,value=127,time=0.1))
ins.control_changes.append(pretty_midi.ControlChange(number=64,value=0,time=1.5))
pm.instruments.append(ins); pm.write(pt)
data=open(pt,"rb").read()
st=app.convert_bytes(data,wt,app.Config(wave_type="sine"),progress=lambda a,b:None,log=lambda m:None)
print("bend 文件 ok 音符", st["notes"], "时长", st["duration"])

# 直接用函数验证弯音曲线
class N: pass
note=N(); note.start=0.0; note.end=2.0; note.pitch=69
bends=(np.array([0.0,1.0]), np.array([0.0,2.0]))
c=app.pitch_curve(note,bends,44100,44100*2)
print("弯音起点 %.3f 半程 %.3f 终点 %.3f" % (c[0], c[44100], c[-1]))
cc11=(np.array([0.0,1.0]), np.array([1.0,0.25]))
e=app.expr_curve(note,cc11,44100,44100*2)
print("表情起点 %.2f 半程 %.2f 终点 %.2f" % (e[0], e[44100], e[-1]))
# 没有弯音的轨
print("无弯音轨 ->", app.pitch_curve(note, None, 44100, 10).sum())
