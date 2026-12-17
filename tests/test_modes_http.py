# -*- coding: utf-8 -*-
"""HTTP 端到端测试：对运行中的服务依次用 13 种非五声调式 + 五声转换。

用法：
  MIDI2JUST_BASE=http://127.0.0.1:8091 MIDI2JUST_TOKEN=你的口令 python tests/test_modes_http.py
"""
import json, time, urllib.request, urllib.parse, os, sys

BASE = os.environ.get("MIDI2JUST_BASE", "http://127.0.0.1:8091").rstrip("/")
TOK = os.environ.get("MIDI2JUST_TOKEN", "")
if not TOK:
    print("跳过：请设置 MIDI2JUST_TOKEN 环境变量（服务启动时的 --token）")
    sys.exit(0)
demo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo.mid")
raw = open(demo, "rb").read()

def run(scale, root=-1):
    q = urllib.parse.urlencode({"token": TOK, "scale": scale, "gong": root, "wave": "auto", "decay": "1"})
    req = urllib.request.Request(BASE + "/api/convert?" + q, data=raw, method="POST",
                                 headers={"Content-Type": "application/octet-stream",
                                          "X-Filename": urllib.parse.quote("demo.mid")})
    j = json.loads(urllib.request.urlopen(req, timeout=30).read())
    jid = j.get("id") or j.get("job_id")
    job = {}
    for _ in range(180):
        time.sleep(0.5)
        r = json.loads(urllib.request.urlopen(BASE + "/api/job?id=%s&token=%s" % (jid, TOK), timeout=20).read())
        job = r.get("job", r)
        if job.get("state") in ("done", "error", "failed"):
            break
    return job

for sc in ("pent", "major", "dorian", "lydian", "mixolydian", "phrygian", "locrian",
           "harm_minor", "mel_minor", "in_scale", "hijaz", "blues", "whole"):
    job = run(sc)
    line = next((l for l in job.get("log", []) if "调式化" in l), "")
    assert job["state"] == "done", (sc, job.get("state"), job.get("msg"))
    st = job.get("stats", {})
    print("%-11s %-5s 波形=%s | %s" % (sc, job["state"], st.get("wave"), line[:90]))
print("HTTP 端到端 13 种调式全部完成")
