# midi2just · MIDI → 纯律波形在线转换器

把普通十二平均律 MIDI 文件转换成**纯律（Just Intonation）音频**：自动识别调式、按乐理把音符调式化、按和弦/主音分配纯律比例，用四种基础波形合成 WAV/FLAC，带 GM 乐器响度衰减、自动波形分配、混响、LUFS 归一化和网页界面。

## 功能一览

- **音阶与调式（14 种）**：中国五声（宫商角徵羽）+ 大调、自然/和声/旋律小调、多利亚、弗里几亚、利底亚、混合利底亚、洛克里亚、日本都节、阿拉伯 Hijaz、布鲁斯、全音阶。
  - 五声走专用 `to_pentatonic`：按旋律走向、短经过音、乐句句尾、低音声部、和弦组避碰。
  - 其余 13 种走 `to_mode_scale`：每种调式有“调外音 → 解决靶点”倾向表、特色音落点加分、按调式自身音阶计算稳定音/强拍/终止/低音权重，支持分段变主音。
- **纯律与和弦感知**：按主音/调式取五限纯律比例；自动检测和弦并按和弦根音/性质分配比例；支持负和声镜像、倒放、分段调式识别。
- **合成**：正弦/三角/方波/锯齿（可选 polyBLEP 带限）、**自动分配**（按 GM 音色族 + 音区 + 复音密度逐轨挑选）、力度→音色、GM 16 音色族**乐器响度衰减**、LC 自动化（CC7 音量 / CC10 声像 / CC11 表情）、连奏、相位连续、高频柔化、Schroeder 混响、LUFS 归一化、抖动、WAV/FLAC 导出。
- **性能**：热路径 C 内核（波形合成/包络/混音/混响），GCC 自动 SIMD 向量化；无 `.so` 时自动退回纯 NumPy 路径。350 秒 / 10 轨 / 2580 音符的合成 MIDI 转换约 2.5 秒。
- **Web 服务**：单文件 Python 标准库 HTTP 服务 + 单文件前端，异步任务与进度轮询、历史记录、在线试听与下载，带 `--token` 口令保护。

## 目录结构

```
app.py              服务端 + 全部音频算法（零 Web 框架依赖）
index.html          单文件网页界面
fastsynth.c         C 热路径内核源码
build.sh            编译 libfastsynth.so（可选）
requirements.txt    Python 依赖
samples/demo.mid    示例 MIDI
tests/              单元测试 / 等价性测试 / HTTP 端到端测试
```

## 快速开始

要求：Python 3.9+、`pip`；可选 `gcc`（编译 C 内核加速）。

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 可选：编译 C 内核（不编译也能跑，只是慢一些）
./build.sh

# 启动服务（口令用于网页和 API 鉴权，可自定义或删掉 --token 前先设置 MIDI_TOKEN）
python app.py --bind 127.0.0.1 --port 8091 --token 你的口令
```

浏览器打开：`http://127.0.0.1:8091/?token=你的口令`

## HTTP API

所有接口都需要 `token` 查询参数（或 `X-Panel-Token` 请求头）。

- `POST /api/convert?token=...`，请求体为 MIDI 二进制，`X-Filename` 传 URL 编码后的文件名；返回 `{"ok":true,"id":"..."}`
- `GET /api/job?id=...&token=...`，返回 `{"job":{"state","pct","msg","stats","url","log",...}}`
- `GET /api/history?token=...`，历史记录
- `GET /out/<文件名>?token=...`，下载/试听（支持 Range）
- `POST /api/delete?name=...&token=...`，删除历史文件

`/api/convert` 常用查询参数：

| 参数 | 取值 | 说明 |
|---|---|---|
| `wave` | `sine` / `triangle` / `square` / `sawtooth` / `auto` | 波形，`auto` 为按音色自动分配 |
| `scale` | `off` / `pent` / `major` / `minor` / `dorian` / `phrygian` / `lydian` / `mixolydian` / `locrian` / `harm_minor` / `mel_minor` / `in_scale` / `hijaz` / `blues` / `whole` | 调式化 |
| `root`（或 `gong`） | `-1` 自动 或 `0`–`11`（C=0） | 调式主音/宫音 |
| `tem` | `just`（默认）/ `tet` | 纯律 / 十二平均律 |
| `chord` `legato` `phase` `pan` `vol` `lufs` `vel` `decay` `soft` `rev` `stereo` `seg` `neg` `rvs` `bl` `flac` | `1` / `0` | 和弦纯律、连奏、相位连续、声像、音量、LUFS、力度音色、乐器衰减、高频柔化、混响、立体声、分段识别、负和声、倒放、带限、FLAC |
| `sr` | 8000–192000，默认 44100 | 采样率 |
| `a4` | 默认 440 | 标准音频率 |
| `win` | 默认 8 | 分段识别窗口（秒） |

## 测试

在仓库根目录执行（需先激活 venv；C 内核等价性测试需先 `./build.sh`）：

```bash
python tests/test_modes.py        # 13 种调式乐理规则（倾向落点/音阶内不动/旋律走向/和弦避碰/终止/分段主音）
python tests/test_fast_equiv.py   # C 内核与 Python 路径等价性
python tests/acc_test.py          # 纯律/负和声/弯音等回归
python tests/bend_test.py         # 弯音与表情曲线回归
# HTTP 端到端（需要先启动服务）
MIDI2JUST_BASE=http://127.0.0.1:8091 MIDI2JUST_TOKEN=你的口令 python tests/test_modes_http.py
```

## 部署到服务器（参考）

```ini
# /etc/systemd/system/midi2just.service
[Unit]
Description=midi2just MIDI to just-intonation converter
After=network.target

[Service]
WorkingDirectory=/opt/midi2just
ExecStart=/opt/midi2just/venv/bin/python /opt/midi2just/app.py --bind 127.0.0.1 --port 8091 --token 换成你的口令
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target
```

nginx 反向代理示例（把 `/midi/` 转到本服务，并去掉路径前缀）：

```nginx
location /midi/ {
    proxy_pass http://127.0.0.1:8091/;
    proxy_set_header Host $host;
    client_max_body_size 10m;
    proxy_read_timeout 600s;
}
```

## 参数与限制

- 单文件 MIDI ≤ 8MB；时长 ≤ 600 秒；音符数 ≤ 40000；输出目录 `out/` 24 小时自动清理。
- 内存缓冲按采样数上限控制，适合 1.7G 内存小机器：立体声输出使用 float32，分块处理。
- 无 `gcc` 或 `.so` 缺失时照常工作，仅速度变慢。

## 许可

MIT License
