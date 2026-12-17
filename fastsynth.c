// fastsynth.c —— MIDI→纯律 波形合成 / 混音 / 混响 的 C 热路径内核
// 通过 ctypes 被 app.py 调用；算法与原 numpy 版本逐条对应（float32 波形 + float64 相位）。
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float bleed_wave(char wtype, float p01, float dt, int bl) {
    // dt<=0 时无 blep
    if (!bl) {
        if (wtype == 2) return p01 < 0.5f ? 1.0f : -1.0f;   // square
        if (wtype == 3) return 2.0f * p01 - 1.0f;           // saw
        return 0.0f;
    }
    float m1 = 0.0f, m2 = 0.0f;
    // _blep(p01, dt)
    if (p01 < dt) { float x = p01 / dt; m1 = 2.0f * x - x * x - 1.0f; }
    else if (p01 > 1.0f - dt) { float x = (p01 - 1.0f) / dt; m1 = x * x + 2.0f * x + 1.0f; }
    // _blep((p01+0.5)%1, dt)
    float t2 = p01 + 0.5f;
    t2 -= floorf(t2);
    if (t2 < dt) { float x = t2 / dt; m2 = 2.0f * x - x * x - 1.0f; }
    else if (t2 > 1.0f - dt) { float x = (t2 - 1.0f) / dt; m2 = x * x + 2.0f * x + 1.0f; }
    if (wtype == 2) {
        float y = p01 < 0.5f ? 1.0f : -1.0f;
        return y + m1 - m2;
    }
    return 2.0f * p01 - 1.0f - m1;
}


// 向量化正弦：phase 以圈为单位做四象限归约到 [-π/4, π/4]，11/12 阶泰勒多项式，误差 < 1e-7。
// 四种分支（vt×amp_arr）各自独立循环，循环内无分支，GCC -O3 -march=native 生成 AVX SIMD。
#define SIN_BODY(VT, AMP) \
    do { \
        for (i = 0; i < n; i++) { \
            double tt = ph64[i] * INV2PI; \
            int ti = (int)tt; \
            float tf = (float)(tt - (double)ti); \
            float u = tf * 4.0f; \
            int kf = (int)(u + 0.5f); \
            float r = (u - (float)kf) * PI2; \
            int km = kf & 3; \
            float r2 = r * r; \
            float sp = r * (1.0f - r2 * (1.0f / 6.0f - r2 * (1.0f / 120.0f \
                      - r2 * (1.0f / 5040.0f - r2 * (1.0f / 362880.0f \
                      - r2 * (1.0f / 39916800.0f)))))); \
            float cp = 1.0f - r2 * (0.5f - r2 * (1.0f / 24.0f - r2 * (1.0f / 720.0f \
                      - r2 * (1.0f / 40320.0f - r2 * (1.0f / 3628800.0f \
                      - r2 * (1.0f / 479001600.0f)))))); \
            float sel = (float)(km & 1); \
            float aa = sp + (cp - sp) * sel; \
            float s1 = aa * (1.0f - (float)(km & 2)); \
            float w = s1; \
            if (VT) { \
                float bb = cp + (sp - cp) * sel; \
                float c1 = bb * (1.0f - (float)((km + 1) & 2)); \
                float ss = s1 * s1; \
                w = s1 + k2 * (s1 * c1) + k3 * (s1 * (3.0f - 4.0f * ss)); \
            } \
            float val = w * (float)env[i]; \
            if (AMP) val *= amp_arr[i]; else val *= (float)amp_scalar; \
            out[i] = val; \
        } \
    } while (0)

__attribute__((noinline)) static void fill_sine(float *out, int n, const double *ph64, int vt,
                      const double *env, const float *amp_arr, double amp_scalar,
                      float k2, float k3) {
    const double INV2PI = 1.0 / (2.0 * M_PI);
    const float PI2 = 1.5707963267948966f;
    int i;
    if (vt) {
        if (amp_arr) { SIN_BODY(1, 1); }
        else { SIN_BODY(1, 0); }
    } else {
        if (amp_arr) { SIN_BODY(0, 1); }
        else { SIN_BODY(0, 0); }
    }
}

// 生成包络（double），长度 n；调用方申请 float/double 缓冲
__attribute__((noinline)) static void make_env(double *env, int n, double sr, double dur, double vel,
                     int has_family, int family, int pitch_valid, double pitch, int legato) {
    int i;
    if (!has_family) {
        // adsr(n, sr, dur, vel, a=0.004 if legato else 0.010, d=0.08, r=0.08)
        double a = legato ? 0.004 : 0.010, d = 0.08, r = 0.08;
        double s = 0.5 + 0.4 * (vel / 127.0);
        int na = (int)(fmin(a, dur * 0.2) * sr);
        int nd = (int)(fmin(d, dur * 0.2) * sr);
        int nr = (int)(fmin(r, dur * 0.3) * sr);
        if (na < 0) na = 0; if (nd < 0) nd = 0; if (nr < 0) nr = 0;
        int ns = n - na - nd - nr; if (ns < 0) ns = 0;
        int pos = 0;
        for (i = 0; i < na && pos < n; i++, pos++) {
            double t = (double)i / (na > 1 ? na - 1 : 1) * M_PI;
            env[pos] = 0.5 * (1.0 - cos(t));
        }
        for (i = 0; i < nd && pos < n; i++, pos++) {
            double t = (double)i / (nd > 1 ? nd - 1 : 1) * M_PI;
            env[pos] = s + (1.0 - s) * 0.5 * (1.0 + cos(t));
        }
        for (i = 0; i < ns && pos < n; i++, pos++) env[pos] = s;
        for (i = 0; i < nr && pos < n; i++, pos++) {
            double t = (double)i / (nr > 1 ? nr - 1 : 1) * M_PI;
            env[pos] = s * 0.5 * (1.0 + cos(t));
        }
        while (pos < n) env[pos++] = 1.0;
        return;
    }
    // 乐器族参数表须与 app.py INST_FAMILIES 一致
    double P_a, P_tau, P_s, P_r, P_pk; int kind_decay;
    switch (family) {
        case 0:  P_a=0.003; P_tau=2.60; P_s=0.30; P_r=0.12; P_pk=0.008; kind_decay=1; break;
        case 1:  P_a=0.002; P_tau=1.10; P_s=0.20; P_r=0.15; P_pk=0.004; kind_decay=1; break;
        case 2:  P_a=0.006; P_tau=0.03; P_s=0.95; P_r=0.04; P_pk=0.0;   kind_decay=0; break;
        case 3:  P_a=0.003; P_tau=2.00; P_s=0.28; P_r=0.08; P_pk=0.006; kind_decay=1; break;
        case 4:  P_a=0.004; P_tau=1.80; P_s=0.32; P_r=0.05; P_pk=0.004; kind_decay=1; break;
        case 5:  P_a=0.035; P_tau=0.12; P_s=0.85; P_r=0.16; P_pk=0.0;   kind_decay=0; break;
        case 6:  P_a=0.050; P_tau=0.15; P_s=0.85; P_r=0.20; P_pk=0.0;   kind_decay=0; break;
        case 7:  P_a=0.020; P_tau=0.10; P_s=0.88; P_r=0.08; P_pk=0.0;   kind_decay=0; break;
        case 8:  P_a=0.020; P_tau=0.10; P_s=0.88; P_r=0.07; P_pk=0.0;   kind_decay=0; break;
        case 9:  P_a=0.025; P_tau=0.10; P_s=0.88; P_r=0.09; P_pk=0.0;   kind_decay=0; break;
        case 10: P_a=0.008; P_tau=0.12; P_s=0.80; P_r=0.08; P_pk=0.0;   kind_decay=0; break;
        case 11: P_a=0.090; P_tau=0.20; P_s=0.85; P_r=0.30; P_pk=0.0;   kind_decay=0; break;
        case 12: P_a=0.010; P_tau=1.50; P_s=0.25; P_r=0.20; P_pk=0.0;   kind_decay=1; break;
        case 13: P_a=0.004; P_tau=1.80; P_s=0.28; P_r=0.10; P_pk=0.004; kind_decay=1; break;
        case 14: P_a=0.002; P_tau=0.80; P_s=0.22; P_r=0.10; P_pk=0.003; kind_decay=1; break;
        default: P_a=0.005; P_tau=1.20; P_s=0.22; P_r=0.12; P_pk=0.0;   kind_decay=1; break;
    }
    if (family < 0) family = 0; if (family > 15) family = 15;
    double v = vel / 127.0; if (v < 0.0) v = 0.0; if (v > 1.0) v = 1.0;
    double a = legato ? fmin(P_a, 0.004) : P_a;
    int na = (int)(fmin(a, dur * 0.5) * sr);
    if (na < 0) na = 0; if (na > n - 1) na = n > 0 ? n - 1 : 0;
    int nr = (int)(fmin(P_r, dur * 0.35) * sr);
    if (nr < 0) nr = 0; if (nr > n - 1) nr = n > 0 ? n - 1 : 0;

    if (kind_decay) {
        double tau = P_tau * (0.70 + 0.60 * v);
        if (pitch_valid && P_pk != 0.0) {
            double f = 1.0 + (60.0 - pitch) * P_pk;
            if (f < 0.5) f = 0.5; if (f > 1.6) f = 1.6;
            tau *= f;
        }
        double inv = -1.0 / (sr * (tau > 1e-3 ? tau : 1e-3));
        for (i = 0; i < n; i++) {
            double e = i - na; if (e < 0) e = 0;
            double val = exp(e * inv) * (1.0 - P_s) + P_s;
            if (i < na) val *= 0.5 * (1.0 - cos(M_PI * (double)i / (na > 1 ? na - 1 : 1)));
            env[i] = val;
        }
    } else {
        double s = P_s * (0.82 + 0.18 * v);
        int nd = (int)(fmin(P_tau, dur * 0.4) * sr);
        if (nd < 0) nd = 0; if (nd > n - na) nd = n - na > 0 ? n - na : 0;
        for (i = 0; i < n; i++) env[i] = s;
        for (i = 0; i < na && i < n; i++)
            env[i] = 0.5 * (1.0 - cos(M_PI * (double)i / (na > 1 ? na - 1 : 1)));
        for (i = 0; i < nd; i++) {
            double t = (double)i / (nd > 1 ? nd - 1 : 1) * M_PI;
            env[na + i] = s + (1.0 - s) * 0.5 * (1.0 + cos(t));
        }
    }
    if (nr > 0) {
        for (i = 0; i < nr; i++) {
            double t = (double)i / (nr > 1 ? nr - 1 : 1) * M_PI;
            env[n - nr + i] *= 0.5 * (1.0 + cos(t));
        }
    }
}

// 主合成：out[n] = waveform * env * amp
// wtype: 0=sine 1=triangle 2=square 3=saw
// freq: double[n]（有弯音）；const_f: 常数频率（无弯音）
int synth_c(float *out, int n, int wtype, int bl, int vt, double sr,
            const double *freq, double const_f, int has_const,
            double start_phase, double vel, int has_family, int family,
            int pitch_valid, double pitch, int legato,
            double amp_scalar, const float *amp_arr, double freq_median,
            double *end_phase_out) {
    if (n <= 0) { *end_phase_out = start_phase; return 0; }
    // 线程局部复用缓冲：避免每个音符 malloc/free 几 MB 造成大量缺页（实测占 synth 70%+ 时间）。
    // 超过 4M 样本（约 90 秒的单音）不缓存，避免长音符把常驻内存拉高。
    static __thread double *g_env = 0; static __thread size_t g_env_cap = 0;
    static __thread double *g_ph = 0; static __thread size_t g_ph_cap = 0;
    int use_cache = ((size_t)n <= (size_t)4 * 1024 * 1024);
    double *env, *ph64;
    if (use_cache) {
        if ((size_t)n > g_env_cap) {
            size_t nc = (size_t)n + (size_t)n / 4 + 1024;
            double *p = (double *)realloc(g_env, nc * sizeof(double));
            if (!p) return -1;
            g_env = p; g_env_cap = nc;
        }
        if ((size_t)n > g_ph_cap) {
            size_t nc = (size_t)n + (size_t)n / 4 + 1024;
            double *p = (double *)realloc(g_ph, nc * sizeof(double));
            if (!p) return -1;
            g_ph = p; g_ph_cap = nc;
        }
        env = g_env; ph64 = g_ph;
    } else {
        env = (double *)malloc(sizeof(double) * (size_t)n);
        ph64 = (double *)malloc(sizeof(double) * (size_t)n);
        if (!env || !ph64) { free(env); free(ph64); return -1; }
    }
    const double TWO_PI = 2.0 * M_PI;
    double step = TWO_PI / sr;
    double sum = 0.0;
    int i;
    double dconst = step * const_f;
    if (has_const) {
        for (i = 0; i < n; i++) ph64[i] = start_phase + (double)(i + 1) * dconst;
    } else {
        for (i = 0; i < n; i++) {
            sum += freq[i];
            ph64[i] = start_phase + step * sum;
        }
    }
    double last = fmod(ph64[n - 1], TWO_PI);
    if (last < 0) last += TWO_PI;
    *end_phase_out = last;
    double dur = n / sr;
    make_env(env, n, sr, dur, vel, has_family, family, pitch_valid, pitch, legato);

    double v = vel / 127.0; if (v < 0) v = 0; if (v > 1) v = 1;
    float k2 = (float)(0.32 * v * v), k3 = (float)(0.06 * v * v);

    if (wtype == 0) {
        fill_sine(out, n, ph64, vt, env, amp_arr, amp_scalar, k2, k3);
        if (!use_cache) { free(env); free(ph64); }
        return 0;
    }

    float dt_const = (float)(const_f / sr);
    float lp_a = 0.0f, lp_b = 0.0f, lp_y = 0.0f;
    if (vt) {
        double f0 = has_const ? const_f : freq_median;
        double fc = f0 * (3.0 + 14.0 * v);
        if (fc < 20.0) fc = 20.0;
        if (fc > sr * 0.45) fc = sr * 0.45;
        double a = exp(-TWO_PI * fc / sr);
        lp_a = (float)a;
        lp_b = (float)(1.0 - a);
    }
    const float inv2pi = (float)(1.0 / TWO_PI);

    if (has_const) {
        float dt = bl ? dt_const : 0.0f;
        for (i = 0; i < n; i++) {
            float phase = (float)ph64[i];
            float p01 = phase * inv2pi;
            p01 -= floorf(p01);
            float w;
            if (wtype == 1) {
                float tt = p01 + 0.75f;
                tt -= floorf(tt);
                w = 4.0f * fabsf(tt - 0.5f) - 1.0f;
            } else {
                w = bleed_wave((char)wtype, p01, dt, bl);
            }
            if (vt) { lp_y = lp_b * w + lp_a * lp_y; w = lp_y; }
            float val = w * (float)env[i];
            if (amp_arr) val *= amp_arr[i];
            else val *= (float)amp_scalar;
            out[i] = val;
        }
        if (!use_cache) { free(env); free(ph64); }
        return 0;
    }
    for (i = 0; i < n; i++) {
        float phase = (float)ph64[i];
        float p01 = phase * inv2pi;
        p01 -= floorf(p01);
        float w;
        if (wtype == 1) {
            float tt = p01 + 0.75f;
            tt -= floorf(tt);
            w = 4.0f * fabsf(tt - 0.5f) - 1.0f;
        } else {
            float dt = 0.0f;
            if (bl) {
                float f32 = (float)freq[i];
                dt = clampf(f32 / (float)sr, 1e-6f, 0.5f);
            }
            w = bleed_wave((char)wtype, p01, dt, bl);
        }
        if (vt) { lp_y = lp_b * w + lp_a * lp_y; w = lp_y; }
        float val = w * (float)env[i];
        if (amp_arr) val *= amp_arr[i];
        else val *= (float)amp_scalar;
        out[i] = val;
    }
    if (!use_cache) { free(env); free(ph64); }
    return 0;
}

// 混音：wave 加到 audio 缓冲
void mix_note(float *audio, int stereo, long long N, long long s0,
              const float *w, long long len, float gl, float gr,
              const float *pan, int pan_arr) {
    long long i;
    if (s0 >= N) return;
    if (s0 + len > N) len = N - s0;
    if (!stereo) {
        float *dst = audio + s0;
        for (i = 0; i < len; i++) dst[i] += w[i];
        return;
    }
    float *dst = audio + 2 * s0;
    if (pan_arr) {
        for (i = 0; i < len; i++) {
            float p = pan[i];
            float l = sqrtf((1.0f - p) * 0.5f);
            float r = sqrtf((1.0f + p) * 0.5f);
            dst[2 * i] += w[i] * l;
            dst[2 * i + 1] += w[i] * r;
        }
    } else {
        for (i = 0; i < len; i++) {
            dst[2 * i] += w[i] * gl;
            dst[2 * i + 1] += w[i] * gr;
        }
    }
}

// Schroeder 混响（与原 _reverb_wet + apply_reverb 等价）：原地加湿声
int reverb_c(float *audio, long long n, int stereo, double sr, double wet) {
    if (n <= 0) return 0;
    double dry_peak = 0.0;
    long long i;
    long long total = n * (stereo ? 2 : 1);
    for (i = 0; i < total; i++) {
        float v = audio[i]; if (v < 0) v = -v;
        if (v > dry_peak) dry_peak = v;
    }
    float *w = (float *)malloc(sizeof(float) * (size_t)n);
    if (!w) return -1;
    double t = sr / 44100.0;
    int cD[4], aD[2];
    double cG[4] = {0.84, 0.83, 0.82, 0.81};
    int raw_c[4] = {1557, 1617, 1491, 1422};
    int raw_a[2] = {556, 1051};
    int k, D;
    float *cbuf[4] = {0}, *xb[2] = {0}, *yb[2] = {0};
    int cidx[4] = {0}, xidx[2] = {0}, yidx[2] = {0};
    for (k = 0; k < 4; k++) {
        D = (int)(raw_c[k] * t); if (D < 1) D = 1; cD[k] = D;
        cbuf[k] = (float *)calloc((size_t)D, sizeof(float));
        if (!cbuf[k]) { for (int j = 0; j < k; j++) free(cbuf[j]); free(w); return -1; }
    }
    for (k = 0; k < 2; k++) {
        D = (int)(raw_a[k] * t); if (D < 1) D = 1; aD[k] = D;
        xb[k] = (float *)calloc((size_t)D, sizeof(float));
        yb[k] = (float *)calloc((size_t)D, sizeof(float));
        if (!xb[k] || !yb[k]) {
            for (int j = 0; j < 4; j++) free(cbuf[j]);
            for (int j = 0; j <= k; j++) { free(xb[j]); free(yb[j]); }
            free(w); return -1;
        }
    }
    for (i = 0; i < n; i++) {
        float mono;
        if (stereo) {
            mono = (audio[2 * i] + audio[2 * i + 1]) * 0.5f;
        } else mono = audio[i];
        float y = 0.0f;
        for (k = 0; k < 4; k++) {
            float *b = cbuf[k]; int idx = cidx[k];
            float v = mono + (float)cG[k] * b[idx];
            b[idx] = v;
            idx++; if (idx >= cD[k]) idx = 0; cidx[k] = idx;
            y += v;
        }
        y *= 0.25f;
        for (k = 0; k < 2; k++) {
            float *xbk = xb[k], *ybk = yb[k];
            int idx = xidx[k];
            float vin = -0.5f * y + xbk[idx] + 0.5f * ybk[idx];
            xbk[idx] = y;
            ybk[idx] = vin;
            idx++; if (idx >= aD[k]) idx = 0;
            xidx[k] = idx; yidx[k] = idx;
            y = vin;
        }
        w[i] = y;
    }
    for (k = 0; k < 4; k++) free(cbuf[k]);
    for (k = 0; k < 2; k++) { free(xb[k]); free(yb[k]); }
    // 一阶低通 6500 Hz（float64 状态，写回 float32）
    double fc = 6500.0;
    if (fc < 20.0) fc = 20.0;
    if (fc > sr * 0.45) fc = sr * 0.45;
    double a = exp(-2.0 * M_PI * fc / sr);
    double b = 1.0 - a, z = 0.0;
    double peak = 0.0;
    for (i = 0; i < n; i++) {
        z = b * (double)w[i] + a * z;
        w[i] = (float)z;
        float av = w[i] < 0 ? -w[i] : w[i];
        if (av > peak) peak = av;
    }
    if (peak < 1e-9) { free(w); return 0; }
    double scale = (dry_peak * 0.5 / peak) * wet;
    for (i = 0; i < n; i++) w[i] = (float)((double)w[i] * scale);
    if (stereo) {
        const int sh = 23;
        for (i = 0; i < n; i++) {
            audio[2 * i] += w[i];
            if (i + sh < n) audio[2 * (i + sh) + 1] += w[i];
        }
    } else {
        for (i = 0; i < n; i++) audio[i] += w[i];
    }
    free(w);
    return 0;
}
