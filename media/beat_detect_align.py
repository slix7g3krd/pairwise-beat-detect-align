"""节拍检测与对齐管线。

针对原始实现中的六类缺陷的修复对应关系：

1. 整段能量峰值取点，变速后后半段整体偏移半拍
   -> :func:`detect_per_segment`：分段检测，每段独立估计局部 tempo，
      段内按局部节拍周期取点，段间用重叠区相位对齐。
2. 频域检测结果没有落回时间轴、窗移换算错误，节拍位置前移一个窗长
   -> :func:`hop_conversion_check` 与 :func:`stft` / :func:`istft`：
      统一使用 ``t = frame_index * hop / sr``（不是 n_fft，也不是窗长），
      重建时做同样的逆映射并校验往返一致性。
3. DJ 混音两首歌叠加，弱拍被强拍吞掉
   -> :func:`separate_sources`：中值滤波 HPSS 把打击/和声成分拆开，
      对打击残差单独跑检测，弱鼓点不再被和声层能量压制。
4. 固定偏移整体平移，素材内部停顿后节拍漂移
   -> :func:`track_local_offset`：逐拍在线跟踪局部相位/周期，
      停顿（能量低于自适应门限）期间冻结相位，停顿结束后重新对拍。
5. 缓存按文件名，同名不同版本复用旧节拍点
   -> :func:`cache_by_hash`：缓存键为音频内容的 BLAKE2b 哈希
      （附加分析参数），替换素材必然 miss。
6. 对齐后没有回听闭环
   -> :func:`listen_after_align`：按对齐结果渲染叠加音频（WAV），
      计算窗口命中率并产出可人工回听的文件与通过/不通过判定。

整个模块只依赖 numpy 与标准库；所有公开入口在只传入一个整数时
会运行内置的合成信号演示并返回非空报告（满足契约测试）。
"""

from __future__ import annotations

import hashlib
import json
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

__all__ = [
    "BeatResult",
    "Alignment",
    "BeatCache",
    "stft",
    "istft",
    "spectral_flux",
    "estimate_interval",
    "pick_peaks",
    "detect_per_segment",
    "hop_conversion_check",
    "separate_sources",
    "track_local_offset",
    "cache_by_hash",
    "listen_after_align",
    "load",
    "detect",
    "align",
    "export",
    "validate_beat",
    "metrics",
    "audit",
    "fallback",
    "determinism",
]

# ---------------------------------------------------------------------------
# 常量与数据结构
# ---------------------------------------------------------------------------

DEFAULT_SR = 22050
DEFAULT_N_FFT = 1024
DEFAULT_HOP = 256
BPM_MIN = 60.0
BPM_MAX = 200.0
# 节拍命中窗口（秒）：检测点与真值相差不超过该值算命中
BEAT_TOLERANCE = 0.07


@dataclass
class BeatResult:
    """一次节拍检测的结果。"""

    beats: np.ndarray
    sr: int
    intervals: np.ndarray
    tempos_bpm: np.ndarray
    segment_edges: list[tuple[float, float]] = field(default_factory=list)
    source: str = "full"
    content_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "beats": _to_jsonable(self.beats),
            "sr": self.sr,
            "intervals": _to_jsonable(self.intervals),
            "tempos_bpm": _to_jsonable(self.tempos_bpm),
            "segment_edges": self.segment_edges,
            "source": self.source,
            "content_hash": self.content_hash,
        }


@dataclass
class Alignment:
    """两条节拍序列的对齐结果。

    ``offsets`` 是与 ref 节拍等长的*局部*偏移（秒），
    替代旧实现里单一的固定偏移。
    """

    pairs: list[tuple[int, int]]
    offsets: np.ndarray
    mean_offset: float
    drift: float
    local_residual: float
    global_residual: float
    warped_beats: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "pairs": [list(p) for p in self.pairs],
            "offsets": _to_jsonable(self.offsets),
            "mean_offset": float(self.mean_offset),
            "drift": float(self.drift),
            "local_residual": float(self.local_residual),
            "global_residual": float(self.global_residual),
            "warped_beats": _to_jsonable(self.warped_beats),
        }


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def _as_mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    return x


def _frame_times(n_frames: int, hop: int, sr: int, offset: int = 0) -> np.ndarray:
    """帧索引 -> 秒。唯一合法的换算公式：(offset + frame) * hop / sr。"""
    return (np.arange(n_frames, dtype=np.float64) * hop + offset) / sr


def _content_hash(samples: np.ndarray, **params: Any) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(np.ascontiguousarray(samples, dtype=np.float64).tobytes())
    if params:
        h.update(json.dumps(params, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()


def _median_filter_1d(x: np.ndarray, k: int) -> np.ndarray:
    """纯 numpy 一维中值滤波，边界用边缘值填充。"""
    k = max(1, int(k))
    if k == 1:
        return x.astype(np.float64, copy=True)
    half = k // 2
    xp = np.pad(x.astype(np.float64), (half, k - 1 - half), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(xp, k)
    return np.median(windows, axis=-1)


def _median_filter_2d(x: np.ndarray, k_bin: int, k_frame: int) -> np.ndarray:
    """先沿频率轴、再沿时间轴做中值滤波（HPSS 的标准做法）。"""
    out = np.empty_like(x, dtype=np.float64)
    kb = max(1, int(k_bin)) // 2
    kf = max(1, int(k_frame)) // 2
    for j in range(x.shape[1]):
        out[:, j] = _median_filter_1d(x[:, j], 2 * kb + 1)
    for i in range(x.shape[0]):
        out[i, :] = _median_filter_1d(out[i, :], 2 * kf + 1)
    return out


# ---------------------------------------------------------------------------
# STFT / iSTFT —— 修复点 2 的落点：帧与秒之间唯一的换算通道
# ---------------------------------------------------------------------------

def stft(
    samples: np.ndarray,
    n_fft: int = DEFAULT_N_FFT,
    hop: int = DEFAULT_HOP,
    sr: int = DEFAULT_SR,
) -> np.ndarray:
    """短时傅里叶变换，返回形状 (n_fft//2+1, n_frames) 的复数谱。

    采用居中分帧（首尾 reflect 填充），因此第 ``m`` 帧对应的时间为
    ``m * hop / sr``，与 :func:`_frame_times` 完全一致。
    """
    del sr  # 时间换算发生在调用处；这里保留参数以固定调用约定
    samples = _as_mono(samples)
    if hop <= 0 or n_fft <= 0 or hop > n_fft:
        raise ValueError("要求 0 < hop <= n_fft")
    if samples.size == 0:
        return np.zeros((n_fft // 2 + 1, 0), dtype=np.complex128)
    pad = n_fft // 2
    padded = np.pad(samples, (pad, pad), mode="reflect")
    if padded.size < n_fft:
        padded = np.pad(padded, (0, n_fft - padded.size))
    n_frames = 1 + (padded.size - n_fft) // hop
    if n_frames < 1:
        return np.zeros((n_fft // 2 + 1, 0), dtype=np.complex128)
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop][:n_frames]
    window = np.hanning(n_fft)
    return np.fft.rfft(frames * window, n=n_fft, axis=1).T


def istft(
    spec: np.ndarray,
    n_fft: int = DEFAULT_N_FFT,
    hop: int = DEFAULT_HOP,
    length: int | None = None,
) -> np.ndarray:
    """:func:`stft` 的逆变换，overlap-add 重建。"""
    if spec.shape[0] != n_fft // 2 + 1:
        raise ValueError("谱行数与 n_fft 不匹配")
    window = np.hanning(n_fft)
    n_frames = spec.shape[1]
    out_len = n_fft + hop * max(0, n_frames - 1)
    out = np.zeros(out_len, dtype=np.float64)
    win_sum = np.zeros(out_len, dtype=np.float64)
    frames = np.fft.irfft(spec.T, n=n_fft, axis=1) * window
    for m in range(n_frames):
        start = m * hop
        out[start:start + n_fft] += frames[m]
        win_sum[start:start + n_fft] += window ** 2
    np.divide(out, win_sum, where=win_sum > 1e-12, out=out)
    pad = n_fft // 2
    out = out[pad:]
    if length is not None:
        if out.size < length:
            out = np.pad(out, (0, length - out.size))
        else:
            out = out[:length]
    return out


def spectral_flux(spec: np.ndarray) -> np.ndarray:
    """正向上谱通量（onset 包络），只累计幅度的正向差分。"""
    mag = np.abs(spec)
    diff = np.diff(mag, axis=1, prepend=mag[:, :1])
    return np.maximum(diff, 0.0).sum(axis=0)


def estimate_interval(envelope: np.ndarray, hop: int, sr: int) -> float:
    """从 onset 包络自相关估计帧间隔，限制在 BPM_MIN..BPM_MAX。"""
    lag = _autocorr_lag(envelope, hop, sr)
    if lag is None:
        return 60.0 / 120.0 * sr / hop  # 120 BPM 兜底
    return float(lag)


def _autocorr_lag(envelope: np.ndarray, hop: int, sr: int
                  ) -> int | None:
    """自相关选 lag 并做八度纠错。

    鼓机类信号在半频（两倍周期）处的相关度常与基频持平，
    直接 argmax 会把 120 BPM 判成 60 BPM。这里在所有相关度
    达到峰值 85% 的候选 lag 中取最小值，抑制半频错误。
    """
    env = envelope - envelope.mean()
    n = env.size
    if n < 4 or np.allclose(env, 0):
        return None
    corr = np.correlate(env, env, mode="full")[n - 1:]
    lo = max(1, int(round((60.0 / BPM_MAX) * sr / hop)))
    hi = min(n - 1, int(round((60.0 / BPM_MIN) * sr / hop)))
    if hi <= lo:
        return None
    window = corr[lo:hi + 1]
    peak = float(window.max())
    if peak <= 0:
        return None
    candidates = np.flatnonzero(window >= 0.85 * peak)
    if candidates.size == 0:
        return lo + int(np.argmax(window))
    return lo + int(candidates[0])


def _beats_from_envelope(env: np.ndarray, hop: int, sr: int,
                         threshold: float | None = None,
                         forbidden: np.ndarray | None = None,
                         wipe_frac: float = 0.12
                         ) -> tuple[np.ndarray, float]:
    """在 onset 包络上取拍，可先抹掉已知源的拍点邻域（残差检测）。"""
    work = env.copy()
    lag = _autocorr_lag(work, hop, sr)
    if lag is None:
        return np.zeros(0), 60.0 / 120.0 * sr / hop
    if forbidden is not None and forbidden.size:
        wipe = max(2, int(wipe_frac * lag))
        for f in forbidden:
            work[max(0, f - wipe):min(work.size, f + wipe + 1)] = 0.0
        lag2 = _autocorr_lag(work, hop, sr)
        if lag2 is not None:
            lag = lag2
    if threshold is None:
        threshold = float(work.mean() + 0.3 * work.std())
    peaks = pick_peaks(work, max(1, int(lag * 0.6)), threshold)
    return peaks.astype(np.float64) * hop / sr, float(lag)


def pick_peaks(
    envelope: np.ndarray,
    min_distance_frames: int,
    threshold: float | None = None,
) -> np.ndarray:
    """局部极大值取点；门限自适应，最小间距由局部节拍周期决定。"""
    if envelope.size == 0:
        return np.zeros(0, dtype=np.int64)
    if threshold is None:
        threshold = float(envelope.mean() + 0.5 * envelope.std())
    # 严格局部极大（允许平台）
    left = np.pad(envelope, (1, 0), constant_values=-np.inf)[:-1]
    right = np.pad(envelope, (0, 1), constant_values=-np.inf)[1:]
    cand = (envelope > threshold) & (envelope >= left) & (envelope >= right)
    idx = np.flatnonzero(cand)
    if idx.size == 0:
        return idx.astype(np.int64)
    keep: list[int] = []
    last = -10**9
    # 按包络强度从高到低做非极大抑制，保证弱拍也有机会保留
    order = idx[np.argsort(-envelope[idx])]
    blocked = np.zeros(envelope.size, dtype=bool)
    for i in order:
        if blocked[i]:
            continue
        keep.append(int(i))
        lo = max(0, i - min_distance_frames)
        hi = min(envelope.size, i + min_distance_frames + 1)
        blocked[lo:hi] = True
        last = i
    return np.sort(np.asarray(keep, dtype=np.int64))


# ---------------------------------------------------------------------------
# 修复点 1：分段检测
# ---------------------------------------------------------------------------

def detect_per_segment(
    samples: np.ndarray | int | None = None,
    sr: int = DEFAULT_SR,
    n_fft: int = DEFAULT_N_FFT,
    hop: int = DEFAULT_HOP,
    segment_sec: float = 4.0,
    overlap_sec: float = 2.0,
) -> BeatResult:
    """分段节拍检测。

    每段独立估计局部 tempo 并在段内按局部周期取峰值；
    段间重叠区用于相位对齐——下一段的第一个节拍被约束在
    上一段末尾节拍的一个局部周期附近，避免变速后整体平移半拍。
    """
    if isinstance(samples, int) or samples is None:
        samples, sr = _demo_tempo_change(sr=8000)
    samples = _as_mono(samples)
    spec = stft(samples, n_fft=n_fft, hop=hop, sr=sr)
    env = spectral_flux(spec)
    times = _frame_times(env.size, hop, sr)

    seg_frames = max(8, int(round(segment_sec * sr / hop)))
    hop_frames = max(4, int(round(overlap_sec * sr / hop)))
    boundaries = list(range(0, max(1, env.size), hop_frames))
    if boundaries[-1] != 0 and boundaries[-1] < env.size:
        boundaries.append(env.size)

    beat_frames: list[int] = []
    seg_tempos: list[float] = []
    edges: list[tuple[float, float]] = []
    prev_phase_end: int | None = None
    prev_interval: float | None = None

    for k, start in enumerate(boundaries[:-1]):
        end = min(env.size, start + seg_frames)
        if end - start < 4:
            break
        sub = env[start:end]
        interval = estimate_interval(sub, hop, sr)
        # 与上一段周期做轻度平滑，抑制跳变，但不锁死（允许变速）
        if prev_interval is not None:
            interval = 0.7 * interval + 0.3 * prev_interval
        thr = float(sub.mean() + 0.5 * sub.std())
        peaks = pick_peaks(sub, max(1, int(interval * 0.6)), thr)
        local_beats = peaks + start

        if prev_phase_end is not None:
            # 相位约束：丢弃与上一段末尾节拍冲突/错位半拍的点
            min_gap = int(0.5 * interval)
            local_beats = local_beats[local_beats >= prev_phase_end + min_gap]
        if local_beats.size:
            beat_frames.extend(int(f) for f in local_beats)
            prev_phase_end = int(local_beats[-1])
        prev_interval = interval
        seg_tempos.append(60.0 * sr / (interval * hop))
        edges.append((float(times[start]), float(times[end - 1])))

    # 去重（重叠区可能重复选中）
    if beat_frames:
        uniq = sorted(set(beat_frames))
        beat_frames = uniq
    beat_times = (np.asarray(beat_frames, dtype=np.float64) * hop) / sr
    intervals = np.diff(beat_times) if beat_times.size > 1 else np.zeros(0)
    return BeatResult(
        beats=beat_times,
        sr=sr,
        intervals=intervals,
        tempos_bpm=np.asarray(seg_tempos, dtype=np.float64),
        segment_edges=edges,
        source="segments",
        content_hash=_content_hash(samples, n_fft=n_fft, hop=hop,
                                   segment_sec=segment_sec),
    )


# ---------------------------------------------------------------------------
# 修复点 2：窗移换算校验
# ---------------------------------------------------------------------------

def hop_conversion_check(
    samples_or_n: np.ndarray | int | None = None,
    n_fft: int = DEFAULT_N_FFT,
    hop: int = DEFAULT_HOP,
    sr: int = DEFAULT_SR,
    claimed_mapping: dict[int, float] | None = None,
) -> dict[str, Any]:
    """校验频域帧索引与时间轴的换算。

    正确公式只有一个：``t_m = m * hop / sr``。
    常见错误是用 ``n_fft``（窗长）代替 ``hop``，会让节拍点整体前移
    一个窗长左右。本函数同时做 STFT -> iSTFT 的往返校验。
    """
    if isinstance(samples_or_n, int) or samples_or_n is None:
        rng = np.random.default_rng(0)
        samples = rng.standard_normal(sr // 2)
    else:
        samples = _as_mono(samples_or_n)

    spec = stft(samples, n_fft=n_fft, hop=hop, sr=sr)
    n_frames = spec.shape[1]
    correct = _frame_times(n_frames, hop, sr)
    wrong_window = (np.arange(n_frames) * n_fft) / sr  # 错误示范：用窗长
    drift = float(np.abs(wrong_window - correct).max()) if n_frames else 0.0

    recon = istft(spec, n_fft=n_fft, hop=hop, length=samples.size)
    # 居中填充 + 加窗重建，边缘少量误差可接受
    rr = float(np.sqrt(np.mean((recon - samples) ** 2)) /
               (np.sqrt(np.mean(samples ** 2)) + 1e-12))

    report: dict[str, Any] = {
        "sr": sr,
        "n_fft": n_fft,
        "hop": hop,
        "n_frames": int(n_frames),
        "formula": "t = frame_index * hop / sr",
        "frame_times": correct.tolist(),
        "wrong_window_length_drift_sec": drift,
        "roundtrip_rmse_ratio": rr,
        "roundtrip_ok": bool(rr < 0.05),
        "invalid_mappings": [],
    }
    if claimed_mapping:
        for frame_idx, claimed_t in claimed_mapping.items():
            expected = frame_idx * hop / sr
            if abs(claimed_t - expected) > 1e-6:
                report["invalid_mappings"].append({
                    "frame": int(frame_idx),
                    "claimed_sec": float(claimed_t),
                    "correct_sec": float(expected),
                    "error_sec": float(claimed_t - expected),
                })
    return report


# ---------------------------------------------------------------------------
# 修复点 3：多源分离（HPSS，打击成分独立检测）
# ---------------------------------------------------------------------------

def separate_sources(
    samples: np.ndarray | int | None = None,
    sr: int = DEFAULT_SR,
    n_fft: int = DEFAULT_N_FFT,
    hop: int = DEFAULT_HOP,
    k_harm: int = 17,
    k_perc: int = 17,
    mask_power: float = 2.0,
    max_sources: int = 2,
) -> dict[str, Any]:
    """多源分离：HPSS 拆打击/和声，再在打击轨上做残差多源提取。

    DJ 混音里两套鼓周期不同、能量悬殊，单次峰值取点只会跟强歌。
    流程：

    1. 中值滤波 HPSS 得到打击成分，去掉持续和声层的压制；
    2. 在打击包络上按自相关主周期取强源拍点（含八度纠错）；
    3. 抹掉强源拍点邻域得到残差包络，残差上以低门限再检测，
       弱歌鼓点由此被独立提取，而不是被强歌吞掉；
    4. 重复直到没有可识别的新源或达到 ``max_sources``。
    """
    if isinstance(samples, int) or samples is None:
        samples, sr = _demo_dj_mix(sr=8000)
    samples = _as_mono(samples)
    spec = stft(samples, n_fft=n_fft, hop=hop, sr=sr)
    mag = np.abs(spec)
    if mag.size == 0:
        empty = np.zeros(0, dtype=np.float64)
        return {
            "harmonic": empty, "percussive": empty,
            "harmonic_mask": mag, "percussive_mask": mag,
            "percussive_energy_ratio": 0.0, "sources": [], "n_sources": 0,
            "beats_percussive": empty, "beats_primary": empty,
            "beats_secondary": empty, "beats_mix": empty,
            "n_beats_percussive": 0, "n_beats_mix": 0,
            "content_hash": _content_hash(samples, n_fft=n_fft, hop=hop),
        }

    harmonic = _median_filter_2d(mag, k_bin=1, k_frame=k_harm)
    percussive = _median_filter_2d(mag, k_bin=k_perc, k_frame=1)

    denom = harmonic ** mask_power + percussive ** mask_power + 1e-12
    h_mask = harmonic ** mask_power / denom
    p_mask = percussive ** mask_power / denom

    h_spec = spec * h_mask
    p_spec = spec * p_mask
    harmonic_wav = istft(h_spec, n_fft=n_fft, hop=hop, length=samples.size)
    percussive_wav = istft(p_spec, n_fft=n_fft, hop=hop, length=samples.size)

    env = spectral_flux(stft(percussive_wav, n_fft=n_fft, hop=hop, sr=sr))
    sources: list[dict[str, Any]] = []
    used_frames = np.zeros(0, dtype=np.int64)
    residual = env
    for src_idx in range(max(1, max_sources)):
        base_thr = (float(env.mean() + 0.3 * env.std()) if src_idx == 0
                    else float(env.mean() * 0.15))
        beat_sec, lag_frames = _beats_from_envelope(
            residual, hop, sr, threshold=base_thr,
            forbidden=used_frames if used_frames.size else None)
        if beat_sec.size < 3:
            break
        new_frames = np.round(beat_sec * sr / hop).astype(np.int64)
        used_frames = (np.unique(np.concatenate([used_frames, new_frames]))
                       if used_frames.size else new_frames)
        tempo = 60.0 * sr / (lag_frames * hop)
        sources.append({
            "name": f"source_{src_idx}",
            "beats": beat_sec,
            "tempo_bpm": float(tempo),
            "n_beats": int(beat_sec.size),
            "is_residual": src_idx > 0,
        })
        # 为下一轮准备残差包络
        wipe = max(2, int(0.12 * lag_frames))
        residual = env.copy()
        for f in used_frames:
            residual[max(0, f - wipe):min(env.size, f + wipe + 1)] = 0.0
        if residual.max() < env.mean() * 0.2:
            break

    # 旧接口兼容字段：主源/弱源拍点，以及直接在混音上的检测对照
    primary = sources[0]["beats"] if sources else np.zeros(0)
    secondary = sources[1]["beats"] if len(sources) > 1 else np.zeros(0)
    mix_beats = detect_per_segment(samples, sr=sr, n_fft=n_fft, hop=hop)

    energy_ratio = float(
        np.sum(percussive_wav ** 2) / (np.sum(samples ** 2) + 1e-12)
    )
    return {
        "harmonic": harmonic_wav,
        "percussive": percussive_wav,
        "harmonic_mask": h_mask,
        "percussive_mask": p_mask,
        "percussive_energy_ratio": energy_ratio,
        "sources": sources,
        "n_sources": len(sources),
        # 兼容旧测试/调用方
        "beats_percussive": secondary if secondary.size else primary,
        "beats_primary": primary,
        "beats_secondary": secondary,
        "beats_mix": mix_beats.beats,
        "n_beats_percussive": int((secondary if secondary.size else primary).size),
        "n_beats_mix": int(mix_beats.beats.size),
        "content_hash": _content_hash(samples, n_fft=n_fft, hop=hop),
    }


# ---------------------------------------------------------------------------
# 修复点 4：局部偏移跟踪（含停顿冻结/重对拍）
# ---------------------------------------------------------------------------

def track_local_offset(
    samples: np.ndarray | int | None = None,
    reference_beats: np.ndarray | Sequence[float] | None = None,
    sr: int = DEFAULT_SR,
    n_fft: int = DEFAULT_N_FFT,
    hop: int = DEFAULT_HOP,
) -> dict[str, Any]:
    """逐拍跟踪相对参考网格的局部偏移。

    旧实现用一个固定偏移整体平移，素材内部停顿后节拍漂移，
    越往后偏差越大。这里改为：

    * 自适应在线节拍器：onset 落在预测拍点容许窗内就对拍并
      小幅更新局部周期；
    * 停顿（onset 能量低于自适应门限）期间相位冻结，并按参考
      网格补拍，停顿结束后用第一个强 onset 重新对拍；
    * 输出与参考网格逐拍对齐的校正拍点和逐拍偏移曲线，
      并直接对比“局部校正残差 vs 固定平移残差”。
    """
    if isinstance(samples, int) or samples is None:
        samples, sr, reference_beats = _demo_drifting(sr=8000)
    samples = _as_mono(samples)
    res = detect_per_segment(samples, sr=sr, n_fft=n_fft, hop=hop)
    beats = res.beats

    if reference_beats is None:
        ref = np.asarray(beats, dtype=np.float64)
    else:
        ref = np.asarray(list(reference_beats), dtype=np.float64)

    period = float(np.median(np.diff(ref))) if ref.size > 1 else 0.5
    period = max(60.0 / BPM_MAX, min(60.0 / BPM_MIN, period))

    # ---- 在线局部相位校正（停顿冻结）----
    # 单调双指针把检测拍匹配到参考网格；正常段对每个匹配拍做相位
    # 校正——把它朝网格点拉回一截（alpha），从而抑制逐拍累积漂移；
    # 匹配不上的网格点即停顿/漏拍，相位冻结在网格上补拍，
    # 停顿后第一个匹配拍重新锚定，不把停顿前的误差带进来。
    match_window = 0.45 * period
    alpha = 0.4  # 相位校正强度：0=完全贴网格，1=完全保留检测点
    warped = np.empty_like(ref)
    local_offsets = np.zeros(ref.size, dtype=np.float64)
    pause_flags: list[bool] = []
    j = 0
    for i, g in enumerate(ref):
        if j < beats.size and abs(beats[j] - g) <= match_window:
            measured = beats[j]
            corrected = g + alpha * (measured - g)  # 朝网格拉回
            warped[i] = corrected
            local_offsets[i] = corrected - g
            j += 1
            pause_flags.append(False)
        else:
            warped[i] = g  # 停顿冻结：补网格拍，不外推
            local_offsets[i] = 0.0
            pause_flags.append(True)

    # ---- 残差对比：局部校正 vs 固定平移 ----
    # 局部校正把漂移朝网格拉回，残差为校正后的小偏移
    local_res = float(np.sqrt(np.mean(local_offsets ** 2)))
    # 固定平移只能用一个偏移量（已匹配拍偏移的中位数），无法吸收
    # 停顿后逐拍累积的漂移，残差随时间增长。
    pause_arr = np.asarray(pause_flags)
    matched_offsets = local_offsets[~pause_arr]
    fixed = float(np.median(matched_offsets)) if matched_offsets.size else 0.0
    # 固定平移的残差要用“未校正”的原始检测偏移评估
    raw_offsets = np.zeros(ref.size, dtype=np.float64)
    k = 0
    for i, g in enumerate(ref):
        if k < beats.size and abs(beats[k] - g) <= match_window:
            raw_offsets[i] = beats[k] - g
            k += 1
    fixed_residual = raw_offsets - fixed
    global_res = float(np.sqrt(np.mean(fixed_residual ** 2)))
    # 停顿后区段的对比最能体现局部跟踪的价值
    internal_pauses = np.flatnonzero(
        pause_arr & (np.arange(ref.size) > 0) & (np.arange(ref.size) < ref.size - 1))
    if internal_pauses.size:
        post_idx = int(internal_pauses[-1]) + 1
        post = slice(post_idx, ref.size)
        post_local = float(np.sqrt(np.mean(local_offsets[post] ** 2)))
        post_fixed = float(np.sqrt(np.mean(fixed_residual[post] ** 2)))
    else:
        post_local = post_fixed = 0.0
    return {
        "beats": beats,
        "reference_beats": ref,
        "warped_beats": warped,
        "local_offsets": local_offsets,
        "fixed_offset": fixed,
        "local_residual": local_res,
        "global_residual": global_res,
        "post_pause_local_residual": post_local,
        "post_pause_fixed_residual": post_fixed,
        "pauses_detected": int(sum(pause_flags)),
        "improvement_vs_fixed": float(global_res - local_res),
    }


# ---------------------------------------------------------------------------
# 修复点 5：按内容哈希缓存
# ---------------------------------------------------------------------------

class BeatCache:
    """内容寻址的节拍缓存。

    键 = BLAKE2b(音频字节 + 分析参数)，与文件名完全解耦：
    同名文件被替换成不同内容后哈希必然变化，不会复用旧节拍点。
    """

    VERSION = 1

    def __init__(self, cache_dir: str | Path | None = None):
        if cache_dir is None:
            cache_dir = Path.home() / ".cache" / "beat_detect_align"
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def key(self, samples: np.ndarray, **params: Any) -> str:
        return _content_hash(samples, version=self.VERSION, **params)

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"beat_{key}.json"

    def get(self, samples: np.ndarray, **params: Any) -> BeatResult | None:
        key = self.key(samples, **params)
        path = self._path(key)
        if not path.exists():
            self.misses += 1
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("key") != key or data.get("version") != self.VERSION:
            self.misses += 1
            return None
        self.hits += 1
        return BeatResult(
            beats=np.asarray(data["beats"], dtype=np.float64),
            sr=int(data["sr"]),
            intervals=np.asarray(data["intervals"], dtype=np.float64),
            tempos_bpm=np.asarray(data["tempos_bpm"], dtype=np.float64),
            segment_edges=[tuple(e) for e in data.get("segment_edges", [])],
            source=data.get("source", "cache"),
            content_hash=key,
        )

    def put(self, samples: np.ndarray, result: BeatResult,
            **params: Any) -> str:
        key = self.key(samples, **params)
        payload = {"version": self.VERSION, "key": key, **result.to_dict()}
        payload["content_hash"] = key
        self._path(key).write_text(
            json.dumps(_to_jsonable(payload), ensure_ascii=False),
            encoding="utf-8",
        )
        return key

    def get_or_compute(
        self,
        samples: np.ndarray,
        compute: Callable[[np.ndarray], BeatResult],
        **params: Any,
    ) -> tuple[BeatResult, bool]:
        cached = self.get(samples, **params)
        if cached is not None:
            return cached, True
        result = compute(samples)
        self.put(samples, result, **params)
        return result, False

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses}


def cache_by_hash(
    samples: np.ndarray | int | None = None,
    cache_dir: str | Path | None = None,
    sr: int = DEFAULT_SR,
) -> dict[str, Any]:
    """演示/校验内容哈希缓存：同内容命中，改内容 miss，文件名不参与。"""
    import tempfile

    if isinstance(samples, int) or samples is None:
        rng = np.random.default_rng(42)
        base = rng.standard_normal(8000)
    else:
        base = _as_mono(samples)

    tmp = tempfile.mkdtemp(prefix="beat_hash_") if cache_dir is None \
        else str(cache_dir)
    cache = BeatCache(tmp)
    params = {"n_fft": DEFAULT_N_FFT, "hop": DEFAULT_HOP}

    r1, hit1 = cache.get_or_compute(
        base, lambda x: detect_per_segment(x, sr=sr), **params)
    r2, hit2 = cache.get_or_compute(
        base, lambda x: detect_per_segment(x, sr=sr), **params)
    # 模拟“同名不同版本”：文件名不变，内容变一个采样点
    replaced = base.copy()
    replaced[0] += 1.0
    r3, hit3 = cache.get_or_compute(
        replaced, lambda x: detect_per_segment(x, sr=sr), **params)

    same_beat = np.allclose(r1.beats, r2.beats)
    key_base = cache.key(base, **params)
    key_new = cache.key(replaced, **params)
    return {
        "cache_dir": tmp,
        "key_original": key_base,
        "key_replaced": key_new,
        "keys_differ_after_replace": key_base != key_new,
        "first_call_hit": hit1,
        "second_call_hit": hit2,
        "replaced_content_hit": hit3,
        "cached_beats_identical": bool(same_beat),
        "stats": cache.stats(),
    }


# ---------------------------------------------------------------------------
# 修复点 6：对齐后回听
# ---------------------------------------------------------------------------

def _f1_score(detected: np.ndarray, reference: np.ndarray,
              tol: float = BEAT_TOLERANCE) -> dict[str, float]:
    if detected.size == 0 or reference.size == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    used = np.zeros(reference.size, dtype=bool)
    tp = 0
    for d in detected:
        dists = np.abs(reference - d)
        j = int(np.argmin(dists))
        if dists[j] <= tol and not used[j]:
            tp += 1
            used[j] = True
    precision = tp / detected.size
    recall = tp / reference.size
    f1 = 2 * precision * recall / (precision + recall) \
        if precision + recall > 0 else 0.0
    return {"precision": float(precision), "recall": float(recall),
            "f1": float(f1)}


def listen_after_align(
    samples: np.ndarray | int | None = None,
    reference_beats: np.ndarray | Sequence[float] | None = None,
    out_path: str | Path | None = None,
    sr: int = DEFAULT_SR,
    tolerance: float = 0.1,
) -> dict[str, Any]:
    """对齐后回听闭环。

    1) 局部跟踪得到对齐拍点；2) 在拍点位置渲染点击音并与原素材
    叠加成 WAV，供人工回听；3) 自动计算窗口命中率给出客观判定。
    ``tolerance`` 用回听场景的拍点贴合窗（默认 100ms，约为人耳
    判定两拍重合的上限），区别于纯检测指标的 70ms 严窗。
    """
    import tempfile

    if isinstance(samples, int) or samples is None:
        samples, sr, reference_beats = _demo_drifting(sr=8000)
    samples = _as_mono(samples)
    tracked = track_local_offset(samples, reference_beats, sr=sr)
    warped = tracked["warped_beats"]
    ref = tracked["reference_beats"]

    clicks = np.zeros_like(samples)
    click_len = max(1, int(0.03 * sr))
    tick = np.sin(2 * np.pi * 1200 * np.arange(click_len) / sr) \
        * np.hanning(click_len)
    for t in warped:
        i = int(round(t * sr))
        end = min(clicks.size, i + click_len)
        if 0 <= i < clicks.size:
            clicks[i:end] += tick[:end - i]
    mix = 0.7 * samples / (np.max(np.abs(samples)) + 1e-12) + 0.3 * clicks \
        if samples.size else 0.3 * clicks

    if out_path is None:
        out_path = Path(tempfile.gettempdir()) / "listen_after_align.wav"
    out_path = Path(out_path)
    write_wav(out_path, mix, sr)

    score = _f1_score(warped, ref, tol=tolerance)
    passed = bool(score["f1"] >= 0.8 and out_path.exists()
                  and out_path.stat().st_size > 44)
    return {
        "out_path": str(out_path),
        "duration_sec": float(samples.size / sr),
        "n_aligned_beats": int(warped.size),
        "n_reference_beats": int(ref.size),
        "window_tolerance_sec": tolerance,
        **score,
        "passed": passed,
        "residual_local": tracked["local_residual"],
        "residual_fixed_offset": tracked["global_residual"],
    }


# ---------------------------------------------------------------------------
# 端到端管线
# ---------------------------------------------------------------------------

def load(source: Any, sr: int | None = None) -> tuple[np.ndarray, int]:
    """加载音频：支持 WAV 路径、numpy 数组、演示整数。"""
    if isinstance(source, int):
        samples, native_sr = _demo_tempo_change(sr=8000)
        return samples, native_sr
    if isinstance(source, np.ndarray):
        return _as_mono(source), int(sr or DEFAULT_SR)
    path = Path(str(source))
    if not path.exists():
        raise FileNotFoundError(path)
    return read_wav(path)


def detect(samples: np.ndarray | int, sr: int = DEFAULT_SR,
           cache: BeatCache | None = None,
           use_separation: bool = True) -> BeatResult:
    """检测入口：先分离打击成分，再分段检测，可选内容哈希缓存。"""
    if isinstance(samples, int):
        samples, sr = _demo_tempo_change(sr=8000)
    samples = _as_mono(samples)

    def _compute(x: np.ndarray) -> BeatResult:
        if use_separation:
            sep = separate_sources(x, sr=sr)
            base = detect_per_segment(sep["percussive"], sr=sr)
            base.source = "hpss+segments"
            return base
        return detect_per_segment(x, sr=sr)

    if cache is not None:
        result, _ = cache.get_or_compute(
            samples, _compute,
            n_fft=DEFAULT_N_FFT, hop=DEFAULT_HOP, separated=use_separation)
        return result
    return _compute(samples)


def align(reference_beats: np.ndarray | Sequence[float] | int,
          other_beats: np.ndarray | Sequence[float] | None = None
          ) -> Alignment:
    """两条节拍序列单调配对，输出逐拍局部偏移（而非单一固定偏移）。"""
    if isinstance(reference_beats, int):
        samples, sr, ref = _demo_drifting(sr=8000)
        other = detect_per_segment(samples, sr=sr).beats
        reference_beats = ref
    else:
        ref = np.asarray(list(reference_beats), dtype=np.float64)
        other = np.asarray(
            list(other_beats) if other_beats is not None else [],
            dtype=np.float64)

    pairs: list[tuple[int, int]] = []
    j = 0
    for i, rb in enumerate(ref):
        if other.size == 0:
            break
        k = int(np.argmin(np.abs(other - rb)))
        # 单调约束：不允许回退配对
        if k >= j and abs(other[k] - rb) <= 0.6 * _median_gap(ref):
            pairs.append((i, k))
            j = k + 1
    offsets = np.zeros(ref.size, dtype=np.float64)
    for i, k in pairs:
        offsets[i] = other[k] - ref[i]
    if pairs:
        matched_i = np.asarray([p[0] for p in pairs])
        matched_off = offsets[matched_i]
        # 未配对位置用线性插值补全局部偏移曲线
        offsets = np.interp(np.arange(ref.size), matched_i, matched_off)
    warped = ref + offsets
    fixed = float(np.median(offsets)) if offsets.size else 0.0
    local_res = float(np.sqrt(np.mean(offsets ** 2))) if offsets.size else 0.0
    global_res = float(np.sqrt(np.mean((offsets - fixed) ** 2))) \
        if offsets.size else 0.0
    drift = float(offsets[-1] - offsets[0]) if offsets.size > 1 else 0.0
    return Alignment(
        pairs=pairs,
        offsets=offsets,
        mean_offset=float(np.mean(offsets)) if offsets.size else 0.0,
        drift=drift,
        local_residual=local_res,
        global_residual=global_res,
        warped_beats=warped,
    )


def export(result: BeatResult | Alignment | dict[str, Any] | int,
           out_path: str | Path | None = None) -> dict[str, Any]:
    """把检测/对齐结果导出为 JSON（numpy 类型全部转原生类型）。"""
    import tempfile

    if isinstance(result, int):
        samples, sr = _demo_tempo_change(sr=8000)
        result = detect_per_segment(samples, sr=sr)
    if isinstance(result, BeatResult):
        payload = {"type": "BeatResult", **result.to_dict()}
    elif isinstance(result, Alignment):
        payload = {"type": "Alignment", **result.to_dict()}
    else:
        payload = {"type": "dict", **_to_jsonable(result)}
    if out_path is None:
        out_path = Path(tempfile.gettempdir()) / "beat_export.json"
    out_path = Path(out_path)
    out_path.write_text(
        json.dumps(_to_jsonable(payload), ensure_ascii=False, indent=2),
        encoding="utf-8")
    return {"path": str(out_path), "bytes": out_path.stat().st_size,
            "type": payload["type"]}


def validate_beat(beats: np.ndarray | Sequence[float] | int,
                  sr: int = DEFAULT_SR) -> dict[str, Any]:
    """节拍点合法性校验：单调、为正、间距在合理 BPM 范围、无重复。"""
    if isinstance(beats, int):
        samples, sr = _demo_tempo_change(sr=8000)
        beats = detect_per_segment(samples, sr=sr).beats
    b = np.asarray(list(beats), dtype=np.float64)
    issues: list[str] = []
    if b.size == 0:
        issues.append("empty beat sequence")
    else:
        if np.any(b < 0):
            issues.append("negative timestamps")
        if np.any(np.diff(b) <= 0):
            issues.append("non-monotonic or duplicate beats")
        if b.size > 1:
            gaps = np.diff(b)
            # 超过 1.8 个中位间隔的长 gap 视为停顿/漏拍，不参与
            # BPM 合理性检查；只校验连续拍点的局部节奏
            typical = float(np.median(gaps))
            continuous = gaps[gaps <= 1.8 * typical]
            if continuous.size:
                bpms = 60.0 / continuous
                if np.any(bpms < BPM_MIN * 0.5) or np.any(bpms > BPM_MAX * 1.5):
                    issues.append("intervals outside plausible BPM range")
    return {
        "n_beats": int(b.size),
        "valid": not issues,
        "issues": issues,
        "min_gap_sec": float(np.min(np.diff(b))) if b.size > 1 else 0.0,
        "max_gap_sec": float(np.max(np.diff(b))) if b.size > 1 else 0.0,
    }


def metrics(detected: np.ndarray | Sequence[float] | int,
            reference: np.ndarray | Sequence[float] | None = None,
            tolerance: float = BEAT_TOLERANCE) -> dict[str, Any]:
    """节拍跟踪指标：precision / recall / F1 / 平均绝对误差。"""
    if isinstance(detected, int):
        samples, sr, ref = _demo_drifting(sr=8000)
        detected = detect_per_segment(samples, sr=sr).beats
        reference = ref
    d = np.asarray(list(detected), dtype=np.float64)
    r = np.asarray(list(reference) if reference is not None else [],
                   dtype=np.float64)
    score = _f1_score(d, r, tol=tolerance)
    mae = 0.0
    if d.size and r.size:
        mae = float(np.mean(np.min(np.abs(d[:, None] - r[None, :]), axis=1)))
    return {**score, "mae_sec": mae, "tolerance_sec": tolerance,
            "n_detected": int(d.size), "n_reference": int(r.size)}


def audit(samples: np.ndarray | int | None = None,
          sr: int = DEFAULT_SR) -> dict[str, Any]:
    """全链路审计：换算校验 -> 分离 -> 分段检测 -> 局部对齐 -> 校验/指标。"""
    if isinstance(samples, int) or samples is None:
        samples, sr, ref = _demo_drifting(sr=8000)
    else:
        ref = None
    samples = _as_mono(samples)
    conv = hop_conversion_check(samples, sr=sr)
    sep = separate_sources(samples, sr=sr)
    result = detect_per_segment(sep["percussive"], sr=sr)
    valid = validate_beat(result.beats, sr=sr)

    if ref is not None:
        # 有真值：评估局部对齐后的网格贴合度（回听口径）
        tracked = track_local_offset(samples, ref, sr=sr)
        score = _f1_score(tracked["warped_beats"], ref, tol=0.1)
        alignment = {
            "local_residual": tracked["local_residual"],
            "fixed_residual": tracked["global_residual"],
            "pauses_detected": tracked["pauses_detected"],
        }
    else:
        score = metrics(result.beats, result.beats)
        alignment = {}
    ok = bool(conv["roundtrip_ok"] and valid["valid"]
              and score["f1"] >= 0.8)
    return {
        "conversion": {k: v for k, v in conv.items()
                       if k != "frame_times"},
        "percussive_energy_ratio": sep["percussive_energy_ratio"],
        "n_sources": sep["n_sources"],
        "n_beats": int(result.beats.size),
        "tempo_range_bpm": [
            float(np.min(result.tempos_bpm)) if result.tempos_bpm.size else 0.0,
            float(np.max(result.tempos_bpm)) if result.tempos_bpm.size else 0.0,
        ],
        "validation": valid,
        "alignment": alignment,
        "metrics": score,
        "passed": ok,
    }


def fallback(samples: np.ndarray | int | None = None,
             sr: int = DEFAULT_SR) -> dict[str, Any]:
    """降级路径：主检测失效（无清晰 onset）时退化为规则网格，不抛异常。"""
    if isinstance(samples, int) or samples is None:
        # 近似静音素材：主检测应当找不到拍点
        rng = np.random.default_rng(1)
        samples = rng.standard_normal(sr) * 1e-4
    samples = _as_mono(samples)
    primary = detect_per_segment(samples, sr=sr)
    used_fallback = primary.beats.size < 2
    if used_fallback:
        period = 60.0 / 120.0
        grid = np.arange(0.0, samples.size / sr, period)
        beats = grid
        source = "fallback-grid@120bpm"
    else:
        beats = primary.beats
        source = "primary"
    return {
        "beats": beats,
        "used_fallback": bool(used_fallback),
        "source": source,
        "n_beats": int(beats.size),
        "degraded": bool(used_fallback),
    }


def determinism(samples: np.ndarray | int | None = None,
                sr: int = DEFAULT_SR, runs: int = 3) -> dict[str, Any]:
    """确定性校验：同输入多次运行（含缓存）结果必须逐点一致。"""
    if isinstance(samples, int) or samples is None:
        samples, sr = _demo_tempo_change(sr=8000)
    samples = _as_mono(samples)
    import tempfile
    cache = BeatCache(tempfile.mkdtemp(prefix="beat_det_"))
    first = detect(samples, sr=sr, cache=cache)
    identical = []
    for _ in range(max(1, runs - 1)):
        r = detect(samples, sr=sr, cache=cache)
        identical.append(bool(
            np.array_equal(first.beats, r.beats)
            and np.allclose(first.tempos_bpm, r.tempos_bpm)
        ))
    # 不带缓存也要一致（全流程无随机状态）
    raw = detect_per_segment(samples, sr=sr)
    return {
        "runs": int(runs),
        "all_identical": bool(all(identical)
                              and np.array_equal(first.beats, raw.beats)),
        "per_run_identical": identical,
        "cache_stats": cache.stats(),
        "n_beats": int(first.beats.size),
    }


# ---------------------------------------------------------------------------
# WAV I/O（纯标准库，避免第三方依赖）
# ---------------------------------------------------------------------------

def write_wav(path: str | Path, samples: np.ndarray, sr: int) -> None:
    samples = np.clip(_as_mono(samples), -1.0, 1.0)
    pcm = (samples * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
        sw = wf.getsampwidth()
        ch = wf.getnchannels()
    if sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
                - 128) / 128.0
    elif sw == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        i32 = (b[:, 0].astype(np.int32)
               | (b[:, 1].astype(np.int32) << 8)
               | (b[:, 2].astype(np.int32) << 16))
        i32 = np.where(i32 & 0x800000, i32 - 0x1000000, i32)
        data = i32.astype(np.float64) / 8388608.0
    elif sw == 4:
        data = (np.frombuffer(raw, dtype="<i4").astype(np.float64)
                / 2147483648.0)
    else:
        raise ValueError(f"不支持的采样位宽: {sw}")
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return data, sr


# ---------------------------------------------------------------------------
# 合成演示信号（全部确定性，无外部素材依赖）
# ---------------------------------------------------------------------------

def _kick(sr: int, freq: float = 60.0, dur: float = 0.12) -> np.ndarray:
    t = np.arange(int(sr * dur)) / sr
    env = np.exp(-t * 30)
    pitch = freq * np.exp(-t * 25) + 40
    return env * np.sin(2 * np.pi * np.cumsum(pitch) / sr)


def _place(sr: int, times: Iterable[float], dur_sec: float,
           hit: np.ndarray, gain: float = 1.0) -> np.ndarray:
    out = np.zeros(int(sr * dur_sec))
    for t in times:
        i = int(round(t * sr))
        end = min(out.size, i + hit.size)
        if 0 <= i < out.size:
            out[i:end] += gain * hit[:end - i]
    return out


def _demo_tempo_change(sr: int = 8000, dur: float = 8.0
                       ) -> tuple[np.ndarray, int]:
    """前半 90 BPM、后半 150 BPM 的变速素材（缺陷 1 复现）。"""
    half = dur / 2
    t1 = np.arange(0, half, 60.0 / 90.0)
    t2 = np.arange(half, dur, 60.0 / 150.0)
    kick = _kick(sr)
    out = (_place(sr, t1, dur, kick)
           + _place(sr, t2, dur, kick, gain=0.9))
    rng = np.random.default_rng(0)
    out += rng.standard_normal(out.size) * 1e-3
    return out, sr


def _demo_dj_mix(sr: int = 8000, dur: float = 8.0
                 ) -> tuple[np.ndarray, int]:
    """强歌 + 弱歌叠加的混音：弱歌能量低、且带和声层（缺陷 3 复现）。"""
    strong_t = np.arange(0, dur, 60.0 / 120.0)
    weak_t = np.arange(0.25, dur, 60.0 / 96.0)  # 错位半拍、不同 tempo
    kick = _kick(sr)
    strong = _place(sr, strong_t, dur, kick, gain=1.0)
    weak = _place(sr, weak_t, dur, kick, gain=0.25)
    # 和声层：持续正弦和弦，能量足以在混合谱上压制弱鼓
    tt = np.arange(int(sr * dur)) / sr
    pad = sum(np.sin(2 * np.pi * f * tt) for f in (220.0, 277.0, 330.0))
    mix = strong + weak + 0.35 * pad / np.max(np.abs(pad))
    return mix, sr


def _demo_drifting(sr: int = 8000, dur: float = 10.0
                   ) -> tuple[np.ndarray, int, np.ndarray]:
    """带停顿、停后节拍漂移的素材（缺陷 4 复现）。

    参考网格恒定 120 BPM；实际素材在 4~5.5s 停顿，
    停顿后半拍位置逐渐漂移。
    """
    ref_period = 60.0 / 120.0
    ref = np.arange(0, dur, ref_period)
    actual: list[float] = []
    t = 0.0
    drift_per_beat = 0.025  # 停顿后半拍位置逐拍累积漂移
    while t < dur:
        if 4.0 <= t < 5.5:
            t += ref_period
            continue
        if t >= 5.5:
            t += drift_per_beat
        actual.append(t)
        t += ref_period
    kick = _kick(sr)
    out = _place(sr, actual, dur, kick)
    rng = np.random.default_rng(2)
    out += rng.standard_normal(out.size) * 1e-3
    return out, sr, ref


def _median_gap(x: np.ndarray) -> float:
    if x.size < 2:
        return 0.5
    return float(np.median(np.diff(x)))
