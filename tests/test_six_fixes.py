"""六个原始缺陷的回归测试。

每个测试对应一条用户报告的故障模式，断言修复后的可观测行为，
而不是函数签名是否存在。全部使用模块内置的确定性合成信号，
不依赖外部素材或第三方库。
"""

import numpy as np
import pytest

import media.beat_detect_align as mod


# ---- 缺陷 1：整段能量峰值取点，变速后后半段偏移半拍 ----
def test_segmented_detection_tracks_tempo_change():
    x, sr = mod._demo_tempo_change()
    res = mod.detect_per_segment(x, sr=sr)

    # 前 90 BPM / 后 150 BPM，分段 tempo 必须体现变速，不能是单一值
    tempos = res.tempos_bpm
    assert tempos.size >= 2
    early = np.median(tempos[: max(1, tempos.size // 2)])
    late = np.median(tempos[tempos.size // 2:])
    assert late > early + 20  # BPM

    # 对真值的命中：分段检测应能对上两段各自的拍点
    truth = np.concatenate([
        np.arange(0, 4.0, 60.0 / 90.0),
        np.arange(4.0, 8.0, 60.0 / 150.0),
    ])
    score = mod._f1_score(res.beats, truth)
    assert score["f1"] >= 0.8


# ---- 缺陷 2：频点索引换算用错窗移，节拍前移一个窗长 ----
def test_hop_conversion_uses_hop_not_window_length():
    sr, n_fft, hop = 8000, 1024, 256
    x, _ = mod._demo_tempo_change(sr=sr)
    report = mod.hop_conversion_check(x, n_fft=n_fft, hop=hop, sr=sr)

    # 错误地用窗长换算会产生随帧数增长的显著漂移
    assert report["wrong_window_length_drift_sec"] > (n_fft - hop) / sr
    # 第 m 帧时间必须是 m*hop/sr
    assert report["frame_times"][3] == pytest.approx(3 * hop / sr)
    # STFT -> iSTFT 往返必须忠实重建
    assert report["roundtrip_ok"]

    # 传入一个用窗长（错误）算出的映射，必须被识别为非法
    bad = mod.hop_conversion_check(
        x, n_fft=n_fft, hop=hop, sr=sr,
        claimed_mapping={3: 3 * n_fft / sr})
    assert len(bad["invalid_mappings"]) == 1
    assert bad["invalid_mappings"][0]["error_sec"] == pytest.approx(
        3 * (n_fft - hop) / sr)


# ---- 缺陷 3：混音只跟强歌，弱歌鼓点被吞 ----
def test_separation_recovers_weak_source_beats():
    mix, sr = mod._demo_dj_mix()
    sep = mod.separate_sources(mix, sr=sr)

    # 必须分离出至少两个源，第二个来自残差检测
    assert sep["n_sources"] >= 2
    assert sep["sources"][1]["is_residual"] is True

    weak_truth = np.arange(0.25, 8.0, 60.0 / 96.0)
    strong_truth = np.arange(0.0, 8.0, 60.0 / 120.0)

    strong_score = mod._f1_score(sep["beats_primary"], strong_truth)
    weak_score = mod._f1_score(sep["beats_secondary"], weak_truth)
    single_pass = mod._f1_score(sep["beats_mix"], weak_truth)

    assert strong_score["f1"] >= 0.85
    assert weak_score["f1"] >= 0.7
    # 残差二次检测对弱歌的召回必须明显优于单遍混合检测
    assert weak_score["f1"] > single_pass["f1"] + 0.3


# ---- 缺陷 4：固定偏移整体平移，停顿后节拍漂移越往后越大 ----
def test_local_offset_tracking_beats_fixed_shift():
    x, sr, ref = mod._demo_drifting()
    tracked = mod.track_local_offset(x, ref, sr=sr)

    # 停顿必须被识别出来
    assert tracked["pauses_detected"] >= 3
    # 局部校正的整体残差小于固定平移
    assert tracked["local_residual"] < tracked["global_residual"]
    # 停顿后的优势更明显：局部跟踪抑制了累积漂移
    assert (tracked["post_pause_local_residual"]
            < tracked["post_pause_fixed_residual"])
    # 输出与参考网格等长（停顿处补了网格拍）
    assert tracked["warped_beats"].shape == ref.shape


# ---- 缺陷 5：缓存按文件名，同名不同版本复用旧节拍点 ----
def test_cache_keyed_by_content_not_filename(tmp_path):
    rng = np.random.default_rng(7)
    base = rng.standard_normal(8000)
    report = mod.cache_by_hash(base, cache_dir=tmp_path)

    # 同内容第二次命中缓存，结果逐点一致
    assert report["second_call_hit"] is True
    assert report["first_call_hit"] is False
    assert report["cached_beats_identical"] is True

    # 替换一个采样点（模拟同名文件被换成新版本）必须 miss
    assert report["replaced_content_hit"] is False
    assert report["keys_differ_after_replace"] is True

    # 缓存键与文件名无关：只由内容决定
    cache = mod.BeatCache(tmp_path)
    k1 = cache.key(base, n_fft=1024, hop=256)
    k2 = cache.key(base.copy(), n_fft=1024, hop=256)
    assert k1 == k2
    # 分析参数变化也应使键变化
    k3 = cache.key(base, n_fft=512, hop=256)
    assert k3 != k1


# ---- 缺陷 6：对齐后没有回听闭环 ----
def test_listen_after_align_produces_verifiable_artifact(tmp_path):
    x, sr, ref = mod._demo_drifting()
    out = tmp_path / "listen.wav"
    report = mod.listen_after_align(x, ref, out_path=out, sr=sr)

    # 必须产出可回听的真实 WAV（含 44 字节头 + 音频数据）
    assert out.exists()
    assert out.stat().st_size > 44
    # 客观窗口命中率达标
    assert report["passed"] is True
    assert report["f1"] >= 0.8
    # 回听报告同时给出局部与固定偏移的残差对比
    assert report["residual_local"] < report["residual_fixed_offset"]


def test_end_to_end_audit_and_determinism():
    assert mod.audit(1)["passed"] is True
    det = mod.determinism(1)
    assert det["all_identical"] is True


def test_fallback_grid_when_no_onsets():
    rng = np.random.default_rng(3)
    silence = rng.standard_normal(8000) * 1e-5
    out = mod.fallback(silence, sr=8000)
    assert out["used_fallback"] is True
    assert out["n_beats"] >= 2
