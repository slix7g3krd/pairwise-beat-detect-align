# pairwise-beat-detect-align

## 领域

游戏、图形与多媒体

## 主题

音乐节拍检测对齐

## 说明

分段检测、多源分离与局部偏移跟踪。纯 numpy + 标准库实现，无第三方音频依赖。

## 六个缺陷与修复对应

| # | 原始缺陷 | 修复入口 | 修复方式 |
|---|---------|---------|---------|
| 1 | 整段能量峰值取点，段落变速后峰值间隔不再等于节拍周期，后半段整体偏移半拍 | `detect_per_segment` | 分段（默认 4s、50% 重叠）独立估计局部 tempo，段内按局部周期取峰，段间重叠区做相位约束 |
| 2 | 频域检测没落回时间轴，频点索引换算用错窗移（用了窗长），节拍前移一个窗长 | `hop_conversion_check`、`stft`/`istft` | 唯一合法换算 `t = frame * hop / sr`；STFT↔iSTFT 往返校验；可传入声称的映射做非法值检查 |
| 3 | DJ 混音两首歌叠加，只跟到能量强的那首，弱歌鼓点被吞 | `separate_sources` | 中值滤波 HPSS 拆打击/和声 → 打击包络上自相关（含八度纠错）提强源 → 抹掉强源拍点邻域做残差二次检测提弱源 |
| 4 | 固定偏移整体平移，素材内停顿后节拍漂移，越往后偏差越大 | `track_local_offset` | 单调双指针对齐参考网格，在线相位校正（朝网格拉回）；停顿/漏拍冻结相位并补网格拍，停顿后重新锚定 |
| 5 | 缓存按文件名，同名不同版本素材复用旧节拍点 | `cache_by_hash`、`BeatCache` | 缓存键 = BLAKE2b(音频字节 + 分析参数 + 版本)，与文件名解耦；内容变一个采样点即 miss |
| 6 | 对齐后没有回听闭环 | `listen_after_align` | 对齐拍点渲染点击音与原素材叠加成 WAV，计算窗口命中率（回听口径 100ms），产出可人工回听文件与通过判定 |

## 模块结构

- `stft` / `istft` / `spectral_flux`：时频变换与 onset 包络
- `_autocorr_lag`：自相关 tempo 估计 + 八度纠错（抑制半频误判）
- `BeatResult` / `Alignment`：检测与对齐结果的数据类
- `BeatCache`：内容寻址缓存
- 端到端管线：`load` → `detect`（HPSS + 分段，可选缓存）→ `align` → `export`
- 质量保障：`validate_beat`、`metrics`、`audit`、`fallback`、`determinism`
- WAV I/O：`read_wav` / `write_wav`（标准库 `wave`）
- 内置确定性合成素材：`_demo_tempo_change`、`_demo_dj_mix`、`_demo_drifting`

所有公开入口只传一个整数时会跑内置合成演示并返回非空报告。

## 测试

```bash
python -m pytest -q
```

- `tests/test_beat_detect_align.py`：15 个入口的契约测试
- `tests/test_six_fixes.py`：六个缺陷的回归测试，断言可观测行为而非签名

期望全部通过（23 passed）。
