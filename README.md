# pairwise-beat-detect-align

## 领域

游戏、图形与多媒体

## 主题

音乐节拍检测对齐

## 说明

分段检测、多源分离与局部偏移跟踪。

初始状态下 `media/beat_detect_align.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
