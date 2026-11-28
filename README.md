# pairwise-pinball-flipper

## 领域

游戏、图形与多媒体

## 主题

弹珠台的挡板扫掠与多球生命周期

## 说明

挡板连续扫掠、球池代际引用、模式表装载屏障。

初始状态下 `game/pinball.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
