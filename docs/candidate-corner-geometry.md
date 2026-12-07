# 候选面板圆角几何

候选面板、候选格、序号徽章三层圆弧必须同心：内层半径 = 外层实际半径 − 该层到外层的垂直间距。
全部计算收在 `CandidateAppearance.cornerStyle`，宿主面板与设置预览共用这一个入口。

## 高度预算是 `height / 2`，不是 `height / (2 × 1.5287)`

`CALayer.cornerCurveExpansionFactor(.continuous) = 1.528665` 描述的是连续曲线**沿边**的肩部
扩张，不能拿去除**高度**预算。实测（8× 离屏渲染，29pt 高盒子）：

| 曲线族 | radius | 垂直跨度 | 跨度/radius | 顶边完整 |
|---|---|---|---|---|
| circular | 14 | 13.00 | 0.929 | 是 |
| continuous | 9 | 10.00 | 1.111 | 是 |
| continuous | 13 | 13.50 | 1.125 | 是 |
| continuous | 14 | 14.12 | 1.009 | 是 |
| continuous | 15 | 13.00 | 0.867 | 是（已饱和） |

连续曲线的垂直跨度约 `1.125 × radius`，远小于 1.5287 倍；且 Core Animation 自己会把半径夹到
`min(w, h) / 2`（上表 r=15、r=20 的塌陷即此），所以不存在溢出风险，无需提前用更窄的预算夹取。

## 派生必须用夹取后的面板半径

同心要求 `cell = resolvedPanel − paddingV`。若用滑杆上的原始值（如 24）去减、再各自夹取，
两次夹取的基准不同，结果必然对不上。`cornerStyle` 先夹面板、再由夹取结果派生内层，
参数名 `resolvedPanelRadius` 即为此设。

## 三层共用同一 `continuous` 基准

面板与内层必须同族。此前 glass 让面板走 `continuous = false`（预算 `h/2`）而候选格恒为
`true`（预算 `h/3.057`），同一对半径被两套预算夹取，同心关系被结构性破坏。

## 内层下限是 0，不是 2

Apple 的嵌套矩形约定是 `max(outer − inset, 0)`。此前 `innerRadiusFloor = 2` 在小半径时
把内层顶高到 2，同样破坏同心（面板 0 时内层却是 2）。

## 实测对照（paddingV=6, cellHeight=29, 面板内容高=41）

| 方案 | 面板 R | 候选 r | 同心要求 | 结果 |
|---|---|---|---|---|
| 修复前（glass） | 20 | 9 | 14 | 差 5pt，候选格角戳出面板弧外 |
| 修复后 | 20 | 14 | 14 | 同心 |
| 修复后（vibrancy） | 13 | 7 | 7 | 同心 |
