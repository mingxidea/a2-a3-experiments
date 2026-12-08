# A3 在 0.015 和 0.020 bpp 预算下的真实接收图

下图使用同一张 Kodak01 原照与固定的十种目标风格。20 张风格图均来自先前的接收端归档，每张 PNG 的 SHA-256 已与冻结的八档逐图表核对。A5 对这些既有像素做评价。并排比较时以实际传输流字节数计费，图像展示文件的大小不参与 bpp 计算。

## 低于 0.015 bpp 的实测结果

已逐个读取 R015 档 240 个风格预装码流（24 源 × 10 风格）及对应的 240 个首次使用码流。预装包有 10 个 735 字节、80 个 736 字节、150 个 737 字节。分母为 393,216 个原图像素，因此实测区间为 **0.01495361–0.01499430 bpp**，均值 **0.01498583 bpp**，全部严格低于 0.015。首次使用需发送风格包，实测平均 0.10561693 bpp。独立标称目标的判断依据是冻结的 1,920 行清单，其八档最低目标为 0.015。本次核对的 Kodak24 十风格归档没有 0.010 或 0.005 的独立目标档。

[逐包字节和 SHA-256](r015_actual_streams.csv) · [20 张展示图的原始像素 SHA-256、两种 bpp 与归档路径](images.csv) · [同源常规编解码器对照](../kodak24-pareto-8rate/kodim01_at_0015.png)

![Kodak01 原照](kodim01.png)

### R015 · 十种风格

![Kodak01，R015，十种风格](R015.jpg)

### R020 · 十种风格

![Kodak01，R020，十种风格](R020.jpg)

### 原尺寸 PNG

| 目标风格 | R015，预装实测 bpp | R020，预装实测 bpp |
|---|---:|---:|
| Vector | [0.01499430](R015/Vector.png) | [0.01999919](R020/Vector.png) |
| Pop Art | [0.01499430](R015/Pop_Art.png) | [0.01999919](R020/Pop_Art.png) |
| LEGO | [0.01499430](R015/LEGO.png) | [0.01999919](R020/LEGO.png) |
| Line | [0.01499430](R015/Line.png) | [0.01999919](R020/Line.png) |
| Poly | [0.01499430](R015/Poly.png) | [0.01999919](R020/Poly.png) |
| Origami | [0.01499430](R015/Origami.png) | [0.01999919](R020/Origami.png) |
| Oil Painting | [0.01499430](R015/Oil_Painting.png) | [0.01999919](R020/Oil_Painting.png) |
| 3D Chibi | [0.01499430](R015/3D_Chibi.png) | [0.01999919](R020/3D_Chibi.png) |
| Rick Morty | [0.01499430](R015/Rick_Morty.png) | [0.01999919](R020/Rick_Morty.png) |
| Ghibli | [0.01499430](R015/Ghibli.png) | [0.01999919](R020/Ghibli.png) |

[原实验新增四档完整图包（包含 R015 的 24 源 × 10 风格）](https://github.com/mingxidea/a2-a3-experiments/releases/download/kodak24-a3r3-20261205/Kodak24-A3R3-lowrate.zip) · [原四档实验入口（含 R020）](../../A3/kodak24-new10/README.md)
