# 原生接收器风格干预

共 4 个源、4 个码率和 5 个条件，均使用油画风格码流。同一源和档位沿用相同的传输字节数。关闭适配器是接收端干预。

|指标|条件|R015→R220 平均增益|每 0.1 installed bpp 平均增益|
|---|---|---:|---:|
|psnr_db|Historical oil painting|+1.036595|+0.505666|
|psnr_db|Caption + content + style adapters|+2.721958|+1.327806|
|psnr_db|Caption + content adapter|+2.319456|+1.131452|
|psnr_db|Style prompt + content + style adapters|+1.036595|+0.505666|
|psnr_db|Style prompt + content adapter|+1.092908|+0.533137|
|ssim|Historical oil painting|+0.013986|+0.006823|
|ssim|Caption + content + style adapters|+0.063402|+0.030929|
|ssim|Caption + content adapter|+0.064684|+0.031554|
|ssim|Style prompt + content + style adapters|+0.013986|+0.006823|
|ssim|Style prompt + content adapter|+0.016008|+0.007809|

四个源先各自计算端点差和按实测码率归一化的斜率，再对源等权平均。逐源逐档差值和完整 SHA-256 记录见配套 CSV。

同一轮重跑的四格用于计算交互项。交互项等于带风格文字时启用适配器的效应，减去仅用 caption 时启用适配器的效应。
- psnr_db 的平均交互项从 R015 至 R220 变化 -0.458815。
- ssim 的平均交互项从 R015 至 R220 变化 -0.000741。
- 同轮带风格文字和适配器的重跑有 16/16 张与历史 PNG 字节一致。
