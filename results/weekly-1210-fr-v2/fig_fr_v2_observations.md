# V2 开发集图示观察

在 R015，E3 与 S0、Early 的重绘风格相近；到 R220，E3 的帽子透视更接近原照，鹦鹉油画仍保留笔触，折纸图仍有清楚的折面。两档 A3R5 更贴近原照的构图和色彩，但低码率油画图的笔触较弱，部分高码率 Vector 图也保留了照片式光影。码率图显示，A3R5 的绝对 PSNR 较高，但随码率上升的幅度较小；E3 同时满足了本开发面板的风格、画质和端点增益门槛。两组 T2 曲线均来自 60 图完整冻结评分，图中取四个非文本档共 48 张；在 R220，T2 + E3 的 PSNR、DINO mix 和 LPIPS 均优于 T2 + Early。

[六列拼图](fig_fr_v2_visual_compare_kodim03_kodim23.jpg) · [码率图 PDF](fig_fr_v2_rd_comparison.pdf) · [80 张候选和基线图的输入哈希](fig_fr_v2_visual_verification.csv) · [图件和冻结评分回执](fig_fr_v2_receipt.json)

