# A6 四档实码流独立验收

24 张 Kodak 原图各有 4 个内容包，每包对应 10 个风格。96 个内容包全部通过 CRC32 和系数解码校验，每包 32,768 维 float32 向量与训练阶段保存的 reference.npy 逐字节相同。三个非文本档的 72 个包均成功从解码整数符号重新编码，得到逐字节相同的 rANS 载荷。

960 组风格传输对应 1,920 个落盘文件。预装与首次使用文件的内容区、类型与长度前缀、请求标识、码流字节数、SHA-256 和以 393,216 源像素计算的 bpp 全部与冻结清单一致。首次使用文件另含同一风格在 A2 注册表绑定的风格包，逐字节核对通过。

| 档位 | 包数 / 风格组合数 | 非零系数范围 | 预装字节范围 / 上限 | 首用字节范围 | 实测预装 bpp | 实测首用 bpp |
|---|---:|---:|---:|---:|---:|---:|
| R_text | 24 / 240 | 0 | 102–139 / 145 | 4,556–4,594 | 0.002075–0.002828 | 0.092692–0.093465 |
| R005 | 24 / 240 | 67–97 | 242–245 / 245 | 4,696–4,700 | 0.004924–0.004985 | 0.095540–0.095622 |
| R0075 | 24 / 240 | 159–203 | 365–368 / 368 | 4,819–4,823 | 0.007426–0.007487 | 0.098043–0.098124 |
| R010 | 24 / 240 | 275–327 | 488–491 / 491 | 4,942–4,946 | 0.009928–0.009989 | 0.100545–0.100627 |

单个内容包的分段字节数、CRC、整数系数和向量摘要见 [96 包清单](content_packets_96.csv)。两类外层流的实际文件路径、风格注册序号、码率、SHA-256 见 [960 组成对清单](wire_stream_pairs_960.csv)。[机器核验回执](verification.json) 同时绑定源计划、注册表和解码器的字节摘要。

## offset 勘误及收集入口

原始 prepared.json 把三个非文本档的 720 条 offset 全部写成 0。对应 72 个实际 A3R4 头中的量化符号偏移均为 −1。R_text 的 240 条 offset=0 正确。收发端按码流头解码，系数和预算验收通过。逐条映射见 [720 行勘误表](prepared_offset_corrections.csv)。

更新后的 run_ultralow.py 在新建计划时直接读取包头。收集已有冻结计划时，入口验证各包内容 SHA，解码真实 offset，在收据检查通过后一次性写入 rows.json。评分入口继续使用 rows.json。已在隔离目录以全部 960 条冻结记录核验，并在已完成的 120 行 pilot 上调用实际收集入口和历史收据校验，确认 90 个 offset 得到校正、其余字段逐值相同。独立负控提供错误的包 SHA 时，收集报错且上一个 rows.json 字节不变。

原始 pilot 表 SHA-256 为 `8f03cc8a81d5fd38c6546cf151b0fd5aab34fa0bcd4ba5432c3233d7b8bea516`。[校正后的 pilot 副本](phase0_points_corrected.csv) 同时基于实测清单补入 first_use_bytes、first_use_stream、first_use_stream_sha256；已有的 first_use_bpp 在 120 条上逐项通过实码流核对。修复已原子安装到 /root/a6 与 /root/repo/results/A6/ultralow-under-015 各自的 run_ultralow.py，每处均保留原 SHA 对应的备份。[部署与回归回执](offset_deployment.json)

## 复跑

在原 A6 Linux 环境运行。脚本通过官方扩展解码和重编码 rANS，独立解析包头、CRC 与外层 TLV，再与发布的 A3R4 接收端交叉验证。所有读取的输入均位于现有 A6 工作目录和冻结 A2 库中。

```bash
/root/miniconda3/envs/app/bin/python -B verify_wire_packets.py --output /tmp/a6-wire-verification
/root/miniconda3/envs/app/bin/python -B test_offset_fix.py ./run_ultralow.py
```

校正已有 pilot 时，向脚本提供原始 CSV、核验清单目录和新输出文件名。

```bash
python correct_pilot_metadata.py --pilot /path/to/phase0_points.csv --audit /path/to/packet-check --output /path/to/phase0_points_corrected.csv
```

