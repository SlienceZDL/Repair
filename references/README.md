# 实验参考文件

本目录收录 `VeriCCL实验-2` 的六份参考文件。配对实验读取 A100 表的 `VeriCCL algbw` 列。[单份调度实验](../docs/rail.md)读取同尺寸 SyCCL 列，NCCL 列仅作历史参考。其余五份文件用于核对输出格式和图面。另附[发送队列对比](rail-structure.csv)，含参考 XML 摘要和同切分 VeriCCL 候选的结构指标，不含新实测。

| 参考内容 | 文件 | 用途 |
|---|---|---|
| A100 带宽 | [A100-Algbw.md](A100-Algbw.md) | AG、AR 各含 2×8 和 4×8 两组，每组 6 个 size，共 24 个参考值，单位 GB/s |
| 修复前后带宽 | [修复前后algbw.csv](修复/修复前后algbw.csv) | 仅保留原表的 2×8 数据，AG 和 AR 各 6 行，用于对照五列表头、字节单位、排列和收益倍数 |
| 2×8 AllGather | [CSV](热图/2x8-AG.csv) · [PDF](热图/2x8-AG.pdf) | 对照 AG 的 17 列数据、左右面板、时间轴和色标 |
| 2×8 AllReduce | [CSV](热图/2x8-AR.csv) · [PDF](热图/2x8-AR.pdf) | 对照 AR 的 17 列数据、左右面板、时间轴和色标 |

两份历史热图来自 V100 的 256 MiB 实验。每份 CSV 有 80 条有向链路，每条 240 个时间桶。新实验在 A100 上使用各组带宽实验正式计时的 **64 MiB** XML 对，链路行数、时长和色标由新数据决定。正式结果写入 `$BASE/runs/<会话名>/`，与本目录分开。

## 核对参考文件

在仓库根目录执行。Linux 可用 `(cd references && sha256sum -c SHA256SUMS)`。macOS 可用 `(cd references && shasum -a 256 -c SHA256SUMS)`。清单核对仓库中各文件的字节内容，包括原有的换行符和尾空格。

历史 CSV 包含模型列，当时的模型完成时间和峰值还参与分箱与设色。请直接查看随附 PDF 对照排版。新绘图脚本拒绝用这种混合表生成目标机结果。仅删除四列仍会保留旧分箱。

现场按[目标机指南](../docs/nic.md)第 7 节用 `nicrun plot` 复核纯实测设备轨迹并出图。如需旧列序，可加 `--compat17`，四个模型字段留空。

## 本轮实验输入

分别校验参考文件和[新合成的修复对](../xml/pairs.csv)。在仓库根目录执行 `(cd xml && sha256sum -c SHA256SUMS)`，再按指南解包 [vericcl-pairs.zip](../xml/vericcl-pairs.zip)。同一组内的 XML 跨六档复用，所有编号从 1 开始。原有的参考表和图仅用于核对历史数据与格式。
