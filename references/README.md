# 实验参考文件

本目录保留 `VeriCCL实验-2` 中指定的六份原文件。正式选优只读取 A100 表的 `VeriCCL algbw` 列。其余五份文件用于核对输出格式和图面。

| 参考内容 | 原始文件 | 用途 |
|---|---|---|
| A100 带宽 | [A100-Algbw.md](A100-Algbw.md) | AG、AR 各含 2×8 和 4×8 两组，每组 6 个 size，共 24 个参考值，单位 GB/s |
| 修复前后带宽 | [修复前后algbw.csv](修复/修复前后algbw.csv) | 对照五列表头、字节单位、排列和收益倍数。原表包含 2×8 和 2×4，新实验使用 2×8 和 4×8 |
| 2×8 AllGather | [CSV](热图/2x8-AG.csv) · [PDF](热图/2x8-AG.pdf) | 对照 AG 的 17 列数据、左右面板、时间轴和色标 |
| 2×8 AllReduce | [CSV](热图/2x8-AR.csv) · [PDF](热图/2x8-AR.pdf) | 对照 AR 的 17 列数据、左右面板、时间轴和色标 |

两份历史热图来自 V100 的 256 MiB 实验。每份 CSV 有 80 条有向链路，每条 240 个时间桶。新实验在 A100 上使用各组带宽实验正式计时的 **64 MiB** XML 对，链路行数、时长和色标由新数据决定。正式结果写入 `$BASE/runs/<会话名>/`，与本目录分开。

## 核对文件和复画

在仓库根目录执行。Linux 可用 `(cd references && sha256sum -c SHA256SUMS)`。macOS 可用 `(cd references && shasum -a 256 -c SHA256SUMS)`。清单记录原始字节的哈希，包括原有的换行符和尾空格。

已安装绘图依赖时，在本地 Python 3.12 环境复画两张图。指定独立输出目录可防止覆盖参考 PDF。

```bash
python3.12 -m repair.plot references/热图 --output-dir results/reference-plots
```

在已部署的 gpu3 授权容器中可使用以下命令。

```bash
source /root/repair-a100/Repair/env.sh
"$PY" -m repair.targets check
"$PY" -m repair.plot references/热图 --output-dir "$BASE/reference-plots"
```

需要复刻字形时，按[绘图说明](../docs/run.md)加上 `--fonts` 和已授权的字体目录。完整选优与复测条件见[实验验收](../docs/selection.md)。
