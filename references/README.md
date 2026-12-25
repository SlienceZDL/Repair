# 实验参考文件

本目录收录 `VeriCCL实验-2` 的六份参考文件。正式选优只读取 A100 表的 `VeriCCL algbw` 列。其余五份文件用于核对输出格式和图面。

| 参考内容 | 文件 | 用途 |
|---|---|---|
| A100 带宽 | [A100-Algbw.md](A100-Algbw.md) | AG、AR 各含 2×8 和 4×8 两组，每组 6 个 size，共 24 个参考值，单位 GB/s |
| 修复前后带宽 | [修复前后algbw.csv](修复/修复前后algbw.csv) | 仅保留原表的 2×8 数据，AG 和 AR 各 6 行，用于对照五列表头、字节单位、排列和收益倍数 |
| 2×8 AllGather | [CSV](热图/2x8-AG.csv) · [PDF](热图/2x8-AG.pdf) | 对照 AG 的 17 列数据、左右面板、时间轴和色标 |
| 2×8 AllReduce | [CSV](热图/2x8-AR.csv) · [PDF](热图/2x8-AR.pdf) | 对照 AR 的 17 列数据、左右面板、时间轴和色标 |

两份历史热图来自 V100 的 256 MiB 实验。每份 CSV 有 80 条有向链路，每条 240 个时间桶。新实验在 A100 上使用各组带宽实验正式计时的 **64 MiB** XML 对，链路行数、时长和色标由新数据决定。正式结果写入 `$BASE/runs/<会话名>/`，与本目录分开。

## 核对文件和复画

在仓库根目录执行。Linux 可用 `(cd references && sha256sum -c SHA256SUMS)`。macOS 可用 `(cd references && shasum -a 256 -c SHA256SUMS)`。清单核对仓库中各文件的字节内容，包括原有的换行符和尾空格。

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

## NICusage 备用实验包

[本分支的运行指南](../docs/nic.md) 使用两个独立包，与原六份参考文件分开校验。下载分支后在本目录运行 `sha256sum -c NIC-SHA256SUMS`。

- [nicusage.zip](nicusage.zip) 包含 72 份原始 XML 和 `catalog.json`，逐份保存原始路径、SHA-256、配方标识和 644 对结构比较结果。
- [nicusage-sizes.tar.xz](nicusage-sizes.tar.xz) 按组和 MiB 数分为 24 个目录，含 432 份头部已适配的 XML 和 `manifest.csv`。目录例子为 `ag-2x8-64/vericcl-ag-2x8-5.xml`。

在开发机可用 [NICusage 固定版本](https://github.com/SlienceZDL/NICusage/tree/e9b9785a09060e0abf8d19de02fb63d72bb70c7b) 复核原件。下列命令仅供开发机在 Repair 仓库根目录复现打包，不需要在目标机运行。第二条从本分支已核验的原件包生成分尺寸文件。不同压缩库产生的容器字节可能不同，可逐项比较解压内容。

```bash
python3.12 -m repair.nic_catalog --pack ../NICusage --output ../nic-source-check.zip
python3.12 -m repair.nic_catalog --bundle ../nic-sizes-check.tar.xz
```
