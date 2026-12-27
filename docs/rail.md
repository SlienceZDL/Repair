# 在 A100 上检验单份 VeriCCL 调度的带宽

要在全部空闲双机组合上逐份实测两家的 XML，使用[跨节点复测指南](survey.md)。该实验独立保存结果。

**目标**　在同一算子、节点数、消息量和固定缓冲下，从本轮 VeriCCL 原生 Initial 和 Final 中寻找 in-place algbw 最高的调度。用锁定调度的独立复测中位数与[历史表](../references/A100-Algbw.md)的 SyCCL 列比较。先跑 4 MiB，再按可用窗口扩展至六档。

## 1　范围与证据

- 本轮在 node3、node4、node131、node132 完成 338 个 CPU 离线任务。采用目标拓扑的标称代价，未做异机在线校准。135 次采纳不同的修复结果，203 次保留原方案。按完整 XML 的 SHA-256 去重后共 **64 份调度和 36 个不同有向修复对**。有 6 份内容与前批相同，沿用其原编号。发布[原生 XML](../xml/vericcl-rail.zip)、[求解记录](../xml/rail-jobs.csv)和[复核明细](../xml/rail-checks.csv)。
- 单份调度实验允许 Initial 胜出，保留原方案时按 Initial 记。它不要求六档曲线递增，也不用带宽比挑选 Initial。需要报告“修复前后”或采集热图时，使用[配对实验](nic.md)，只取同次求解采纳的真实配对。两条路径的实测相互独立。
- [8 份指定的 SyCCL XML](https://github.com/SlienceZDL/test/tree/0bfd2ca3ae7a5e37e77cb30b03d6cfdf8142de66/SyCCL) 均为 AR。另用 18 份本地 SyCCL 消融 AG XML 做结构对照。20 张历史照片有 119 个可读的六档 in-place 数值，缺少逐次启动时的 XML 摘要和缓冲配置。照片编号与具体 XML 的对应关系不足以独立复核，结构比较不为某个文件归属历史带宽。验收使用原表的 24 个固定值。
- 本批完成 CPU 端的生成、验证与运行时检查。A100 的数值正确性、实际分派和带宽需在目标容器复测。历史 NCCL 列来自 out-of-place 对照，`above_table_NCCL` 仅比较表内数字。特别是 AR 4×8 自 64 MiB 起，SyCCL 列低于该对照。若要报告相对现场 NCCL 的提升，还需同环境的独立 in-place 基线。

### 历史 SyCCL 目标，单位 GB/s

| 算子与规模 | 4 MiB | 16 MiB | 64 MiB | 256 MiB | 1 GiB | 2 GiB |
|---|---:|---:|---:|---:|---:|---:|
| AG 2×8 | 37.58 | 67.43 | 89.79 | 109.85 | 124.20 | 128.86 |
| AG 4×8 | 18.49 | 42.40 | 66.18 | 75.83 | 85.70 | 89.70 |
| AR 2×8 | 16.12 | 35.55 | 47.65 | 50.35 | 51.46 | 53.92 |
| AR 4×8 | 13.77 | 23.58 | 27.46 | 29.97 | 32.81 | 33.78 |

## 2　为何调整短消息调度

固定 Simple 协议下，令 `D` 为 nccl-tests 显示的总消息字节数，`N` 为 `nchunksperloop`，`B` 为实际的 `NCCL_BUFFSIZE`。本批每步 `cnt=1`，每块 `D/N` 字节，单步 `min(D/N, B/2)`，轮数 `ceil((D/N)/(B/2))`。例如 4 MiB 输入分 32 块时每步仅 128 KiB，分 128 块则仅 32 KiB。两种缓冲都只用一轮。小消息继续增大缓冲不会合并这类传输，优先考察分块、跨机转发、队列依赖和 TB 占用。到 2 GiB、128 块时，每块 16 MiB，4 和 16 MiB 缓冲分别执行 8 和 2 轮。AG 的 D 含所有 rank 的输出，单 rank 输入为 D 除以总 rank 数。

- **AG** 沿同一 GPU 编号直接发到各远端节点，接收后在本机分发。四机从逐站转发的最长三跳降到一跳，每个原始块仍有三次跨机发送。八个 GPU 对应的有向跨机 rank 对从单向环的 32 组增至 96 组。减少串行等待的代价是更多并发连接，四条共享 bond 仍是带宽约束。保留不同本地扇出、分块和通道宽度，按数字处理等优先级分块。
- **AR** 每个块先在机内归约到对应 GPU，再跨机归约到轮换的根，最后跨机和机内分发。交错策略把相邻分块分给并行实例，并为部分机内归约另开队列。另有平铺、树形和流水实现可比较。更多通道会增加可并发工作，也可能导致单步变小、TB 增多。候选限定为 1、2、4、8 通道。
- **硬件约束** 每个 rank 在降低后的 XML 中单独计数，含发送、接收及本地工作，最大值 ≤108。合成时设 `runtime.limits.tbs_per_rank=108`，打包、准备、启动和热图重建时再次检查。旧包中 6 份 128 TB 的 XML 不进入运行列表。截断 TB 或只改 XML 头会破坏依赖。若启动仍失败，按[异常处理](nic.md)保留日志，检查实际加载版本、进程绑定、内存、网络和每个 rank 的错误。

### 调度结构对照

[比较脚本](../synthesis/rail_compare.py)仅在相同算子、规模和 N 下比较。将 AG 的输入别名换算到输出偏移，展开 `cnt`，按有向源、目的、通道记录发送偏移序列。发送重合率为两边发送四元组多重集交集的计数除以较大的总计数。队列一致率为两边偏移序列完全相同的队列数除以队列键并集的大小。先最大化发送重合率，再比较队列一致率。表中的跨机指标仅统计跨节点的队列。

| SyCCL 结构 | 最接近的 VeriCCL 编号 | N / 通道 / 单卡最大 TB（VeriCCL） | 全部发送重合率 | 跨机队列一致率 |
|---|---|---|---:|---:|
| AG 2×8，icu1-i4 | ag-2x8-7 | 64 / 4 / 64 | 100% | 100% |
| AG 4×8，icu1-i4 | ag-4x8-33 | 128 / 4 / 80 | 100% | 100% |
| AR 2×8，rail-icu2-i4 | ar-2x8-69 | 128 / 8 / 72 | 87.08% | 100% |
| AR 4×8，rail-icu1-i1 | ar-4x8-50 | 32 / 2 / 22 | 92.74% | 100% |
| AR 4×8，rail-icu1-i2 | ar-4x8-55 | 64 / 4 / 44 | 92.74% | 100% |

[全部 26 份对照](../references/rail-structure.csv)中有 10 份 AG 对照的全部发送队列一致。8 份 AR 参考中，只有表中 3 份同时满足通道、TB、六档 float32 整除约束。其余包含 3、6、9 或 12 通道，其中 2 份超过 108 TB，另有 N=192 的布局无法整除这些消息的 float32 元素数，条件有重叠。三份 AR 的机内归约和分发顺序仍有差异。发送队列相同只覆盖相应的发送次序，其他依赖、归约次序、TB 排布和硬件性能分别验证。生成器不读取 SyCCL XML，以上分析在合成结束后进行。

## 3　更新容器并试跑

只在获授权的现有容器操作，容器外只做低权限只读检查。只允许从 gpu3 向已核实的参与容器分发，数据保存在容器内，获准文本只经终端手动复制。不要推送 Git、上传日志、向外传文件或改动宿主机。按[部署指南第 1 至 4 节](nic.md)核对每台 8 卡空闲、GPU 顺序、磁盘、版本及入口。已有部署执行第 2 节，首次部署执行第 3 节。完成第 4.2 节的工作端同步，旧会话归档不改。单份实验无需运行配对筛选或预先解压新包。

gpu3 使用 Bash。`cap` 固定 AG 4 MiB、AR 16 MiB。若现场所有算子统一 4 MiB 或统一 16 MiB，将下方 B 设为 4 或 16。实际变量名是 `NCCL_BUFFSIZE`，分别为 4194304 和 16777216 字节。设置在每个 rank 内，启动前手工导出的其他值不会作为控制输入。同一个会话锁定缓冲策略、提前停止模式、包、参考表、节点和部署清单。

```bash
source /root/repair-a100/Repair/env.sh
cd "$BASE/Repair"
(cd xml && sha256sum -c SHA256SUMS)
(cd references && sha256sum -c SHA256SUMS)
B=cap
S=direct01
railtest() { "$PY" -m repair.rail "$@" --buffers "$B" --session "$S" --early-stop; }
railtest plan
"$PY" -m repair.run preflight --nodes 2
railtest run --case ag-2x8-4
```

`plan` 不调用 MPI。`run` 自动提取当前组 XML 并校验摘要。双机按 gpu2、gpu3，四机按 gpu0、gpu1、gpu2、gpu3 顺序，每节点 8 个 rank。使用部署清单中的 MSCCL 2.12.12、CUDA 12.4、Open MPI 4.1.5 和 nccl-tests 2.14.1。控制通信走 bond0，数据通信指定 mlx5_bond_1 到 mlx5_bond_4，GID 3。先看终端是否打印完整的 `PASS` 或 `MISS` 行和 CSV 路径。参数错误也可能返回代码 2，遇到报错要看完整输出。

### 按运行窗口扩展

每条命令单独执行并检查退出状态。双机小试的已封存回执会原样复用。换 Shell 后先恢复上一个代码块的环境、B、S 和函数。可先将 `--group ar-2x8` 替换为 `--case ar-2x8-4` 等检查单档。

```bash
railtest audit --case ag-2x8-4
railtest run --group ag-2x8
railtest run --group ar-2x8
railtest audit --group ag-2x8
railtest audit --group ar-2x8
```

在四机分发和空闲检查通过后继续。`audit` 使用已保存的日志摘要、启动回执、筛选和锁定记录重新计算该范围的结果，不发起 MPI。最后一条不指定范围的命令要求全部 24 点完成。

```bash
"$PY" -m repair.run preflight --nodes 4
railtest run --group ag-4x8
railtest run --group ar-4x8
railtest audit
cat "$BASE/runs/rail-$S/all.csv"
```

需要比较整个候选集时，使用新会话去掉 `--early-stop`。下面示例全量比较双机 AG 的 4 MiB 一档。若该算子、规模和尺寸下所有 XML 都已测试且仍低于目标，保留该结论。跨缓冲或不同会话独立报告。

```bash
"$PY" -m repair.rail run --session direct02 --buffers "$B" --case ag-2x8-4
"$PY" -m repair.rail audit --session direct02 --buffers "$B" --case ag-2x8-4
```

## 4　筛选、复测和判读

1. 每组在六档均允许试跑该组全部 XML。AG 2×8 有 12 份、AG 4×8 有 15 份、AR 2×8 有 21 份、AR 4×8 有 16 份。[排序逻辑](../repair/rail.py)先按同尺寸来源、分块和通道选择一份，再提前试排本组队列匹配的候选。4 MiB 时四组的前三个编号依次为 26/7/28、25/33/35、55/69/53、51/50/55。顺序只决定先测谁。
2. 每份 XML 先做一次检查，`-w 2 -n 3 -c 1`。逐 rank 核对哈希、设备、IB、Simple、缓冲、日志及 TRACE 中的 MSCCL 命中，要求数值校验通过。随后做 5 次独立计时启动，各 `-w 10 -n 20 -c 0`。计时用 INFO 审计初始化和加载，逐调用的 TRACE 命中来自独立检查轮。解析 nccl-tests 右侧 in-place algbw 并核验大小和耗时。详见[启动](../repair/bench.py)及[逐卡检查](../repair/rank.py)。
3. 全量模式锁定五次中位数最高者，同分取队列中靠前者。提前停止模式在首次中位数达到 SyCCL 时锁定，若均未达到则取已测最高者。锁定后独立再检查一次、计时三次，以三次中位数验收。每点最少 10 次启动，全部 24 点上限 `64 × 6 × 6 + 24 × 4 = 2400` 次，不含预检和失败重试。程序串行执行，注意磁盘和 inode 余量。
4. `$BASE/runs/rail-$S/` 下按请求范围生成 `<case>.csv`、`<group>.csv` 或 `all.csv`。查看 `name`、`side`、`job`、`max_tbs`、`step_bytes`、`passes`、`tested`、`available`、`in_place_algbw_GBs`、`SyCCL_GBs`、`gap_GBs` 和 `pass_SyCCL`。完整结果中有未达标点时返回 2。`cases/<case>/ranking.csv` 只含筛选样本，`selection.json` 和 `result.json` 分别绑定选择及正式结果。复测未达标时不换人、不重写带宽。完整复测达标和筛选提前停止是两个条件。
5. 若没有完整结果或有错误，先检查日志、设备和 `in-progress.json`，按[恢复流程第 9 节](nic.md)核实任务已结束。保留现场证据，确认可恢复后重跑原 `repair.rail` 命令，不沿用配对实验的路径。已封存数据缺失或哈希变化会中止。请勿手动删除失败的观测。

## 5　仅供开发机复现

控制端保留原部署的 VeriCCL `9057c7a` 做兼容回放。**合成代码**使用[独立分支的固定提交 cf0b71f](https://github.com/SlienceZDL/VeriCCL/tree/cf0b71fe1030f446d30e34c26f5f4e9adb9d5070)，无需再打旧补丁。`symmetric_sketch` 新增 direct、striped、balanced、pipeline、interleaved，原有默认策略保留。单机 8 卡机内全连，跨节点连接相同本地编号，每两卡共享一条 200 Gb/s bond，收发独立。标称机内、机间启动代价分别为 2、6 μs，带宽为 300、25 GB/s，详见[输入模板](../repair/plan.py)。

[参数网格](../synthesis/rail_generate.py)将任务编码为 `case_策略_缓冲MiB_初始切分_初始通道_修复切分_修复通道_partition`。切分为 k 时 AG 的 N 为总 rank 数乘 k，AR 的 N 为 8k。先得到原生 Initial，按任务做一次改变切分与通道的重合成，切分相同则走结构分支。每次保留原解，候选通过校验且精确预测更快才采纳。本批定向搜索只使用这两种修复分支，原有局部求解能力保留。每个任务单线程，单模型限 15 秒，修复预算 120 秒，任务预算 600 秒。按原生验证和采纳规则导出，关闭在线测算及追踪，不受探针最小粒度限制。

以下在独立 Linux 开发机的 Repair 根目录执行，用第一个任务演示。无需在目标机运行。

```bash
set -euo pipefail
R=$PWD
work=$(mktemp -d)
src="$work/VeriCCL"
git clone --no-checkout https://github.com/SlienceZDL/VeriCCL.git "$src"
git -C "$src" checkout --detach cf0b71fe1030f446d30e34c26f5f4e9adb9d5070
python3.12 -m venv "$work/env"
PY="$work/env/bin/python"
"$PY" -m pip install -r "$src/requirements-lock/python312.txt"
export PYTHONPATH="$src:$R:$R/synthesis" PYTHONINTMAXSTRDIGITS=1000000
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd "$src" && "$PY" tools/build_native.py)
export VERICCL_CORE_LIB="$src/vericcl/native/libvericcl_core.so"
"$PY" synthesis/rail_generate.py > "$work/jobs.txt"
job=$(head -n 1 "$work/jobs.txt")
"$PY" synthesis/rail_generate.py "$job" --dest "$work/out"
unzip -p "$work/out/$job.zip" initial.xml > "$work/initial.xml"
"$PY" synthesis/recheck.py "$work/initial.xml" "${job%%_*}" 4 --safety
```

完整发布时，在四台实际开发机按唯一任务号分派全部 338 个任务，`--node` 使用相应节点标签。汇集后用 `python -m synthesis.rail_pack <任务根目录> <新输出目录>` 复查任务、摘要和有向关系。单个求解可在独立主机复现，发布器会校验正式节点集合。`rail-jobs.csv` 记录合成时的模型时间，不能用该值代替跨尺寸重测。

[复核器](../synthesis/recheck.py)的 `--safety` 路径对每份 XML、六个尺寸、两档缓冲重新构造程序，检查 XML 逐字节回写、存储绑定、容量、进展及完整符号检查。64 × 6 × 2 共 **768 项通过**。新包中进入合并配对实验的 57 份调度另在部署版本上以 64 MiB 和两档缓冲完成 **114 次**带预测的热图程序重建检查。此项只验证采集前的程序和几何条件，实测轨迹由现场作业生成。

旧批次 AG 原先覆盖的最大缓冲为 4 MiB。合并后另有 34 份仅在旧批次的 AG 调度，本次在部署版本上补做了 16 MiB 缓冲下的 204 项跨尺寸安全检查和 34 项 64 MiB 程序重建，均通过。两种模式涉及的 185 份不同 XML 实际单卡 TB 峰值为 104。
