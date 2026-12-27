# A100 小消息调度合成与复测

本批次改变 VeriCCL 的 atom、分块、通道和依赖调度，目标是提高同算子、同规模、同尺寸的实测 in-place algbw。先比较 4 MiB 的旧优胜者和新策略，再测所有尺寸。将同一输入的 Initial 与所采纳的 Final 同时留在候选池，允许两者中的任一个赢得性能测试。两端的身份始终按实际求解记录保留。

[核心代码](https://github.com/SlienceZDL/VeriCCL/commit/0b6e886e147b8fc881cc35cf50e86137ba36a2cf) · [XML 包](../xml/vericcl-latency.zip) · [文件索引](../xml/latency-catalog.csv) · [输入及配对](../xml/latency-jobs.csv) · [验证记录](../xml/latency-checks.csv) · [参考带宽](../references/A100-Algbw.md)

## 1　先在已授权的双机环境运行

以下命令用于已部署的 gpu3 控制容器和 gpu2 工作容器，顺序 `23` 把 rank 0–7 放在 gpu2，8–15 放在 gpu3。仅在已有授权容器内操作，容器外限低权限只读检查。只允许 gpu3 经已核实的容器地址向授权工作端分发。禁止向外传文件、上传报告或提交 Git。获准回传的数据只在终端人工复制文本。不改宿主机或其他容器，也不停止他人任务。

1. 按[现场检查](nic.md#site-check)确认两台机器各有 8 张可用且已分配的 GPU，容器凭证、拓扑、磁盘和共享内存符合要求。出现占用就等下一个窗口。先确认旧作业收尾、没有遗留的锁和活动标记。
2. 在 gpu3 按[已有部署升级](nic.md#update-kit)更新到 `nicusage-backup`，执行第 2 节完整脚本并记录备份位置。保留已有的 `9057c7a` 部署、CUDA 12.4、Open MPI、MSCCL 及 nccl-tests。开发机求解代码与现场加载器分开，现场直接读取生成好的 XML。首次安装按[部署说明](setup.md)操作。此实验无需运行 `repair.nic prepare` 或启动在线校准。
3. 在 gpu3 的 Bash 里检查完整性。既有工作端仅刷新 gpu2。部署版本不同、校验失败或存在本地修改时，先检查差异，保留现场原件。

```bash
source /root/repair-a100/Repair/env.sh
(cd xml && sha256sum -c SHA256SUMS)
"$PY" -m repair.latency plan --placements 23 --fixed-mib 4 --tier pilot --buffers cap
"$PY" -m repair.site refresh gpu2
```

### 固定 4 MiB，先检查再扩大范围

下列十份包括 AG、AR 的旧对照、四种新策略和两份 SyCCL。首条 `run` 完成一份 XML 后停止，检查通过再执行第二条。同一会话同一份 XML 不会重复测量。显式 `--ids` 优先于 `--tier`。要重点对照 AR 4 MiB 的真实修复两端，可追加 `--ids V220 V221 V224 V225 V227 V228 V230 V231`，用同一会话和相同运行参数。

```bash
small=(--session small01 --placements 23 --buffers cap --fixed-mib 4)
ids=(V001 V195 V199 S012 V159 V220 V224 V227 V230 S030)
"$PY" -m repair.latency run "${small[@]}" --ids "${ids[@]}" --limit 1
"$PY" -m repair.latency run "${small[@]}" --ids "${ids[@]}"
"$PY" -m repair.latency show --session small01
"$PY" -m repair.latency run "${small[@]}" --tier pilot
```

固定尺寸与旧 rail 使用相同的 `-b D -e D` 和预热、迭代配置，按当前实验保留五次计时。其他单尺寸可用 `--fixed-mib 16` 或 `64`、`256`、`1024`、`2048`，每档另用新会话。固定尺寸能避免其他尺寸影响缓存、运行顺序和测量时长。报告页的覆盖分母始终为该组全部可用候选，含对照。

### 全尺寸筛选和独立复测

```bash
sweep=(--session xml01 --placements 23 --buffers cap)
"$PY" -m repair.latency plan --placements 23 --tier pilot --buffers cap
"$PY" -m repair.latency run "${sweep[@]}" --tier pilot
"$PY" -m repair.latency show --session xml01
"$PY" -m repair.latency run "${sweep[@]}" --tier full
"$PY" -m repair.latency report --session xml01
cat "$BASE/runs/latency-xml01/report.md"
```

- `pilot` 运行 4 MiB 求解的所有端点及重点对照。双机共 35 份，含 6 份 SyCCL。`full` 双机共 50 份，含 44 份 VeriCCL。每份每个节点顺序先做一次验证，再独立启动五次计时。初筛共 210 次，继续到全量再加 90 次，均未计重试和部署检查。`controls` 只测 6 份旧 VeriCCL 和 6 份 SyCCL。
- 扫描用 `-f 2` 从 4 MiB 到 2 GiB。检查和启动表覆盖十档，报告只列规定的六档。检查使用 `-w 2 -n 3 -c 1`，检查数值、网络、设备、XML 绑定与各 rank 每个尺寸 5 次 MSCCL/Simple 分派。计时使用 `-w 10 -n 20 -c 0`，不把验证时间混入带宽。计时阶段的 INFO 日志不逐次提供内核分派证明。
- `cap` 指 `NCCL_BUFFSIZE` 对 AG 取 4194304，对 AR 取 16777216。先固定缓冲比较调度。再以单独会话对照 AR 的 4 MiB 缓冲。相同文件同一组参数重测时使用新会话名。下面的第二条命令是固定尺寸复核示例，实际应采用筛选中领先的 ID 和相应的对照。

```bash
"$PY" -m repair.latency run --session ar4b --placements 23 --groups ar-2x8 \
    --buffers 4 --ids V159 V220 V224 V227 V230 S028 S030
"$PY" -m repair.latency run --session confirm01 --placements 23 --groups ag-2x8 \
    --fixed-mib 64 --buffers cap --ids V015 V009 V206 S011 S014
```

只启动 `--placements` 明确列出的顺序。若有其他已授权、已部署且空闲的机器，可按现场许可分次指定双机组合，例如 `--placements 01 23`。要研究 rank 映射可单列 `32`。只有四台机器全部具备这些条件后才运行以下四机命令。四机包含 36 份 VeriCCL，暂未放入四机 SyCCL 实测对照。

```bash
"$PY" -m repair.latency run --session four01 --groups ag-4x8 ar-4x8 \
    --placements 0123 --tier full --buffers cap
```

## 2　续跑、输出和取舍

同一会话锁定版本、缓冲方案、测量模式、设备环境和参考表。节点忙时脚本推迟相关组合。下个空闲窗口重发原指令即可。若 MPI 或分发意外中断，先在参与容器只读确认进程已结束、GPU 已释放、`$BASE/survey-active.csv` 与本会话相符。只在存在对应标记时用 `"$PY" -m repair.latency recover --session xml01` 回收本次临时 XML。修复原因后给原始 `run` 命令加 `--retry-failed`。通过检查后才会继续计时。不要删除锁、活动标记或其他作业。

测量结果在 `$BASE/runs/latency-会话名/`，只保留 CSV 和 Markdown。临时 XML 用后清理，诊断日志和 rankfile 使用匿名内存文件。Python 缺少 `os.memfd_create` 时改用 `/dev/shm` 的匿名临时文件。

| 文件 | 判读 |
|---|---|
| `config.csv`、`hosts.csv` | 环境绑定。只留在容器内 |
| `launches.csv` | 每次启动、核验状态、错误与校验和，包含实测 in-place 和 out-of-place 列 |
| `points.csv` | 每个 ID、顺序与尺寸的五个读数，峰值、中位数、峰值对应轮次和该轮 out-of-place 值。后者用作 NCCL in-place 近似参考 |
| `winners.csv` | `peak` 是该条件下已完整测得的 VeriCCL 最高峰值。`monotone` 是六档严格递增的可行选择，依次最大化达到历史 VeriCCL 的档数、达到历史 SyCCL 的档数和六档带宽几何平均。无解时报告缺口，保留真实读数 |
| `pairs.csv` | 同一任务 Initial 和 Final 在同组、同尺寸、同缓冲下的峰值比及中位数比。`adopted=0` 为同一 XML。按真实有向对去重才能统计不同修复数 |
| `report.md` | 每档最好实测峰值、相应中位数、同轮 NCCL 近似值、同场 SyCCL 峰值和历史参考值，单位 GB/s |

`show` 在终端打印报告、测点和赢家表。回传前审阅结果，仅人工复制获准的文字。不把不同顺序、不同缓冲或不同测量协议的极值拼成一次实测。峰值用于找候选，复测同时看中位数和波动。独立会话复测后再确认达标。原 `repair.nic` 的配对库及热图入口保持独立，新批次未经过正式配对带宽和轨迹采集。

## 3　哪些配置改变了 XML

[生成脚本](../synthesis/latency_generate.py) 以 A100 标称拓扑和代价为输入，沿用[设备配置、输入格式及采纳规则](../synthesis/README.md)。跨机沿同一局部 GPU 编号通信，每相邻两张卡共享一条 200 Gb/s bond。四台开发机只提供求解算力，关闭异机在线校准。atom 的 `strategies.symmetric_sketch` 新增四个显式选项，默认搜索保持原样。

| 策略 | 调度选择 | 预期收益和代价 |
|---|---|---|
| `compact` | AG/AR 节点内 XOR 二项树，按 tile 和收发阶段轮换维度 | 8 GPU 节点内每卡最多 3 个不同邻居，减少连接和 TB，树增加转发依赖 |
| `split` | AG 分开本地和跨机到达后的扇出队列，AR 分开节点内归约和回传 | 减少同一 FIFO 前部等待对后续传输的影响，可能增加 TB |
| `paired` | AR 每轮分块只选相邻 GPU 对中的一张承担跨机通信，相邻 tile 切换奇偶，跨机根轮换 | 每 tile 4 个分块即可覆盖四条共享链路，单个 owner 的负载提高 |
| `duplex` | AR 跨机按维度交换该阶段开始前的部分和，双方各自归约 | 双机由先归约后返回改成一轮双向交换。可能增加 scratch，四机总传输量上升 |

初始合成、精确模型、符号执行、BDD 检查、再合成修复和采纳沿用 VeriCCL。每个任务固定初始切分与宽度，在同一次工作流内请求另一个结构或分区。仅采纳通过全部验证、内容不同且精确预测时间严格缩短的候选。输入参数、分块数、实际通道数和 XML 摘要可从两张索引表联查。不把 SyCCL 内容作为合成输入，也不编辑生成的 XML。

| 4 MiB 双机任务 | 初始 ID → 结果 ID | 初始 chunks | 初始 channels | 每个初始分块 | 缓冲 |
|---|---|---:|---:|---:|---:|
| AG compact | V195 → V196 | 16 | 1 | 256 KiB | 4 MiB |
| AG split | V199 → V199 | 16 | 2 | 256 KiB | 4 MiB |
| AR paired | V220 → V221 | 4 | 1 | 1 MiB | 16 MiB |
| AR compact | V224 → V225 | 8 | 1 | 512 KiB | 16 MiB |
| AR split | V227 → V228 | 8 | 2 | 512 KiB | 16 MiB |
| AR duplex | V230 → V231 | 8 | 1 | 512 KiB | 16 MiB |

AG 的 D 为汇集后的总字节数，每卡输入 D/P，P 是 rank 总数。若切分倍数为 k，AG 总分块为 P×k。AR 每卡输入 D，总分块一般为 8×k，`paired` 为 4×k。这里原生 XML 数据步为单分块，实际每步传输上限是分块大小与半个缓冲的较小者，按需多轮。用 `plan` 查实际通道，候选限制为 1、2、4、8，每卡最多 108 个 TB。

| 组 | 完成的任务 | 采纳变化 | 去重 XML | 每卡 TB 最大值 |
|---|---:|---:|---:|---:|
| AG 2×8 | 74 | 31 | 20 | 72 |
| AR 2×8 | 96 | 54 | 24 | 64 |
| AG 4×8 | 62 | 30 | 15 | 104 |
| AR 4×8 | 88 | 44 | 21 | 60 |

320 项任务中有 159 次采纳变化，按两端 SHA-256 有向去重得到 43 个变化对。其余 161 次保留原始 XML。80 份不同 XML 中有 67 份此前未登记，13 份字节与原目录一致，复用原 ID。每个原始任务两端的八项检查均通过。全部 80 份 XML 各以十档尺寸、两档缓冲回放，合计 1600 种配置。离线检查覆盖数据语义、存储、FIFO、循环死锁和 XML 一致性。实际设备正确性、运行带宽和调度排名需按前两节测量。

## 4　仅在开发机复现合成

在干净的 Linux 开发机 Repair 根目录运行 Bash。依赖同[开发机环境说明](../synthesis/README.md)，此版本已含对称再合成支持，勿重复应用旧补丁。

```bash
set -euo pipefail
R=$PWD
work=$(mktemp -d)
echo "$work"
src="$work/VeriCCL"
git clone --no-checkout https://github.com/SlienceZDL/VeriCCL.git "$src"
git -C "$src" checkout --detach 0b6e886e147b8fc881cc35cf50e86137ba36a2cf
python3.12 -m venv "$work/env"
PY="$work/env/bin/python"
"$PY" -m pip install -r "$src/requirements-lock/python312.txt"
export PYTHONPATH="$R:$R/synthesis:$src" PYTHONINTMAXSTRDIGITS=1000000
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd "$src" && "$PY" tools/build_native.py)
export VERICCL_CORE_LIB="$src/vericcl/native/libvericcl_core.so"
"$PY" synthesis/latency_generate.py > "$work/jobs.txt"
job=ar-2x8-4_paired_16_1_1_2_2_partition
"$PY" synthesis/latency_generate.py "$job" --inputs "$work/inputs"
"$PY" synthesis/latency_generate.py "$job" --dest "$work/results"
unzip -p "$work/results/$job.zip" pair.json
"$PY" synthesis/latency_structure.py "$work/structure"
```

任务名依次记录负载、策略、缓冲 MiB、初始 k、初始宽度、修复 k、修复宽度及模式。同 k 请求结构再合成，改变 k 请求分区再合成。`--inputs` 仅展示输入文件，两个宽度及修复请求由驱动程序绑定。结果包内含 `initial.xml`、`final.xml` 和 `pair.json`。复现时比较 XML 的 SHA-256，ZIP 元数据和求解墙钟时间可有差异。`latency_structure.py` 统计实际 TB、步骤和显式依赖，按源、目的、通道比较标准化后的发送分块队列。相同队列仍可能有不同的接收和等待关系。
