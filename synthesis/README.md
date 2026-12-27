# 原批次分尺寸合成、验证与配对依据

下文保留原批次归档的配置及统计。当前运行列表会剔除 6 份超限 XML 及相关配对，再合并[新批次](../docs/rail.md)。以[现场列表](../docs/nic.md)为准。

目标机直接使用[已发布的 XML](../xml/vericcl-pairs.zip) 和[现场指南](../docs/nic.md)。本页用于核对配对来源及在开发机上复现单个任务。

## 1　证据与适用边界

四台 CPU 节点并行运行 [VeriCCL 9057c7a](https://github.com/SlienceZDL/VeriCCL/tree/9057c7a4f52636447b4157a0c28da159269f7ba3) 的独立副本。沿用原生 atom、规划、降低到 XML、符号执行、BDD、代价计算、修复与采纳判定。为了扩大搜索范围，使用[搜索脚本](generate.py)控制初始点、修复分支和预算，并在开发副本应用[一处补丁](symmetric-repair.patch)。目标机验证和采集沿用未修改的同一 VeriCCL 提交。

本批关闭在线校准、实机探测、历史调度与校准结果复用。模型值是**合成时**指定尺寸和缓冲下的标称预测。每条记录只保证在该次求解的模型下修复后预计耗时更短。实验用另一尺寸或缓冲时仍保留原配对方向。现场以正确性检查通过后的 in-place algbw 中位数为选择依据。尚无目标 A100 实测，候选空间也未穷举，不能据此给出硬件最优编号、实际提升或断言达到历史参考值。

| 开发节点 | 正式任务 | 收录记录 | 节点内不同有向对 | 节点内不同 XML |
|---|---:|---:|---:|---:|
| node3 | 755 | 330 | 186 | 115 |
| node4 | 747 | 339 | 196 | 113 |
| node131 | 393 | 177 | 135 | 98 |
| node132 | 401 | 174 | 136 | 97 |
| 合并去重 | 2296 | 1020 | 302 | 136 |

正式批次中，node3 的 `ar-4x8-2048_tree_8_8_4_8_8_partition` 在初始合成时超时。另有 1275 项未采纳新的 XML，包括 29 项带可选阶段失败记录的任务。以上均未发布。前期调试任务不计入正式批次。每个节点只留该节点收录的 XML 与配对表。完整覆盖统计见[分组表](../README.md)。

## 2　配置与搜索

[输入模板](../repair/plan.py) 的 `topology`、`documents` 与 [generate.py](generate.py) 的 `config` 共同定义输入。四台开发机只是求解资源。每个任务都使用指定的 A100 目标拓扑。

| 项目 | 取值和解释 |
|---|---|
| 拓扑 | 每节点连续 8 个 rank。双机 gpu2、gpu3，四机 gpu0 至 gpu3。节点内经 NVSwitch 全连接，跨节点只在同一局部 GPU 编号间建立直连。GPU 0/1、2/3、4/5、6/7 分别共享 bond1、2、3、4，收发分开记账 |
| 标称开销 | 节点内每个收发端口 300000 B/µs，链路启动 2 µs。跨节点每个 bond 每方向 25000 B/µs（200 Gb/s），启动 6 µs。复制 0.3 µs 加字节数除以 700000，归约 0.5 µs 加字节数除以 500000，结果单位 µs |
| 算子 | float32、in-place、Simple，AR 使用 sum。AG 采用 rail、weighted，AR 另加 tree。atom 选择 hierarchy 下的 symmetric_sketch |
| 切分 | D 为 nccl-tests 的字节数，P 为总 rank 数。AG 每 rank 输入 D/P，`nchunksperloop=P×k`。AR 每 rank 输入 D，`nchunksperloop=8×k`。初始和修复的 k 在 1、2、4、8、16 中取值 |
| 通道 | 两阶段都搜索 1、2、4、8，不允许其他值。24 个负载的初始宽度和修复请求均覆盖四档。4×8 AG 的 2 GiB 来源只采纳了 2、4、8 通道的 Final。跨尺寸测试时该组仍有四档 Final |
| 缓冲 | 合成用 AG 4、2 MiB，AR 16、8 MiB。每次求解两侧保持相同缓冲。现场 `full` 另加 AG 1 MiB、AR 4 MiB。`NCCL_BUFFSIZE` 的值以字节传入 |
| 执行粒度 | 本批每条数据指令 `cnt=1`。每个 chunk 的字节数为 D 除以 `nchunksperloop`，每轮每步传输量取 chunk 和半个缓冲中的较小值，轮数为 chunk 除以该值。本批全部整除，最多 256 轮（2×8 AG、2 GiB、16 个 chunk、1 MiB 缓冲）。在线链路测量下限不约束这里的 XML |
| 求解 | SCIP，每任务一个 CPU 预算、每个模型一个线程、一次一个模型，单模型预算 15 秒。最多一轮修复，修复预算 120 秒，任务预算 600 秒。预算在检查点执行，实际墙钟时间可能更长 |

**为什么需要补丁**　原版 `PrimaryWorkflow` 初始合成会按 atom 调用 `symmetric_candidates`。结构和分区再合成原先按 hierarchy 进入通用 `plan_hierarchy`，未沿用这个选择。补丁让存在 `symmetric_sketch` 的再合成也调用原生对称规划器。其他规划分支和验证、代价、采纳规则保留。四台开发机修改后 `vericcl/tuning/resynthesis.py` 的 SHA-256 均为 `efbad139dfc20b7e939ea432ba36ffb17cf3738ba090774df201cbe82bff9604`。

**同一次求解内的流程**

1. `Search` 继承 `PrimaryWorkflow`。每个任务固定合法的初始切分、通道和策略，让 VeriCCL 生成并验证初始方案。进入调优时保存当前已验证的方案和输入。
2. 在同一个修复预算内调用 `resynthesize_branch`。检查返回记录仍指向该初始方案。改变通道、保持切分时走结构再合成（380 条）。改变切分时可同时改变通道，走分区再合成（541 条）。两者可重规划路径。细分分支从初始网络操作出发，保持路径和通道，按 2 或 4 倍拆分（99 条）。另试了原生调优入口 `local`，没有采纳不同 XML。收录的 1020 条记录均属前三类。
3. 对可执行候选按精确预测时间升序调用原生 `compare`。仅接受严格更快且 XML 摘要不同的方案。两侧各自的语义、存储、端点、死锁、XML、启动、兼容性、预测八项必须全为 `valid`。两侧按求解器原始字节保存，生成时已经指定 4 MiB 至 2 GiB 的范围。

## 3　配对、编号与跨尺寸验证

[打包程序](pack.py) 读取同一任务的两个 XML 和一份临时记录，检查版本、生成器、任务编号、修复来源、采纳方向、检查结果和两侧摘要。每组按 `nchunksperloop`、`nchannels`、SHA-256 排序，从 1 编号。包内路径例如 `ag-2x8/vericcl-ag-2x8-1.xml`。编号只在本次发布内有效，与旧 NICusage 编号无关。

[配对表](../xml/pairs.csv) 一行代表一次独立求解。`case` 尾数和 `synth_buf_mib` 单位为 MiB。`job` 按下划线依次记录负载、策略、缓冲、初始 k、初始通道数、目标 k、目标通道数、搜索模式。当两侧 k 相同且模式为 partition，实际发起结构再合成，具体看 `repair` 列。`initial_model_us` 和 `final_model_us` 为微秒。`checks=valid/valid` 表示初始与修复结果各通过八项。`node` 是合成节点。

**只按现有有向边去重。** 同组同一对 XML 摘要按 Initial、Final 顺序定义唯一 `pair_id`。可由不同尺寸、策略和缓冲多次得到同一对。相同 XML 只存一次，既可在一次任务中作为 Initial，也可在另一次任务中作为 Final。`catalog.json` 只保留已有边、原件信息、来源尺寸和调度相似度。筛选时禁止自由组合端点或颠倒方向。现场仅对每份 XML、实际消息大小和缓冲各测一次筛选序列，相同端点的成绩可以供多条已有边使用。

**跨尺寸复核**　136 份 XML × 6 档尺寸 × 3 档缓冲，共 2448 种配置均通过离线正确性检查。按实际切分恢复每个 rank、线程块、FIFO 对端和数据版本，重新发射的 XML 须逐字节一致。再检查依赖、绑定、容量和启动形状，调用 VeriCCL 的 CUDD 符号检查，覆盖可达性、恰好一次、因果、缓冲安全、约束、中继合法性、死锁、FIFO 顺序和 XML 一致性。循环验证上限至少覆盖该配置的全部实际轮次。

[复核工具](recheck.py) 默认执行包含精确时间预测的 `evaluate_program`。64 MiB 下全部 408 种组合均通过该路径。部分 4×8 AR 在 2 GiB、4 MiB 缓冲下的额外时间重算开销很大，采用 `--safety` 单独完成上述正确性检查，不要求跨尺寸的新预测。所有入包记录的原始求解仍要求两侧完整预测。静态复核后，现场仍要验证设备、实际分派与数值结果。

## 4　开发机复现一个任务

仅在开发机使用。需要 Linux x86-64、可读的 `/proc/sys/kernel/random/boot_id`、Python 3.12、CMake 3.20 以上、C++20 编译器、GMP 头文件及动态库。使用开发机的独立工作目录，从 Repair 根目录进入 Bash。示例读取发布表第一条，不向现场传送开发副本。

```bash
set -euo pipefail
R=$PWD
work=$(mktemp -d)
echo "$work"
src="$work/VeriCCL"
git clone --no-checkout https://github.com/SlienceZDL/VeriCCL.git "$src"
git -C "$src" checkout --detach 9057c7a4f52636447b4157a0c28da159269f7ba3
git -C "$src" apply --check "$R/synthesis/symmetric-repair.patch"
git -C "$src" apply "$R/synthesis/symmetric-repair.patch"
printf '%s  %s\n' efbad139dfc20b7e939ea432ba36ffb17cf3738ba090774df201cbe82bff9604 \
    "$src/vericcl/tuning/resynthesis.py" | sha256sum -c -
python3.12 -m venv "$work/env"
PY="$work/env/bin/python"
"$PY" -m pip install -r "$src/requirements-lock/python312.txt"
export PYTHONPATH="$R:$src" PYTHONINTMAXSTRDIGITS=1000000
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd "$src" && "$PY" tools/build_native.py)
export VERICCL_CORE_LIB="$src/vericcl/native/libvericcl_core.so"
job=$(awk -F, 'NR==2{print $7}' xml/pairs.csv)
"$PY" -m synthesis.generate "$job" --dest "$work/jobs"
"$PY" - "$work/jobs" <<'PY'
import csv, hashlib, pathlib, sys, zipfile
with open("xml/pairs.csv") as f:
    row = next(csv.DictReader(f))
with zipfile.ZipFile(pathlib.Path(sys.argv[1]) / (row["job"] + ".zip")) as z:
    for side in ("initial", "final"):
        actual = hashlib.sha256(z.read(side + ".xml")).hexdigest()
        print(side, actual)
        assert actual == row[side + "_sha256"]
PY
unzip -p "$work/jobs/$job.zip" final.xml >"$work/final.xml"
"$PY" -m synthesis.recheck "$work/final.xml" ag-2x8-64 4 --safety
```

首行为 2×8 AG、1 GiB、4 MiB 缓冲，k 和通道都从 1 变到 2。node3 复跑时两侧摘要与发布表一致。最后一条命令将同一个 Final 放到 64 MiB 下复核。更换任务时按该行更换算子、规模和缓冲。不同求解器版本或预算耗尽可能改变结果，应核对摘要和采纳记录。

完整打包使用 `python -m synthesis.pack <仅含本批任务结果的目录> <新发布目录>`。生成时的 `--node` 只用于标注真实节点号，发布程序限定为本批四个节点。单个复现实例无需打包。临时目录随每个求解任务自动释放，复现结束后只需自行清理本次 `work`。不在仓库保存运行目录、逐候选报告、构建缓存和未经采纳的 XML。
