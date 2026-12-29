# VeriCCL 修复前后热力图实验指南 · A100 · 64 MiB

**任务**　在目标服务器按已勾选的 4 对调度，采集 AllGather（AG）和 AllReduce（AR）在 2×8、4×8 下的真实 GPU 时间戳，比较修复前后各有向 GPU 对的未完成数据量。每组交付 1 份 CSV 和 1 张左右对照 PDF，另交 1 份八行汇总表和 1 份实验报告。

**执行顺序**　按第 1 节核对 XML，按第 2–4 节初始化、预检和运行。第 5 节给出读图口径，第 6–8 节说明验收、恢复和交付。附录脚本可从本文直接提取。已有 `pairs-bw01` 部署时，无需重新合成、校准、搜索六档尺寸或替换原来的带宽记录。

## 1　只运行这四对 XML

依据 `VeriCCL-勾选-24.csv` 的 `MiB=64` 行锁定方向。24 条记录对应 24 个不同的 case，四组各命中一行。表中箭头均从 **Initial（修复前，左图）** 指向 **Final（修复后，右图）**。

| 组与已选编号 | 仓库 pair_id | Initial | Final | 修复类型 |
|---|---|---|---|---|
| 2×8 AG · A012 | `vericcl-ag-2x8-p0023` | `vericcl-ag-2x8-7.xml` | `vericcl-ag-2x8-12.xml` | `refinement_repair` |
| 2×8 AR · B036 | `vericcl-ar-2x8-p0067` | `vericcl-ar-2x8-36.xml` | `vericcl-ar-2x8-48.xml` | `partition_repair` |
| 4×8 AG · B054 | `vericcl-ag-4x8-p0001` | `vericcl-ag-4x8-1.xml` | `vericcl-ag-4x8-3.xml` | `partition_repair` |
| 4×8 AR · A088 | `vericcl-ar-4x8-p0056` | `vericcl-ar-4x8-35.xml` | `vericcl-ar-4x8-44.xml` | `partition_repair` |

**登记尺寸和运行尺寸分开核对。** A012、A088 有 64 MiB 登记。B036 来自 256 MiB 登记，B054 来自 1024、2048 MiB 登记，两个端点都已有各自的 64 MiB 实测。按 `pair_id` 和两侧 SHA-256 找 XML，按 `case` 和 XML 名找带宽记录。只在 `xml/pairs.csv` 中过滤 `*-64` 会漏掉 B036、B054。重复登记不会增加实验次数。A088 的历史 Final 有一次明显低值，原记录标为 `within_noise`，必须披露该波动。保留这四对已选 XML，无论新对照速度怎样都不重新选对。

### 1.1　运行参数和预期结构

所有运行使用 **`NCCL_BUFFSIZE=16777216`（16 MiB）**，包括 AG。勾选表里 AG 合成时的 4 MiB 与本轮执行参数分属不同阶段。每次只加载一个 XML，保持原始字节、头部范围、指令、channel 和 TB 编号。使用 in-place、FP32、Simple，AR 用 sum。

| 组 | channels | nchunksperloop | 单个 chunk / 本次单步大小（MiB） | 单卡最大 TB | SHA-256 前 12 位 |
|---|---:|---:|---:|---:|---|
| 2×8 AG | 4 → 4 | 64 → 128 | 1 → 0.5 | 64 → 64 | `4c262ce7c1ed` → `3d3fcb025dec` |
| 2×8 AR | 8 → 8 | 64 → 128 | 1 → 0.5 | 72 → 72 | `e3c0a6ac4024` → `bd5415b39efc` |
| 4×8 AG | 1 → 2 | 32 → 64 | 2 → 1 | 16 → 32 | `d7d26a3efeec` → `8ee153149e48` |
| 4×8 AR | 8 → 8 | 64 → 128 | 1 → 0.5 | 80 → 88 | `5ceed6ffc105` → `e9c342e5b042` |

- `nccl-tests` 显示的 size 固定为 67,108,864 B。AG 每 rank 输入分别为 4 MiB、2 MiB，输出均为 64 MiB。AR 每 rank 输入和输出均为 64 MiB。
- 本批 XML 的 chunk 大小等于 64 MiB 除以 `nchunksperloop`。Simple 每步上限为缓冲的一半，即 8 MiB。八份 XML 每个 chunk 都只需 1 个物理 pass。每次集合操作仍有多个调度步骤。每个 rank 的 TB 数必须 ≤108。
- 表中短摘要便于目检。附录按已固定的压缩包、登记表和完整 SHA-256 校验，读取 `xml/vericcl-pairs.zip` 内 `<组>/<文件名>`。例如 `ag-2x8/vericcl-ag-2x8-7.xml`。现场保留的 `pairs-bw01/xml` 同名文件若存在也要一致。

### 1.2　版本、参考资料和结论边界

| 核对内容 | 依据与适用范围 |
|---|---|
| 目标端代码 | [Repair 的 nicusage-backup 分支](https://github.com/SlienceZDL/Repair/tree/nicusage-backup) 使用[已部署基线 1d575a9](https://github.com/SlienceZDL/Repair/tree/1d575a903dce4baea597d86ea97bf0ccd4cb5397) 或仅 `docs/` 不同的版本。VeriCCL 固定为 [9057c7a](https://github.com/SlienceZDL/VeriCCL/tree/9057c7a4f52636447b4157a0c28da159269f7ba3) |
| 身份和来源 | [配对登记表](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/xml/pairs.csv)、[XML 压缩包](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/xml/vericcl-pairs.zip)、[校验清单](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/xml/SHA256SUMS) 和 [目录校验代码](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/repair/nic_catalog.py)。勾选表原文件 SHA-256 为 `f2158d3dd8b94f7ef0a3e1b40ca59977f55030dc6dd73ad922577c4171bf9922`。目标端只用附录固定清单，无需上传原表 |
| 执行与证据 | [目标机部署、采集、恢复](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/docs/nic.md) 的第 1–4、7–9 节，[方法说明](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/docs/method.md) 的热图定义，[回放](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/repair/nic_heat.py)、[设备时间戳](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/repair/heat.py)、[轨迹绑定](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/repair/binding.py)、[积分](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/repair/grid.py)、[绘图前审计](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/repair/nic_plot.py) 和 [绘图](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/repair/plot.py) |
| 历史对照 | [A100 参考带宽](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/references/A100-Algbw.md) 和 [原修复表](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/references/%E4%BF%AE%E5%A4%8D/%E4%BF%AE%E5%A4%8D%E5%89%8D%E5%90%8Ealgbw.csv) 供查阅。历史 [AG 数据](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/references/%E7%83%AD%E5%9B%BE/2x8-AG.csv) 与 [AG 图](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/references/%E7%83%AD%E5%9B%BE/2x8-AG.pdf)、[AR 数据](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/references/%E7%83%AD%E5%9B%BE/2x8-AR.csv) 与 [AR 图](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/references/%E7%83%AD%E5%9B%BE/2x8-AR.pdf) 来自 V100 的 256 MiB 实验，只参考版式。[参考目录说明](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/references/README.md) 列出差异 |

**区分三组证据。** 已选 XML、运行尺寸、缓冲和 rank 顺序保持一致。历史带宽与新轨迹使用的库、网络和启动方式存在差异，结论应限定在各自条件内。

| 数据 | 调用方式 | 用途 |
|---|---|---|
| 原 `pairs-bw01` | `/mnt/agtest` 下的 nccl-tests 和 agtestlib，口径 B 允许 `mlx5_bond_0…4`，另设 SL=5、TC=16、GDR level=2 等参数 | 保留勾选表的三轮数值、峰值及波动判断，解释选对来源 |
| 新带宽对照 | Repair 私有 nccl-tests，链接 `$BASE/rt/build/lib/libnccl.so.2`（kitlib），关闭逐步跟踪，数据 HCA 允许 `mlx5_bond_1…4` | 检查同一套跟踪库关闭采集时的 in-place algbw，报告三次值和中位数 |
| 新热力图 | `vericcl-native` 使用同一 kitlib、四个数据 HCA 和同一 XML，开启逐步跟踪 | 只由本次完整设备事件构图。时间含跟踪开销，反映新环境下的调度行为 |

历史记录显示两个库的版本号相同，实际加载路径和摘要不同。旧库缺少可供本流程验收的逐步跟踪兼容性证据，不能仅通过更换动态库路径获取等价轨迹。HCA 列表限定可用设备，实际各口承载量还需单独测量。图上差异可以描述同一新环境下的拥塞变化。仅凭这些图无法确定旧带宽峰值变化的成因，也无法隔离库、网络和工具差异各自的贡献。四对经过选择，不适合据此推算全体候选的平均修复收益。

## 2　准备现有授权容器

**操作范围**　由使用者自行进入已授权容器。在容器外只做 `nvidia-smi` 等低权限只读检查。gpu3 负责控制并参与计算，只允许它向已确认的其他参与容器单向分发所需文件。SSH、MPI 和回执沿已授权的容器内通道运行。禁止改宿主机或其他容器、停止他人进程、绕开 GPU 分配、把结果推送到 GitHub、向外传文件或用编码转移文件。对外仅可人工复制获准的终端明文，详见第 8 节。

| 拓扑 | 固定主机顺序与全局 rank | 执行条件 |
|---|---|---|
| 2×8 | gpu2 为 0–7，gpu3 为 8–15 | 两台各 8 卡均已授权且空闲 |
| 4×8 | gpu0 为 0–7，gpu1 为 8–15，gpu2 为 16–23，gpu3 为 24–31 | 四台全部就绪。与双机组串行执行 |

每个 rank 对应本机 GPU `rank % 8`。各参与容器内先逐台检查。无需新建容器。

```bash
id -u
cat /root/repair-a100/identity
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu,driver_version --format=csv
nvidia-smi --query-compute-apps=pid,process_name --format=csv
nvidia-smi topo -m
df -h /root/repair-a100 /dev/shm
df -i /root/repair-a100
```

- 要求原容器 root、身份标记和分配一致，每台 8 张 A100 SXM 80GB、机内 NV12 全互联。每卡显存使用低于 1024 MiB、GPU 利用率为 0、无可见计算进程。另行核对调度器授权。gpu3 可用空间至少 32 GiB，工作端至少 12 GiB，另留运行余量。
- 数据 bond1–4 为 802.3ad、200000 Mb/s、MTU 1500，端口 1 为 ACTIVE、Ethernet，GID 3 为对应 bond 的 IPv4 映射 RoCE v2。bond0 用于 SSH、MPI 和引导。沿用容器 SSH 端口 17997、控制端口 39517 和仓库传输包装器。端口或身份异常时先停下核实。
- 复用 Python 3.12、CUDA 12.4、Open MPI 4.1.5 和各机一致的部署清单。gpu1、gpu3 的默认 `nvcc` 可能指向 13.1，使用 `env.sh` 设定的路径。无需补装 pandas、调整 HugePages 或改动全局库。
- 已健康部署的工作端跳过 `stage`、`refresh` 和重编译。缺少部署时，先按 [setup.md](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/docs/setup.md) 第 1.1–1.4 节及 [nic.md](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/docs/nic.md) 第 3、4.2 节完成身份、`hosts.json`、容器 SSH、构建和分发。首次 stage 要求工作端可用空间大于 16 GiB 且部署目录只有身份标记。旧清单不一致按原指南第 2 节单独维护，完成后再回本文。

## 3　在 gpu3 取出脚本并核对八份 XML

### 3.1　初始化当前 Bash

以下所有现场命令均在 **gpu3 授权容器内的专用 Bash** 执行，各块依次运行，失败即停。只在首次建会话时选一个未用过的 `S`。恢复时使用原值。名称为 `heat64v3-` 加 1–12 个英文字母或数字。

```bash
source /root/repair-a100/Repair/env.sh || exit 1
set -euo pipefail
export S=heat64v3-01
export RUN="$BASE/runs/$S"
export H="$RUN/热图"
export SUP="$BASE/$S-tools"
export REF=1d575a903dce4baea597d86ea97bf0ccd4cb5397
export SCRIPT_SHA=62ded2eb1380e689921b053311588fb56fabec30c1d303420ca5b860616528de
test ! -e "$BASE/in-progress.json"
test ! -e "$BASE/survey-active.csv"
test "$(git remote get-url origin)" = https://github.com/SlienceZDL/Repair.git
git rev-parse HEAD
git diff --exit-code HEAD --
test "$(git -C "$BASE/VeriCCL" rev-parse HEAD)" = 9057c7a4f52636447b4157a0c28da159269f7ba3
git -C "$BASE/VeriCCL" diff --exit-code HEAD --
"$PY" -V
"$CUDA_HOME/bin/nvcc" --version
"$MPI/bin/mpirun" --version
"$PY" -c 'from repair import site; site.controller(); print(site.check_files())'
(cd xml && sha256sum -c SHA256SUMS)
(cd references && sha256sum -c SHA256SUMS)
df -h "$BASE"
df -i "$BASE"
```

`env.sh` 会进入 `$BASE/Repair`，清除旧通信变量并设置 `$PY`、`PYTHONPATH`、MPI 和动态库路径。请保留此环境运行附录，不加 `-I`，也不套用旧 `measure_pairs.py` 的干净 shell。若 shell 中断，先看第 7 节处理活动标记，再恢复本节变量。

### 3.2　首次取文档，不切换部署提交

只读取分支上的说明文件。已有 `manifest.json` 绑定部署 HEAD，不能为获得本文直接 `git pull`、`switch` 或重建清单。下载后的文档和脚本都在仓库外。已取过且脚本摘要相同的会话跳过此块。

```bash
test ! -e "$RUN"
mkdir -m 700 "$SUP"
git fetch --no-tags origin refs/heads/nicusage-backup
git rev-parse FETCH_HEAD > "$SUP/guide.commit"
git show FETCH_HEAD:docs/heat64-v3.md > "$SUP/guide.md"
if ! git cat-file -e "$REF^{commit}" 2>/dev/null; then
    git fetch --no-tags --depth=1 origin "$REF"
fi
git diff --exit-code "$REF" HEAD -- . ':(exclude)docs/**'
awk '/^```python$/ {active=1; next} active && /^```$/ {exit} active {print}' \
    "$SUP/guide.md" > "$SUP/heat64.py"
cat "$SUP/guide.commit"
printf '%s  %s\n' "$SCRIPT_SHA" "$SUP/heat64.py" | sha256sum -c -
```

若 GitHub 仅允许从指定入口读取，可在本机查看本文，按现场已有授权将附录唯一的 Python 代码块原文放到新目录 `$SUP/heat64.py`，用同一 SHA-256 验收。保留 UTF-8、LF 和末尾换行。部署 HEAD 若不同于基线，须能取到基线对象并通过上述 `git diff`。任何代码或 XML 差异都应先确认版本。不要在目标端登录外部发布工具。

### 3.3　预演，不启动 GPU 作业

```bash
printf '%s  %s\n' "$SCRIPT_SHA" "$SUP/heat64.py" | sha256sum -c -
"$PY" "$SUP/heat64.py" plan all
"$PY" "$SUP/heat64.py" replay all | tee "$SUP/replay.log"
test "$(grep -c '^ADMITTED .* 8$' "$SUP/replay.log")" -eq 8
```

`plan` 输出四对八份文件的完整摘要、实际执行几何、TB 和传输数。`replay` 重新构造原生调度，要求重新编码的 XML 与原文件逐字节一致，执行 VeriCCL 的八项准入检查，逐项要求 `valid`，并比对传输端点、channel、pass 和大小。每份都应打印 `ADMITTED <名称> 8`。回放需要初始代价模型完成准入，热图计算不读取预测时间。正式采集仍会重新核对这些条件。

如仍保留 `$BASE/runs/pairs-bw01/raw.csv`，`run` 和 `verify` 会校验它与原始交付表的 SHA-256。若历史表已按现场规定归档，脚本在 `fixed.json` 标记 `upstream_raw_checked=false`，沿用已核对的勾选清单和仓库 XML。此时在报告里写明现场未复核历史表。历史文件状态应在同一会话中保持不变。

## 4　按组执行，最后统一复核

### 4.1　双机窗口

```bash
"$PY" -m repair.run preflight --nodes 2
"$PY" "$SUP/heat64.py" run ag-2x8 --session "$S"
"$PY" "$SUP/heat64.py" run ar-2x8 --session "$S"
wc -l "$H"/2x8-*.csv
df -h "$BASE"
du -sh "$RUN" "$BASE/logs"
```

先看 `PASS ag-2x8-64`，再看 `PASS ar-2x8-64`。若暂时只有双机可用，在此结束当前窗口。四机就绪后按第 3.1 节恢复同一会话，复核脚本 SHA-256，再继续。

### 4.2　四机窗口

```bash
printf '%s  %s\n' "$SCRIPT_SHA" "$SUP/heat64.py" | sha256sum -c -
"$PY" -m repair.run preflight --nodes 4
"$PY" "$SUP/heat64.py" run ag-4x8 --session "$S"
"$PY" "$SUP/heat64.py" run ar-4x8 --session "$S"
```

四台从开始就有完整窗口时，也可在两项 preflight 均通过后用一条 `"$PY" "$SUP/heat64.py" run all --session "$S"` 代替四次 `run`。每组使用同一套站点检查和互斥锁。不要并行启动其他实验，尤其要避免两个拓扑争用 gpu2、gpu3。

### 4.3　运行时实际执行的工作

1. **锁定配对。** 只取第 1 节已选的 8 份，逐组固化 `selection.json` 和两份 XML。`nicrun heat`、`nicrun plot` 的原入口依赖六档候选筛选证据，无法直接读取这份手选表。本流程固定手选配对并另存结果，复用 Repair 的计时、设备采集、验证和绘图函数。不要补造筛选记录或调用整套 `nicrun all`。
2. **先做正确性检查。** 双机 16 ranks、四机 32 ranks。每个 XML 先一次 `-b 67108864 -e 67108864 -d float -g 1 -w 2 -n 3 -c 1`，AR 加 `-o sum`。每个 rank 都应正确加载对应 XML、识别 Simple 和指定 RoCE 设备、命中 5 次目标 MSCCL 调用，校验错误数为 0。出现 NCCL WARN、错卡、回退、缺 rank 或命中数异常即停止。
3. **单独测关闭跟踪的带宽。** 两侧三轮，按 I→F、F→I、I→F 交错。每轮独立 `mpirun`，改为 `-w 10 -n 20 -c 0`。只取 in-place algbw（GB/s），保留三次和中位数。关闭校验时 `#wrong` 为 `N/A`，正确性由前一步负责。`INFO` 日志不逐次计数调度命中。检查与计时都设 `VERICCL_TRACE_ENABLE=0`，检查模式的 `NCCL_DEBUG=TRACE` 是调试日志级别。
4. **采集设备轨迹。** 两侧各 5 次，按 I→F、F→I、I→F、F→I、I→F 交错。每次独立启动，预热 3 次，仅记录 1 次完整集合操作。核对全 rank 结果及清理回执，校准各 GPU 时间轴。只有 `native_msccl`、`global_complete=true`，且全部 rank 对齐、步骤齐全的记录进入热图。
5. **选择代表轨迹并作图。** 每侧把五次全局时长从短到长排序，取第三条完整轨迹。时长并列时按原始重复顺序稳定排序。两侧可选中不同重复，`chosen` 从 0 开始。保留其余四次，不拼接最快步骤、不逐格取中位数，也不根据 Final 是否更快重选样本。

四组合计 8 次正确性检查、24 次带宽计时、40 次独立轨迹采集。预检 MPI 和失败后重试另计。带宽对照通过 [bench.py](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/repair/bench.py) 和 [rank.py](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/repair/rank.py) 启动。MPI 使用 rankfile、`--bind-to none`、`pml ob1`、`btl tcp,self,vader`、`osc ^ucx`，TCP/OOB 限定 bond0，不与原带宽脚本的排除式网卡参数混用。

### 4.4　完成四组后的独立复核

```bash
"$PY" "$SUP/heat64.py" verify all --session "$S"
wc -l "$RUN/summary.csv" "$H"/{2x8-AG,2x8-AR,4x8-AG,4x8-AR}.csv
sha256sum "$RUN/summary.csv" "$H"/*.csv "$H"/*.pdf
```

要求四个 `PASS` 和最后的 `VERIFIED`。这条复核命令不启动 GPU 工作。它复验计时收据、两侧 XML、原始采集计划和完成报告、重复编号、全量传输以及图表摘要，再根据选中的设备事件独立重建 CSV 比对。第一次 `verify all` 可生成 `summary.csv`，已存在时必须与新计算逐字节一致。单独执行 `verify ag-2x8` 等仅检查一组，不签发四组汇总。

## 5　热度的物理含义与计算方法

### 5.1　从两端的实际步骤恢复一次传输

1. 在一次完整集合调用内，以 `sidecar.json` 的 `(rank, tb_id, step_index)` 映射到传输标识，按物理 pass 和方向配对发送、接收两端。核对操作、peer、channel、字节数和记录唯一性。原始记录需满足 `0 < tb_reach ≤ dependency_done ≤ transfer_start ≤ transfer_end`。不同 GPU 的原始时钟先对齐，不能直接相减。
2. 对每侧独立将最早 `tb_reach` 置零。该侧完成时间为全 rank 最晚 `transfer_end` 减去起点，落在时钟对齐报告的全局时长区间内。这里的完成时间与 nccl-tests 的平均调用时间分开报告。
3. 对一笔传输，`ready` 为发送端原始输入的零时刻，或同一 pass 中产生该输入的前驱在发送端完成的时刻。`start` 取发送端 `transfer_start`。机内 `end` 取发送端结束，机间取接收端结束。记录同时保留 `send_end`、`recv_end`。
4. 机间结束早于开始且超出双方时钟误差之和及数值容差时拒收。容差内的负时长收至零，保留等待区间。当机间结束减开始不超过两端误差之和时，累计到 `uncertain_inter`。报告中同时列出最大时间戳不确定度和此类笔数，当时间差与误差同量级时，无法可靠判断两个事件的先后。

### 5.2　从事件得到格值

热度表示一个**有向 GPU 对上已就绪、尚未完成的数据量**，单位 MiB。时间端点来自设备实测，端点之间的传输进度采用线性估计。它包含已就绪后的等待和传输中的剩余量，不能直接换算为物理 NIC 队列深度、链路利用率或网络阻塞时间。

- 对大小为 `b` MiB 的传输，`ready` 之前取零，`[ready,start)` 取 `b`，`[start,end)` 取 `b × (end − t)/(end − start)`，结束后取零。若 `end=start`，传输段面积为零。
- 同一 `src→dst` 叠加所有 channel 与 pass。两侧共用区间 `[0,T]`，`T` 取两条入选轨迹完成时间的较大者。均分 240 个时间桶，格值为桶内曲线积分除以桶宽。较早完成的一侧自然补零。保留时间尺度，不按各自完成比例拉伸。
- 例如 1 MiB 数据在 0.10 ms 就绪、0.14 ms 开始、0.18 ms 完成。它在 0.10–0.14 ms 的平均贡献是 1 MiB，在 0.14–0.18 ms 是 0.5 MiB，总面积是 0.06 MiB·ms。可用 `Σ b × [(start−ready) + (end−start)/2]` 核对所有格值乘桶宽的总和，先统一时间单位。
- 每台保留 8×7=56 条机内有向边，机间取入选两侧实际边的并集。先机内后机间，各按 `(src,dst)` 排序。某一侧没有走过的边可填零，采集缺步必须报错。

### 5.3　读图和报告比较

每张图左右共享 rank 行、时间尺度和色标。使用仓库默认的 18.78 英寸页宽、7.52 英寸单面板宽和每行 18.5 pt 的行高，保持 240 列原始格值，禁止平滑。左为 Initial，右为 Final。`Rank` 标出 `src→dst`，`Intra` 与 `Inter` 分区，横轴 `Time (ms)`，竖虚线标出本侧完成时间。白到深红、`gamma=0.5`，每张图按两侧最高格值向上取整确定 `vmax_MiB`。峰值 ≤18 时按 2 MiB，超过 18 且小于 40 时按 5 MiB，其余按 10 MiB。不同图之间按数值比较。

报告每组的完整时长、峰值、机内和机间积分、机间累计面积最大的有向边。建议同时给出新对照 `median(F)/median(I)` 和轨迹时长比 `T_I/T_F`，各项独立判断，比值大于 1 分别表示对照带宽提高、跟踪耗时缩短。按 `Final − Initial` 计算面积变化，初值为零时只报绝对变化。热点可能转移，按同一对 `src,dst` 回查两侧。若必要，另列并列最大边。面积受传输路径、数据量、等待和服务时长共同影响，不能仅凭颜色或单一峰值断言因果。

## 6　现场验收与文件定位

### 6.1　每次完整调用应有的记录数

下列数值从八份 XML 回放得到，均为单次集合调用的结构校验值。传输按逻辑操作与 pass 计一次，端点按发送和接收各计一次。最后两列每组只有一个数字，左右面板共用一份表。

| 组 | 传输笔数 I → F | 其中机间 I → F | 端点条数 I → F | 机内 + 机间并集 | CSV 行数含表头 |
|---|---:|---:|---:|---:|---:|
| 2×8 AG | 960 → 1920 | 64 → 128 | 1920 → 3840 | 112 + 16 = 128 | 30,721 |
| 2×8 AR | 1920 → 3840 | 128 → 256 | 3840 → 7680 | 112 + 16 = 128 | 30,721 |
| 4×8 AG | 992 → 1984 | 96 → 192 | 1984 → 3968 | 224 + 32 = 256 | 61,441 |
| 4×8 AR | 3968 → 7936 | 384 → 768 | 7936 → 15872 | 224 + 64 = 288 | 69,121 |

正式 CSV 共 13 列。`row` 从 1 开始，`src`、`dst` 是全局 rank，`link_class` 取 `intra` 或 `inter`，每条边的 `bin` 连续为 0–239。起止与完成时间用 ms，格值用 MiB。行数等于 `1 + 240 × 有向边数`。

```text
row,src,dst,link_class,bin,t_start_ms,t_end_ms,measured_initial_MiB,measured_initial_end_ms,measured_final_MiB,measured_final_end_ms,vmax_MiB,gamma
```

### 6.2　正式目录

以下路径均相对 `$RUN`。四组实际 case 名为 `ag-2x8-64`、`ar-2x8-64`、`ag-4x8-64`、`ar-4x8-64`。

| 位置 | 验收重点 |
|---|---|
| `fixed.json`、`site-2.json`、`site-4.json` | 脚本、库、版本、部署清单、分配与设备身份。现场留存，含环境信息 |
| `cases/<case>/selected/` | `selection.json` 记录编号、原文件名、完整摘要、来源尺寸、物理参数。`initial.xml`、`final.xml` 是原封不动的副本 |
| `cases/<case>/formal/<side>/{check,0,1,2}/` 和 `cases/<case>/result.json` | 每组 8 个不同的启动 token，命令、校验与三次 in-place 对照，绑定同一个选择记录摘要 |
| `events/<case>/` | `binding.json`、`metadata.json`、两份 sidecar、`initial-0.json` 至 `initial-4.json` 和 `final-0.json` 至 `final-4.json`、`audit.json`。按 `examples/heat/output/` 下的原计划和原生报告复查 |
| `热图/` | 每个图名保留 `.csv`、`.pdf`、`.audit.json`、`.plot.json`，共 16 个文件。后两者用于现场核查十条轨迹和 CSV、PDF 摘要 |
| `summary.csv` | 1 行表头 + 8 行端点。每行对应一个 XML，包含 3 次对照带宽及中位数、5 次轨迹时长（µs）、入选编号、结束时间（ms）、时钟误差、机间不确定笔数、两类积分（MiB·ms）、机间热点、峰值、色标和文件摘要 |

除 `verify all` 外还要看图。核对标题、左右方向、行标签、分界、峰值和虚线，确认无遮挡、裁切和错位。没有授权查看 PDF 时，在获准的本地明文重绘后复核。自动验收检查 PDF 文件头及摘要，不能代替图面检查。

如对方需要历史 17 列顺序，可另存兼容表，4 个模型字段留空。禁止用模型值、额定带宽、测得的整次 algbw 或旧图格值补数据。可用下列命令在**独立目录**重绘，保留已验收的原图。

```bash
"$PY" -m repair.plot "$H" --output-dir "$RUN/另行绘图" \
    --compat17-dir "$RUN/热图-兼容17列"
```

默认寻找 Times New Roman，缺少时回退 STIXGeneral。若 `$BASE/fonts/labels.ttf` 与 `labels-bold.ttf` 已按许可安装，附录绘图时将自动使用该目录，手工重绘另加 `--fonts "$BASE/fonts"`。无需修改系统字体。

## 7　失败处理、恢复与空间

| 现象 | 处理 |
|---|---|
| 清单、脚本、配对或 XML 摘要不一致 | 停在核对阶段，确认原始版本、压缩包和会话。`raw.csv` 字节差异也先核对来源和换行。保留现场，不编辑摘要、头部或旧文件来通过校验 |
| GPU 忙、节点身份错误、SSH 或 MPI 卡住 | 等待授权窗口，核对容器内身份、bond0、已核实的主机密钥和 rankfile。确认没有误选 Docker 网桥，不改网络配置或 SSH 校验策略 |
| `#wrong`、rank、dispatch 或原生检查失败 | 保存该轮的 stdout、rank 日志和所属 case。先排查是否混入 agtestlib、系统 NCCL、错误缓冲或 HCA。停止该组，保留原 XML、TB 上限和正确性检查 |
| 时钟逆序、步骤缺失、重复、溢出或收据不完整 | 对照 sidecar、capture ID、时间边界和原始报告。缺任一有效重复时该组尚未完成。禁止删掉慢样本、用其他组代替或补零 |
| Final 变慢或低值明显 | 结构和正确性合格就如实保存全部数据。记录资源争用、时钟误差和波动，必要复核另开独立会话，完整保留前次结果 |
| 磁盘或 inode 不足 | 暂停新作业。通过 `df -h`、`df -i`、`du -sh` 定位。沿用仓库对验收后日志的压缩和已正常结束的原生任务归档，不删除本次来源、审计文件、历史带宽或任何其他作业 |

**发生中断时按顺序处理。**

1. 在 gpu3 只读查看 `cat /root/repair-a100/in-progress.json`（若存在）。检查本次会话与失败位置。每台参与容器确认属于本次作业的 MPI、nccl-tests 和 native 进程已退出，GPU 已释放，远程工作已结束，相关释放回执完整。资源状态不明时保持停止。
2. 仅当上述条件全部成立，且标记属于本会话时，才按 [nic.md 第 9 节](https://github.com/SlienceZDL/Repair/blob/1d575a903dce4baea597d86ea97bf0ccd4cb5397/docs/nic.md) 将旧标记另存。下列块只用于该情形。它要求已恢复本次 `S`，并在互斥锁内复核归属。

```bash
source /root/repair-a100/Repair/env.sh || exit 1
S=heat64v3-01   # 必须改为刚才中断的实际会话
(
    set -euo pipefail
    exec 9>>"$BASE/controller.lock"
    flock -n 9
    "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get("session")==sys.argv[2] and d.get("profile")=="fixed-heat64-v3" else 1)' "$BASE/in-progress.json" "$S"
    mv -n "$BASE/in-progress.json" "$BASE/interrupted-$S-$(date +%s).json"
)
```

3. 重新执行 `3.1`，检查脚本摘要并做对应节点数的 preflight，重跑第 4 节同一组命令。已封存的完整计时、轨迹和图会复核复用，未完成的项目继续执行。若版本、设备身份、分配或已封存证据变化，保留原会话，换新会话重新建立可比较的证据。不要跨会话拼接。

## 8　最终交付和授权明文回传

### 8.1　交付清单

在 gpu3 的 `$RUN` 下准备下列 10 项。审计 JSON、XML、原始事件、设备信息、执行日志和运行脚本另行原位保留。若只有部分组完成，报告中分别标明已完成和未完成项，未通过的组不得以正式图交付。

```text
热图/2x8-AG.csv    热图/2x8-AG.pdf
热图/2x8-AR.csv    热图/2x8-AR.pdf
热图/4x8-AG.csv    热图/4x8-AG.pdf
热图/4x8-AR.csv    热图/4x8-AR.pdf
summary.csv
report.md
```

`summary.csv` 由 `verify all` 生成。实验执行人根据原始记录填写 `report.md`。下表是报告正文的最小结构，数值列均按 Initial → Final，保留单位，完整重复值可引用同目录汇总表。

| 组 | 编号 | 新对照中位数 GB/s | F/I | 入选序号与时长 ms | 机内 / 机间面积 MiB·ms | 峰值 MiB 与机间热点 | 时钟误差 µs、短区间数和异常 |
|---|---|---|---|---|---|---|---|
| 2×8 AG | A012 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| 2×8 AR | B036 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| 4×8 AG | B054 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| 4×8 AR | A088 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |

报告另写明日期、会话名、两仓库提交号、指南提交与脚本摘要、节点别名与 rank 顺序、实际库和 HCA、缓冲、字体、版本及授权窗口。列出历史记录是否复核、对照和采集是否完整、失败或中断次数、低值和已知差异。用实际时间桶举例说明热点是否转移或等待是否缩短，并列出支持该判断的 `src→dst`、时间范围及格值。若要区分等待和传输贡献，回到设备事件分别积分。附四张图和数据表的摘要、`verify all` 结果及图面检查状态。不得把旧带宽、示例值或测试轨迹写进新实测列。

复核通过后可运行下列命令，在会话目录生成已填入实测数值的 `report.md` 草稿。它不覆盖同名文件。检查终端记录和图面，补齐草稿末尾的现场信息后再交付。

```bash
"$PY" - "$RUN" "$SUP" <<'PY'
import csv, json, sys
from pathlib import Path
from repair.plan import sha
run, tools = map(Path, sys.argv[1:])
cfg = json.loads((run/"fixed.json").read_text())
with (run/"summary.csv").open(newline="") as stream:
    rows = list(csv.DictReader(stream))
order = ["ag-2x8-64","ar-2x8-64","ag-4x8-64","ar-4x8-64"]
if [(r["case"],r["side"]) for r in rows] != [(c,s) for c in order for s in ("initial","final")]:
    raise SystemExit("请先执行 verify all")
commit = tools/"guide.commit"
lines = ["# A100 64 MiB 热力图实验报告（待人工核对）", "",
         f'会话 {run.name}，Repair {cfg["kit"]}，VeriCCL {cfg["vericcl"]}。',
         f'指南 {commit.read_text().strip() if commit.exists() else "待填"}，脚本 SHA-256 为 {cfg["code_sha"]}。',
         f'kitlib SHA-256 为 {cfg["library_sha"]}，HCA 为 {cfg["hca"]}，缓冲为 16 MiB。',
         '历史 raw.csv 现场摘要核对' + ('通过。' if cfg["upstream_raw_checked"] else '未执行。'),
         "双机为 gpu2、gpu3，四机为 gpu0、gpu1、gpu2、gpu3。每机按顺序分配 8 个 rank。",
         "以下各列按 Initial → Final。完整独立重复值见 summary.csv。", "",
         "| 组 | 编号 | 对照 GB/s | F/I | 入选编号 | 结束 ms | 时长 I/F | 机内面积 | 机间面积 | 峰值 MiB | 机间热点 | 误差 µs | 短区间数 |",
         "|---|" + "---|"*12]
for i in range(0,8,2):
    a,b = rows[i:i+2]
    def pair(k):
        return " → ".join(format(float(r[k]),".6g") for r in (a,b))
    def ratio(k,x,y):
        return format(float(x[k])/float(y[k]),".4f")
    hot = " → ".join(f'{r["inter_top_src"]}→{r["inter_top_dst"]}' for r in (a,b))
    fields = [a["case"], a["choice"], pair("control_median_GBs"),
              ratio("control_median_GBs",b,a), pair("chosen"), pair("end_ms"),
              ratio("end_ms",a,b), pair("intra_area_MiB_ms"), pair("inter_area_MiB_ms"),
              pair("peak_MiB"), hot, pair("clock_error_us"), pair("uncertain_inter")]
    lines.append("| " + " | ".join(fields) + " |")
lines += ["", "面积单位为 MiB·ms。机间热点取该侧面积最大的一条有向边。", "",
          "## 文件 SHA-256", ""]
for p in [run/"summary.csv", *sorted((run/"热图").glob("*.csv")), *sorted((run/"热图").glob("*.pdf"))]:
    lines.append(f"- {p.relative_to(run)}  {sha(p)}")
lines += ["", "## 现场核对", "", "- 日期、授权窗口、实际版本与字体待填。",
          "- 四组复核结果、正确性、采集完整性、图面检查与异常待填。",
          "- 历史五个 HCA 与新四个 HCA、库差异、A088 低值及对照波动待说明。",
          "- 各组热点时段、修复前后变化和结论范围待分析。"]
with (run/"report.md").open("x", encoding="utf-8") as out:
    out.write("\n".join(lines)+"\n")
print(run/"report.md")
PY
```

### 8.2　需要在本地重绘时

**目标端只允许人工复制已获准的终端明文。** 优先核对报告和 8 行汇总。确认脱敏及授权后，可在终端用 `sed -n '1,9p' "$RUN/summary.csv"` 查看汇总，报告只复制获准段落。整张热图只有在明确允许全部表格明文时才分页复制。以下为一个文件的操作。

```bash
F="$H/2x8-AG.csv"
"$PY" -m repair.plain "$F" --rows 500
"$PY" -m repair.plain "$F" --rows 500 --page 1
```

先记下 `normalized_sha256`、行数和页数。逐页给 `--page` 填入从 1 开始的页号，首次仅复制一个表头，其后按原序拼接纯数据，避免复制状态行和终端提示符。每页最多 500 行，四个文件依次为 62、62、123、139 页。若不允许复制完整表格，只交付授权摘要，原图与完整数据留在容器。禁止传 PDF、ZIP、二进制、编码内容、环境清单或原始日志。

下面仅在**接收端本地**执行。用上述 Repair 基线或仅文档变化的副本，在仓库根目录运行。准备带 Matplotlib、NumPy 的 Python 3.12，将手工还原的四个 CSV 放在独立目录 `$HOME/heat64-v3/热图`。依次输入各自现场记录的规范化摘要。校验通过再绘制，不要覆盖仓库参考文件。

```bash
set -euo pipefail
DEST="$HOME/heat64-v3"
for name in 2x8-AG 2x8-AR 4x8-AG 4x8-AR; do
    read -r -p "$name normalized_sha256 = " HASH
    [[ "$HASH" =~ ^[0-9a-f]{64}$ ]]
    python3.12 -m repair.plain "$DEST/热图/$name.csv" --rows 500 --check "$HASH"
done
python3.12 -m repair.plot "$DEST/热图" --output-dir "$DEST/图"
```

规范化摘要会消除 BOM、行尾空白和换行差异。它与原始文件的字节摘要分别记录。字体和渲染环境可能改变本地 PDF 字节，复现时核对归一化 CSV、图面、时间轴和色标。目标服务器的原 PDF 摘要用于现场验收。

## 附录　固定配对运行脚本

第 3.2 节直接提取下方代码。脚本仅为这四对固定输入设计，导入上述基线的内部接口。`plan`、`replay` 不启动 GPU。`run` 使用真实站点保护和实际测量路径。`verify` 复查已生成的证据，现场验收要求原生设备采集记录。

```python
"""Fixed A100 pairs. Run from a private directory outside the deployed kit."""
import argparse
import csv
import fcntl
import io
import math
import re
import statistics
import tempfile
from pathlib import Path

from repair import binding, grid, nic, nic_catalog as catalog, nic_heat, nic_plot
from repair import nicxml, plain, plot, site
from repair.plan import BASE, CASES, HOSTS, LIB, M, NETWORK, PIN, read, require, sha
from repair.selection import SIDES

# selection, pair suffix, initial, final, source sizes, transfers I/F, inter-link union
FIXED = {
    "ag-2x8": ("A012", "p0023", 7, 12, [16, 64], [960, 1920], 16),
    "ar-2x8": ("B036", "p0067", 36, 48, [256], [1920, 3840], 16),
    "ag-4x8": ("B054", "p0001", 1, 3, [1024, 2048], [992, 1984], 32),
    "ar-4x8": ("A088", "p0056", 35, 44, [64, 256], [3968, 7936], 64),
}
BASELINE = "1d575a903dce4baea597d86ea97bf0ccd4cb5397"
VERSION = "9057c7a4f52636447b4157a0c28da159269f7ba3"
SELECTION = "f2158d3dd8b94f7ef0a3e1b40ca59977f55030dc6dd73ad922577c4171bf9922"
BW_RAW = "a2bf6d297097a22a95e76acacd5a0c0f6ee4fbb305dfa0d95076aa3f0771bc3c"


def files_for(c):
    label, suffix, ini, fin, sizes, counts, inter = FIXED[c.group]
    prefix = "vericcl-" + c.group + "-"
    i, f = prefix + str(ini), prefix + str(fin)
    key = catalog.key(i, f)
    require(key in catalog.catalog()["pairs"], "unknown or excluded pair")
    require(sorted(catalog.historical()["pairs"][key]["source_mib"]) == sizes, "size provenance")
    with catalog.LEDGER.open() as stream:
        rs = [r for r in csv.DictReader(stream) if r["pair_id"] == prefix + suffix]
    require(sorted({int(r["case"].split("-")[-1]) for r in rs}) == sizes, "wrong ledger")
    pair = dict(case=c.name, choice=label, choice_csv_sha=SELECTION, pair_id=prefix+suffix,
                initial=i, final=f, source_mib=sizes, buf=16, size_bytes=64*M,
                xml={}, geometry={}, hosts=list(HOSTS[c.nodes]), index_sha=catalog.INDEX_SHA)
    files, edges = {}, set()
    for side, count in zip(SIDES, counts, strict=True):
        name = pair[side]
        raw, geo = catalog.xml(name, c, 16)
        digest = catalog.digest(raw)
        require(all(r[side] == name and r[side+"_sha256"] == digest
                    and r["checks"] == "valid/valid" for r in rs), "wrong XML")
        previous = BASE / "runs/pairs-bw01/xml" / c.group / (name + ".xml")
        if previous.exists():
            require(sha(previous) == digest, "historical XML differs from kit")
        peak = nicxml.check_launch(raw, c)
        require(geo["passes"] == 1, "unexpected pass")
        pair["xml"][side], pair["geometry"][side], files[side] = digest, geo, raw
        moves = nic_plot.expected(c, pair, side)
        require(len(moves) == count, "transfer count")
        edges.update((s, d) for s, d, _, _ in moves.values() if s//8 != d//8)
        print(c.name, label, side, name, digest, geo, "TB", peak, "events", count, flush=True)
    require(len(edges) == inter, "inter edge set")
    return pair, files


def freeze_folder(exp, c, pair, files, create):
    folder = exp.point(c) / "selected"
    if create:
        folder.mkdir(parents=True, exist_ok=True)
    for side in SIDES:
        path = folder / (side + ".xml")
        if create and not path.exists():
            with path.open("xb") as out:
                out.write(files[side])
        require(not path.is_symlink() and sha(path) == pair["xml"][side], "changed selection")
    meta = folder / "selection.json"
    if create:
        binding.bind(meta, pair)
    require(read(meta) == pair, "selection mismatch")


def verify_plot(exp, c, pair, identity, make, seen):
    root = exp.results
    exp.heat(c, pair, identity, verify=True)
    csvfile, series, receipts, records = nic_plot.inspect(root, c, pair, identity)
    if make and not csvfile.with_suffix(".plot.json").exists():
        fonts = BASE / "fonts"
        use_fonts = all((fonts / n).is_file() for n in ("labels.ttf", "labels-bold.ttf"))
        nic_plot.draw(root, c, pair, identity, fonts=fonts if use_fonts else None)
    pdf, audit = csvfile.with_suffix(".pdf"), csvfile.with_suffix(".audit.json")
    hashes = read(csvfile.with_suffix(".plot.json"))
    require(hashes == dict(csv_sha=sha(csvfile), pdf_sha=sha(pdf),
                           audit_sha=sha(audit), source=grid.SOURCE), "plot digest")
    require(pdf.read_bytes().startswith(b"%PDF-"), "PDF header")
    with tempfile.TemporaryDirectory(dir=csvfile.parent) as t:
        again = Path(t) / csvfile.name
        info = grid.grid(again, c, series)
        require(sha(again) == sha(csvfile), "grid mismatch")
    events = root / "events" / c.name
    require(read(audit) == dict(**info, binding=identity, captures=records,
                                native_receipts=receipts, source_audit_sha=sha(events/"audit.json"),
                                csv_sha=sha(csvfile)), "plot audit")
    require(info["links"] == 56*c.nodes + FIXED[c.group][-1], "link count")
    require(len(plain.lines(csvfile)) == 1+info["links"]*240, "grid length")
    for side in SIDES:
        for n in range(5):
            token = read(events / f"{side}-{n}.json")["capture"]
            require(token not in seen, "reused capture")
            seen.add(token)
    return csvfile, records, info


def describe(csvfile, records, pair, data, info):
    keys, split, values, _, horizon = plot.load(csvfile)
    for j, side in enumerate(SIDES):
        rec = records[side]
        y, dt = values[j], horizon / grid.BINS
        by_link = [math.fsum(y[k:k+grid.BINS])*dt for k in range(0, len(y), grid.BINS)]
        hot = max(range(split, len(keys)), key=by_link.__getitem__)
        yield dict(case=pair["case"], choice=pair["choice"], pair_id=pair["pair_id"],
                   side=side, xml=pair[side]+".xml", xml_sha=pair["xml"][side],
                   buffer_MiB=16, control_median_GBs=statistics.median(data[side]),
                   **{f"control_{idx}_GBs":v for idx,v in enumerate(data[side])},
                   **{f"trace_{idx}_us":v for idx,v in enumerate(rec["times_us"])},
                   chosen=rec["chosen"], end_ms=rec["times_us"][rec["chosen"]]/1000,
                   clock_error_us=rec["uncertainty_us"], uncertain_inter=rec["uncertain_inter"],
                   intra_area_MiB_ms=math.fsum(by_link[:split]),
                   inter_area_MiB_ms=math.fsum(by_link[split:]),
                   inter_top_src=keys[hot][0], inter_top_dst=keys[hot][1],
                   inter_top_area_MiB_ms=by_link[hot], peak_MiB=max(y),
                   vmax_MiB=info["vmax_MiB"], links=len(keys), csv_sha=sha(csvfile),
                   pdf_sha=sha(csvfile.with_suffix(".pdf")))


def finish(root, rows):
    require(len(rows) == 8, "need four complete groups")
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator=chr(10))
    writer.writeheader()
    writer.writerows(rows)
    target = root / "summary.csv"
    if target.exists():
        require(target.read_bytes() == stream.getvalue().encode(), "summary changed")
    else:
        with target.open("xb") as out:
            out.write(stream.getvalue().encode())
    print("VERIFIED", target, sha(target))


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("action", choices=["plan", "replay", "run", "verify"])
    arg.add_argument("group", choices=[*FIXED, "all"])
    arg.add_argument("--session", default="heat64v3-01")
    args = arg.parse_args()
    require(PIN == VERSION, "VeriCCL pin")
    require(re.fullmatch("heat64v3-[A-Za-z0-9]{1,12}", args.session), "session name")
    cases = [CASES[g+"-64"] for g in FIXED if args.group in (g, "all")]
    if args.action in ("plan", "replay"):
        for c in cases:
            pair, _ = files_for(c)
            if args.action == "replay":
                with tempfile.TemporaryDirectory() as temp:
                    for side in SIDES:
                        inp, bundle = nic_heat.decode(Path(temp)/side, c, pair[side], 16)
                        require(bundle.xml_sha256 == pair["xml"][side] and
                                nic_heat.heat.expected_transfers(bundle, inp) ==
                                nic_plot.expected(c, pair, side), "replay endpoints")
                        print("ADMITTED", pair[side], len(bundle.checks), flush=True)
        return
    site.controller()
    with (BASE/"controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (BASE/"in-progress.json").exists(), "resolve prior launch first")
        manifest = site.check_files()
        kit = read(BASE/"manifest.json")["kit"]
        if kit != BASELINE:
            site.command(["git","-C",site.KIT,"diff","--exit-code",BASELINE,"HEAD","--",
                          ".",":(exclude)docs/**"])
        history = BASE / "runs/pairs-bw01/raw.csv"
        if history.exists():
            require(sha(history) == BW_RAW, "unexpected pairs-bw01 raw.csv")
            print("Historical raw.csv digest verified")
        else:
            print("Historical raw.csv absent. Using the frozen selection and repository XML.")
        root = BASE / "runs" / args.session
        do_run = args.action == "run"
        require(root.resolve() == root, "session symlink")
        cfg = dict(protocol="fixed-heat64-v3", code_sha=sha(Path(__file__)), kit=kit,
                   vericcl=PIN, selection_sha=SELECTION, buffer_bytes=16*M,
                   manifest_sha=manifest, library_sha=sha(LIB/"libnccl.so.2"), hca=NETWORK,
                   upstream_raw_checked=history.exists())
        if do_run:
            require(not root.exists() or (root/"fixed.json").is_file(), "occupied session")
            binding.bind(root/"fixed.json", cfg)
        require(read(root/"fixed.json") == cfg, "session changed")
        exp = nic.Experiment(root, "16", {})
        exp.results = root  # runs/<session>/events/... is a supported archive layout
        exp.protocol = cfg["protocol"]
        used, seen, rows = set(), set(), []
        for c in cases:
            pair, files = files_for(c)
            freeze_folder(exp, c, pair, files, do_run)
            if do_run and not (exp.point(c)/"result.json").exists():
                exp.perform(c, "fixed-control", lambda: exp.time(c, pair))
            data, identity = exp.measured(c, pair, used)
            devices = root / f"site-{c.nodes}.json"
            snapshot = read(devices)
            require(set(snapshot) == set(pair["hosts"]) and
                    all(x["manifest"] == manifest for x in snapshot.values()), "site mismatch")
            identity.update(protocol=exp.protocol, fixed_sha=sha(root/"fixed.json"),
                            site_sha=sha(devices),
                            choice=pair["choice"], upstream_raw_sha=BW_RAW)
            if do_run and not (root/"events"/c.name/"audit.json").exists():
                exp.perform(c, "fixed-trace", lambda: exp.heat(c, pair, identity))
            path, records, info = verify_plot(exp, c, pair, identity, do_run, seen)
            rows.extend(describe(path, records, pair, data, info))
            print("PASS", c.name, sha(path), flush=True)
        if args.group == "all":
            require(len(used) == 32 and len(seen) == 40, "missing launches")
            finish(root, rows)


if __name__ == "__main__":
    main()
```
