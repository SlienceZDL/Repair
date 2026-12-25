# NICusage 历史调度配对实验 · A100 2×8 / 4×8

**本分支的入口是 [完整运行指南](docs/nic.md)。** 从 72 份历史 XML 中筛选相近调度，在目标容器中独立复测带宽并生成四组 64 MiB 热图。跳过校准、求解、修复及单步 128 KiB 下限。Initial 和 Final 来自性能匹配，报告时须标明比较来源。

| 入口 | 交付内容 |
|---|---|
| [72 份原件与 644 对结构评分](references/nicusage.zip) | [NICusage 来源](https://github.com/SlienceZDL/NICusage/tree/e9b9785a09060e0abf8d19de02fb63d72bb70c7b/xml)及原始 SHA-256 |
| [432 份可直接执行的分尺寸 XML](references/nicusage-sizes.tar.xz) | 每份仅调整消息范围，附 manifest.csv 和[包校验和](references/NIC-SHA256SUMS) |
| [批量脚本](repair/nic.py) · [MPI 启动](repair/bench.py) · [联合筛选](repair/nic_select.py) | [A100 参考表](references/A100-Algbw.md) ±5%，AG 比值 1.15–1.30，AR 比值 1.20–1.40。两列随尺寸严格递增，在可行曲线中优先最大化调度相似度 |
| [设备采集](repair/heat.py) · [现场绘图](repair/nic_plot.py) | 复用 64 MiB 正式 XML 和缓冲。两侧各采 5 次 MSCCL 轨迹，CSV、时间窗、色标和结束线只使用实测数据。PDF 标记 NIC matched pair |

只在获准的已有容器内运行。gpu3 负责控制，双机使用 gpu2、gpu3，四机使用 gpu0 至 gpu3。已部署用户按指南第 2 节更新。首次部署按第 3 节准备。目标端禁止向外上传文件。

正式带宽测完后，在 gpu3 执行 `nicrun heat` 和 `nicrun plot`。若已运行 `nicrun all`，只需执行 `nicrun plot`。默认输出 13 列实测表，加 `--compat17` 可另存旧列序的兼容表。会话设置见[第 4.1 节](docs/nic.md)，旧版已有轨迹的重绘方法见[第 7.3 节](docs/nic.md)。

在本分支根目录可先用 Python 3.12 离线核对所有 XML 和批次数。

```bash
python3.12 -m repair.nic plan --buffers full
```

下方保留 [main](https://github.com/SlienceZDL/Repair/tree/main) 的合成与修复说明，供需要真实修复前后证据时参考。执行本分支的历史配对请使用上方独立指南。

---

## 原版 VeriCCL 合成与修复实验（独立流程）

这套教程在已有的授权容器内，从设备标称参数开始，完成 **初始合成 → 在线逐链路测算与校准 → 验证 → 局部求解修复 → 实机选优 → 独立测量与绘图**。VeriCCL 基于 `48a4168`，本版固定为 [9057c7a](https://github.com/SlienceZDL/VeriCCL/commit/9057c7a4f52636447b4157a0c28da159269f7ba3)。本仓库提供调用程序、测试、教程和[六份历史参考文件](references/README.md)。需要独立读取该提交的权限。

| 项目 | 实验设计 |
|---|---|
| 算子 | AllGather（AG）和 AllReduce（AR，sum），float32，in-place |
| 规模 | gpu2 + gpu3 共 16 个 rank，gpu0 + gpu1 + gpu2 + gpu3 共 32 个 rank，每卡一个进程 |
| 带宽 | 每组 4、16、64、256、1024、2048 MiB，24 对 XML，正式报告取 nccl-tests 第 11 列 algbw 的三次中位数 |
| 性能验收 | 每档 Final 相对 `A100-Algbw.md` 对应的 VeriCCL 值偏差不超过 ±5%。在每个算子和规模内，Initial、Final 两列均须随 size 严格递增 |
| 热图 | 四组各自复用带宽实验选定且正式计时的 64 MiB XML 对和缓冲设置，每侧取 5 条完整轨迹中总时长居中的一条。CSV 只含实测结果，PDF 并排显示 Initial / Final |
| 控制端 | gpu3 容器负责启动、CPU 求解和保存证据，双机与四机都使用其全部 8 张 GPU |

**执行顺序**　[部署和身份核对](docs/setup.md) → [试跑和核对参考列](docs/run.md) → [联合选优与独立验收](docs/selection.md) → [实验口径和适用边界](docs/method.md)。首次运行请通读部署页，使用隔离的 Python 3.12。现场命令均由操作者在已有授权容器内运行。gpu3 自动读取仓库内的参考表，无需手工粘贴。

**已部署旧版或试跑超时**　请先读[升级、压缩旧会话和重试](docs/recovery.md)。新版逐链路校准会过滤异常计时、独立补测拟合缺口，限制并发组合数，并为原生验证预留时间。每次求解结束并核实资源释放后，在本容器内无损压缩原始大文件。

**跨规模和跨消息量复用**　同一会话内自动查找同算子、同缓冲的已封存模型。四机可用时，求解器按同算子、同总量先做四机再做双机。gpu2 和 gpu3 上仍会核验设备、抽测并补齐缺口。单步从 128 KiB 开始逐次翻倍，测点独立于总消息量。默认 AG 测到 2 MiB，AR 包含 2 MiB 并测到 8 MiB。小消息优先少切分，修复阶段保持 128 KiB 下限。参见[运行示例、复用判据和回执](docs/reuse.md)。

## 参考文件

- [A100-Algbw.md](references/A100-Algbw.md) 提供选优和验收使用的 24 个带宽参考值。
- [修复前后algbw.csv](references/修复/修复前后algbw.csv) 仅保留 2×8 的 AG 和 AR 共 12 行数据，展示历史五列带宽表的格式。
- 2×8 AG [热图 PDF](references/热图/2x8-AG.pdf) · [CSV](references/热图/2x8-AG.csv) 和 2×8 AR [热图 PDF](references/热图/2x8-AR.pdf) · [CSV](references/热图/2x8-AR.csv) 供比对排版和[核对格式](references/README.md)。

## 交付物

在 gpu3 的 `/root/repair-a100/runs/main/` 下生成以下文件。中间数据和原始日志仍在授权容器内。

```text
修复/修复前后algbw.csv
修复/A100-comparison.csv    修复/assessment.json
热图/2x8-AG.csv    热图/2x8-AG.pdf
热图/2x8-AR.csv    热图/2x8-AR.pdf
热图/4x8-AG.csv    热图/4x8-AG.pdf
热图/4x8-AR.csv    热图/4x8-AR.pdf
selection.csv
groups/<组名>-<profile>.json
events/<组名>-64/{binding.json,audit.json}
cases/<组名>-<MiB>/selected/{initial.xml,final.xml,initial.sidecar.json,final.sidecar.json,selection.json}
```

`selection.csv` 逐份记录 NCCL_BUFFSIZE 的实际字节数、channel、chunk、单步大小、轮数、SHA-256、预测与实测值。`cases/ag-2x8-64/selected/` 是一个完整例子。每个 size 分开合成和实测，同一组的六档联合选优。五列原表保持原格式，另表列出相对偏差和相邻两档的差值。

## 已部署后的正式命令

完成 [部署](docs/setup.md)、[试跑和参考值核对](docs/run.md) 后，在四机独占窗口内执行。`main` 是一次实验的会话名。默认先运行 260 组完整合成，只有选优无解的组追加搜索，总上限 564 组。

```bash
source /root/repair-a100/Repair/env.sh
"$PY" -m repair.targets check &&
"$PY" -m repair.run preflight &&
"$PY" -m repair.run all --session main --profile wide &&
"$PY" -m repair.plot "$BASE/runs/main/热图"
```

验收通过时应有 `near=24`、`initial_up=20`、`final_up=20`。无可行组合时查看 `groups/`。正式复测未达标时保留原始结果，返回 2，按[诊断步骤](docs/selection.md)单独绘图。GPU 被占用或磁盘满时使用 [分批方案](docs/run.md)。精确复刻 Times New Roman 字形时，在有授权字体的环境给绘图命令附加 `--fonts 目录`。不需要 pandas、gnuplot 或图形桌面。

## 安全与证据边界

- 自行登录已有容器。外部只作获准的低权限只读检查。脚本不创建、进入、重启容器，不接触宿主机配置，不改驱动、路由、网卡、系统库、其他用户进程或全局 Python。
- 只在 gpu3 下载源代码和依赖。分发仅从 gpu3 到已确认的同组容器。测量和 MPI 需要节点间通信，VeriCCL 通过内部 SSH 会话把测量回执和轨迹汇总到 gpu3。若连这种组内回传也未获许可，停在部署前。本项目没有数据外发、远端提交、外部日志服务或反向 scp 步骤。对外只允许在终端查看并手动复制获准的明文。
- 旧实验的表头、计量单位、聚合办法和图面样式可复用。旧热图采用 V100 和 256 MiB。本次用 A100、64 MiB，保留实际拓扑的行，按同样的行高延长页面。正式带宽实验仍覆盖 2×8 和 4×8。
- 在已测候选中，选择满足相近与严格递增条件且 **六档 Final 带宽几何平均值最高** 的组合。Initial 与 Final 始终来自同一 trial，使用相同缓冲配置。保留不变的 XML、负收益及单档更快的对照。±5% 是这套流程对“相近”的预设。正式复测独立于选优，可能出现偏离或次序变化。
- 仓库中的参考值来自历史实验。本次目标服务器的原始结果保存在授权容器内。已做的离线检查、未覆盖的实机环节和适用限制见 [验证记录](docs/method.md#验证记录)。

## 文件入口

| 入口 | 作用 |
|---|---|
| [build.sh](build.sh) · [env.sh](env.sh) · [site.py](repair/site.py) | 私有构建、容器内环境、单向分发、MPI 布局与资源检查 |
| [plan.py](repair/plan.py) · [check.py](repair/check.py) | 生成四份输入并通过固定版 VeriCCL 核对参数域和探测粒度 |
| [reuse.py](repair/reuse.py) · [复用说明](docs/reuse.md) | 从同一部署筛选来源，核对设备子集和单步实测覆盖 |
| [calibration.py](repair/calibration.py) · [native.py](repair/native.py) · [refit.py](repair/refit.py) | 逐链路主测、并发组合预算、离群值过滤和独立补测 |
| [space.py](repair/space.py) · [diagnosis.py](repair/diagnosis.py) · [archive.py](repair/archive.py) | 定位拟合缺口，检查、压缩、校验和恢复关闭的会话 |
| [solve.py](repair/solve.py) | 在原工作流进入 tuning 前取 Initial，读取已接受的 Final 并回验 |
| [targets.py](repair/targets.py) · [selection.py](repair/selection.py) · [compare.py](repair/compare.py) | 核验参考列、六档联合选择、复测验收和本机核对 |
| [binding.py](repair/binding.py) | 核对 64 MiB 带宽和轨迹是否使用同一对 XML |
| [run.py](repair/run.py) · [bench.py](repair/bench.py) · [rank.py](repair/rank.py) | 编排、选优、独立性能实验、核验每个 rank 的调度日志 |
| [heat.py](repair/heat.py) · [grid.py](repair/grid.py) · [plot.py](repair/plot.py) | 逐轮解析、核验设备回执、时间积分、CSV 和 PDF |
| [tests](tests) | 不访问网络和 GPU 的协议测试 |
