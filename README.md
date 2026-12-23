# VeriCCL 修复前后实验 · A100 2×8 / 4×8

这套教程在已有的授权容器内，从设备标称参数开始，完成 **初始合成 → 在线逐链路测算与校准 → 验证 → 局部求解修复 → 实机选优 → 独立测量与绘图**。VeriCCL 固定为 [48a4168](https://github.com/SlienceZDL/VeriCCL/commit/48a4168b25de1711ea60f63df57c7bccf9d23305)。本仓库只含调用程序、测试和说明。需要独立读取该提交的权限。

| 项目 | 实验设计 |
|---|---|
| 算子 | AllGather（AG）和 AllReduce（AR，sum），float32，in-place |
| 规模 | gpu1 + gpu2 共 16 个 rank，gpu0 + gpu1 + gpu2 + gpu3 共 32 个 rank，每卡一个进程 |
| 带宽 | 每组 4、16、64、256、1024、2048 MiB，24 对 XML，正式报告取 nccl-tests 第 11 列 algbw 的三次中位数 |
| 热图 | 四组各 64 MiB，每侧取 5 条完整轨迹中总时长居中的一条。CSV 同存实测和模型，PDF 并排显示实测 Initial / Final |
| 控制端 | gpu3 容器。双机时 gpu3 仅负责启动、CPU 求解及保存证据。四机时它也参加 GPU 通信 |

**执行顺序**　[部署和身份核对](docs/setup.md) → [运行、验收与故障恢复](docs/run.md) → [实验口径和适用边界](docs/method.md)。首次运行请通读部署页，使用隔离的 Python 3.12，先做 pilot，再开正式批次。所有命令均由操作者在现有授权容器内运行。

## 交付物

在 gpu3 的 `/root/repair-a100/runs/main/` 下生成以下文件。中间数据和原始日志仍在授权容器内。

```text
修复/修复前后algbw.csv
热图/2x8-AG.csv    热图/2x8-AG.pdf
热图/2x8-AR.csv    热图/2x8-AR.pdf
热图/4x8-AG.csv    热图/4x8-AG.pdf
热图/4x8-AR.csv    热图/4x8-AR.pdf
selection.csv
cases/<组名>-<MiB>/selected/{initial.xml,final.xml,initial.sidecar.json,final.sidecar.json,selection.json}
```

`selection.csv` 逐份记录 NCCL_BUFFSIZE 的实际字节数、channel、chunk、单步大小、轮数、SHA-256、预测与实测值。`cases/ag-2x8-64/selected/` 是一个完整例子。每个 size 独立选优，不能将不同 size 的 XML 混挂到同一轮测试里。

## 已部署后的正式命令

仅在 [部署](docs/setup.md) 和 [试跑](docs/run.md) 均通过、所有节点可独占时执行。命令中的 `main` 是一次实验的会话名。

```bash
source /root/repair-a100/Repair/env.sh
"$PY" -m repair.run preflight &&
"$PY" -m repair.run all --session main --profile wide &&
"$PY" -m repair.plot "$BASE/runs/main/热图"
```

如照片采集时那样有 GPU 被占用或磁盘满，请用 [分批方案](docs/run.md)。需要完全相同的 Times New Roman 字形时，在有授权字体的环境给绘图命令附加 `--fonts 目录`。不需要 pandas、gnuplot 或图形桌面。

## 安全与证据边界

- 自行登录已有容器。外部只作获准的低权限只读检查。脚本不创建、进入、重启容器，不接触宿主机配置，不改驱动、路由、网卡、系统库、其他用户进程或全局 Python。
- 只在 gpu3 下载源代码和依赖。分发仅从 gpu3 到已确认的同组容器。测量和 MPI 需要节点间通信，VeriCCL 通过内部 SSH 会话把测量回执和轨迹汇总到 gpu3。若连这种组内回传也未获许可，停在部署前。本项目没有数据外发、远端提交、外部日志服务或反向 scp 步骤。对外只允许在终端查看并手动复制获准的明文。
- 旧实验的表头、计量单位、聚合办法和图面样式可复用。旧热图采用 V100 和 256 MiB。本次用 A100、64 MiB，保留实际拓扑的行，按同样的行高延长页面。四机替换早期带宽表里的双机四卡组。
- 目标是从本次成功完成完整流程的候选中选择 **in-place algbw 中位数最高的 Final**。原始 Initial 与它来自同一轮合成、同一缓冲配置。保留相同 XML、负收益和更强的 Initial 对照。有限候选和时间预算不提供全局最优证明。
- 本仓库不包含目标服务器结果。已做的离线检查、未覆盖的实机环节和适用限制见 [验证记录](docs/method.md#验证记录)。

## 文件入口

| 入口 | 作用 |
|---|---|
| [build.sh](build.sh) · [env.sh](env.sh) · [site.py](repair/site.py) | 私有构建、容器内环境、单向分发、MPI 布局与资源检查 |
| [plan.py](repair/plan.py) · [check.py](repair/check.py) | 生成四份输入并通过固定版 VeriCCL 核对参数域和探测粒度 |
| [solve.py](repair/solve.py) | 在原工作流进入 tuning 前取 Initial，读取已接受的 Final 并回验 |
| [run.py](repair/run.py) · [bench.py](repair/bench.py) · [rank.py](repair/rank.py) | 编排、选优、独立性能实验、核验每个 rank 的调度日志 |
| [heat.py](repair/heat.py) · [grid.py](repair/grid.py) · [plot.py](repair/plot.py) | 逐轮解析、分段回放、时间积分、CSV 和 PDF |
| [tests](tests) | 不访问网络和 GPU 的协议测试 |
