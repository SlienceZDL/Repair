# 1　准备四个已有容器

以下只在用户已经登录的授权容器内操作。先确认允许在这四个容器间运行 MPI、SSH 辅助进程以及由 gpu3 单向分发程序、输入和 XML。容器共享宿主机网络，端口不能随意占用。请使用已批准的独占窗口。严禁为了通过检查去停止别人的进程、改 GPU 可见范围、调整网卡、清理他人磁盘、修改 hosts、SSH 配置或关闭主机密钥校验。

## 1.1 核对现场

原环境记录是一个快照。gpu1 和 gpu2 当时各有 8 张空闲卡，gpu0 卡忙且根盘已满，gpu3 的 0、1 号卡被占用。当前双机组合为 gpu2 和 gpu3，需要两台均获准使用完整 8 卡。gpu0 和 gpu1 可以推迟到四机阶段再部署。确认有独立空间再建目录。gpu3 当控制端也需要专属 CPU、磁盘、控制端网络和读取现场状态的授权。

| 核对点 | 本教程采用的设置 |
|---|---|
| 计算节点 | 每台 8 张 A100-SXM4-80GB，SM80，机内 NVSwitch，任意两卡 NV12。双路 NUMA，按实际 PCI 顺序核对 GPU |
| 网络 | bond0 管理和启动。数据只列 mlx5_bond_1 至 4，端口 1，Ethernet，RoCE v2，IPv4 GID 3。每个 bond 两个 100 Gb/s 成员，802.3ad，netdev MTU 1500，现场记录 active_mtu 1024 |
| 亲和性 | 本地 GPU 0/1、2/3、4/5、6/7 分别靠近 bond1、2、3、4。需逐台对照 NIC 图例、PCI 总线和拓扑，不能仅按 NIC 编号猜测 |
| 软件 | x86_64 Ubuntu 22.04.4，驱动 550.144.03，gpu1 为 550.163.01。CUDA 编译和运行固定 12.4，Open MPI 固定 /usr/local/mpi 4.1.5 |
| 编译器 | gpu1、gpu3 的默认 nvcc 为 13.1，gcc 为 9.5。gpu0、gpu2 分别为 12.4 和 11.4。使用 gpu3 显式指定的 CUDA 12.4 编译一次，分发同一产物 |

各容器内分别检查。`ip`、`ibv_devinfo` 等只读取信息。确认管理地址和本次计划使用的容器 SSH 端点一一对应。核对 `/root` 是容器私有、可写、容器间互不共享的路径。若是宿主机映射或共享卷，先取得符合边界的私有工作空间，不在其中执行下面的写操作。

```bash
id
hostname
findmnt -T /root
df -h /root /dev/shm
df -i /root
nvidia-smi
nvidia-smi topo -m
nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version,memory.used --format=csv
ip -4 address show dev bond0
/usr/local/cuda-12.4/bin/nvcc --version
/usr/local/mpi/bin/mpirun --version
ulimit -l
ls -l /dev/infiniband
for i in 1 2 3 4; do
  ip -4 address show dev bond"$i"
  p=/sys/class/infiniband/mlx5_bond_$i/ports/1
  cat "$p"/{state,link_layer,rate,gids/3,gid_attrs/types/3,gid_attrs/ndevs/3}
  cat /sys/class/net/bond"$i"/{speed,mtu,bonding/mode,bonding/slaves}
  ibv_devinfo -d "mlx5_bond_$i" -i 1 | grep -E 'state:|active_mtu|link_layer'
done
```

检查容器的 GPU、RDMA 设备及 memlock 配额是否已授权且满足作业需要，核对 GID 3 映射的 IPv4 地址属于对应的 bond，确认不同节点的 GID 可互通。`/sys/class/net/bondX/speed` 应为 `200000`，RDMA 端口 `rate` 可能仅报单口 100G。确认没有会干扰实验的 `/etc/nccl.conf`、`~/.nccl.conf` 或登录脚本预置。若有冲突，保留现场并暂停。请勿直接修改这些文件。若 GPU 被分配给他人，即使空闲检测通过也不能运行。

控制端至少保留 32 GiB、分发前工作端至少 16 GiB、运行时工作端至少 12 GiB。它们是脚本的停止阈值。完整批次的轨迹、逐次探测和审计文件可能远大于阈值。首次试跑前检查所有参与磁盘。运行过程中记录峰值，结束归档后用 `du` 估算单次净增量，再为各批次预留空间。预留量要覆盖下一次归档前的全部原始写入。任何阶段磁盘低于阈值都应停止新任务。

## 1.2 每台容器自行建立身份标记

在已核实的每台容器**各执行一次**。按实际容器把第一行改成 `gpu0`、`gpu1`、`gpu2` 或 `gpu3`。不依据旧 FQDN 自动判断。目录已存在时先检查位置和归属，不能覆盖原目录。

```bash
ME=gpu3
umask 077
[[ $ME =~ ^gpu[0-3]$ ]] && test "$(id -u)" = 0 &&
mkdir -m 700 /root/repair-a100 &&
printf '%s\n' "$ME" > /root/repair-a100/identity
```

后续构建、分发、编排和汇总只在 **gpu3** 进行。建议新开专门的 Bash 会话，保留原登录会话。命令块中任一步失败即停止，不跳过失败项。

## 1.3 在 gpu3 准备只读代码和地址

只下载代码和依赖。禁止把现场路径、地址、身份文件、令牌、实验文件或诊断日志写入公开仓库。工作目录和运行目录均在仓库外。不要把令牌写入 URL、命令行、脚本或环境快照。

```bash
cd /root/repair-a100
git clone --depth 1 --branch nicusage-backup https://github.com/SlienceZDL/Repair.git Repair
git -C Repair remote set-url --push origin disabled://no-upload
git -C Repair rev-parse HEAD
PIN=9057c7a4f52636447b4157a0c28da159269f7ba3
if git -C /root/VeriCCL cat-file -e "$PIN^{commit}" 2>/dev/null; then
    git clone --no-local --no-checkout /root/VeriCCL VeriCCL
else
    git clone --no-checkout https://github.com/SlienceZDL/VeriCCL.git VeriCCL
fi
git -C VeriCCL remote set-url --push origin disabled://no-upload
if ! git -C VeriCCL cat-file -e "$PIN^{commit}" 2>/dev/null; then
    git -C VeriCCL fetch --no-tags origin "$PIN"
fi
git -C VeriCCL checkout --detach "$PIN"
test "$(git -C VeriCCL rev-parse HEAD)" = "$PIN"
git -C VeriCCL status --short
```

私有提交需要已授权的只读凭据或容器内已有的 Git 对象。如果已有仓库只有一个孤立提交、未被克隆，使用获准的只读源获取这个哈希，禁止把默认分支当成替代品。上述过程不更改原来的 `/root/VeriCCL`。不要初始化额外子模块或拉取其他 MSCCL 版本。

在 gpu3 输入四个**容器已核实的 bond0 IPv4**。以下命令交互读取地址，仅写入 gpu3 的私有 JSON。即使分两批实验也一次填完整，保证后续映射不变。

```bash
cd /root/repair-a100
/usr/bin/python3 -c '
import ipaddress,json
a={h:str(ipaddress.IPv4Address(input(h+" bond0 IPv4 > ").strip())) for h in ("gpu0","gpu1","gpu2","gpu3")}
if len(set(a.values()))!=4: raise ValueError("duplicate address")
with open("hosts.json","x") as f: json.dump(a,f)
'
```

内部 SSH 使用已有容器端口 17997，必须由管理员或用户预先通过可信渠道核对密钥，保证 gpu3 对参与容器的 `[IPv4]:17997` 已有可信记录和非交互认证。程序通过 `transport/ssh`、`transport/scp` 和 Open MPI 的 rsh agent 固定端口，强制 BatchMode 和 StrictHostKeyChecking，忽略原有 SSH 重定向和旧 FQDN。使用默认身份文件或已授权的本地代理，禁止转发代理。不要将私钥复制到程序目录。若配置只对别名有效，先在批准的登录环境解决直接 IP 认证。仅当目标 IP 和端口已确认为容器入口才可测试，例如把变量替换成已核实的 gpu2 管理地址。

```bash
cd /root/repair-a100
addr=$(/usr/bin/python3 -c 'import json; print(json.load(open("hosts.json"))["gpu2"])')
Repair/transport/ssh "$addr" 'cat /root/repair-a100/identity && ip -4 addr show bond0'
```

应看到对应身份和地址。逐个确认本次参与节点。MPI 通过 gpu3 直接启动远端进程，不要求在其他节点间复制密钥。数据面通信、节点间 MPI 和固定控制端口 39517 必须已获准，工具不会改防火墙。

## 1.4 构建隔离软件栈

在 gpu3 先核对 `/usr/bin/python3 -m pip --version`、`git`、`make`、`patch`、`sha256sum`、`gcc`、`g++`、`tar` 和 CUDA、Open MPI 开发文件。安装走获准的入站依赖源。脚本把 uv 0.11.11、受管 CPython 3.12 和虚拟环境分别放在私有目录中。若系统 Python 没有 pip，可先用可用的容器 Python 执行 `python3 -m pip install --target /root/repair-a100/uvtool uv==0.11.11`，或使用已获准的同版本工具放在 `uvtool/bin/uv`。不使用 apt 安装，不更改系统 Python。

```bash
cd /root/repair-a100/Repair
bash build.sh
source ./env.sh
"$PY" -m repair.run plan --profile wide | wc -l
```

输出应有 `260` 条首轮计划。完整参数检查覆盖 `extended` 的 564 条，包含 wide 和 standard 的配置。构建使用固定提交中的 `requirements-lock/python312.txt` 和 matplotlib 3.11.2。构建脚本还会跑单元测试、工作流启动检查和完整矩阵的 CPU 参数检查。启动检查在临时目录使用实际求解入口，确认由固定版 VeriCCL 写出有效请求，进入初始合成前即停止。后续统一使用 `$PY`，不能用默认 Python 3.9 或 3.10 替换，旧版本缺少 `hashlib.file_digest`。vericcl 通过固定目录的 PYTHONPATH 导入，不要求安装全局包。

- 默认 `PERF_SOURCE=build` 从 `/mnt/agtest/nccl-tests` 的 `b4300cc7` 导出源码至私有目录，使用 CUDA 12.4、MPI 4.1.5 和本次构建的头文件编译 v2.14.1 两个测试。这样可避免新版 NCCL 头文件引入旧库没有的接口。原目录不写入。若现场只保留了二进制，确认它们确实来自这一版本并兼容本次库后，首次构建改用 `PERF_SOURCE=existing bash build.sh`，脚本只复制已有测试。动态链接或运行失败时，使用可核实来源的原版本重新构建。
- 默认使用 VeriCCL 自带 CPU 实现。若 gpu3 已有 `/usr/bin/g++-11`、CMake、GMP 开发文件，首次构建可运行 `BUILD_CPU=1 bash build.sh` 启用可选 C++20 加速。不要用默认 gcc 9.5 强行开启它。开始后保持构建一致。
- 对大消息多轮精确回放，`env.sh` 仅在本实验 Bash 及其子进程中设置 `PYTHONINTMAXSTRDIGITS=1000000`。原生预测器返回精确分数，个别分子可能超过 Python 默认的 4300 位。不要把此设置写入全局环境，也不要改用浮点近似代替精确比较。只处理本批次生成的可信输入。
- `rt/build/lib` 是该提交准备和编译的 MSCCL，`probe/build/bin/vericcl-probe` 用于链路校准，`native/build/bin/vericcl-native` 用于真实调度、时间测量和轨迹。编译 `TRACE=1` 允许校验时检查调度分派，和设备逐步采集开关分开。原 `/mnt/agtest/msccl`、系统 NCCL、PyTorch 自带 NCCL 均不覆盖。
- 检查 `rt/result.json`、`probe/result.json`、`native/result.json` 和 `manifest.json`。未完成的构建不能原地冒充成功。首次分发前若单个构建目录失败，确认无活动构建，单独将本次失败目录改名留证，再重建该目录和它的下游。分发后不要单独更换任何节点的软件栈。

```bash
for exe in "$BASE"/bin/*_perf "$BASE"/{native/build/bin/vericcl-native,probe/build/bin/vericcl-probe}; do
    ldd "$exe" | grep -E 'libnccl|libvericcl|libmpi|libcudart|not found'
done
"$PY" -c 'import vericcl,dd.cudd,pyscipopt,gmpy2; print(vericcl.__file__)'
```

核对 libnccl.so.2 指向 `/root/repair-a100/rt/build/lib/`，MPI 指向 `/usr/local/mpi`，有动态 cudart 时为 CUDA 12，不能出现 `not found`。若环境中还有自定义 CUDA 路径，先查明来源。脚本不重写任何系统软链接。

## 1.5 单向分发和预检

旧版试跑中断或已有同一套原生程序时，先按[原地升级及恢复](recovery.md)核对。若曾部署旧版，核对 `manifest.json` 的 `kit` 与 `git -C /root/repair-a100/Repair rev-parse HEAD`，并检查 `references/A100-Algbw.md` 和 `references/SHA256SUMS` 是否存在。已分发旧版时不能只在控制端更新脚本。待实验完全停止且无活动资源，在各自容器内保留旧版独立目录并重新按本页部署，使用新会话。旧版单档选择结果不能混入新版曲线。

```bash
source /root/repair-a100/Repair/env.sh
"$PY" -m repair.site stage gpu2
"$PY" -m repair.run preflight --nodes 2
```

gpu0 和 gpu1 有授权和空间、四机均可用后再执行下一组。已部署的机器不用重复 stage。

```bash
source /root/repair-a100/Repair/env.sh
"$PY" -m repair.site stage gpu0 gpu1
"$PY" -m repair.run preflight --nodes 4
```

stage 只向确认身份、地址、权限、空间且仅含 identity 的目标目录分发。包内为 Python、运行模块、`Repair/transport` 下的 SSH 和 SCP 包装脚本、schema、测试二进制、动态库及清单，不含 .git、认证材料、hosts.json、运行数据。分发后校验归档哈希、代码、库、二进制和 ldd。预检额外核对 GPU 型号、UUID 唯一性、NV12、占用、bond、GID、端口和 MPI 的 rank 映射。身份文件只用于防止误选，不能替代容器授权。正式启动前还需人工核对本节的 CPU、GPU 与 NIC 亲和性、实际独占时段和组网。

NICusage 备用实验请回到 [配对实验第 4 节](nic.md)。原版合成实验按[试跑和正式运行](run.md)继续。
