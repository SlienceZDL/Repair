"""Container identity, distribution from gpu3, and launch gates."""

import fcntl
import ipaddress
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .plan import (
    BASE,
    BIN,
    CUDA,
    HOSTS,
    LIB,
    MPI,
    PIN,
    PY,
    SRC,
    addresses,
    placement,
    environment,
    read,
    require,
    sha,
    write,
)

KIT = BASE / "Repair"
CONTROLLER = "gpu3"
RUNNERS = (
    BASE / "probe/build/bin/vericcl-probe",
    BASE / "native/build/bin/vericcl-native",
    BIN / "all_gather_perf",
    BIN / "all_reduce_perf",
)
TAR = (
    "python",
    "env",
    "bin",
    "VeriCCL/vericcl",
    "VeriCCL/schemas",
    "Repair/repair",
    "Repair/transport",
    "rt/build/lib",
    "native/build",
    "probe/build",
    "manifest.json",
)
GIB = 1 << 30
PREVIOUS_CORE = "48a4168b25de1711ea60f63df57c7bccf9d23305"
CORE_UPGRADE = (
    "VeriCCL/vericcl/cli/lifecycle.py",
    "VeriCCL/vericcl/cli/main.py",
    "VeriCCL/vericcl/planner/parameters.py",
    "VeriCCL/vericcl/verification/online/component_fitting.py",
    "VeriCCL/vericcl/verification/online/directed.py",
    "VeriCCL/vericcl/verification/online/probe_jobs.py",
    "VeriCCL/vericcl/verification/online/subtopology.py",
    "VeriCCL/vericcl/workflow_v5.py",
)


def command(argv, timeout=30):
    return subprocess.run(
        list(map(str, argv)),
        check=True,
        capture_output=False,
        stdout=subprocess.PIPE,
        text=True,
        timeout=timeout,
    ).stdout.strip()


def bond0():
    info = json.loads(command(["ip", "-j", "-4", "addr", "show", "dev", "bond0"]))
    ips = [a["local"] for a in info[0]["addr_info"] if a["scope"] == "global"]
    require(len(ips) == 1, "ambiguous bond0")
    return ips[0]


def identity(host):
    require(
        host in HOSTS[4]
        and sys.platform == "linux"
        and os.geteuid() == 0
        and Path.home() == Path("/root")
        and BASE.resolve() == BASE
        and (BASE / "identity").read_text().strip() == host,
        "wrong container or user",
    )
    require(not BASE.stat().st_mode & 0o077, "use a private directory (mode 700)")
    return bond0()


def controller(*, maintenance=False, survey=False):
    if not survey:
        require(not (BASE / "survey-active.csv").exists(), "recover interrupted survey first")
    require(
        identity(CONTROLLER) == addresses()[CONTROLLER] and os.getenv("REPAIR_ON_SITE") == "1",
        "source env.sh inside the authorized gpu3 container",
    )
    require(
        Path(sys.executable) == PY and Path(__file__).resolve().parent == KIT / "repair",
        "wrong kit or Python",
    )
    require(
        all(shutil.which(k) == str(KIT / "transport" / k) for k in ("ssh", "scp"))
        and os.getenv("OMPI_MCA_plm_rsh_agent") == str(KIT / "transport/ssh")
        and os.getenv("OMPI_MCA_plm_rsh_no_tree_spawn") == "1",
        "unexpected SSH route",
    )
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7") == "0,1,2,3,4,5,6,7",
        "do not override a GPU allocation",
    )
    require(command(["git", "-C", SRC, "rev-parse", "HEAD"]) == PIN, "wrong VeriCCL version")
    command(["git", "-C", SRC, "diff", "--exit-code", "HEAD", "--"])
    command(["git", "-C", KIT, "diff", "--exit-code", "HEAD", "--"])
    if (BASE / "manifest.json").is_file():
        require(
            read(BASE / "manifest.json")["kit"] == command(["git", "-C", KIT, "rev-parse", "HEAD"]),
            "deployment commit changed",
        )
    if not maintenance:
        require(shutil.disk_usage(BASE).free >= 32 * GIB, "less than 32 GiB free on controller")


def parallel(fn, hosts):
    with ThreadPoolExecutor(max_workers=len(hosts)) as pool:
        return dict(zip(hosts, pool.map(fn, hosts), strict=True))


def remote(host, args, timeout=60):
    require(host in HOSTS[4], "unapproved alias")
    if host == CONTROLLER:
        return command(args, timeout)
    return command(["ssh", addresses()[host], shlex.join(list(map(str, args)))], timeout)


def worker(host, module, *args, timeout=90):
    argv = [
        "env",
        "PYTHONPATH=" + str(KIT) + ":" + str(SRC),
        "PYTHONNOUSERSITE=1",
        "LD_LIBRARY_PATH=" + environment(4)["LD_LIBRARY_PATH"],
        "PATH=" + str(MPI / "bin") + ":" + str(CUDA / "bin") + ":/usr/local/bin:/usr/bin:/bin",
        PY,
        "-m",
        "repair." + module,
        *args,
    ]
    return json.loads(remote(host, argv, timeout))


def copy_to(host, src, target):
    require(
        host in HOSTS[4][:-1]
        and target.parent in (BASE, BASE / "xml")
        and (target.name in ("stage.tar", "kit-update.tar") or target.suffix == ".xml"),
        "unexpected transfer",
    )
    command(["scp", "-q", src, addresses()[host] + ":" + str(target)], timeout=900)


def fingerprint():
    files = [*RUNNERS, LIB / "libnccl.so.2", BASE / "native/build/lib/libvericcl.so", PY]
    for wrapper in ("ssh", "scp"):
        path = KIT / "transport" / wrapper
        require(
            path.is_file() and not path.is_symlink() and os.access(path, os.X_OK),
            "missing transport wrapper",
        )
        files.append(path)
    for root in (KIT / "repair", SRC / "vericcl", SRC / "schemas"):
        files.extend(p for p in root.rglob("*") if p.suffix in (".py", ".json", ".so") and p.is_file())
    return {str(p.relative_to(BASE)): sha(p) for p in sorted(files)}


def manifest():
    controller()
    require(
        not command(["git", "-C", KIT, "status", "--porcelain", "--untracked-files=no"]), "modified kit"
    )
    record = dict(
        vericcl=PIN,
        kit=command(["git", "-C", KIT, "rev-parse", "HEAD"]),
        perf=(BASE / "perf-origin").read_text().strip(),
        files=fingerprint(),
    )
    p = BASE / "manifest.json"
    if p.exists():
        require(read(p) == record, "build changed, do not reuse an old deployment")
    else:
        write(p, record)
    check_files()


def verify_linkage(exe, linked):
    require(
        "not found" not in linked
        and ("libnccl.so.2 => " + str(LIB) + "/") in linked
        and any(
            line.strip().startswith("libmpi.so") and f" => {MPI}/" in line
            for line in linked.splitlines()
        )
        and "libcudart.so.13" not in linked,
        f"ldd mismatch for {exe}, inspect in this container",
    )


def check_files():
    doc = read(BASE / "manifest.json")
    require(doc["vericcl"] == PIN and doc["files"] == fingerprint(), "inconsistent code or binaries")
    require(
        "release 12.4" in command([CUDA / "bin/nvcc", "--version"])
        and "4.1.5" in command([MPI / "bin/mpirun", "--version"]),
        "toolchain mismatch",
    )
    for exe in RUNNERS:
        linked = command(["ldd", exe])
        verify_linkage(exe, linked)
    return sha(BASE / "manifest.json")


def destination(host):
    require(host in HOSTS[4][:-1], "stage gpu0/1/2 only")
    require(remote(host, ["cat", BASE / "identity"]) == host, "wrong remote marker")
    net = json.loads(remote(host, ["ip", "-j", "-4", "addr", "show", "dev", "bond0"]))
    require(addresses()[host] in {a["local"] for a in net[0]["addr_info"]}, "wrong destination")


def refresh(host):
    """Only for an inactive worker with a previously verified identical native stack."""
    controller(maintenance=True)
    check_files()
    destination(host)
    with (BASE / "controller.lock").open("a") as lock, tempfile.TemporaryDirectory(dir=BASE) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (BASE / "in-progress.json").exists(), "check the interrupted run first")
        # Check the *installed* code and binaries against their old manifest first.
        old = worker(host, "site", "files", host)
        require(isinstance(old, str) and re.fullmatch("[0-9a-f]{64}", old), "bad worker manifest")
        if old == sha(BASE / "manifest.json"):
            print(host, "already current")
            return
        bundle = Path(tmp) / "kit-update.tar"
        entries = [name for name in fingerprint() if name.startswith("Repair/") or name in CORE_UPGRADE]
        command(["tar", "-C", BASE, "-cf", bundle, "manifest.json", *entries])
        pre = """set -eu
cd /root/repair-a100
test "$(pwd -P)" = "$PWD" && test "$(id -u)" = 0 || exit 1
test "$(stat -c %a .)" = 700
test "$(df -B1 --output=avail . | tail -1)" -gt 67108864
test ! -e in-progress.json && test ! -e Repair/.git || exit 1
for d in Repair Repair/repair; do test -d "$d" && test ! -L "$d" || exit 1; done
test ! -L Repair/transport
if test -e Repair/transport; then test -d Repair/transport; fi
test -f manifest.json && test ! -L manifest.json || exit 1
test ! -e kit-update.tar && test ! -L kit-update.tar || exit 1
"""
        remote(host, ["bash", "-c", pre])
        copy_to(host, bundle, BASE / bundle.name)
        swap = """set -eu
umask 077
cd /root/repair-a100
echo "$1  kit-update.tar" | sha256sum -c -
echo "$2  manifest.json" | sha256sum -c -
backup=$(mktemp -d kit-backup.XXXXXXXX)
mv kit-update.tar "$backup/"
tar -xf "$backup/kit-update.tar" -C "$backup"
env/bin/python -I - "$backup" "$3" "$4" "$5" <<'PY'
import hashlib, json, shutil, sys
from pathlib import Path
backup = Path(sys.argv[1])
old = json.loads(Path("manifest.json").read_text())
new = json.loads((backup / "manifest.json").read_text())
upgrade = set()
if old["vericcl"] != new["vericcl"]:
    if (old["vericcl"], new["vericcl"]) != (sys.argv[2], sys.argv[3]):
        sys.exit("unsupported core revision")
    upgrade = set(json.loads(sys.argv[4]))
def unchanged(manifest):
    return {k:v for k,v in manifest["files"].items() if not k.startswith("Repair/") and k not in upgrade}
if unchanged(old) != unchanged(new):
    sys.exit("native stack changed, old deployment preserved")
for name in upgrade:
    p = Path(name)
    if p.resolve() != Path.cwd() / p or p.is_symlink() or not p.parent.is_dir():
        sys.exit("unsafe core destination")
    if p.exists() != (name in old["files"]) or (p.exists() and not p.is_file()):
        sys.exit("unexpected core file")
    if hashlib.sha256((backup / p).read_bytes()).hexdigest() != new["files"][name]:
        sys.exit("changed core payload")
for name in sorted(upgrade):
    p = Path(name)
    if p.exists():
        dst = backup / "old-core" / p
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
    (backup / p).replace(p)
PY
mkdir "$backup/old"
mv Repair/repair manifest.json "$backup/old/"
if test -d Repair/transport; then mv Repair/transport "$backup/old/"; fi
mv "$backup/Repair/repair" "$backup/Repair/transport" Repair/
mv "$backup/manifest.json" .
echo "$backup"
"""
        args = [
            "bash",
            "-c",
            swap,
            "refresh",
            sha(bundle),
            old,
            PREVIOUS_CORE,
            PIN,
            json.dumps(CORE_UPGRADE),
        ]
        print(host, remote(host, args), flush=True)
        require(worker(host, "site", "files", host) == sha(BASE / "manifest.json"), "refresh mismatch")
        print(host, "verified", flush=True)


def stage(hosts):
    controller()
    check_files()
    require(
        hosts and len(set(hosts)) == len(hosts) and set(hosts) <= set(HOSTS[4][:-1]),
        "stage gpu0/1/2 only",
    )
    archive = BASE / "stage.tar"
    if not archive.exists():
        part = archive.with_suffix(".partial")
        command(["tar", "-C", BASE, "--exclude=__pycache__", "-cf", part, *TAR], timeout=900)
        part.replace(archive)
    require(
        json.loads(command(["tar", "-xOf", archive, "manifest.json"], timeout=900))
        == read(BASE / "manifest.json"),
        "stale stage.tar, preserve it separately and rebuild the deployment archive",
    )
    checksum = sha(archive)
    for host in hosts:
        # Only read the pre-provisioned identity and management address until both match.
        destination(host)
        pre = 'set -eu; cd /root/repair-a100; test "$(pwd -P)" = "$PWD"; test "$(id -u)" = 0; '
        pre += 'test "$(stat -c %a .)" = 700; test "$(df -B1 --output=avail . | tail -1)" -gt 17179869184; '
        pre += 'test "$(find . -mindepth 1 -maxdepth 1 ! -name identity -print -quit)" = ""'
        remote(host, ["bash", "-c", pre])
        copy_to(host, archive, archive)
        install = (
            "set -eu; umask 077; cd /root/repair-a100; "
            'echo "' + checksum + '  stage.tar" | sha256sum -c -; '
            "tar -xf stage.tar --keep-old-files; mkdir xml logs tmp cuda-cache"
        )
        remote(host, ["bash", "-c", install], timeout=900)
        require(
            worker(host, "site", "files", host) == sha(BASE / "manifest.json"), "stage verification"
        )
        print(host, "verified", flush=True)


def verify_bond(i, net, port):
    require(
        (net / "speed").read_text().strip() == "200000"
        and (net / "mtu").read_text().strip() == "1500"
        and "802.3ad" in (net / "bonding/mode").read_text(),
        f"bond{i} link configuration",
    )
    addresses_v4 = json.loads(command(["ip", "-j", "-4", "addr", "show", "dev", f"bond{i}"]))
    mapped = ipaddress.IPv6Address((port / "gids/3").read_text().strip()).ipv4_mapped
    require(
        (port / "state").read_text().strip() == "4: ACTIVE"
        and (port / "link_layer").read_text().strip() == "Ethernet"
        and "roce v2" in (port / "gid_attrs/types/3").read_text().lower()
        and (port / "gid_attrs/ndevs/3").read_text().strip() == f"bond{i}"
        and mapped is not None
        and str(mapped) in {a["local"] for a in addresses_v4[0]["addr_info"]},
        f"RoCEv2 / GID mismatch bond{i}",
    )


class Occupied(ValueError):
    pass


def inspect(host, full):
    ip = identity(host)
    require(shutil.disk_usage(BASE).free >= 12 * GIB, "insufficient worker disk")
    rows = command(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version,uuid",
            "--format=csv,noheader,nounits",
        ]
    ).splitlines()
    require(
        len(rows) == 8 and os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7") == "0,1,2,3,4,5,6,7",
        "requires all eight GPUs allocated in ordinal order",
    )
    ids = []
    for i, row in enumerate(rows):
        index, name, total, mem, use, driver, uid = [x.strip() for x in row.split(",")]
        require(
            int(index) == i and "A100" in name and "SXM" in name and int(total) > 76000, "GPU mismatch"
        )
        if int(mem) >= 1024 or int(use) != 0:
            raise Occupied(f"{host} GPU {i} busy")
        ids.append(uid)
    if command(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"]):
        raise Occupied(f"{host} visible compute processes")
    if not full:
        return dict(ip=ip, ids=ids)
    from vericcl.verification.online.remote import physical_cores, rdma_inventory

    require(
        Path("/proc/sys/kernel/random/boot_id").is_file() and physical_cores() >= 8,
        "Linux CPU allocation",
    )
    topo = command(["nvidia-smi", "topo", "-m"])
    gpu_rows = [
        r.split()
        for r in topo.splitlines()
        if r.split() and r.split()[0] in {f"GPU{i}" for i in range(8)}
    ]
    require(
        len(gpu_rows) == 8 and all(r[1:9].count("NV12") == 7 for r in gpu_rows),
        "unexpected NVLink matrix",
    )
    bonds = {}
    for i in range(1, 5):
        net = Path(f"/sys/class/net/bond{i}")
        port = Path(f"/sys/class/infiniband/mlx5_bond_{i}/ports/1")
        verify_bond(i, net, port)
        bonds[str(i)] = dict(
            gid=(port / "gids/3").read_text().strip(),
            slaves=sorted((net / "bonding/slaves").read_text().split()),
        )
    with socket.socket() as s:
        s.bind((ip, 39517))
    return dict(
        ip=ip,
        ids=ids,
        driver=driver,
        cores=physical_cores(),
        manifest=check_files(),
        topo=topo,
        boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        bonds=bonds,
        rdma=rdma_inventory(),
    )


def ready(nodes, full=False, *, hosts=None, survey=False):
    controller(survey=survey)
    hosts = placement(nodes, hosts)
    if not full:
        # Let NVML's utilization sampling window clear after our last process exits.
        time.sleep(1.2)
    answers = parallel(lambda h: worker(h, "site", "inspect" if full else "idle", h), hosts)
    require(len({u for d in answers.values() for u in d["ids"]}) == nodes * 8, "duplicate GPUs")
    for host, d in answers.items():
        require(d["ip"] == addresses()[host], "allocation mismatch")
        if full:
            require(d["manifest"] == sha(BASE / "manifest.json"), "inconsistent manifest")
    return answers


def mpi_test(nodes, info, hosts=None):
    """Check rankfile placement over the exact MPI and container SSH route, without a CUDA call."""
    from vericcl.verification.online.remote import unbound_rankfile

    from .plan import Case, mapping

    hosts = placement(nodes, hosts)
    ips = addresses()
    with tempfile.TemporaryDirectory(dir=BASE / "tmp") as d:
        ranks = Path(d) / "ranks"
        ranks.write_bytes(
            unbound_rankfile(
                mapping(Case("ag", nodes, 64), hosts),
                lambda ip: ip == ips[CONTROLLER],
                {ips[h]: v["cores"] for h, v in info.items()},
            )
        )
        lines = command(
            [
                MPI / "bin/mpirun",
                "--rankfile",
                ranks,
                "--bind-to",
                "none",
                "-np",
                8 * nodes,
                "--timeout",
                "90",
                "--wdir",
                SRC,
                "-x",
                "PYTHONPATH",
                PY,
                "-m",
                "repair.site",
                "placement",
                nodes,
                *hosts,
            ],
            timeout=120,
        )
        found = sorted(int(x.split()[1]) for x in lines.splitlines() if x.startswith("PLACED "))
        require(found == list(range(8 * nodes)), "MPI placement receipt mismatch")


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    if action == "manifest":
        manifest()
    elif action == "stage":
        stage(args)
    elif action == "refresh":
        refresh(*args)
    elif action == "placement":
        i = int(os.environ["OMPI_COMM_WORLD_RANK"])
        identity(placement(int(args[0]), args[1:] or None)[i // 8])
        require(int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"]) == i % 8, "MPI local rank")
        print("PLACED", i)
    elif action == "available":
        try:
            print(json.dumps(inspect(args[0], False)))
        except Occupied:
            print("null")
    elif action == "space":
        print(json.dumps(dict(ip=identity(args[0]), free=shutil.disk_usage(BASE).free)))
    elif action == "files":
        identity(args[0])
        print(json.dumps(check_files()))
    else:
        require(action in ("idle", "inspect"), "unknown site action")
        print(json.dumps(inspect(args[0], action == "inspect")))
