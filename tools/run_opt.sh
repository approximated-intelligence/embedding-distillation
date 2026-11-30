#!/usr/bin/env bash
set -euo pipefail

if [[ $# -eq 0 ]]; then
    echo "Usage: $0 <command> [args...]" >&2
    exit 1
fi

export MKL_DYNAMIC=FALSE
export OMP_PROC_BIND=close
export OMP_PLACES=cores

unset KMP_AFFINITY GOMP_CPU_AFFINITY

PIN_INFO=$(python3 - <<'PY'
import os, time

def parse_cpulist(spec: str) -> list[int]:
    out = []
    for part in spec.strip().split(","):
        if "-" in part:
            a, b = map(int, part.split("-", 1))
            out.extend(range(a, b + 1))
        elif part:
            out.append(int(part))
    return out

def cpu_perf_score(c: int) -> int:
    cap_f = f"/sys/devices/system/cpu/cpu{c}/cpu_capacity"
    if os.path.exists(cap_f):
        try:
            return int(open(cap_f).read().strip())
        except ValueError:
            pass
    freq_f = f"/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq"
    if os.path.exists(freq_f):
        try:
            return int(open(freq_f).read().strip())
        except ValueError:
            pass
    return 1

def p_phys_only(cpus: list[int]) -> list[int]:
    if not cpus:
        return []
    scores = {c: cpu_perf_score(c) for c in cpus}
    max_score = max(scores.values())
    p_cpus = [c for c in sorted(cpus) if scores[c] >= max_score * 0.95]
    seen, out = set(), []
    for c in p_cpus:
        f = f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list"
        first = parse_cpulist(open(f).read())[0] if os.path.exists(f) else c
        if first not in seen:
            seen.add(first)
            out.append(first)
    return out

nodes = {}
ndir = "/sys/devices/system/node"
if os.path.isdir(ndir):
    for e in sorted(os.listdir(ndir)):
        if e.startswith("node") and e[4:].isdigit():
            f = os.path.join(ndir, e, "cpulist")
            if os.path.exists(f):
                cpus = p_phys_only(parse_cpulist(open(f).read()))
                if cpus:
                    nodes[int(e[4:])] = cpus

if not nodes:
    online = parse_cpulist(open("/sys/devices/system/cpu/online").read())
    nodes = {0: p_phys_only(online)}

if len(nodes) == 1:
    best = next(iter(nodes))
    use_numa = "0"
else:
    def stat():
        d = {}
        for ln in open("/proc/stat"):
            if ln.startswith("cpu") and ln[3:4].isdigit():
                p = ln.split()
                v = list(map(int, p[1:]))
                idle = v[3] + (v[4] if len(v) > 4 else 0)
                d[int(p[0][3:])] = (sum(v) - idle, sum(v))
        return d

    s1 = stat()
    time.sleep(0.2)
    s2 = stat()
    forced = os.environ.get("NUMA_NODE")
    best = int(forced) if forced is not None else min(
        nodes,
        key=lambda n: sum((s2[c][0] - s1[c][0]) / max(s2[c][1] - s1[c][1], 1) for c in nodes[n]) / len(nodes[n]),
    )
    use_numa = "1"

cores = ",".join(map(str, nodes[best]))
print(f"{use_numa}|{best}|{cores}|{len(nodes[best])}")
PY
)

if [[ -n "${PIN_INFO}" ]]; then
    IFS='|' read -r USE_NUMA BEST_NODE PHYS_CORES NTHR <<< "${PIN_INFO}"
    export _RUNTIME_PINNED=1
    export OMP_NUM_THREADS="${NTHR}"
    export MKL_NUM_THREADS="${NTHR}"
    export OPENBLAS_NUM_THREADS="${NTHR}"
    echo "[run_opt.sh] node=${BEST_NODE} p_phys_cores=${PHYS_CORES} threads=${NTHR}" >&2
    if [[ "${USE_NUMA}" == "1" ]] && command -v numactl >/dev/null 2>&1; then
        exec numactl --cpunodebind="${BEST_NODE}" --membind="${BEST_NODE}" taskset -c "${PHYS_CORES}" "$@"
    elif command -v taskset >/dev/null 2>&1; then
        exec taskset -c "${PHYS_CORES}" "$@"
    fi
fi

exec "$@"
