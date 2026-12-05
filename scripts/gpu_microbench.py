#!/usr/bin/env python3
"""Measure real hardware bandwidth, Tensor Core GEMM TFLOPS, PCIe H2D/D2H bandwidth,
and NOCOW NVMe sequential read speed for _shared/hardware-ceilings.md and scripts/ceiling.py."""
import json
import os
import time
import torch


def bench_cuda_event(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) / 1000.0)
    times.sort()
    return {
        "min_s": times[0],
        "median_s": times[len(times) // 2],
        "p90_s": times[int(len(times) * 0.9)],
    }


def main():
    assert torch.cuda.is_available(), "CUDA not available!"
    dev = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    res = {
        "device_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "total_vram_gib": round(props.total_memory / (1024**3), 2),
        "sm_count": props.multi_processor_count,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }

    # 1. Sustained GDDR7 Device-to-Device copy bandwidth (512 MiB buffer -> 1024 MiB read+write)
    n_bytes = 512 * 1024 * 1024
    src = torch.empty(n_bytes // 4, dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)
    t = bench_cuda_event(lambda: dst.copy_(src), warmup=10, iters=60)
    res["gddr7_copy_gbs_median"] = round((2 * n_bytes / 1e9) / t["median_s"], 1)
    res["gddr7_copy_gbs_peak"] = round((2 * n_bytes / 1e9) / t["min_s"], 1)
    del src, dst
    torch.cuda.empty_cache()

    # 2. GEMM TFLOPS at 4096^3 and 8192^3 (FP16 & BF16) — reveals thermal/clock behavior
    res["gemm_tflops"] = {}
    for dtype_name, dtype in [("fp16", torch.float16), ("bf16", torch.bfloat16)]:
        for n in (4096, 8192):
            a = torch.randn((n, n), dtype=dtype, device="cuda")
            b = torch.randn((n, n), dtype=dtype, device="cuda")
            t = bench_cuda_event(lambda: torch.matmul(a, b), warmup=10, iters=40 if n == 4096 else 20)
            flops = 2.0 * (n**3)
            res["gemm_tflops"][f"{dtype_name}_{n}"] = {
                "median_tflops": round((flops / 1e12) / t["median_s"], 2),
                "peak_tflops": round((flops / 1e12) / t["min_s"], 2),
            }
            del a, b
            torch.cuda.empty_cache()

    # 3. PCIe 5.0 x16 Pinned H2D / D2H bandwidth (256 MiB)
    p_bytes = 256 * 1024 * 1024
    h_pin = torch.empty(p_bytes // 4, dtype=torch.float32, pin_memory=True)
    d_buf = torch.empty(p_bytes // 4, dtype=torch.float32, device="cuda")
    t_h2d = bench_cuda_event(lambda: d_buf.copy_(h_pin, non_blocking=True), warmup=5, iters=30)
    t_d2h = bench_cuda_event(lambda: h_pin.copy_(d_buf, non_blocking=True), warmup=5, iters=30)
    res["pcie_h2d_gbs_median"] = round((p_bytes / 1e9) / t_h2d["median_s"], 2)
    res["pcie_d2h_gbs_median"] = round((p_bytes / 1e9) / t_d2h["median_s"], 2)
    del h_pin, d_buf
    torch.cuda.empty_cache()

    # 4. NOCOW NVMe sequential write + cold read test (1 GiB temp file inside models/)
    tmp_path = "/home/para/llm-engine/models/.nvme_bench.tmp"
    if os.path.isdir("/home/para/llm-engine/models"):
        chunk = os.urandom(16 * 1024 * 1024)
        t0 = time.monotonic()
        with open(tmp_path, "wb") as f:
            for _ in range(64):
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
        t1 = time.monotonic()
        res["nvme_nocow_write_gbs"] = round(1.073741824 / (t1 - t0), 2)
        # Try O_DIRECT-like drop via posix_fadvise DONTNEED
        fd = os.open(tmp_path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass
        os.close(fd)
        t2 = time.monotonic()
        with open(tmp_path, "rb") as f:
            while f.read(16 * 1024 * 1024):
                pass
        t3 = time.monotonic()
        res["nvme_nocow_read_gbs"] = round(1.073741824 / (t3 - t2), 2)
        os.remove(tmp_path)

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
