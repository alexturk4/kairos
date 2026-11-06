"""XPU environment smoke test: device discovery, BF16 matmul, SDPA, Triton, FP64/complex."""
import time

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

assert torch.xpu.is_available(), "Intel XPU is unavailable"
dev = torch.device("xpu", 0)
print("torch", torch.__version__, "| triton", triton.__version__)
print("devices:", [torch.xpu.get_device_name(i) for i in range(torch.xpu.device_count())])
props = torch.xpu.get_device_properties(0)
print("device 0:", props)
print("has_fp64:", getattr(props, "has_fp64", "n/a"))


def check(name, got, ref, atol, rtol):
    got, ref = got.cpu(), ref.cpu()
    if got.is_complex():
        got, ref = torch.view_as_real(got), torch.view_as_real(ref)
    err = (got.double() - ref.double()).abs().max().item()
    ok = torch.allclose(got.double(), ref.double(), atol=atol, rtol=rtol)
    print(f"[{'OK' if ok else 'FAIL'}] {name}: max_abs_err={err:.3e}")
    return ok


def timed(fn, iters=20):
    fn()
    torch.xpu.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.xpu.synchronize()
    return (time.perf_counter() - t) / iters * 1e3


results = []
torch.manual_seed(0)

# BF16 matmul
a = torch.randn(512, 512)
b = torch.randn(512, 512)
results.append(check("bf16 matmul", a.bfloat16().to(dev) @ b.bfloat16().to(dev), a @ b, atol=0.5, rtol=0.05))

# SDPA (full, and with a boolean mask)
q, k, v = (torch.randn(1, 4, 256, 64) for _ in range(3))
ref = F.scaled_dot_product_attention(q, k, v)
got = F.scaled_dot_product_attention(*(t.bfloat16().to(dev) for t in (q, k, v)))
results.append(check("sdpa bf16", got, ref, atol=3e-2, rtol=3e-2))
mask = torch.rand(256, 256) > 0.3
mask.fill_diagonal_(True)
ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
got = F.scaled_dot_product_attention(*(t.bfloat16().to(dev) for t in (q, k, v)), attn_mask=mask.to(dev))
results.append(check("sdpa bf16 bool mask", got, ref, atol=3e-2, rtol=3e-2))


# Triton
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=m) + tl.load(y_ptr + offs, mask=m), mask=m)


x = torch.randn(10_000)
y = torch.randn(10_000)
out = torch.empty(10_000, device=dev)
add_kernel[(triton.cdiv(10_000, 1024),)](x.to(dev), y.to(dev), out, 10_000, BLOCK=1024)
results.append(check("triton add", out, x + y, atol=1e-6, rtol=1e-6))

# FP64 and complex arithmetic (rope_apply uses complex half * complex128 freqs)
xd = torch.randn(4096, dtype=torch.float64)
results.append(check("fp64 mul/sum", (xd.to(dev) * xd.to(dev)).sum(), (xd * xd).sum(), atol=1e-9, rtol=1e-12))
results.append(check("fp64 sin/cos", torch.sin(xd.to(dev)) + torch.cos(xd.to(dev)), torch.sin(xd) + torch.cos(xd), atol=1e-12, rtol=1e-12))
z64 = torch.randn(4096, dtype=torch.complex64)
z128 = torch.randn(4096, dtype=torch.complex128)
results.append(check("complex64 mul", z64.to(dev) * z64.to(dev), z64 * z64, atol=1e-5, rtol=1e-5))
results.append(check("complex128 mul", z128.to(dev) * z128.to(dev), z128 * z128, atol=1e-12, rtol=1e-12))
freqs = torch.polar(torch.ones(1024, 64, dtype=torch.float64), torch.randn(1024, 64, dtype=torch.float64))
xh = torch.randn(1024, 64, 2, dtype=torch.float64)
ref = torch.view_as_real(torch.view_as_complex(xh) * freqs)
got = torch.view_as_real(torch.view_as_complex(xh.to(dev)) * freqs.to(dev))
results.append(check("view_as_complex * complex128 (rope pattern)", got, ref, atol=1e-12, rtol=1e-12))

# Throughput of the RoPE pattern at a production-like shape (25,200 tokens x 20 heads x 64 pairs)
xr = torch.randn(25_200, 20, 64, 2, device=dev, dtype=torch.float64)
fr = torch.polar(torch.ones(25_200, 1, 64, device=dev, dtype=torch.float64),
                 torch.rand(25_200, 1, 64, device=dev, dtype=torch.float64))
ms128 = timed(lambda: torch.view_as_real(torch.view_as_complex(xr) * fr))
xr32, fr32 = xr.float(), fr.to(torch.complex64)
ms64 = timed(lambda: torch.view_as_real(torch.view_as_complex(xr32) * fr32))
print(f"rope-pattern timing: complex128 {ms128:.3f} ms | complex64 {ms64:.3f} ms per call")

print("ALL PASSED" if all(results) else "SOME CHECKS FAILED")
