"""TP1 Mamba recurrence for fixed rectangular batches. Each tile owns its history."""

import triton
import triton.language as tl


@triton.jit
def causal(X, W, B, H, Y, T: tl.constexpr):
    row = tl.program_id(1)
    j = tl.program_id(0) * T + tl.arange(0, T)
    ptr = H + row * 12288 + j * 3
    a = tl.load(ptr)
    b = tl.load(ptr + 1)
    c = tl.load(ptr + 2)
    d = tl.load(X + row * 8192 + j)
    weight = W + 4 * j
    val = tl.load(B + j).to(tl.float32)
    val += tl.load(weight) * a
    val += tl.load(weight + 1) * b
    val += tl.load(weight + 2) * c
    val += tl.load(weight + 3) * d
    tl.store(ptr, b)
    tl.store(ptr + 1, c)
    tl.store(ptr + 2, d)
    tl.store(Y + row * 4096 + j, val / (1 + tl.exp(-val)))


@triton.jit
def scan(X, Delta, Bias, A, B, C, D, Z, H, Y, T: tl.constexpr):
    row = tl.program_id(1)
    j = tl.program_id(0) * T + tl.arange(0, T)
    i = row * 4096 + j
    d = tl.arange(0, 16)
    jd = j[:, None] * 16 + d[None, :]
    ptr = H + row * 65536 + jd
    x = tl.load(X + i).to(tl.float32)
    a = tl.load(A + jd)
    h = tl.load(ptr).to(tl.float32)
    dt = tl.load(Delta + i).to(tl.float32) + tl.load(Bias + j)
    dt = tl.where(dt <= 20, tl.log(tl.exp(dt) + 1), dt)
    b = tl.load(B + row * 160 + d).to(tl.float32)
    c = tl.load(C + row * 160 + d).to(tl.float32)
    g = tl.load(Z + row * 8192 + j).to(tl.float32)
    skip = tl.load(D + j).to(tl.float32)
    decay = tl.exp2((a * dt[:, None]) * 1.4426950408889634)
    h = h * decay + (b[None, :] * dt[:, None]) * x[:, None]
    tl.store(ptr, h)
    val = tl.sum(h * c[None, :], axis=1) + x * skip
    tl.store(Y + i, val * (g * tl.sigmoid(g)))
