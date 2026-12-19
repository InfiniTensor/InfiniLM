#pragma once

// Scalar float pow implementation matching SLEEF's powf_u10.
// RoPE inv_freq tables must match PyTorch's vectorized CPU pow bit-for-bit;
// glibc powf differs by 1 ULP on a few table entries for Gemma4 Unified.
// Derived from SLEEF (Boost Software License 1.0, Naoki Shibata and contributors,
// https://github.com/shibatch/sleef).
#include <cmath>
#include <cstdint>
#include <cstring>

namespace infinilm::utils::detail {

struct Float2 {
    float x;
    float y;
};

inline float add(float x, float y) { return x + y; }
inline float sub(float x, float y) { return x - y; }
inline float mul(float x, float y) { return x * y; }
inline float div(float x, float y) { return x / y; }
inline float mla(float x, float y, float z) { return std::fma(x, y, z); }
inline float fma_pn(float x, float y, float z) { return std::fma(x, y, -z); }
inline float fma_np(float x, float y, float z) { return std::fma(-x, y, z); }

inline Float2 set2(float x, float y) { return Float2{x, y}; }
inline Float2 scale(Float2 d, float s) { return set2(mul(d.x, s), mul(d.y, s)); }
inline Float2 add2(Float2 t) {
    float s = add(t.x, t.y);
    return set2(s, add(sub(t.x, s), t.y));
}
inline Float2 add2_ss(float x, float y) {
    float s = add(x, y);
    float v = sub(s, x);
    return set2(s, add(sub(x, sub(s, v)), sub(y, v)));
}
inline Float2 add2_sv(Float2 x, float y) {
    float s = add(x.x, y);
    float v = sub(s, x.x);
    float t = add(sub(x.x, sub(s, v)), sub(y, v));
    return set2(s, add(t, x.y));
}
inline Float2 add2_vv(Float2 x, Float2 y) {
    float s = add(x.x, y.x);
    float v = sub(s, x.x);
    float t = add(sub(x.x, sub(s, v)), sub(y.x, v));
    return set2(s, add(t, add(x.y, y.y)));
}
inline Float2 add_sv2(float x, Float2 y) {
    float s = add(x, y.x);
    return set2(s, add(add(sub(x, s), y.x), y.y));
}
inline Float2 add_vv(Float2 x, Float2 y) {
    float s = add(x.x, y.x);
    return set2(s, add(add(sub(x.x, s), y.x), add(x.y, y.y)));
}
inline Float2 mul_vv(float x, float y) {
    float s = mul(x, y);
    return set2(s, fma_pn(x, y, s));
}
inline Float2 mul_vv2(Float2 x, float y) {
    float s = mul(x.x, y);
    return set2(s, mla(x.y, y, fma_pn(x.x, y, s)));
}
inline Float2 mul_vv6(Float2 x, Float2 y) {
    float s = mul(x.x, y.x);
    return set2(s, mla(x.x, y.y, mla(x.y, y.x, fma_pn(x.x, y.x, s))));
}
inline Float2 squ(Float2 x) {
    float s = mul(x.x, x.x);
    return set2(s, mla(add(x.x, x.x), x.y, fma_pn(x.x, x.x, s)));
}
inline Float2 div2(Float2 n, Float2 d) {
    float t = div(1.0f, d.x);
    float s = mul(n.x, t);
    float u = fma_pn(t, n.x, s);
    float v = fma_np(d.y, t, fma_np(d.x, t, 1.0f));
    return set2(s, mla(s, v, mla(n.y, t, u)));
}

inline int ilogb2k(float d) {
    std::uint32_t bits;
    std::memcpy(&bits, &d, sizeof(bits));
    return static_cast<int>((bits >> 23) & 0xffu) - 0x7f;
}
inline float ldexp3(float d, int q) {
    std::uint32_t bits;
    std::memcpy(&bits, &d, sizeof(bits));
    bits = static_cast<std::uint32_t>(static_cast<std::int32_t>(bits) + (q << 23));
    std::memcpy(&d, &bits, sizeof(bits));
    return d;
}
inline int rint_i(float x) { return static_cast<int>(std::rint(x)); }

inline Float2 logkf(float d) {
    d = d < 0x1p-126f ? mul(d, static_cast<float>(std::int64_t{1} << 32) * static_cast<float>(std::int64_t{1} << 32)) : d;
    int e = ilogb2k(mul(d, 1.0f / 0.75f));
    float m = ldexp3(d, -e);
    Float2 x = div2(add2_ss(-1.0f, m), add2_ss(1.0f, m));
    Float2 x2 = squ(x);
    float t = 0.240320354700088500976562f;
    t = mla(t, x2.x, 0.285112679004669189453125f);
    t = mla(t, x2.x, 0.400007992982864379882812f);
    Float2 c = set2(0.66666662693023681640625f, 3.69183861259614332084311e-09f);
    Float2 s = mul_vv2(set2(0.69314718246459960938f, -1.904654323148236017e-09f), static_cast<float>(e));
    s = add_vv(s, scale(x, 2.0f));
    s = add_vv(s, mul_vv6(mul_vv6(x2, x), add2_vv(mul_vv(x2.x, t), c)));
    return s;
}

inline float expkf(Float2 d) {
    float u = mul(add(d.x, d.y), 1.442695040888963407359924681001892137426645954152985934135449406931f);
    int q = rint_i(u);
    Float2 s = add2_sv(d, mul(static_cast<float>(q), -0.693145751953125f));
    s = add2_sv(s, mul(static_cast<float>(q), -1.428606765330187045e-06f));
    s = add2(s);
    u = 0.00136324646882712841033936f;
    u = mla(u, s.x, 0.00836596917361021041870117f);
    u = mla(u, s.x, 0.0416710823774337768554688f);
    u = mla(u, s.x, 0.166665524244308471679688f);
    u = mla(u, s.x, 0.499999850988388061523438f);
    Float2 t = add_vv(s, mul_vv2(squ(s), u));
    t = add_sv2(1.0f, t);
    u = add(t.x, t.y);
    u = ldexp3(u, q);
    if (d.x < -104.0f) {
        u = 0.0f;
    }
    return u;
}

} // namespace infinilm::utils::detail

namespace infinilm::utils {
inline float powf_u10(float x, float y) {
    // Positive finite inputs are the only values used by RoPE frequency tables.
    if (x > 0.0f && std::isfinite(x) && std::isfinite(y)) {
        return detail::expkf(detail::mul_vv2(detail::logkf(x), y));
    }
    return std::pow(x, y);
}
} // namespace infinilm::utils
