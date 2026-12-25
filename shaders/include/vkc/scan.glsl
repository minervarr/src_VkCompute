// SPDX-License-Identifier: AGPL-3.0-only
// vkc scan: generic inclusive prefix scan over an ASSOCIATIVE (not necessarily commutative) operation, in three
// passes with a FIXED association, so results do not depend on scheduling (bit-identical run to run):
//   pass 0: one workgroup per block of 256*ITEMS elements -> the block total          (src, partial)
//   pass 1: ONE workgroup scans the block totals in chunks, carrying the running prefix (partial, scanned)
//   pass 2: each block rescans itself and prepends the prefix of the blocks before it   (src, scanned, dst)
// The includer defines, BEFORE including this file:
//   VKC_SCAN_T                     element type (any std430 type)
//   VKC_SCAN_PASS                  0, 1 or 2
//   VKC_SCAN_ITEMS                 elements per thread (optional, default 8)
//   VKC_SCAN_T vkc_scan_op(a, b)   "a then b": a is EARLIER in the sequence; must be associative
//   VKC_SCAN_T vkc_scan_identity() neutral element (used only to pad the last block)
// Push constants: pass 0 and 2 {uint n}; pass 1 {uint count} (= number of blocks).
#ifndef VKC_SCAN_GLSL
#define VKC_SCAN_GLSL
#ifndef VKC_SCAN_ITEMS
#define VKC_SCAN_ITEMS 8
#endif
#ifndef VKC_SCAN_STAGE
#define VKC_SCAN_STAGE 1   // 1: coalesced loads/stores through shared memory; 0: each thread reads its own run directly
#endif
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer VkcSrc { VKC_SCAN_T src[]; };
#if VKC_SCAN_PASS == 0
layout(std430, binding = 1) writeonly buffer VkcAux { VKC_SCAN_T aux[]; };
#elif VKC_SCAN_PASS == 1
layout(std430, binding = 1) writeonly buffer VkcAux { VKC_SCAN_T aux[]; };
#else
layout(std430, binding = 1) readonly buffer VkcAux { VKC_SCAN_T aux[]; };
layout(std430, binding = 2) writeonly buffer VkcDst { VKC_SCAN_T dst[]; };
#endif
layout(push_constant) uniform VkcPush { uint n; } vkc_push;

// One shared array serves two jobs, never at the same time (barriers between them): the two Hillis-Steele
// buffers (first 512 elements) and the staging area through which a chunk is loaded / stored COALESCED
// (consecutive threads touch consecutive addresses), whatever the per-thread layout of the scan needs.
// VKC_PAD spreads the per-thread runs over the shared-memory banks.
#define VKC_PAD(k) ((k) + ((k) >> 5))
#if VKC_SCAN_STAGE
#define VKC_SH_N (VKC_PAD(256 * VKC_SCAN_ITEMS) > 512 ? VKC_PAD(256 * VKC_SCAN_ITEMS) : 512)
#else
#define VKC_SH_N 512
#endif
shared VKC_SCAN_T vkc_sh[VKC_SH_N];

// Inclusive scan of one value per thread across the workgroup (Hillis-Steele; "earlier" thread = left operand).
// Returns the inclusive result of this thread, the exclusive one (valid if t > 0) and the workgroup total.
void vkc_wg_scan(VKC_SCAN_T v, out VKC_SCAN_T incl, out VKC_SCAN_T excl, out VKC_SCAN_T total) {
    uint t = gl_LocalInvocationID.x;
    uint cur = 0u;
    barrier();
    vkc_sh[t] = v;
    barrier();
    for (uint off = 1u; off < 256u; off <<= 1u) {
        VKC_SCAN_T x = vkc_sh[cur * 256u + t];
        if (t >= off) x = vkc_scan_op(vkc_sh[cur * 256u + t - off], x);
        vkc_sh[(1u - cur) * 256u + t] = x;
        cur = 1u - cur;
        barrier();
    }
    incl = vkc_sh[cur * 256u + t];
    excl = t > 0u ? vkc_sh[cur * 256u + t - 1u] : v;
    total = vkc_sh[cur * 256u + 255u];
}

// Scans the chunk of 256*ITEMS elements starting at `first` (elements >= n are padding). `cv`/`carry` is the
// prefix of everything before the chunk. Stores results when `store` and returns the new running prefix.
VKC_SCAN_T vkc_chunk(uint first, uint n, bool cv, VKC_SCAN_T carry, bool store, out VKC_SCAN_T chunk_total) {
    uint t = gl_LocalInvocationID.x;
    VKC_SCAN_T loc[VKC_SCAN_ITEMS];
#if VKC_SCAN_STAGE
    barrier();  // the staging area may still be in use by the previous chunk
    for (uint j = 0u; j < uint(VKC_SCAN_ITEMS); ++j) {
        uint idx = first + j * 256u + t;
        vkc_sh[VKC_PAD(j * 256u + t)] = idx < n ? src[idx] : vkc_scan_identity();
    }
    barrier();
#endif
    for (int i = 0; i < VKC_SCAN_ITEMS; ++i) {
#if VKC_SCAN_STAGE
        VKC_SCAN_T v = vkc_sh[VKC_PAD(t * uint(VKC_SCAN_ITEMS) + uint(i))];
#else
        uint idx = first + t * uint(VKC_SCAN_ITEMS) + uint(i);
        VKC_SCAN_T v = idx < n ? src[idx] : vkc_scan_identity();
#endif
        loc[i] = i == 0 ? v : vkc_scan_op(loc[i - 1], v);
    }
    VKC_SCAN_T incl, excl;
    vkc_wg_scan(loc[VKC_SCAN_ITEMS - 1], incl, excl, chunk_total);
    bool lead_ok = cv;
    VKC_SCAN_T lead = carry;
    if (t > 0u) { lead = lead_ok ? vkc_scan_op(lead, excl) : excl; lead_ok = true; }
    if (store) {
#if VKC_SCAN_STAGE
        barrier();  // everyone has read the scan buffers
        for (int i = 0; i < VKC_SCAN_ITEMS; ++i)
            vkc_sh[VKC_PAD(t * uint(VKC_SCAN_ITEMS) + uint(i))] = lead_ok ? vkc_scan_op(lead, loc[i]) : loc[i];
        barrier();
        for (uint j = 0u; j < uint(VKC_SCAN_ITEMS); ++j) {
            uint idx = first + j * 256u + t;
            if (idx < n) {
#if VKC_SCAN_PASS == 1
                aux[idx] = vkc_sh[VKC_PAD(j * 256u + t)];
#elif VKC_SCAN_PASS == 2
                dst[idx] = vkc_sh[VKC_PAD(j * 256u + t)];
#endif
            }
        }
#else
        for (int i = 0; i < VKC_SCAN_ITEMS; ++i) {
            uint idx = first + t * uint(VKC_SCAN_ITEMS) + uint(i);
            if (idx < n) {
#if VKC_SCAN_PASS == 1
                aux[idx] = lead_ok ? vkc_scan_op(lead, loc[i]) : loc[i];
#elif VKC_SCAN_PASS == 2
                dst[idx] = lead_ok ? vkc_scan_op(lead, loc[i]) : loc[i];
#endif
            }
        }
#endif
    }
    return cv ? vkc_scan_op(carry, chunk_total) : chunk_total;
}

void main() {
    const uint chunk = 256u * uint(VKC_SCAN_ITEMS);
    VKC_SCAN_T tot;
#if VKC_SCAN_PASS == 0
    vkc_chunk(gl_WorkGroupID.x * chunk, vkc_push.n, false, vkc_scan_identity(), false, tot);
    if (gl_LocalInvocationID.x == 0u) aux[gl_WorkGroupID.x] = tot;
#elif VKC_SCAN_PASS == 1
    bool cv = false;
    VKC_SCAN_T carry = vkc_scan_identity();
    for (uint c0 = 0u; c0 < vkc_push.n; c0 += chunk) {
        carry = vkc_chunk(c0, vkc_push.n, cv, carry, true, tot);
        cv = true;
    }
#else
    uint blk = gl_WorkGroupID.x;
    bool cv = blk > 0u;
    VKC_SCAN_T carry = cv ? aux[blk - 1u] : vkc_scan_identity();
    vkc_chunk(blk * chunk, vkc_push.n, cv, carry, true, tot);
#endif
}
#endif
