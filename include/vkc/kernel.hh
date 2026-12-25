// SPDX-License-Identifier: AGPL-3.0-only
// Kernels: SPIR-V + how to run it. A KernelSet holds several VARIANTS of the same operation
// (e.g. fp64 / double-double, subgroup / shared-memory); the library picks the best the device supports
// and reports the choice as an Advisory. DESIGN CONTRACT: docs/02_arquitectura.tex.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vkc {

enum class Precision {
    Fast,     // compiler may fuse and relax: highest throughput
    Strict,   // NoContraction, denormals preserved, no relaxed precision: reproducible bit by bit on one device
};

struct Spirv {
    const std::uint32_t* words = nullptr;
    std::size_t count = 0;
};

// What a variant needs from the device. A variant is eligible only if every flag it sets is available.
struct VariantNeeds {
    bool fp64 = false, int64 = false, subgroup_arithmetic = false, buffer_device_address = false;
    bool denorm_preserve_fp64 = false;
    std::uint32_t min_shared_memory_bytes = 0;
};

struct KernelVariant {
    std::string name;            // "scan_affine2_fp64_subgroup"
    Spirv code;
    std::string entry = "main";
    VariantNeeds needs;
    Precision precision = Precision::Strict;
    std::uint32_t push_constant_bytes = 0;
    std::uint32_t storage_images = 0;   // storage images: descriptor bindings storage_buffers..storage_buffers+n-1 of set 0
    std::uint32_t storage_buffers = 0;  // descriptor bindings 0..n-1 of set 0 (0 for buffer-address kernels)
    std::uint32_t local_size[3] = {64, 1, 1};
    int quality_rank = 0;        // higher = preferred when several variants are eligible
};

struct KernelSet {
    std::string name;
    std::vector<KernelVariant> variants;
};

// A 32-bit specialization constant (SPIR-V SpecId -> value), fixed when the pipeline is created.
struct SpecConstant {
    std::uint32_t id = 0, value = 0;
};

struct KernelOptions {
    Precision precision = Precision::Strict;  // Strict only admits Strict variants; Fast admits both
    std::vector<SpecConstant> spec;
};

struct Dispatch {
    std::uint32_t x = 1, y = 1, z = 1;  // workgroup counts
};

// A compiled compute pipeline for the variant chosen on a given device. Created by Device::create_kernel.
class Kernel {
public:
    ~Kernel();
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;

    const KernelVariant& variant() const;  // the variant that was chosen
    const std::string& name() const;       // "<set>/<variant>"

private:
    friend class Device;
    Kernel();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vkc
