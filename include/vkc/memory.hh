// SPDX-License-Identifier: AGPL-3.0-only
// Buffers and the memory behind them. DESIGN CONTRACT (see docs/02): own sub-allocator, no VMA.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace vkc {

enum class MemoryKind {
    DeviceLocal,   // fastest for the GPU; filled through staging
    Upload,        // host-visible, write-combined: CPU writes, GPU reads
    Readback,      // host-visible, cached: GPU writes, CPU reads
    Unified,       // host-visible AND device-local (integrated GPUs): zero-copy
};

enum BufferUsage : std::uint32_t {
    kStorage = 1u << 0,
    kTransferSrc = 1u << 1,
    kTransferDst = 1u << 2,
    kDeviceAddress = 1u << 3,   // can be addressed from shaders by 64-bit pointer (BDA)
};

struct BufferDesc {
    std::size_t size = 0;
    std::uint32_t usage = kStorage | kTransferSrc | kTransferDst;
    MemoryKind memory = MemoryKind::DeviceLocal;
    std::string debug_name = {};
};

// Owning handle of a buffer and its memory. Created by Device::create_buffer.
class Buffer {
public:
    ~Buffer();
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    std::size_t size() const;
    MemoryKind kind() const;
    // CPU pointer for Upload/Readback/Unified buffers (persistently mapped); nullptr for DeviceLocal.
    void* mapped() const;
    // 64-bit GPU address (needs kDeviceAddress); 0 otherwise.
    std::uint64_t device_address() const;
    const std::string& name() const;

private:
    friend class Device;
    friend class Realtime;
    Buffer();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

enum class ImageFormat { R32F, RGBA32F };  // both are guaranteed storage-image formats on every Vulkan device

struct ImageDesc {
    std::uint32_t width = 0, height = 0;
    ImageFormat format = ImageFormat::R32F;
};

// 2-D storage image in device-local memory, always in the GENERAL layout (the library tracks no layouts).
// Created by Device::create_image; filled and read with Device::upload_image / download_image.
class Image {
public:
    ~Image();
    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;
    std::uint32_t width() const;
    std::uint32_t height() const;
    ImageFormat format() const;
    std::size_t texel_bytes() const;  // 4 or 16

private:
    friend class Device;
    Image();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vkc
