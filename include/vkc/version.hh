// SPDX-License-Identifier: AGPL-3.0-only
// vk_compute: general-purpose GPU compute on Vulkan. Version and build information.
#pragma once

namespace vkc {

inline constexpr int kVersionMajor = 0;
inline constexpr int kVersionMinor = 1;
inline constexpr int kVersionPatch = 0;

// "1.0.0"
const char* version_string() noexcept;

// True when this build embeds SPIR-V kernels (glslc was available at build time).
bool has_embedded_kernels() noexcept;

}  // namespace vkc
