// SPDX-License-Identifier: AGPL-3.0-only
#include "vkc/version.hh"

#include "vkc/vkc.h"

namespace vkc {

const char* version_string() noexcept { return "1.0.0"; }

bool has_embedded_kernels() noexcept {
#ifdef VKC_HAS_EMBEDDED_KERNELS
    return true;
#else
    return false;
#endif
}

}  // namespace vkc

extern "C" const char* vkc_version(void) { return vkc::version_string(); }
