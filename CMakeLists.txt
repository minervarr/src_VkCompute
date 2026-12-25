# SPDX-License-Identifier: AGPL-3.0-only
cmake_minimum_required(VERSION 3.22)
project(vk_compute VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)               # implementation; public headers stay C++17-compatible
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)    # clangd-ready ensure
set(CMAKE_POSITION_INDEPENDENT_CODE ON)  # linked into shared hosts too

include(cmake/VkcShaders.cmake)
find_package(Threads REQUIRED)

# Vulkan headers are an API definition (system package), not a library. The loader is
# opened with dlopen at run time, so there is NO link-time dependency on libvulkan.
find_path(VKC_VULKAN_INCLUDE_DIR vulkan/vulkan.h)
if(VKC_VULKAN_INCLUDE_DIR)
  message(STATUS "vk_compute: Vulkan headers in ${VKC_VULKAN_INCLUDE_DIR}")
else()
  message(FATAL_ERROR "vk_compute: Vulkan headers not found (install the system package, e.g. vulkan-headers)")
endif()

# Kernels written in GLSL (shaders/kernels/*.comp), embedded as SPIR-V at build time.
file(GLOB VKC_KERNEL_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/kernels/*.comp")
vkc_embed_shaders(VKC_SPIRV_INCS SOURCES ${VKC_KERNEL_SOURCES}
                  INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/include")

add_library(vkc STATIC src/version.cc src/context.cc src/device.cc src/graph.cc src/blocks.cc src/realtime.cc src/c_api.cc src/embedded_kernels.cc ${VKC_SPIRV_INCS})
add_library(vkc::vkc ALIAS vkc)
target_include_directories(vkc PUBLIC include PRIVATE src "${CMAKE_CURRENT_BINARY_DIR}/vkc_generated")
target_compile_options(vkc PRIVATE -Wall -Wextra -Wpedantic)
if(VKC_VULKAN_INCLUDE_DIR)
  target_include_directories(vkc SYSTEM PRIVATE "${VKC_VULKAN_INCLUDE_DIR}")
  target_compile_definitions(vkc PRIVATE VKC_VULKAN_HEADERS_FOUND=1 VK_NO_PROTOTYPES=1)
endif()
if(VKC_SHADERS_AVAILABLE)
  target_compile_definitions(vkc PRIVATE VKC_HAS_EMBEDDED_KERNELS=1)
endif()
target_link_libraries(vkc PUBLIC ${CMAKE_DL_LIBS} Threads::Threads)
