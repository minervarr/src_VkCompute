# SPDX-License-Identifier: AGPL-3.0-only
# Helper for projects that want vk_compute as an OPTIONAL dependency: if the library is not there, the
# project still configures and builds, and the feature that needs the GPU falls back to the CPU.
#
#   # In the consumer's CMakeLists.txt (VKC_DIR may be overridden with -DVKC_DIR=...):
#   set(VKC_DIR "${CMAKE_SOURCE_DIR}/../vk_compute" CACHE PATH "Path of the vk_compute checkout (optional)")
#   if(EXISTS "${VKC_DIR}/cmake/vk_compute_optional.cmake")
#     include("${VKC_DIR}/cmake/vk_compute_optional.cmake")
#   endif()
#   vkc_use_optional(VKC_FOUND)                      # sets VKC_FOUND to ON or OFF
#   add_executable(app main.cc)
#   vkc_link_optional(app)                           # links vkc::vkc and defines VKC_AVAILABLE=1 when found
#
# The C++ side then guards the GPU path with `#if defined(VKC_AVAILABLE)` and keeps its CPU path always.
# If the include() above was skipped (library absent), define no-op stand-ins:
#   if(NOT COMMAND vkc_use_optional)
#     function(vkc_use_optional out) set(${out} OFF PARENT_SCOPE) endfunction()
#     function(vkc_link_optional) endfunction()
#   endif()
include_guard(GLOBAL)

set(VKC_DIR "${CMAKE_SOURCE_DIR}/../vk_compute" CACHE PATH "Path of the vk_compute checkout (optional dependency)")
set(_VKC_OPTIONAL_HELPER_DIR "${CMAKE_CURRENT_LIST_DIR}")

# vkc_use_optional(<out_var> [DIR <path>] [BINARY_DIR <path>])
# Adds vk_compute with add_subdirectory (library only: no tests, no tools) when it can be built here, and
# sets <out_var> to ON; otherwise sets it to OFF with a status message (never an error).
function(vkc_use_optional out_var)
  cmake_parse_arguments(ARG "" "DIR;BINARY_DIR" "" ${ARGN})
  if(NOT ARG_DIR)
    # Prefer the checkout this file lives in, then VKC_DIR.
    if(EXISTS "${_VKC_OPTIONAL_HELPER_DIR}/../CMakeLists.txt")
      get_filename_component(ARG_DIR "${_VKC_OPTIONAL_HELPER_DIR}/.." ABSOLUTE)
    else()
      set(ARG_DIR "${VKC_DIR}")
    endif()
  endif()
  if(NOT ARG_BINARY_DIR)
    set(ARG_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/vk_compute")
  endif()
  set(${out_var} OFF PARENT_SCOPE)
  if(TARGET vkc)
    set(${out_var} ON PARENT_SCOPE)
    return()
  endif()
  if(NOT EXISTS "${ARG_DIR}/CMakeLists.txt")
    message(STATUS "vk_compute not found at '${ARG_DIR}': GPU features fall back to the CPU (set -DVKC_DIR=<path> to enable)")
    return()
  endif()
  find_path(_vkc_vulkan_headers vulkan/vulkan.h)
  if(NOT _vkc_vulkan_headers)
    message(STATUS "vk_compute found but the Vulkan headers are missing (system package vulkan-headers): GPU features fall back to the CPU")
    return()
  endif()
  set(VKC_BUILD_TESTS OFF)
  set(VKC_BUILD_TOOLS OFF)
  add_subdirectory("${ARG_DIR}" "${ARG_BINARY_DIR}")
  message(STATUS "vk_compute: using ${ARG_DIR}")
  set(${out_var} ON PARENT_SCOPE)
endfunction()

# vkc_link_optional(<target> [PRIVATE|PUBLIC])  Links vkc::vkc and defines VKC_AVAILABLE=1 when vk_compute is present;
# does nothing when it is absent.
function(vkc_link_optional target)
  set(vis PRIVATE)
  if(ARGC GREATER 1)
    set(vis "${ARGV1}")
  endif()
  if(TARGET vkc)
    target_link_libraries(${target} ${vis} vkc)
    target_compile_definitions(${target} ${vis} VKC_AVAILABLE=1)
  endif()
endfunction()
