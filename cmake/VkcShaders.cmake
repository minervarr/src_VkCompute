# SPDX-License-Identifier: AGPL-3.0-only
# vkc_embed_shaders(<out_var> SOURCES <a.comp> ... [INCLUDE_DIRS <dir> ...])
#
# Compiles GLSL compute shaders to SPIR-V with glslc at build time and turns each
# one into a generated header  <build>/vkc_generated/<name>.spv.inc  holding a
# little-endian array of 32-bit words named  vkc_spirv_<name>.  The list of
# generated headers is returned in <out_var> so the caller can depend on it.
#
# glslc is a BUILD-TIME tool only (the library has no runtime dependency on it).
# If glslc is missing, the function does nothing and sets VKC_SHADERS_AVAILABLE=OFF;
# the caller then builds without embedded kernels.
function(vkc_embed_shaders out_var)
  cmake_parse_arguments(ARG "" "" "SOURCES;INCLUDE_DIRS" ${ARGN})
  find_program(VKC_GLSLC glslc)
  if(NOT VKC_GLSLC)
    message(WARNING "glslc not found: building without embedded kernels")
    set(VKC_SHADERS_AVAILABLE OFF PARENT_SCOPE)
    set(${out_var} "" PARENT_SCOPE)
    return()
  endif()
  set(VKC_SHADERS_AVAILABLE ON PARENT_SCOPE)
  set(gen_dir "${CMAKE_CURRENT_BINARY_DIR}/vkc_generated")
  file(MAKE_DIRECTORY "${gen_dir}")
  set(inc_flags "")
  foreach(d IN LISTS ARG_INCLUDE_DIRS)
    list(APPEND inc_flags "-I${d}")
  endforeach()
  set(outputs "")
  foreach(src IN LISTS ARG_SOURCES)
    get_filename_component(base "${src}" NAME_WE)
    set(spv "${gen_dir}/${base}.spv")
    set(inc "${gen_dir}/${base}.spv.inc")
    add_custom_command(
      OUTPUT "${inc}"
      COMMAND "${VKC_GLSLC}" --target-env=vulkan1.2 -O ${inc_flags} -MD -MF "${spv}.d" "${src}" -o "${spv}"
      COMMAND "${CMAKE_COMMAND}" -DSPV=${spv} -DOUT=${inc} -DNAME=${base}
              -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/VkcSpvToInc.cmake"
      DEPENDS "${src}"
      DEPFILE "${spv}.d"
      COMMENT "SPIR-V: ${base}"
      VERBATIM)
    list(APPEND outputs "${inc}")
  endforeach()
  set(${out_var} "${outputs}" PARENT_SCOPE)
endfunction()
