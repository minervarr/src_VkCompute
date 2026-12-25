# SPDX-License-Identifier: AGPL-3.0-only
# Script mode: turns a .spv file into a C++ include with an array of little-endian 32-bit words.
# Usage: cmake -DSPV=<in.spv> -DOUT=<out.inc> -DNAME=<name> -P VkcSpvToInc.cmake
file(READ "${SPV}" hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])" "0x\\4\\3\\2\\1u," words "${hex}")
file(SIZE "${SPV}" bytes)
math(EXPR count "${bytes} / 4")
file(WRITE "${OUT}" "// SPDX-License-Identifier: AGPL-3.0-only\n// Generated from ${NAME}.comp by cmake/VkcSpvToInc.cmake. Do not edit.\n"
  "inline constexpr unsigned int vkc_spirv_${NAME}[] = {${words}};\n"
  "inline constexpr unsigned long vkc_spirv_${NAME}_count = ${count};\n")
