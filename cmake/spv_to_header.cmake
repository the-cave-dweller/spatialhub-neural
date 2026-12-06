# spv_to_header.cmake — a SPIR-V file as a C array of 32-bit words:
#   cmake -DIN=x.spv -DOUT=x.h -DNAME=kX -P spv_to_header.cmake
file(READ "${IN}" hex HEX)
string(LENGTH "${hex}" len)
math(EXPR words "${len} / 8")
string(REGEX REPLACE "(..)(..)(..)(..)" "0x\\4\\3\\2\\1,\n" body "${hex}")
file(WRITE "${OUT}" "/* generated from a shader: do not edit */\n#include <stdint.h>\nstatic const uint32_t ${NAME}[${words}] = {\n${body}};\n")
