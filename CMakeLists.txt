cmake_minimum_required(VERSION 3.16)
project(spatialhub_neural VERSION 0.1.0 LANGUAGES CXX)

# SpatialHub Neural: the plugin SpatialHub's Vulkan layer loads inside a game (include/spatialhub/neural_plugin.h).
# It is loaded in Steam's container next to whatever C++ library the game brings: its own goes inside it, as in the layer.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Vulkan REQUIRED)
find_program(GLSLC glslc REQUIRED)

set(GEN ${CMAKE_BINARY_DIR}/generated)
file(MAKE_DIRECTORY ${GEN})
function(shn_shader name source symbol)
  add_custom_command(
    OUTPUT ${GEN}/${name}_spv.h
    COMMAND ${GLSLC} -fshader-stage=compute -O ${CMAKE_SOURCE_DIR}/${source} -o ${GEN}/${name}.spv
    COMMAND ${CMAKE_COMMAND} -DIN=${GEN}/${name}.spv -DOUT=${GEN}/${name}_spv.h -DNAME=${symbol} -P ${CMAKE_SOURCE_DIR}/cmake/spv_to_header.cmake
    DEPENDS ${CMAKE_SOURCE_DIR}/${source} ${CMAKE_SOURCE_DIR}/cmake/spv_to_header.cmake
    VERBATIM)
endfunction()
shn_shader(test_pass shaders/test_pass.comp kTestPassSpv)

add_library(spatialhub_neural SHARED src/plugin.cpp ${GEN}/test_pass_spv.h)
target_include_directories(spatialhub_neural PRIVATE include ${GEN} ${Vulkan_INCLUDE_DIRS})
target_compile_options(spatialhub_neural PRIVATE -Wall -Wextra -Wno-missing-field-initializers -O2)
set_target_properties(spatialhub_neural PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
target_link_options(spatialhub_neural PRIVATE -static-libstdc++ -static-libgcc -Wl,--no-undefined)

# where SpatialHub's layer looks for it without being told: ~/.local/share/spatialhub/neural (no root needed), or the system's
install(TARGETS spatialhub_neural LIBRARY DESTINATION lib/spatialhub/neural)

# the hold's own test: a small Vulkan program that does what a game does around a DLSS evaluate (tests/hold_test.cpp)
option(SHN_BUILD_TESTS "Build the hold test" ON)
if(SHN_BUILD_TESTS)
  shn_shader(game_pass tests/game_pass.comp kGamePassSpv)
  add_executable(hold_test tests/hold_test.cpp ${GEN}/game_pass_spv.h)
  target_include_directories(hold_test PRIVATE include ${GEN} ${Vulkan_INCLUDE_DIRS})
  target_link_libraries(hold_test PRIVATE Vulkan::Vulkan)
  target_compile_definitions(hold_test PRIVATE SHN_TEST_PTX="${CMAKE_SOURCE_DIR}/tests/mock_upscaler.ptx")
endif()
