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
# the C++ runtime inside is nobody else's business: only shn_plugin_entry is exported
target_link_options(spatialhub_neural PRIVATE -static-libstdc++ -static-libgcc -Wl,--no-undefined -Wl,--exclude-libs,ALL)

# The plugin as SpatialHub looks for it (its layout for every plugin; this one's id is «neural»): a folder with the
# manifest and the module the layer opens. build/plugin is that folder, ready to copy:
#   ~/.local/share/spatialhub/plugins/neural/    the user's own, no root needed (tools/install-user.sh)
#   <prefix>/lib/spatialhub/plugins/neural/      the system's (cmake --install)
set(SHN_PLUGIN_FOLDER ${CMAKE_BINARY_DIR}/plugin)
configure_file(plugin.conf.in ${SHN_PLUGIN_FOLDER}/plugin.conf @ONLY)
add_custom_command(TARGET spatialhub_neural POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:spatialhub_neural> ${SHN_PLUGIN_FOLDER}/layer.so
  VERBATIM)
install(DIRECTORY ${SHN_PLUGIN_FOLDER}/ DESTINATION lib/spatialhub/plugins/neural USE_SOURCE_PERMISSIONS)

# the hold's own test: a small Vulkan program that does what a game does around a DLSS evaluate (tests/hold_test.cpp)
option(SHN_BUILD_TESTS "Build the hold test" ON)
if(SHN_BUILD_TESTS)
  shn_shader(game_pass tests/game_pass.comp kGamePassSpv)
  add_executable(hold_test tests/hold_test.cpp ${GEN}/game_pass_spv.h)
  target_include_directories(hold_test PRIVATE include ${GEN} ${Vulkan_INCLUDE_DIRS})
  target_link_libraries(hold_test PRIVATE Vulkan::Vulkan)
  target_compile_definitions(hold_test PRIVATE SHN_TEST_PTX="${CMAKE_SOURCE_DIR}/tests/mock_upscaler.ptx")
endif()
