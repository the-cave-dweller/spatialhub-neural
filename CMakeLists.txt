cmake_minimum_required(VERSION 3.16)
project(spatialhub_neural VERSION 0.5.23 LANGUAGES CXX)

# SpatialHub Neural: the plugin's two modules. `layer.so`, which SpatialHub's Vulkan layer loads inside a game
# (include/spatialhub/neural_plugin.h), and `viewer.so`, which SpatialHub's viewer loads for the desktop, videos and any
# game it shows (include/spatialhub/neural_viewer.h). The first is loaded in Steam's container next to whatever C++ library
# the game brings: its own goes inside it, as in the layer; the second is built the same way.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Vulkan REQUIRED)
find_package(Threads REQUIRED)
find_program(GLSLC glslc REQUIRED)
find_program(GLSLANG glslangValidator REQUIRED)   # the network's own kernels: glslang 16 or newer (FP8 cooperative matrices)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(GEN ${CMAKE_BINARY_DIR}/generated)
file(MAKE_DIRECTORY ${GEN})
function(shn_shader name source symbol)
  add_custom_command(
    OUTPUT ${GEN}/${name}_spv.h
    COMMAND ${GLSLC} -fshader-stage=compute -O ${ARGN} -I ${CMAKE_SOURCE_DIR}/shaders ${CMAKE_SOURCE_DIR}/${source} -o ${GEN}/${name}.spv
    COMMAND ${CMAKE_COMMAND} -DIN=${GEN}/${name}.spv -DOUT=${GEN}/${name}_spv.h -DNAME=${symbol} -P ${CMAKE_SOURCE_DIR}/cmake/spv_to_header.cmake
    DEPENDS ${CMAKE_SOURCE_DIR}/${source} ${CMAKE_SOURCE_DIR}/shaders/nr_frame.glsl ${CMAKE_SOURCE_DIR}/cmake/spv_to_header.cmake
    VERBATIM)
endfunction()
shn_shader(test_pass shaders/test_pass.comp kTestPassSpv)
shn_shader(nr_pre shaders/nr_pre.comp kNrPreSpv)
shn_shader(nr_blend shaders/nr_blend.comp kNrBlendSpv)
shn_shader(nr_post shaders/nr_post.comp kNrPostSpv)
# (0.3.0) the edit cache (shaders/nr_cache.comp): its pass, and the blend that also keeps the proxy its answer stood on. Only
# with the cache on; without it the blend above runs and nothing of the cache is made
shn_shader(nr_cache shaders/nr_cache.comp kNrCacheSpv)
shn_shader(nr_blend_cache shaders/nr_blend.comp kNrBlendCacheSpv -DSHN_CACHE=1)
# (0.4.0) where the picture moves, for the foveation without a head (src/fovea.h)
shn_shader(fov_saliency shaders/fov_saliency.comp kFovSaliencySpv)
# (0.5.0) the offload to the other card (src/remote.h): on the card that shows the frame, which answer lands, its landing, the
# carry and what is sent; on the other card, the two passes around the network with what was sent instead of the picture
shn_shader(nr_choose shaders/nr_choose.comp kNrChooseSpv)
shn_shader(nr_fetch shaders/nr_fetch.comp kNrFetchSpv)
shn_shader(nr_send shaders/nr_send.comp kNrSendSpv)
shn_shader(nr_cache_offload shaders/nr_cache.comp kNrCacheOffloadSpv -DSHN_OFFLOAD=1)
shn_shader(nr_pre_remote shaders/nr_pre.comp kNrPreRemoteSpv -DSHN_REMOTE=1)
shn_shader(nr_blend_remote shaders/nr_blend.comp kNrBlendRemoteSpv -DSHN_REMOTE=1)
# the same three passes for the viewer's module: a captured frame instead of a game's (SHN_VIEWER in shaders/nr_frame.glsl)
function(shn_viewer_shader name source symbol)
  add_custom_command(
    OUTPUT ${GEN}/${name}_spv.h
    COMMAND ${GLSLC} -fshader-stage=compute -O -DSHN_VIEWER=1 ${ARGN} -I ${CMAKE_SOURCE_DIR}/shaders ${CMAKE_SOURCE_DIR}/${source} -o ${GEN}/${name}.spv
    COMMAND ${CMAKE_COMMAND} -DIN=${GEN}/${name}.spv -DOUT=${GEN}/${name}_spv.h -DNAME=${symbol} -P ${CMAKE_SOURCE_DIR}/cmake/spv_to_header.cmake
    DEPENDS ${CMAKE_SOURCE_DIR}/${source} ${CMAKE_SOURCE_DIR}/shaders/nr_frame.glsl ${CMAKE_SOURCE_DIR}/shaders/nr_near.glsl ${CMAKE_SOURCE_DIR}/cmake/spv_to_header.cmake
    VERBATIM)
endfunction()
shn_viewer_shader(nr_pre_viewer shaders/nr_pre.comp kNrPreViewerSpv)
shn_viewer_shader(nr_blend_viewer shaders/nr_blend.comp kNrBlendViewerSpv)
shn_viewer_shader(nr_post_viewer shaders/nr_post.comp kNrPostViewerSpv)
shn_viewer_shader(nr_cache_viewer shaders/nr_cache.comp kNrCacheViewerSpv)
shn_viewer_shader(nr_blend_cache_viewer shaders/nr_blend.comp kNrBlendCacheViewerSpv -DSHN_CACHE=1)
shn_viewer_shader(fov_saliency_viewer shaders/fov_saliency.comp kFovSaliencyViewerSpv)
shn_viewer_shader(fov_contrast_viewer shaders/fov_contrast.comp kFovContrastViewerSpv)
add_custom_command(OUTPUT ${GEN}/fov_contrast_viewer_spv.h APPEND DEPENDS ${CMAKE_SOURCE_DIR}/shaders/nr_contrast.glsl)
shn_viewer_shader(nr_send_viewer shaders/nr_send.comp kNrSendViewerSpv)
shn_viewer_shader(nr_cache_offload_viewer shaders/nr_cache.comp kNrCacheOffloadViewerSpv -DSHN_OFFLOAD=1)
shn_viewer_shader(nr_pre_remote_viewer shaders/nr_pre.comp kNrPreRemoteViewerSpv -DSHN_REMOTE=1)
shn_viewer_shader(nr_blend_remote_viewer shaders/nr_blend.comp kNrBlendRemoteViewerSpv -DSHN_REMOTE=1)
shn_viewer_shader(nr_choose_viewer shaders/nr_choose.comp kNrChooseViewerSpv)
shn_viewer_shader(nr_fetch_viewer shaders/nr_fetch.comp kNrFetchViewerSpv)

# The network: third_party/OpenDLSS-NR's sources as they are (its graph, kernels' wrappers, model loading and the SiLU
# table of its CPU reference), compiled against src/nr/volk.h, with src/nr/nr_host.cpp as their Vulkan host in place of
# upstream's vk_context.cpp. Its tool, its bisect and its own host are not built.
set(NR ${CMAKE_SOURCE_DIR}/third_party/OpenDLSS-NR)
set(NR_SOURCES ${NR}/src/kernels.cpp ${NR}/src/nr_graph.cpp ${NR}/src/nr_model.cpp ${NR}/src/reference.cpp)
set_source_files_properties(${NR_SOURCES} PROPERTIES COMPILE_OPTIONS "-w")
add_library(spatialhub_neural SHARED src/plugin.cpp src/remote.cpp src/nr/nr_host.cpp src/nr/network.cpp ${NR_SOURCES}
            ${GEN}/test_pass_spv.h ${GEN}/nr_pre_spv.h ${GEN}/nr_blend_spv.h ${GEN}/nr_post_spv.h
            ${GEN}/nr_cache_spv.h ${GEN}/nr_blend_cache_spv.h ${GEN}/fov_saliency_spv.h
            ${GEN}/nr_choose_spv.h ${GEN}/nr_fetch_spv.h ${GEN}/nr_send_spv.h ${GEN}/nr_cache_offload_spv.h
            ${GEN}/nr_pre_remote_spv.h ${GEN}/nr_blend_remote_spv.h)
# src/nr first: <volk.h> must be ours
target_include_directories(spatialhub_neural PRIVATE src/nr src include ${NR}/src ${GEN} ${Vulkan_INCLUDE_DIRS})
target_compile_definitions(spatialhub_neural PRIVATE VK_NO_PROTOTYPES VK_ENABLE_BETA_EXTENSIONS SHN_VERSION_TEXT="${PROJECT_VERSION}")
target_compile_options(spatialhub_neural PRIVATE -Wall -Wextra -Wno-missing-field-initializers -O2)
set_target_properties(spatialhub_neural PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
target_link_libraries(spatialhub_neural PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
# the C++ runtime inside is nobody else's business: only shn_plugin_entry is exported
target_link_options(spatialhub_neural PRIVATE -static-libstdc++ -static-libgcc -Wl,--no-undefined -Wl,--exclude-libs,ALL
                    -Wl,--version-script=${CMAKE_SOURCE_DIR}/cmake/exports.map)
set_property(TARGET spatialhub_neural APPEND PROPERTY LINK_DEPENDS ${CMAKE_SOURCE_DIR}/cmake/exports.map)

# The viewer's module: the same network sources and the same host under them (src/nr/nr_host.h says why one host serves
# both), with src/viewer.cpp in place of src/plugin.cpp. Its own copy of everything: the two modules never share a process.
add_library(spatialhub_neural_viewer SHARED src/viewer.cpp src/remote.cpp src/nr/nr_host.cpp src/nr/network.cpp ${NR_SOURCES}
            ${GEN}/nr_pre_viewer_spv.h ${GEN}/nr_blend_viewer_spv.h ${GEN}/nr_post_viewer_spv.h
            ${GEN}/nr_cache_viewer_spv.h ${GEN}/nr_blend_cache_viewer_spv.h ${GEN}/fov_saliency_viewer_spv.h ${GEN}/fov_contrast_viewer_spv.h
            ${GEN}/nr_send_viewer_spv.h ${GEN}/nr_cache_offload_viewer_spv.h ${GEN}/nr_pre_remote_viewer_spv.h
            ${GEN}/nr_blend_remote_viewer_spv.h ${GEN}/nr_choose_viewer_spv.h ${GEN}/nr_fetch_viewer_spv.h)
target_include_directories(spatialhub_neural_viewer PRIVATE src/nr src include ${NR}/src ${GEN} ${Vulkan_INCLUDE_DIRS})
target_compile_definitions(spatialhub_neural_viewer PRIVATE VK_NO_PROTOTYPES VK_ENABLE_BETA_EXTENSIONS SHN_VERSION_TEXT="${PROJECT_VERSION}")
target_compile_options(spatialhub_neural_viewer PRIVATE -Wall -Wextra -Wno-missing-field-initializers -O2)
set_target_properties(spatialhub_neural_viewer PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
target_link_libraries(spatialhub_neural_viewer PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
target_link_options(spatialhub_neural_viewer PRIVATE -static-libstdc++ -static-libgcc -Wl,--no-undefined -Wl,--exclude-libs,ALL
                    -Wl,--version-script=${CMAKE_SOURCE_DIR}/cmake/exports_viewer.map)
set_property(TARGET spatialhub_neural_viewer APPEND PROPERTY LINK_DEPENDS ${CMAKE_SOURCE_DIR}/cmake/exports_viewer.map)

# The plugin as SpatialHub looks for it (its layout for every plugin; this one's id is «neural»): a folder with the
# manifest and the module the layer opens. build/plugin is that folder, ready to copy:
#   ~/.local/share/spatialhub/plugins/neural/    the user's own, no root needed (tools/install-user.sh)
#   <prefix>/lib/spatialhub/plugins/neural/      the system's (cmake --install)
set(SHN_PLUGIN_FOLDER ${CMAKE_BINARY_DIR}/plugin)
configure_file(plugin.conf.in ${SHN_PLUGIN_FOLDER}/plugin.conf @ONLY)
add_custom_command(TARGET spatialhub_neural POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:spatialhub_neural> ${SHN_PLUGIN_FOLDER}/layer.so
  VERBATIM)
add_custom_command(TARGET spatialhub_neural_viewer POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:spatialhub_neural_viewer> ${SHN_PLUGIN_FOLDER}/viewer.so
  VERBATIM)
# (0.3.0) `neural-models`: the user's own models (src/models/models.cpp, docs/MODELS.md), next to the modules, with the curated list
# (0.4.3) with the extractor of the official model from the user's own nvngx_dlssnr.dll (src/models/extract.cpp), which is also
# `extract.so` for SpatialHub to call (include/spatialhub/neural_extract.h; only its shn_* functions are exported)
add_executable(neural_models src/models/models.cpp src/models/extract.cpp)
target_include_directories(neural_models PRIVATE ${NR}/src include)
target_compile_options(neural_models PRIVATE -Wall -Wextra -O2)
target_link_options(neural_models PRIVATE -static-libstdc++ -static-libgcc)
set_target_properties(neural_models PROPERTIES OUTPUT_NAME neural-models RUNTIME_OUTPUT_DIRECTORY ${SHN_PLUGIN_FOLDER})
add_library(spatialhub_neural_extract SHARED src/models/extract.cpp)
target_include_directories(spatialhub_neural_extract PRIVATE ${NR}/src include)
target_compile_options(spatialhub_neural_extract PRIVATE -Wall -Wextra -O2)
set_target_properties(spatialhub_neural_extract PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
                      PREFIX "" OUTPUT_NAME extract LIBRARY_OUTPUT_DIRECTORY ${SHN_PLUGIN_FOLDER})
target_link_options(spatialhub_neural_extract PRIVATE -static-libstdc++ -static-libgcc -Wl,--no-undefined -Wl,--exclude-libs,ALL
                    -Wl,--version-script=${CMAKE_SOURCE_DIR}/cmake/exports_extract.map)
set_property(TARGET spatialhub_neural_extract APPEND PROPERTY LINK_DEPENDS ${CMAKE_SOURCE_DIR}/cmake/exports_extract.map)
add_custom_command(
  OUTPUT ${SHN_PLUGIN_FOLDER}/models/index.conf
  COMMAND ${CMAKE_COMMAND} -E make_directory ${SHN_PLUGIN_FOLDER}/models
  COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_SOURCE_DIR}/models/index.conf ${SHN_PLUGIN_FOLDER}/models/index.conf
  DEPENDS ${CMAKE_SOURCE_DIR}/models/index.conf
  VERBATIM)
add_custom_target(spatialhub_neural_model_index ALL DEPENDS ${SHN_PLUGIN_FOLDER}/models/index.conf)

# the network's kernels, next to the module: nr/shaders/*.spv and nr/ptx/*.ptx (tools/build-kernels.sh says how they are made)
file(GLOB NR_KERNEL_SOURCES ${NR}/shaders/* ${NR}/scripts/ptx/*.py)
add_custom_command(
  OUTPUT ${SHN_PLUGIN_FOLDER}/nr/kernels.stamp
  COMMAND ${CMAKE_COMMAND} -E env GLSLANG=${GLSLANG} PYTHON=${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/build-kernels.sh ${SHN_PLUGIN_FOLDER}/nr
  COMMAND ${CMAKE_COMMAND} -E touch ${SHN_PLUGIN_FOLDER}/nr/kernels.stamp
  DEPENDS ${NR_KERNEL_SOURCES} ${CMAKE_SOURCE_DIR}/tools/build-kernels.sh
  VERBATIM)
add_custom_target(spatialhub_neural_kernels ALL DEPENDS ${SHN_PLUGIN_FOLDER}/nr/kernels.stamp)
# the looks that come with the plugin (profiles/*.conf, docs/DESIGN.md section 15): SpatialHub lists them under its general
# profiles, after the user's own, and cannot overwrite them
file(GLOB SHN_PROFILES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/profiles/*.conf)
add_custom_command(
  OUTPUT ${SHN_PLUGIN_FOLDER}/profiles/profiles.stamp
  COMMAND ${CMAKE_COMMAND} -E rm -rf ${SHN_PLUGIN_FOLDER}/profiles
  COMMAND ${CMAKE_COMMAND} -E make_directory ${SHN_PLUGIN_FOLDER}/profiles
  COMMAND ${CMAKE_COMMAND} -E copy ${SHN_PROFILES} ${SHN_PLUGIN_FOLDER}/profiles
  COMMAND ${CMAKE_COMMAND} -E touch ${SHN_PLUGIN_FOLDER}/profiles/profiles.stamp
  DEPENDS ${SHN_PROFILES}
  VERBATIM)
add_custom_target(spatialhub_neural_profiles ALL DEPENDS ${SHN_PLUGIN_FOLDER}/profiles/profiles.stamp)
install(DIRECTORY ${SHN_PLUGIN_FOLDER}/ DESTINATION lib/spatialhub/plugins/neural USE_SOURCE_PERMISSIONS)

# the hold's own test: a small Vulkan program that does what a game does around a DLSS evaluate (tests/hold_test.cpp)
option(SHN_BUILD_TESTS "Build the hold test" ON)
if(SHN_BUILD_TESTS)
  # CPU-only profile tests use each module's configure callback and status writer with an idle module.
  add_library(profile_test_support STATIC EXCLUDE_FROM_ALL src/remote.cpp src/nr/nr_host.cpp src/nr/network.cpp ${NR_SOURCES})
  target_include_directories(profile_test_support PUBLIC src/nr src include ${NR}/src ${GEN} ${Vulkan_INCLUDE_DIRS})
  target_compile_definitions(profile_test_support PUBLIC VK_NO_PROTOTYPES VK_ENABLE_BETA_EXTENSIONS SHN_VERSION_TEXT="${PROJECT_VERSION}")
  target_link_libraries(profile_test_support PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
  foreach(module IN ITEMS viewer layer)
    add_executable(${module}_profile_test EXCLUDE_FROM_ALL tests/fovea_profile_test.cpp)
    target_link_libraries(${module}_profile_test PRIVATE profile_test_support)
  endforeach()
  target_compile_definitions(viewer_profile_test PRIVATE SHN_TEST_VIEWER)
  add_dependencies(viewer_profile_test spatialhub_neural_viewer)
  add_dependencies(layer_profile_test spatialhub_neural)

  shn_shader(game_pass tests/game_pass.comp kGamePassSpv)
  add_executable(hold_test tests/hold_test.cpp ${GEN}/game_pass_spv.h)
  target_include_directories(hold_test PRIVATE include ${GEN} ${Vulkan_INCLUDE_DIRS})
  target_link_libraries(hold_test PRIVATE Vulkan::Vulkan)
  target_compile_definitions(hold_test PRIVATE SHN_TEST_PTX="${CMAKE_SOURCE_DIR}/tests/mock_upscaler.ptx")
  # the viewer's module without a viewer: a small Vulkan program that does what SpatialHub's viewer does around a captured
  # frame (tests/viewer_test.cpp), on the card named, with no window
  add_executable(viewer_test tests/viewer_test.cpp)
  target_include_directories(viewer_test PRIVATE include ${Vulkan_INCLUDE_DIRS})
  target_compile_definitions(viewer_test PRIVATE VK_ENABLE_BETA_EXTENSIONS)
  target_link_libraries(viewer_test PRIVATE Vulkan::Vulkan ${CMAKE_DL_LIBS})
  # (0.5.0) what each card's link really carries, for the offload (tests/offload_bench.cpp; docs/DESIGN.md, section 20)
  add_executable(offload_bench tests/offload_bench.cpp)
  target_include_directories(offload_bench PRIVATE ${Vulkan_INCLUDE_DIRS})
  target_link_libraries(offload_bench PRIVATE Vulkan::Vulkan Threads::Threads)
  # (0.4.3) extract.so as SpatialHub calls it, by dlopen (tests/run_extract_test.sh runs it; no GPU)
  add_executable(extract_test tests/extract_test.cpp)
  target_include_directories(extract_test PRIVATE include)
  target_link_libraries(extract_test PRIVATE ${CMAKE_DL_LIBS})
  add_dependencies(extract_test spatialhub_neural_extract neural_models)
  # a layer that only looks at what reaches the driver around the upscaler's evaluate (tests/spy_layer.cpp says how to
  # use it): build/spy/ is its folder, with its manifest
  add_library(shn_spy SHARED tests/spy_layer.cpp)
  target_include_directories(shn_spy PRIVATE ${Vulkan_INCLUDE_DIRS})
  target_compile_definitions(shn_spy PRIVATE VK_ENABLE_BETA_EXTENSIONS)
  target_compile_options(shn_spy PRIVATE -Wall -Wextra -Wno-missing-field-initializers -Wno-unused-parameter -O2)
  set_target_properties(shn_spy PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/spy)
  target_link_options(shn_spy PRIVATE -static-libstdc++ -static-libgcc -Wl,--no-undefined)
  file(WRITE ${CMAKE_BINARY_DIR}/spy/spy_layer.json
"{
  \"file_format_version\": \"1.2.0\",
  \"layer\": {
    \"name\": \"VK_LAYER_SHN_spy\",
    \"type\": \"GLOBAL\",
    \"library_path\": \"./libshn_spy.so\",
    \"api_version\": \"1.3.0\",
    \"implementation_version\": \"1\",
    \"description\": \"SpatialHub Neural's test layer: what reaches the driver around the upscaler's evaluate\",
    \"functions\": { \"vkNegotiateLoaderLayerInterfaceVersion\": \"vkNegotiateLoaderLayerInterfaceVersion\" }
  }
}
")
endif()
