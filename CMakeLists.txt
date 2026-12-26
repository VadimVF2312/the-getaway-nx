cmake_minimum_required(VERSION 3.20)
project(ps2-web-recomp CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(PS2_BUILD_TOOLS "Build the recompiler tools" ON)
if(NINTENDO_SWITCH)
    set(PS2_BUILD_TOOLS OFF CACHE BOOL "Build the recompiler tools" FORCE)
endif()
set(PS2_GENERATED "" CACHE PATH "Folder with the C++ generated for a game")

if(EMSCRIPTEN)
    add_compile_options(-msimd128 -mtail-call -fwasm-exceptions -sWASM_LEGACY_EXCEPTIONS=0 -pthread)
    add_link_options(-msimd128 -mtail-call -fwasm-exceptions -sWASM_LEGACY_EXCEPTIONS=0 -pthread)
endif()

if(NOT EMSCRIPTEN AND PS2_BUILD_TOOLS)
    add_executable(eerecomp
        recomp/main.cpp
        recomp/r5900.cpp
        recomp/elf.cpp
        recomp/analysis.cpp
        recomp/codegen.cpp
        recomp/snr2.cpp)

    add_executable(vujit_dump recomp/vujit_dump.cpp runtime/src/vu_jit.cpp)
    target_include_directories(vujit_dump PRIVATE runtime/include runtime/src)
    add_executable(vurecomp recomp/vurecomp.cpp)
    target_include_directories(vurecomp PRIVATE runtime/include)
    if(NOT MSVC)
        target_compile_options(eerecomp PRIVATE -Wall -Wextra)
        target_compile_options(vurecomp PRIVATE -Wall -Wextra)
    endif()
endif()

add_library(ps2runtime STATIC
    runtime/src/memory.cpp
    runtime/src/dispatch.cpp
    runtime/src/system.cpp
    runtime/src/kernel.cpp
    runtime/src/hw.cpp
    runtime/src/cop.cpp
    runtime/src/disc.cpp
    runtime/src/dmac.cpp
    runtime/src/vif.cpp
    runtime/src/vu_micro.cpp
    runtime/src/vu_jit.cpp
    runtime/src/vu_jit_web.cpp
    runtime/src/ipu/ipu.cpp
    runtime/src/gs/gs.cpp
    runtime/src/gs/gif.cpp
    runtime/src/gs/queue.cpp
    runtime/src/gs/raster.cpp
    runtime/src/gs/rows.cpp
    runtime/src/iop/cpu.cpp
    runtime/src/iop/kernel.cpp
    runtime/src/iop/libs.cpp
    runtime/src/iop/hw.cpp
    runtime/src/iop/spu2.cpp
    runtime/src/iop/sio2.cpp
    runtime/src/iop/io.cpp
    runtime/src/iop/cdvd.cpp
    runtime/src/iop/sif.cpp
    runtime/src/iop/cdvdfsv.cpp)
target_include_directories(ps2runtime PUBLIC runtime/include)
if(NOT MSVC)
    target_compile_options(ps2runtime PRIVATE -Wall -Wextra)
endif()
if(WIN32)
    target_compile_definitions(ps2runtime PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()

option(PS2_GL "Draw with OpenGL compute shaders" ON)
if(PS2_GL AND NOT EMSCRIPTEN)
    foreach(shader gs blit)
        string(REPLACE "gs" "kGsShader" name "${shader}")
        string(REPLACE "blit" "kBlitShader" name "${name}")
        set(out "${CMAKE_BINARY_DIR}/${shader}_glsl.cpp")
        add_custom_command(OUTPUT "${out}"
            COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_SOURCE_DIR}/runtime/src/gs/gpu/${shader}.glsl -DOUT=${out} -DNAME=${name} -P ${CMAKE_SOURCE_DIR}/cmake/embed.cmake
            DEPENDS runtime/src/gs/gpu/${shader}.glsl cmake/embed.cmake)
        target_sources(ps2runtime PRIVATE "${out}")
    endforeach()
    target_sources(ps2runtime PRIVATE runtime/src/gs/gpu/gpu.cpp)
    target_compile_definitions(ps2runtime PUBLIC PS2_GPU PS2_GL)
endif()

set(PS2_WGPU_DIR "${CMAKE_SOURCE_DIR}/third_party/wgpu-native" CACHE PATH "wgpu-native release folder")
if(EMSCRIPTEN OR (NOT PS2_GL AND NOT NINTENDO_SWITCH AND EXISTS "${PS2_WGPU_DIR}/lib/libwgpu_native.a"))
    set(PS2_GS_WGSL "${CMAKE_BINARY_DIR}/gs_wgsl.cpp")
    add_custom_command(OUTPUT "${PS2_GS_WGSL}"
        COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_SOURCE_DIR}/runtime/src/gs/gpu/gs.wgsl -DOUT=${PS2_GS_WGSL} -DNAME=kGsShader -P ${CMAKE_SOURCE_DIR}/cmake/embed.cmake
        DEPENDS runtime/src/gs/gpu/gs.wgsl cmake/embed.cmake)
    set(PS2_BLIT_WGSL "${CMAKE_BINARY_DIR}/blit_wgsl.cpp")
    add_custom_command(OUTPUT "${PS2_BLIT_WGSL}"
        COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_SOURCE_DIR}/runtime/src/gs/gpu/blit.wgsl -DOUT=${PS2_BLIT_WGSL} -DNAME=kBlitShader -P ${CMAKE_SOURCE_DIR}/cmake/embed.cmake
        DEPENDS runtime/src/gs/gpu/blit.wgsl cmake/embed.cmake)
    target_sources(ps2runtime PRIVATE runtime/src/gs/gpu/gpu.cpp "${PS2_GS_WGSL}" "${PS2_BLIT_WGSL}")
    target_compile_definitions(ps2runtime PUBLIC PS2_GPU)
    if(EMSCRIPTEN)
        target_compile_options(ps2runtime PUBLIC --use-port=emdawnwebgpu)
        target_link_options(ps2runtime PUBLIC --use-port=emdawnwebgpu)
    else()
        target_include_directories(ps2runtime PRIVATE "${PS2_WGPU_DIR}/include")
        target_link_libraries(ps2runtime PUBLIC "${PS2_WGPU_DIR}/lib/libwgpu_native.a" dl pthread m)
        if(APPLE)
            target_link_libraries(ps2runtime PUBLIC "-framework Metal" "-framework QuartzCore" "-framework Foundation" "-framework CoreFoundation" "-framework IOKit" "-framework IOSurface" objc)
        endif()
    endif()
endif()

if(PS2_GENERATED)
    file(GLOB PS2_UNITS CONFIGURE_DEPENDS "${PS2_GENERATED}/*.cpp")
    add_library(ps2game STATIC ${PS2_UNITS})
    if(EXISTS "${PS2_GENERATED}/vu1_table.cpp")
        target_compile_definitions(ps2runtime PRIVATE PS2_HAS_GENERATED_VU)
    endif()
    target_include_directories(ps2game PRIVATE "${PS2_GENERATED}")
    target_link_libraries(ps2game PUBLIC ps2runtime)
    if(MSVC)
        target_compile_options(ps2game PRIVATE /wd4101 /wd4102 /wd4189 /wd4244 /wd4267 /bigobj)
    else()
        target_compile_options(ps2game PRIVATE -Wno-unused-label -Wno-unused-variable)
        # A product and a sum made into one operation round differently from the PlayStation 2 and from the PC build.
        target_compile_options(ps2game PRIVATE -ffp-contract=off)
    endif()

    if(EMSCRIPTEN)
        set(PS2_WEB_ELF "" CACHE FILEPATH "Game executable preloaded as /game/core.elf")
        set(PS2_WEB_BOOT_FILE "" CACHE FILEPATH "Text file holding the argv[0] the game sees, preloaded as /game/boot.txt")
        set(PS2_WEB_PATCHES "" CACHE FILEPATH "Patch list the runtime writes into memory, preloaded as /game/patches.txt")
        add_executable(ps2web host/web.cpp)
        if(PS2_WEB_BOOT_FILE)
            target_link_options(ps2web PRIVATE "SHELL:--preload-file \"${PS2_WEB_BOOT_FILE}@/game/boot.txt\"")
        endif()
        if(PS2_WEB_PATCHES)
            target_link_options(ps2web PRIVATE "SHELL:--preload-file \"${PS2_WEB_PATCHES}@/game/patches.txt\"")
        endif()
        target_link_libraries(ps2web PRIVATE ps2game ps2runtime)
        target_link_options(ps2web PRIVATE --profiling-funcs -sJSPI -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=268435456 -sPTHREAD_POOL_SIZE=2 -sALLOW_TABLE_GROWTH=1 -lidbfs.js -sSTACK_SIZE=16777216 -sENVIRONMENT=web
            -sEXPORTED_FUNCTIONS=_main,_ps2web_pad,_ps2web_pad_connected,_ps2web_resize,_ps2web_gpu_ms,_ps2web_frames,_ps2web_primitives,_ps2web_audio_ring,_ps2web_audio_queued_ms,_ps2web_idle_ms,_ps2web_vu_interpreted,_ps2web_quick_state,_ps2web_video_options,_ps2web_stream
            -sEXPORTED_RUNTIME_METHODS=callMain,addRunDependency,removeRunDependency,HEAPU8,ENV
            --shell-file ${CMAKE_SOURCE_DIR}/web/shell.html --preload-file ${PS2_WEB_ELF}@/game/core.elf)
        set_target_properties(ps2web PROPERTIES SUFFIX ".html" LINK_DEPENDS ${CMAKE_SOURCE_DIR}/web/shell.html)
        return()
    endif()

    if(NINTENDO_SWITCH)
        add_executable(ps2run host/main.cpp host/window.cpp host/settings.cpp host/sample_switch.cpp)
        target_link_libraries(ps2run PRIVATE ps2game ps2runtime)
        target_compile_definitions(ps2run PRIVATE PS2_WINDOW PS2_SWITCH)
        option(PS2_SWITCH_NXLINK "Enable nxlink stdio for Switch builds" OFF)
        if(PS2_SWITCH_NXLINK)
            target_compile_definitions(ps2run PRIVATE PS2_SWITCH_NXLINK)
        endif()
        find_package(SDL2 REQUIRED)
        target_link_libraries(ps2run PRIVATE SDL2::SDL2)
        set(PS2_SWITCH_APP_TITLE "The Getaway" CACHE STRING "Switch app title")
        set(PS2_SWITCH_APP_AUTHOR "ps2-web-recomp" CACHE STRING "Switch app author")
        set(PS2_SWITCH_APP_VERSION "1.0.0" CACHE STRING "Switch app version")
        set(PS2_SWITCH_ROMFS "" CACHE PATH "RomFS directory bundled into the NRO")
        set(_nx_romfs "")
        if(PS2_SWITCH_ROMFS AND EXISTS "${PS2_SWITCH_ROMFS}")
            set(_nx_romfs ROMFS "${PS2_SWITCH_ROMFS}")
        endif()
        nx_generate_nacp(${CMAKE_CURRENT_BINARY_DIR}/ps2run.nacp NAME "${PS2_SWITCH_APP_TITLE}" AUTHOR "${PS2_SWITCH_APP_AUTHOR}" VERSION "${PS2_SWITCH_APP_VERSION}")
        nx_create_nro(ps2run NACP ${CMAKE_CURRENT_BINARY_DIR}/ps2run.nacp ${_nx_romfs})
        return()
    endif()

    add_executable(ps2run host/main.cpp host/settings.cpp)
    if(WIN32)
        target_sources(ps2run PRIVATE host/sample_win.cpp)
        target_link_options(ps2run PRIVATE /MAP:ps2run.map)
    endif()
    target_link_libraries(ps2run PRIVATE ps2game ps2runtime)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        target_sources(ps2run PRIVATE host/profile.cpp)
        target_compile_definitions(ps2run PRIVATE PS2_PROFILE)
    endif()
    find_package(SDL2 QUIET)
    if(SDL2_FOUND AND NOT EMSCRIPTEN)
        target_sources(ps2run PRIVATE host/window.cpp)
        target_compile_definitions(ps2run PRIVATE PS2_WINDOW)
        target_link_libraries(ps2run PRIVATE SDL2::SDL2)
        if(WIN32)
            get_target_property(_sdl2_dll SDL2::SDL2 IMPORTED_LOCATION)
            if(_sdl2_dll)
                add_custom_command(TARGET ps2run POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_sdl2_dll}" "$<TARGET_FILE_DIR:ps2run>")
            endif()
        endif()
    endif()
endif()
