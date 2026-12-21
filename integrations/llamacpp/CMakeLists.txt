cmake_minimum_required(VERSION 3.16)
project(mugen_llamacpp_integration LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(MUGEN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.." CACHE PATH "Path to Mugen repository root")
set(LLAMA_CPP_DIR "" CACHE PATH "Path to llama.cpp source or install directory")
set(MUGEN_FFI_LIB "" CACHE FILEPATH "Optional explicit path to libmugen_ffi.a / mugen_ffi.lib")
option(MUGEN_LLAMA_LEGACY_KV_API "Use legacy llama_kv_self_seq_rm/add instead of llama_memory_seq_rm/add" OFF)

if(NOT TARGET llama)
    if(LLAMA_CPP_DIR STREQUAL "")
        message(FATAL_ERROR "Please pass -DLLAMA_CPP_DIR=/path/to/llama.cpp")
    endif()
    if(EXISTS "${LLAMA_CPP_DIR}/CMakeLists.txt")
        add_subdirectory("${LLAMA_CPP_DIR}" llama_cpp_build EXCLUDE_FROM_ALL)
    else()
        find_package(llama REQUIRED PATHS "${LLAMA_CPP_DIR}")
    endif()
endif()

if(MUGEN_FFI_LIB STREQUAL "")
    if(WIN32)
        set(MUGEN_FFI_LIB "${MUGEN_DIR}/target/release/mugen_ffi.lib")
    else()
        set(MUGEN_FFI_LIB "${MUGEN_DIR}/target/release/libmugen_ffi.a")
    endif()
endif()

if(NOT EXISTS "${MUGEN_FFI_LIB}")
    message(FATAL_ERROR
        "Mugen static library not found at ${MUGEN_FFI_LIB}. "
        "Run `cargo build --release -p mugen-ffi` in ${MUGEN_DIR} first.")
endif()

add_executable(mugen_llama_cli mugen_llama_cli.cpp)
target_include_directories(mugen_llama_cli PRIVATE "${MUGEN_DIR}/include")
target_link_libraries(mugen_llama_cli PRIVATE llama "${MUGEN_FFI_LIB}")

if(MUGEN_LLAMA_LEGACY_KV_API)
    target_compile_definitions(mugen_llama_cli PRIVATE MUGEN_LLAMA_LEGACY_KV_API=1)
endif()

if(WIN32)
    target_link_libraries(mugen_llama_cli PRIVATE ws2_32 userenv bcrypt ntdll advapi32)
elseif(APPLE)
    target_link_libraries(mugen_llama_cli PRIVATE pthread dl m)
else()
    target_link_libraries(mugen_llama_cli PRIVATE pthread dl m)
endif()
