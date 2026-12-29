cmake_minimum_required(VERSION 3.24)
project(zeusllm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(ZEUS_BUILD_CUDA "Build CUDA kernels for sm_86 (Ampere)" OFF)

add_library(zeus_core STATIC
  src/gguf.cpp
  src/tokenizer.cpp
  src/quant.cpp
  src/model.cpp
  src/jinja.cpp
)
target_include_directories(zeus_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(zeus_core PRIVATE -Wall -Wextra -Wpedantic)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(zeus_core PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(zeus-gguf tools/gguf_dump.cpp)
target_link_libraries(zeus-gguf PRIVATE zeus_core)

add_executable(zeus-tokenize tools/tokenize.cpp)
target_link_libraries(zeus-tokenize PRIVATE zeus_core)

add_executable(zeus-cli tools/zeus_cli.cpp)
target_link_libraries(zeus-cli PRIVATE zeus_core)

enable_testing()
add_executable(test_gguf tests/test_gguf.cpp)
target_link_libraries(test_gguf PRIVATE zeus_core)
add_test(NAME test_gguf COMMAND test_gguf)

add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE zeus_core)
add_test(NAME test_tokenizer COMMAND test_tokenizer)

add_executable(test_quant tests/test_quant.cpp)
target_link_libraries(test_quant PRIVATE zeus_core)
add_test(NAME test_quant COMMAND test_quant)
add_executable(test_jinja tests/test_jinja.cpp)
target_link_libraries(test_jinja PRIVATE zeus_core)
add_test(NAME test_jinja COMMAND test_jinja)

if(ZEUS_BUILD_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  add_library(zeus_cuda STATIC src/cuda/gemv.cu src/cuda/gemm.cu src/cuda/qwen4_runner.cu src/cuda/glimmer_runner.cu src/cuda/glimmer_mma.cu src/cuda/glimmer_draft.cu src/cuda/batched.cu src/cuda/gemm_q.cu src/cuda/hc.cu src/cuda/tmat.cu src/cuda/moe_fast.cu src/cuda/qfast.cu src/cuda/dflash2.cu src/cuda/prefill_kernels.cu src/cuda/prefill_f16.cu src/cuda/prefill_gdn.cu src/cuda/prefill_qsa.cu)
  target_include_directories(zeus_cuda PUBLIC include)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(zeus_cuda PUBLIC OpenMP::OpenMP_CXX)
  endif()
  set_target_properties(zeus_cuda PROPERTIES CUDA_ARCHITECTURES 86 CUDA_SEPARABLE_COMPILATION OFF)
  add_executable(zeus-bench-gemv tools/bench_gemv.cu)
  target_link_libraries(zeus-bench-gemv PRIVATE zeus_cuda zeus_core)
  set_target_properties(zeus-bench-gemv PROPERTIES CUDA_ARCHITECTURES 86)
  add_executable(zeus-bench-gemm tools/bench_gemm.cu)
  target_link_libraries(zeus-bench-gemm PRIVATE zeus_cuda zeus_core)
  set_target_properties(zeus-bench-gemm PROPERTIES CUDA_ARCHITECTURES 86)
  add_executable(zeus-bench-dequant tools/bench_dequant.cu)
  target_link_libraries(zeus-bench-dequant PRIVATE zeus_cuda zeus_core)
  set_target_properties(zeus-bench-dequant PROPERTIES CUDA_ARCHITECTURES 86)
  add_executable(zeus-gpu tools/zeus_gpu.cpp)
  target_link_libraries(zeus-gpu PRIVATE zeus_cuda zeus_core)
  set_target_properties(zeus-gpu PROPERTIES CUDA_ARCHITECTURES 86)
  add_executable(zeus-glimmer tools/zeus_glimmer.cpp)
  target_link_libraries(zeus-glimmer PRIVATE zeus_cuda zeus_core)
  set_target_properties(zeus-glimmer PROPERTIES CUDA_ARCHITECTURES 86)
endif()
