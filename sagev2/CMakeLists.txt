cmake_minimum_required(VERSION 3.24)
project(sagev2 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(SAGEV2_BUILD_RUNNER "Build the standalone sample runner" ON)

find_package(CUDAToolkit REQUIRED)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 90)
endif()

add_library(sagev2 SHARED
  csrc/sagev2_api.cpp
  csrc/sagev2_kernels.cu
)

target_include_directories(sagev2
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/include
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

target_compile_options(sagev2 PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -lineinfo -Xcompiler=-fPIC>
)

target_link_libraries(sagev2 PUBLIC CUDA::cuda_driver CUDA::cudart)

set_target_properties(sagev2 PROPERTIES
  OUTPUT_NAME sagev2
)

if(SAGEV2_BUILD_RUNNER)
  add_executable(sagev2_runner csrc/sagev2_runner.cpp)
  target_include_directories(sagev2_runner PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/csrc/include)
  target_link_libraries(sagev2_runner PRIVATE sagev2 CUDA::cuda_driver CUDA::cudart)
endif()
