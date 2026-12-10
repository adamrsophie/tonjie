cmake_minimum_required(VERSION 3.16)
project(tonjie_cpp VERSION 0.1.0 LANGUAGES CXX)

option(TONJIE_WERROR "Treat compiler warnings as errors" OFF)
option(TONJIE_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

set(TONJIE_WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion)
if(TONJIE_WERROR)
  list(APPEND TONJIE_WARNINGS -Werror)
endif()
if(TONJIE_SANITIZE)
  set(TONJIE_SANITIZER_FLAGS -fsanitize=address,undefined -fno-sanitize-recover=all
                             -fno-omit-frame-pointer)
  add_compile_options(${TONJIE_SANITIZER_FLAGS})
  add_link_options(${TONJIE_SANITIZER_FLAGS})
endif()

# The library includes the ABI header as "tonjie_abi.h" from src/, the directory the R
# package build compiles from.
add_library(tonjie-cpp STATIC
  src/engine.cpp
  src/fit.cpp
  src/linalg.cpp
  src/model.cpp
  src/newton.cpp
  src/proposal.cpp
  src/random.cpp
  src/scan.cpp
  src/status.cpp
  src/threads.cpp
)
target_include_directories(tonjie-cpp
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_options(tonjie-cpp PRIVATE ${TONJIE_WARNINGS})
target_link_libraries(tonjie-cpp PUBLIC Threads::Threads)

enable_testing()

add_executable(tonjie-cpp-tests
  tests/fixture.cpp
  tests/harness.cpp
  tests/main.cpp
  tests/test_conformance.cpp
  tests/test_sampler.cpp
  tests/test_unit.cpp
  tests/test_validation.cpp
)
get_filename_component(TONJIE_FIXTURE_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}/../../inst/conformance/fixtures" ABSOLUTE)
target_compile_definitions(tonjie-cpp-tests PRIVATE TONJIE_FIXTURE_DIR="${TONJIE_FIXTURE_DIR}")
target_include_directories(tonjie-cpp-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(tonjie-cpp-tests PRIVATE ${TONJIE_WARNINGS})
target_link_libraries(tonjie-cpp-tests PRIVATE tonjie-cpp)

foreach(group unit validation conformance sampler)
  add_test(NAME cpp_${group} COMMAND tonjie-cpp-tests ${group})
endforeach()
