# Options of the native code, and the functions with which each folder of cpp/ declares a module, a test or a fuzzer.

option(SWARMOPS_PYTHON "Build the Python modules" ON)
option(SWARMOPS_TESTS "Build the native tests" OFF)
option(SWARMOPS_FUZZ "Build the fuzzers; they need Clang" OFF)
set(SWARMOPS_FUZZ_OPTIONS "-max_total_time=60 -seed=1" CACHE STRING "What CTest tells libFuzzer")
option(SWARMOPS_HARDENED "Check every index into spans and vectors" OFF)
set(SWARMOPS_SANITIZE "" CACHE STRING "Value for -fsanitize, for example address,undefined")
set(SWARMOPS_MARCH "" CACHE STRING "Value for -march, for example x86-64-v3; without it, any x86-64 can run the result")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF) # there are none, and the scan adds flags that only one compiler knows
set(CMAKE_EXPORT_COMPILE_COMMANDS ON) # clang-tidy reads them
find_package(Threads REQUIRED)

# Without it, a compiler may join a multiplication and an addition, and the last bit of a result depends on which one.
set(SWARMOPS_RESULT_FLAGS -ffp-contract=off)
if(SWARMOPS_MARCH)
  list(APPEND SWARMOPS_RESULT_FLAGS -march=${SWARMOPS_MARCH})
endif()

# Modules, tests and fuzzers share this target. With different options, what is tested would not be what is published.
add_library(swarmops_options INTERFACE)
# Clang counts sign changes as part of -Wconversion and GCC does not. Indices are `int` here, so both leave them out.
target_compile_options(
  swarmops_options INTERFACE -Wall -Wextra -Wshadow -Wconversion -Wno-sign-conversion ${SWARMOPS_RESULT_FLAGS}
)
if(SWARMOPS_HARDENED)
  target_compile_definitions(swarmops_options INTERFACE _GLIBCXX_ASSERTIONS)
endif()
if(SWARMOPS_SANITIZE)
  target_compile_options(
    swarmops_options INTERFACE -fsanitize=${SWARMOPS_SANITIZE} -fno-sanitize-recover=all -fno-omit-frame-pointer
  )
  target_link_options(swarmops_options INTERFACE -fsanitize=${SWARMOPS_SANITIZE})
endif()

# What a module answers when asked how it was built: it goes with every result.
string(TOUPPER "CMAKE_CXX_FLAGS_${CMAKE_BUILD_TYPE}" build_flags)
string(JOIN " " SWARMOPS_COMPILER ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} ${CMAKE_CXX_FLAGS}
       ${${build_flags}} ${SWARMOPS_RESULT_FLAGS}
)

if(SWARMOPS_PYTHON)
  set(PYBIND11_FINDPYTHON ON)
  find_package(pybind11 3.1 CONFIG REQUIRED)
endif()
if(SWARMOPS_TESTS OR SWARMOPS_FUZZ)
  enable_testing()
endif()

# swarmops_module(<name> <source> <library>...) builds a Python module and installs it as swarmops.<name>.
function(swarmops_module name source)
  if(SWARMOPS_PYTHON)
    pybind11_add_module(${name} ${source})
    target_link_libraries(${name} PRIVATE ${ARGN} swarmops_options)
    target_compile_definitions(${name} PRIVATE "SWARMOPS_COMPILER=\"${SWARMOPS_COMPILER}\"")
    install(TARGETS ${name} LIBRARY DESTINATION swarmops)
  endif()
endfunction()

# swarmops_test(<name> <source> <library>...) builds a program that returns 0 when all is well, and CTest runs it.
function(swarmops_test name source)
  if(SWARMOPS_TESTS)
    add_executable(${name} ${source})
    target_include_directories(${name} PRIVATE "${PROJECT_SOURCE_DIR}/cpp/core/tests") # check.hpp
    target_link_libraries(${name} PRIVATE ${ARGN} swarmops_options)
    add_test(NAME ${name} COMMAND ${name})
  endif()
endfunction()

# swarmops_fuzzer(<name> <source> <library>...) builds a libFuzzer program, and CTest runs it.
function(swarmops_fuzzer name source)
  if(SWARMOPS_FUZZ)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE ${ARGN} swarmops_options)
    target_compile_options(${name} PRIVATE -fsanitize=fuzzer)
    target_link_options(${name} PRIVATE -fsanitize=fuzzer)
    separate_arguments(options NATIVE_COMMAND "${SWARMOPS_FUZZ_OPTIONS}")
    add_test(NAME ${name} COMMAND ${name} ${options})
  endif()
endfunction()
