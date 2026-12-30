cmake_minimum_required(VERSION 3.28)
project(swarmops LANGUAGES CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(Swarmops)

# `core` goes first because the others link to it. The rest are found: adding a native module is adding a folder with its
# own CMakeLists.txt, and nobody has to edit this one.
add_subdirectory(cpp/core)
file(GLOB lists CONFIGURE_DEPENDS cpp/*/CMakeLists.txt)
foreach(list IN LISTS lists)
  cmake_path(GET list PARENT_PATH folder)
  cmake_path(GET folder FILENAME name)
  if(NOT name STREQUAL "core")
    add_subdirectory("${folder}")
  endif()
endforeach()
