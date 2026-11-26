cmake_minimum_required(VERSION 3.14)
project(annlite LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

option(ANNLITE_NATIVE "Tune for the build machine (-march=native); turn off for portable binaries" ON)
option(ANNLITE_URING "Use io_uring when liburing is available (Linux)" ON)

include(CheckCXXCompilerFlag)
if(ANNLITE_NATIVE)
  check_cxx_compiler_flag(-march=native HAS_MARCH_NATIVE)
  if(HAS_MARCH_NATIVE)
    add_compile_options(-march=native)
  endif()
endif()

find_package(Threads REQUIRED)

set(HAVE_URING OFF)
if(ANNLITE_URING AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  find_library(URING_LIB uring)
  find_path(URING_INC liburing.h)
  if(URING_LIB AND URING_INC)
    set(HAVE_URING ON)
  endif()
endif()
message(STATUS "io_uring backend: ${HAVE_URING}")

add_library(annlite_core OBJECT src/index.cpp src/searcher.cpp src/io.cpp src/c_api.cpp)
target_include_directories(annlite_core PUBLIC include PRIVATE src third_party)
set_target_properties(annlite_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(HAVE_URING)
  target_compile_definitions(annlite_core PUBLIC ANNLITE_HAVE_URING)
  target_include_directories(annlite_core PUBLIC ${URING_INC})
endif()

function(annlite_link target)
  target_link_libraries(${target} PRIVATE Threads::Threads)
  if(HAVE_URING)
    target_link_libraries(${target} PRIVATE ${URING_LIB})
  endif()
endfunction()

add_library(annlite SHARED $<TARGET_OBJECTS:annlite_core>)
annlite_link(annlite)

add_executable(annlite_bench tools/bench.cpp $<TARGET_OBJECTS:annlite_core>)
target_include_directories(annlite_bench PRIVATE include src third_party)
annlite_link(annlite_bench)

add_executable(annlite_iobench tools/iobench.cpp $<TARGET_OBJECTS:annlite_core>)
target_include_directories(annlite_iobench PRIVATE include src third_party)
annlite_link(annlite_iobench)
add_executable(annlite_update tools/update.cpp)  # portable page I/O; needs neither the engine nor liburing
target_include_directories(annlite_update PRIVATE include src third_party)
target_link_libraries(annlite_update PRIVATE Threads::Threads)

if(HAVE_URING)
  target_compile_definitions(annlite_bench PRIVATE ANNLITE_HAVE_URING)
  target_compile_definitions(annlite_iobench PRIVATE ANNLITE_HAVE_URING)
endif()

install(TARGETS annlite annlite_bench annlite_iobench annlite_update
        LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(DIRECTORY include/annlite DESTINATION include)
