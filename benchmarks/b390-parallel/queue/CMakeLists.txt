cmake_minimum_required(VERSION 3.16)
project(queue_comparison LANGUAGES CXX)
if(MSVC)
  add_compile_options(/utf-8)
endif()

if(NOT IS_DIRECTORY "${FIXTURES}" OR NOT EXISTS "${ENGINE}/tools/server/server-queue.h")
  message(FATAL_ERROR "Specify FIXTURES (tests/native/queue) and ENGINE (prepared llama.cpp)")
endif()

find_package(Threads REQUIRED)
# Copy only the two queue sources so the quoted includes resolve to the
# test task and log types. configure_file tracks edits in the engine.
foreach(src IN ITEMS server-queue.h server-queue.cpp)
  configure_file("${ENGINE}/tools/server/${src}" "${CMAKE_CURRENT_BINARY_DIR}/${src}" COPYONLY)
endforeach()

add_library(queued STATIC "${CMAKE_CURRENT_BINARY_DIR}/server-queue.cpp")
target_compile_features(queued PUBLIC cxx_std_17)
target_include_directories(queued PUBLIC "${CMAKE_CURRENT_BINARY_DIR}" "${FIXTURES}")
target_link_libraries(queued PUBLIC Threads::Threads)

add_executable(queue_handoff handoff.cpp)
target_link_libraries(queue_handoff PRIVATE queued)
