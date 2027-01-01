find_package(Threads REQUIRED)
# Copy only the two queue sources so the quoted includes resolve to the
# test task and log types. configure_file tracks edits in the engine.
foreach(src IN ITEMS server-queue.h server-queue.cpp)
  configure_file("${ENGINE}/tools/server/${src}" "${CMAKE_CURRENT_BINARY_DIR}/${src}" COPYONLY)
endforeach()

add_library(queued STATIC "${CMAKE_CURRENT_BINARY_DIR}/server-queue.cpp")
target_compile_features(queued PUBLIC cxx_std_17)
target_include_directories(queued PUBLIC "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(queued PUBLIC Threads::Threads)

add_executable(test_server_queue queue.cpp)
target_link_libraries(test_server_queue PRIVATE queued)
foreach(case IN ITEMS ready grouped concurrent shutdown timeout deferred cancel yield broadcast late_send admission arrivals)
  add_test(NAME queue_${case} COMMAND test_server_queue "${case}")
  set_tests_properties(queue_${case} PROPERTIES TIMEOUT 15)
endforeach()
