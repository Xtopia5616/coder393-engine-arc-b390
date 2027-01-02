cmake_minimum_required(VERSION 3.16)
project(coder393_policy_tests LANGUAGES CXX)
enable_testing()
find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
if(MSVC)
  add_compile_options(/utf-8)
endif()

set(ENGINE "${CMAKE_CURRENT_SOURCE_DIR}/../../build/llama.cpp" CACHE PATH "Prepared llama.cpp source")
set(COMMON "${ENGINE}/common")
add_subdirectory(queue)
# Opt in after the full engine build. Use its exact shader binary.
set(B390_SPV "" CACHE PATH "Directory containing the B390 shader headers from the full build")
if(B390_SPV)
  find_package(Vulkan REQUIRED)
  if(NOT EXISTS "${B390_SPV}/v33_spv.h" OR NOT EXISTS "${B390_SPV}/v46_spv.h" OR NOT EXISTS "${B390_SPV}/v50_spv.h")
    message(FATAL_ERROR "B390_SPV must contain the generated v33_spv.h, v46_spv.h and v50_spv.h")
  endif()
  foreach(test IN ITEMS pack_rows decode_masks batch_gemm)
    add_executable(test_${test} ${test}.cpp)
    target_compile_features(test_${test} PRIVATE cxx_std_17)
    target_include_directories(test_${test} PRIVATE "${B390_SPV}")
    target_link_libraries(test_${test} PRIVATE Vulkan::Vulkan)
    add_test(NAME vulkan_${test} COMMAND test_${test})
    set_tests_properties(vulkan_${test} PROPERTIES RUN_SERIAL TRUE LABELS vulkan)
  endforeach()
endif()

add_executable(test_cache_pack cache_pack.cpp)
target_compile_features(test_cache_pack PRIVATE cxx_std_17)
target_include_directories(test_cache_pack PRIVATE "${ENGINE}/tools/server")
foreach(test IN ITEMS roundtrip fragmented corrupt snapshots bypass)
  add_test(NAME cache_pack_${test} COMMAND test_cache_pack "${test}")
endforeach()

add_executable(test_prefill prefill.cpp)
target_compile_features(test_prefill PRIVATE cxx_std_17)
target_include_directories(test_prefill PRIVATE "${ENGINE}/ggml/include" "${ENGINE}/tools/server")
foreach(test IN ITEMS window owner positions mixed draft_span draft_scope cold_prefix prompt_partition)
  add_test(NAME prefill_${test} COMMAND test_prefill "${test}")
endforeach()
set(BASE "${COMMON}/speculative.cpp")
if(NOT EXISTS "${COMMON}/rerank55.h")
  message(FATAL_ERROR "Run engine/build.ps1 -PrepareOnly or set -DENGINE to the patched source root")
endif()
set(HEADER "${CMAKE_CURRENT_BINARY_DIR}/reuse_generated.h")
add_custom_command(OUTPUT "${HEADER}"
  COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/extract.py" "${BASE}" "${HEADER}"
  DEPENDS "${BASE}" "${CMAKE_CURRENT_SOURCE_DIR}/extract.py"
  VERBATIM)
add_executable(test_reuse reuse.cpp "${HEADER}")
target_compile_features(test_reuse PRIVATE cxx_std_17)
target_include_directories(test_reuse PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${COMMON}" "${ENGINE}/tools/server")

foreach(test IN ITEMS
    shared_feedback line_start disabled seven_tokens numeric_probe latin_probe early_control
    early_break late_break long_reuse sampled wide_denied conflicting
    tied_matches limited_suffix invalid_control code_path recovery short_accept
    stale_position backoff reset multi_isolation parallel_profile parallel_width draft_tail donor_restore donor_split full_window
    checkpoint_resume checkpoint_coverage checkpoint_cycles snapshot_boundary compact_tail short_window recent_prompt queued_length keep_system
    mixed_copy mixed_short mixed_miss mixed_denied mixed_sample mixed_reject
    sibling_cache checkpoint_coalesce)
  add_test(NAME reuse_${test} COMMAND test_reuse "${test}")
  set_tests_properties(reuse_${test} PROPERTIES
    ENVIRONMENT "CODER_V53_AUTO=1;CODER_V52_CODE=1;CODER_V54_REUSE_ZH=1;CODER_V55_REUSE=1;CODER_V52_MIN_MATCH=8")
endforeach()

add_executable(test_rerank rerank.cpp)
target_compile_features(test_rerank PRIVATE cxx_std_17)
target_include_directories(test_rerank PRIVATE "${COMMON}")
foreach(test IN ITEMS
    disabled config_limits shape_limits invalid_ids language code special fresh_term
    first_only later margin nonfinite prior stale_prior reset discard trim
    bonus truncated_bonus empty_batch)
  add_test(NAME rerank_${test} COMMAND test_rerank "${test}")
endforeach()

add_executable(test_edit edit.cpp)
target_compile_features(test_edit PRIVATE cxx_std_17)
target_include_directories(test_edit PRIVATE "${COMMON}")
foreach(test IN ITEMS
    chinese ascii mixed multiple shorter longer subword boundary chat
    unchanged conflict overlap repeated negative incomplete code english
    newline control history wrong_slice short_tail invalid split_token)
  add_test(NAME edit_${test} COMMAND test_edit "${test}")
endforeach()
