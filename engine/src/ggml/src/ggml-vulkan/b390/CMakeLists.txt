# Shader generators embed the optimized GLSL kernels as SPIR-V at build time.
set(b390_outputs)
file(GLOB b390_sources CONFIGURE_DEPENDS "gen_*.cpp")
file(GLOB b390_glsl CONFIGURE_DEPENDS "glsl/*.glsl")
foreach(shader IN LISTS b390_glsl)
    get_filename_component(shader_name "${shader}" NAME)
    configure_file("${shader}" "${CMAKE_CURRENT_BINARY_DIR}/glsl/${shader_name}" COPYONLY)
endforeach()

foreach(source IN LISTS b390_sources)
    get_filename_component(generator "${source}" NAME_WE)
    string(REGEX REPLACE "^gen_" "" stem "${generator}")
    set(output "${CMAKE_CURRENT_BINARY_DIR}/${stem}.h")
    add_executable(${generator} EXCLUDE_FROM_ALL "${source}")
    target_compile_features(${generator} PRIVATE cxx_std_17)
    target_compile_definitions(${generator} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    target_link_libraries(${generator} PRIVATE ggml-vulkan::shaderc)
    add_custom_command(
        OUTPUT "${output}"
        COMMAND $<TARGET_FILE:${generator}>
        DEPENDS ${generator} ${b390_glsl}
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
        VERBATIM)
    list(APPEND b390_outputs "${output}")
endforeach()
add_custom_target(b390-shaders DEPENDS ${b390_outputs})
