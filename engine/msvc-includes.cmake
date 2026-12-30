# cl /showIncludes can use UTF-8 in a headless Chinese shell even when CMake
# decodes compiler detection as the Windows OEM code page. Ninja matches the
# prefix byte for byte. Losing that match drops *all* header and Unity deps.
if(MSVC AND CMAKE_GENERATOR STREQUAL "Ninja" AND CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    set(_dir "${CMAKE_BINARY_DIR}/CMakeFiles/b390-includes")
    file(MAKE_DIRECTORY "${_dir}")
    file(WRITE "${_dir}/dep.h" "\n")
    file(WRITE "${_dir}/probe.cpp" "#include \"dep.h\"\n")
    execute_process(
        COMMAND "${CMAKE_CXX_COMPILER}" /nologo /showIncludes /Zs probe.cpp
        WORKING_DIRECTORY "${_dir}"
        OUTPUT_VARIABLE _output ERROR_VARIABLE _errors RESULT_VARIABLE _status
        ENCODING NONE)
    if(NOT _status EQUAL 0 OR NOT "${_output}${_errors}" MATCHES "(^|\n)([^:\n]+:[^:\n]+:[ \t]+)([A-Za-z]:[/\\\\]|[.]?[/\\\\])[^\r\n]*dep[.]h")
        message(FATAL_ERROR "Could not verify the Ninja /showIncludes prefix. Check your MSVC environment.")
    endif()
    if(NOT CMAKE_CL_SHOWINCLUDES_PREFIX STREQUAL CMAKE_MATCH_2)
        message(STATUS "Using the raw MSVC /showIncludes prefix for Ninja dependencies")
        set(CMAKE_CL_SHOWINCLUDES_PREFIX "${CMAKE_MATCH_2}")
    endif()
    unset(_status)
    unset(_output)
    unset(_errors)
    unset(_dir)
endif()
