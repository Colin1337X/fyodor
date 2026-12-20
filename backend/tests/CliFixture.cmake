# Re-enter the test in a unique working directory so a failed assertion or
# process timeout still returns control to the caller for cleanup.
function(run_fixture)
    if(_FYODOR_IN_FIXTURE)
        test_case()
        return()
    endif()
    if(NOT PROGRAM OR NOT EXISTS "${PROGRAM}")
        message(FATAL_ERROR "Pass -DPROGRAM=<path to the native executable>")
    endif()
    cmake_path(ABSOLUTE_PATH PROGRAM NORMALIZE)
    string(RANDOM LENGTH 16 ALPHABET 0123456789abcdef suffix)
    set(work "${CMAKE_CURRENT_BINARY_DIR}/fyodor-test-${suffix}")
    if(EXISTS "${work}" OR IS_SYMLINK "${work}")
        message(FATAL_ERROR "Fixture path already in use: ${work}")
    endif()
    file(MAKE_DIRECTORY "${work}")
    execute_process(
        COMMAND "${CMAKE_COMMAND}" "-DPROGRAM=${PROGRAM}" -D_FYODOR_IN_FIXTURE=ON
                -P "${CMAKE_CURRENT_LIST_FILE}"
        WORKING_DIRECTORY "${work}" RESULT_VARIABLE result)
    file(REMOVE_RECURSE "${work}")
    if(NOT result STREQUAL "0")
        message(FATAL_ERROR "CLI fixture failed (${result})")
    endif()
endfunction()
