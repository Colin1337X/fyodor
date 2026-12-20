cmake_minimum_required(VERSION 3.25)
include("${CMAKE_CURRENT_LIST_DIR}/CliFixture.cmake")

function(check expected needle)
    execute_process(COMMAND "${PROGRAM}" ${ARGN}
        INPUT_FILE stdin.txt TIMEOUT 30 ENCODING UTF-8
        RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE err)
    string(FIND "${out}" "${needle}" pos)
    if(NOT result STREQUAL expected OR pos EQUAL -1)
        message(FATAL_ERROR "${ARGN} expected ${expected} and '${needle}', got ${result}\n${out}\n${err}")
    endif()
    set(output "${out}" PARENT_SCOPE)
endfunction()

function(test_case)
    file(WRITE stdin.txt "")
    check(0 "Trainer" doctor)
    foreach(name IN ITEMS monitor inspect train chat serve tui bench plan doctor)
        check(0 "${name}" "${name}" --help)
    endforeach()
    check(2 "" doctor extra)
    check(2 "" serve --model foo --port 70000)
    check(2 "" serve --host 0.0.0.0 --model fake)
    check(2 "" inspect)
    check(2 "" train --backend unknown)
    check(2 "" train --backend native --backend native)
    check(0 "" train --backend native --help)
    check(0 "" train --backends)
    string(JSON native GET "${output}" native)
    if(NOT native)
        message(FATAL_ERROR "Expected the native trainer: ${output}")
    endif()
    check(0 "FYODOR" monitor --snapshot)

    set(store --store "${CMAKE_CURRENT_BINARY_DIR}/a space 雪.db" --namespace example)
    # Pass the title as its own argument. A trailing backslash in a CMake
    # list would escape the separator before the next argument.
    execute_process(COMMAND "${PROGRAM}" ${store} resource create note
        [=[TUI "quoted" 你好 \]=] "local content"
        INPUT_FILE stdin.txt TIMEOUT 30 ENCODING UTF-8
        RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE err)
    if(NOT result STREQUAL "0")
        message(FATAL_ERROR "Note creation failed (${result})\n${out}\n${err}")
    endif()
    file(WRITE stdin.txt "list\nquit\n")
    check(0 "quoted" tui ${store} --plain)
    file(GLOB databases LIST_DIRECTORIES false "*.db")
    list(LENGTH databases count)
    if(NOT count EQUAL 1 OR NOT EXISTS "a space 雪.db")
        message(FATAL_ERROR "Expected one Unicode database, got ${databases}")
    endif()
endfunction()

run_fixture()
