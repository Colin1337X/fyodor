cmake_minimum_required(VERSION 3.25)
include("${CMAKE_CURRENT_LIST_DIR}/CliFixture.cmake")

function(run_store mode expected)
    execute_process(COMMAND "${PROGRAM}" "${mode}" "${arg}"
        WORKING_DIRECTORY "${root}" TIMEOUT 30 ENCODING UTF-8
        RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE err)
    if(NOT result STREQUAL expected)
        message(FATAL_ERROR "${mode} expected ${expected}, got ${result}\n${out}\n${err}")
    endif()
endfunction()

function(test_case)
    set(root "${CMAKE_CURRENT_BINARY_DIR}/한글-🌍")
    file(MAKE_DIRECTORY "${root}")
    foreach(arg IN ITEMS workspace.db __unicode__)
        # The marker selects a UTF-8 literal in the fixture executable, keeping
        # the test independent of Windows narrow argument conversion.
        if(arg STREQUAL "__unicode__")
            set(journal "${root}/workspace-한글-🌍.db-journal")
        else()
            set(journal "${root}/workspace.db-journal")
        endif()

        run_store(--seed 0)
        run_store(--verify 0)
        run_store(--crash 23)
        file(SIZE "${journal}" bytes)
        if(bytes LESS_EQUAL 512)
            message(FATAL_ERROR "Crash did not preserve a recovery journal: ${journal}")
        endif()
        run_store(--verify 0)
        if(EXISTS "${journal}")
            message(FATAL_ERROR "Recovery left a journal: ${journal}")
        endif()

        # Commands in a single execute_process pipeline run concurrently.
        # Neither updater reads stdin. One must lose the revision race.
        execute_process(COMMAND "${PROGRAM}" --update "${arg}"
            COMMAND "${PROGRAM}" --update "${arg}"
            WORKING_DIRECTORY "${root}" TIMEOUT 30 ENCODING UTF-8
            RESULTS_VARIABLE results OUTPUT_VARIABLE out ERROR_VARIABLE err)
        list(SORT results)
        if(NOT results STREQUAL "0;24")
            message(FATAL_ERROR "Expected one revision conflict, got ${results}\n${out}\n${err}")
        endif()
        run_store(--verify-updated 0)
    endforeach()
endfunction()

run_fixture()
