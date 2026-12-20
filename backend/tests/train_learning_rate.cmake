cmake_minimum_required(VERSION 3.25)
include("${CMAKE_CURRENT_LIST_DIR}/CliFixture.cmake")

function(train name expected_step)
    execute_process(COMMAND "${PROGRAM}" --compute cpu --data data.txt
        --output "${name}.gguf" --checkpoint "${name}.ckpt" --metrics "${name}.csv"
        --steps 1 --dimension 8 --ff 16 --layers 1 --heads 2 --kv-heads 1 --context 8 ${ARGN}
        TIMEOUT 30 ENCODING UTF-8
        RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE err)
    if(NOT result STREQUAL "0")
        message(FATAL_ERROR "${name} training failed (${result})\n${out}\n${err}")
    endif()

    file(STRINGS "${name}.csv" lines)
    list(LENGTH lines count)
    if(NOT count EQUAL 2)
        message(FATAL_ERROR "Expected a header and one metrics row: ${lines}")
    endif()
    list(GET lines 0 header)
    list(GET lines 1 row)
    # The native trainer writes unquoted, comma-free fields. Preserve the
    # empty cells between delimiters when checking column alignment.
    string(REPLACE "," ";" columns "${header}")
    string(REPLACE "," ";" values "${row}")
    list(LENGTH columns width)
    list(LENGTH values fields)
    if(NOT width EQUAL fields)
        message(FATAL_ERROR "Expected ${width} fields, got ${fields}: ${row}")
    endif()
    foreach(key IN ITEMS step learning_rate device_used_bytes)
        list(FIND columns "${key}" index)
        if(index LESS 0)
            message(FATAL_ERROR "Missing ${key} in ${header}")
        endif()
        list(GET values ${index} "${key}")
    endforeach()
    if(NOT step STREQUAL expected_step OR NOT device_used_bytes STREQUAL "")
        message(FATAL_ERROR "Bad CPU metrics for step ${expected_step}: ${row}")
    endif()
    if(NOT learning_rate MATCHES "^[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$"
            OR learning_rate LESS_EQUAL 0.00199999 OR learning_rate GREATER_EQUAL 0.00200001)
        message(FATAL_ERROR "Expected a learning rate within 1e-8 of 0.002: ${row}")
    endif()
    set("${name}_rate" "${learning_rate}" PARENT_SCOPE)
endfunction()

function(test_case)
    string(REPEAT "abc" 24 corpus)
    file(WRITE data.txt "${corpus}")
    train(initial 1 --lr 0.002)
    train(resumed 2 --resume initial.ckpt)
    if(NOT initial_rate STREQUAL resumed_rate)
        message(FATAL_ERROR "Learning rate changed on resume: ${initial_rate} to ${resumed_rate}")
    endif()
endfunction()

run_fixture()
