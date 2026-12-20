cmake_minimum_required(VERSION 3.25)

# Copy only source directories into a unique verification root. Never move or
# delete anything in the user's checkout. Preserve every other provider.
if(NOT NYA_EXCLUDE MATCHES "^(rocm|mlx|optcpp|non-c|cuda|vulkan|cutlass|cpu-only)$")
    message(FATAL_ERROR "Invalid optional directory")
endif()
string(RANDOM LENGTH 12 ALPHABET 0123456789abcdef suffix)
set(root "${NYA_VERIFY_PARENT}/without-${NYA_EXCLUDE}-${suffix}")
file(MAKE_DIRECTORY "${root}/source")
file(COPY "${NYA_SOURCE_ROOT}/CMakeLists.txt" "${NYA_SOURCE_ROOT}/config.yaml" DESTINATION "${root}/source")
set(excluded "${NYA_EXCLUDE}")
if(NYA_EXCLUDE STREQUAL "non-c")
    set(excluded optcpp cutlass cute)
elseif(NYA_EXCLUDE STREQUAL "cpu-only")
    set(excluded CUDA rocm mlx optcpp vulkan)
elseif(NYA_EXCLUDE STREQUAL "cuda")
    set(excluded CUDA)
endif()
set(exclusions)
foreach(directory IN LISTS excluded)
    list(APPEND exclusions PATTERN "${directory}" EXCLUDE)
endforeach()
foreach(directory IN ITEMS backend CUDA rocm mlx optcpp)
    if(EXISTS "${NYA_SOURCE_ROOT}/${directory}" AND NOT directory IN_LIST excluded)
        file(COPY "${NYA_SOURCE_ROOT}/${directory}" DESTINATION "${root}/source"
            ${exclusions} PATTERN vendor EXCLUDE PATTERN "build*" EXCLUDE
            PATTERN benchmarks EXCLUDE)
    endif()
endforeach()
# SQLite is a required native C dependency; optional vendor trees stay excluded.
file(COPY "${NYA_SOURCE_ROOT}/backend/vendor/sqlite"
    DESTINATION "${root}/source/backend/vendor")
# Retain inputs and generated adapters checked by the native application's tests.
file(COPY "${NYA_SOURCE_ROOT}/themes" DESTINATION "${root}/source")
file(COPY "${NYA_SOURCE_ROOT}/scripts/generate-themes.mjs"
    "${NYA_SOURCE_ROOT}/scripts/training_metrics.mjs" DESTINATION "${root}/source/scripts")
if(NOT DEFINED NYA_ENABLE_COMPANIONS)
    set(NYA_ENABLE_COMPANIONS ON)
endif()
if(NYA_ENABLE_COMPANIONS)
    foreach(companion IN ITEMS fyodor_agent.mjs fyodor_desktop_tools.mjs fyodor_desktop_win32.cs neutrino_fyodor.mjs)
        file(COPY "${NYA_SOURCE_ROOT}/scripts/${companion}" DESTINATION "${root}/source/scripts")
    endforeach()
endif()
foreach(adapter IN ITEMS frontend/public/themes.js frontend/public/theme-licenses.txt frontend/src/themes.css)
    get_filename_component(parent "${adapter}" DIRECTORY)
    file(COPY "${NYA_SOURCE_ROOT}/${adapter}" DESTINATION "${root}/source/${parent}")
endforeach()
# Benchmark evidence is large; retain the source harness required by CMake.
file(COPY "${NYA_SOURCE_ROOT}/backend/benchmarks/training_device_bench.c"
    DESTINATION "${root}/source/backend/benchmarks")
foreach(directory IN LISTS excluded)
    foreach(parent IN ITEMS . backend CUDA)
        if(EXISTS "${root}/source/${parent}/${directory}")
            message(FATAL_ERROR "Excluded directory remains: ${parent}/${directory}")
        endif()
    endforeach()
endforeach()
if(NYA_EXCLUDE STREQUAL "cuda" OR NYA_EXCLUDE STREQUAL "cpu-only" OR NYA_EXCLUDE STREQUAL "cutlass")
    set(NYA_CUDA ON)
endif()
if(NYA_EXCLUDE STREQUAL "vulkan" OR NYA_EXCLUDE STREQUAL "cpu-only")
    set(NYA_VULKAN ON)
endif()
set(options -G "${NYA_GENERATOR}" "-DCMAKE_C_COMPILER=${NYA_COMPILER}"
    "-DNYA_ENABLE_COMPANIONS=${NYA_ENABLE_COMPANIONS}"
    -DCMAKE_BUILD_TYPE=Release "-DNYA_C_STANDARD=${NYA_STANDARD}" -DNYA_WARNINGS_AS_ERRORS=ON
    -DNYA_ENABLE_ONNXRUNTIME=OFF -DNYA_ENABLE_CUTLASS=ON -DBUILD_TESTING=ON
    -DNYA_ENABLE_ALIGNED_PREFIX=ON -DNYA_ENABLE_INTERLEAVED_INTEGER=ON
    -DNYA_ENABLE_SMALL_BATCH=ON -DNYA_ENABLE_SMALL_BATCH_REUSE=ON -DNYA_ENABLE_INTERLEAVED_REUSE=ON -DNYA_ENABLE_INTERLEAVED_TWO=ON -DNYA_ENABLE_WIDE_VALUE=ON -DNYA_ENABLE_WIDE_BATCH_SPLIT=ON -DNYA_ENABLE_GEMMA_GATE=ON -DNYA_ENABLE_OPTCPP=ON -DNYA_ENABLE_PORTABLE_ATTENTION=ON -DNYA_ENABLE_ROCM=ON -DNYA_ENABLE_MLX=ON
    "-DNYA_ENABLE_CUDA=${NYA_CUDA}" "-DNYA_ENABLE_VULKAN=${NYA_VULKAN}"
    "-DNYA_CUDA_INCLUDE_DIR=${NYA_CUDA_INCLUDE}" "-DNYA_NVRTC_INCLUDE_DIR=${NYA_NVRTC_INCLUDE}"
    "-DNYA_CUDA_NVRTC_LIBRARY=${NYA_NVRTC_LIBRARY}"
    "-DVulkan_INCLUDE_DIR=${NYA_VULKAN_INCLUDE}" "-DVulkan_LIBRARY=${NYA_VULKAN_LIBRARY}")
if(NYA_MAKE_PROGRAM)
    list(APPEND options "-DCMAKE_MAKE_PROGRAM=${NYA_MAKE_PROGRAM}")
endif()
if(NYA_GENERATOR_PLATFORM)
    list(APPEND options -A "${NYA_GENERATOR_PLATFORM}")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" -S "${root}/source" -B "${root}/build" ${options} COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${root}/build" --config Release --parallel 4 COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir "${root}/build" -C Release --output-on-failure COMMAND_ERROR_IS_FATAL ANY)
if(NOT NYA_BASELINE_BENCH)
    message(STATUS "Verified without ${NYA_EXCLUDE}: ${root}")
    return()
endif()
# Use the same model and measurements for both binaries. The default synthetic
# decoder is a smoke benchmark; set NYA_VERIFY_MODEL to a real GGUF for useful
# performance comparisons. This target makes no significance claim from it.
if(NOT NYA_VERIFY_MODEL)
    set(NYA_VERIFY_MODEL "${root}/build/backend/test_models/pretraining.trained.gguf")
endif()
set(binary "${root}/build/fyodor-bench${NYA_SUFFIX}")
if(NOT EXISTS "${binary}")
    set(binary "${root}/build/Release/fyodor-bench${NYA_SUFFIX}")
endif()
foreach(version IN ITEMS before after)
    set(exe "${binary}")
    if(version STREQUAL "before")
        set(exe "${NYA_BASELINE_BENCH}")
    endif()
    execute_process(COMMAND "${exe}" -m "${NYA_VERIFY_MODEL}" -b cpu -p 8 -n 8 -r 5 --warmup 2 --json
        OUTPUT_FILE "${root}/${version}.json" COMMAND_ERROR_IS_FATAL ANY)
    file(READ "${root}/${version}.json" data)
    foreach(i RANGE 0 1)
        string(JSON ${version}_${i} GET "${data}" results ${i} tokens_per_second)
    endforeach()
endforeach()
message(STATUS "CPU pp8 before=${before_0}, after=${after_0}; tg8 before=${before_1}, after=${after_1} tokens/s")
message(STATUS "Verified without ${NYA_EXCLUDE}: ${root}; benchmark JSON retained")
