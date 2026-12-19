# Staged system ggml package. No source modifications.
foreach(component IN ITEMS ggml-base ggml-cpu ggml-cuda ggml)
  add_library(ggml::${component} SHARED IMPORTED)
  set_target_properties(ggml::${component} PROPERTIES
    IMPORTED_IMPLIB "${CMAKE_CURRENT_LIST_DIR}/lib/${component}.lib"
    IMPORTED_LOCATION "${CMAKE_CURRENT_LIST_DIR}/bin/${component}.dll"
    INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_SOURCE_DIR}/ggml/include"
    INTERFACE_COMPILE_DEFINITIONS "GGML_BACKEND_SHARED;GGML_SHARED;GGML_USE_CPU;GGML_USE_CUDA")
endforeach()
target_link_libraries(ggml::ggml INTERFACE ggml::ggml-cpu ggml::ggml-cuda ggml::ggml-base)
