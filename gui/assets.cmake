# Embed the small logo and stylesheet. A standalone GUI needs no working directory.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${gui_dir}/icons/128x128.png" "${gui_dir}/style.css")
file(READ "${gui_dir}/icons/128x128.png" logo HEX)
string(REGEX REPLACE "(..)" "0x\\1," logo "${logo}")
file(READ "${gui_dir}/style.css" style)
# Expand the palettes at build time so GTK 4.6 can read the stylesheet too.
string(REGEX MATCHALL "--[a-z]+: #[0-9a-f]+;" colors "${style}")
string(REGEX REPLACE "^\\.fyodor [^{]*\\{[^}]*\\}[\r\n]+\\.fyodor.dark \\{[^}]*\\}[\r\n]+" "" rules "${style}")
set(light "${rules}")
set(dark "${rules}")
string(REPLACE ".fyodor" ".fyodor.dark" dark "${dark}")
foreach(pair IN LISTS colors)
    if(pair MATCHES "--([a-z]+): (#[0-9a-f]+)")
        set(key "var(--${CMAKE_MATCH_1})")
        string(FIND "${light}" "${key}" pos)
        if(pos EQUAL -1)
            string(REPLACE "${key}" "${CMAKE_MATCH_2}" dark "${dark}")
        else()
            string(REPLACE "${key}" "${CMAKE_MATCH_2}" light "${light}")
        endif()
    endif()
endforeach()
string(HEX "${light}\n${dark}" css)
string(REGEX REPLACE "(..)" "0x\\1," css "${css}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gui_assets.h"
    "static const unsigned char logo_png[] = {${logo}};\nstatic const char style_css[] = {${css}0};\n")
target_include_directories(fyodor-gui PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")

# The optional code index is local data. A separate translation unit keeps
# GTK rebuilds small and avoids needing any browser assets at runtime.
set(atlas "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/function_atlas/snapshot.json.gz")
set(atlas_c "${CMAKE_CURRENT_BINARY_DIR}/gui_atlas.c")
if(EXISTS "${atlas}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${atlas}")
    file(READ "${atlas}" index HEX)
    string(REGEX REPLACE "(................................)" "\\1\n" index "${index}")
    string(REGEX REPLACE "([a-f0-9][a-f0-9])" "0x\\1," index "${index}")
else()
    set(index "")
endif()
file(CONFIGURE OUTPUT "${atlas_c}" CONTENT
    "#include <stddef.h>\nconst unsigned char fyodor_atlas_gzip[] = {\n@index@0};\nconst size_t fyodor_atlas_size = sizeof(fyodor_atlas_gzip)-1;\n" @ONLY)
target_sources(fyodor-gui PRIVATE "${atlas_c}")
