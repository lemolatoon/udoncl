cmake_minimum_required(VERSION 3.24)
project(udoncl_udonlibc_package_test LANGUAGES NONE)

# A Host C that uses the C library links UdonLibC::libc through the installed
# package: its sources are compiled with the UdonLibC headers and udonclc
# links the library functions the Host calls. A Host that does not name
# UdonLibC::libc does not see the headers.
find_package(UdonCL 0.1 CONFIG REQUIRED)
find_package(UdonLibC 0.1 CONFIG REQUIRED)

# The usual CMake form: the Host library links UdonLibC::libc.
udoncl_add_host_library(string_host "${CMAKE_CURRENT_SOURCE_DIR}/host.c"
                        "${CMAKE_CURRENT_SOURCE_DIR}/library_calls.c"
                        "${CMAKE_CURRENT_SOURCE_DIR}/stdlib_host.c"
                        "${CMAKE_CURRENT_SOURCE_DIR}/math_host.c")
target_link_libraries(string_host INTERFACE UdonLibC::libc)
udoncl_add_unity_library(string_unity HOST_LIBRARIES string_host)

# An aggregate Host library that names UdonLibC::libc next to its sources.
udoncl_add_host_library(aggregate_host_sources
                        "${CMAKE_CURRENT_SOURCE_DIR}/host.c"
                        "${CMAKE_CURRENT_SOURCE_DIR}/library_calls.c"
                        "${CMAKE_CURRENT_SOURCE_DIR}/stdlib_host.c"
                        "${CMAKE_CURRENT_SOURCE_DIR}/math_host.c")
add_library(aggregate_host INTERFACE)
set_property(TARGET aggregate_host PROPERTY UDONCL_HOST_LIBRARIES
             aggregate_host_sources UdonLibC::libc)
udoncl_add_unity_library(aggregate_unity HOST_LIBRARIES aggregate_host)

# snprintf with the default printf variant, and with the integer variant
# that UdonLibC::printf_int selects.
udoncl_add_host_library(printf_host "${CMAKE_CURRENT_SOURCE_DIR}/printf_host.c")
target_link_libraries(printf_host INTERFACE UdonLibC::libc)
udoncl_add_unity_library(printf_unity HOST_LIBRARIES printf_host)
udoncl_add_host_library(printf_int_host
                        "${CMAKE_CURRENT_SOURCE_DIR}/printf_host.c")
target_link_libraries(printf_int_host INTERFACE UdonLibC::printf_int)
udoncl_add_unity_library(printf_int_unity HOST_LIBRARIES printf_int_host)

udoncl_add_host_library(plain_host "${CMAKE_CURRENT_SOURCE_DIR}/host.c")
udoncl_add_unity_library(plain_unity HOST_LIBRARIES plain_host)

# <stdio.h> with the Host's own udonlibc_write and udonlibc_read.
udoncl_add_host_library(stdio_hook_host
                        "${CMAKE_CURRENT_SOURCE_DIR}/stdio_host.c"
                        "${CMAKE_CURRENT_SOURCE_DIR}/stdio_hook.c")
target_link_libraries(stdio_hook_host INTERFACE UdonLibC::libc)
udoncl_add_unity_library(stdio_hook_unity HOST_LIBRARIES stdio_hook_host)

# <stdio.h> without a provider of the hooks fails to link.
udoncl_add_host_library(stdio_missing_host
                        "${CMAKE_CURRENT_SOURCE_DIR}/stdio_missing.c")
target_link_libraries(stdio_missing_host INTERFACE UdonLibC::libc)
udoncl_add_unity_library(stdio_missing_unity HOST_LIBRARIES stdio_missing_host)

# <stdio.h> with the bundled buffer backend, whose exports U# calls to drain
# stdout and stderr and to feed stdin. Its sources join the Host unit, so
# the Host's definitions set its capacity.
udoncl_add_host_library(stdio_buffer_host
                        "${CMAKE_CURRENT_SOURCE_DIR}/stdio_host.c")
target_link_libraries(stdio_buffer_host INTERFACE UdonLibC::stdio_buffer)
target_compile_definitions(stdio_buffer_host INTERFACE
                           UDONLIBC_STDIO_BUFFER_BYTES=1024)
udoncl_add_unity_library(stdio_buffer_unity HOST_LIBRARIES stdio_buffer_host)

# A Host that defines the hooks and links the buffer backend has two
# definitions.
udoncl_add_host_library(stdio_both_host
                        "${CMAKE_CURRENT_SOURCE_DIR}/stdio_host.c"
                        "${CMAKE_CURRENT_SOURCE_DIR}/stdio_hook.c")
target_link_libraries(stdio_both_host INTERFACE UdonLibC::stdio_buffer)
udoncl_add_unity_library(stdio_both_unity HOST_LIBRARIES stdio_both_host)

# <stdio.h> with the bundled Debug.Log backend: each line of stdout and
# stderr is a UnityEngine.Debug.Log or LogError message. Its sources join the
# Host unit, so the Host's definitions set its line length.
udoncl_add_host_library(stdio_debuglog_host
                        "${CMAKE_CURRENT_SOURCE_DIR}/stdio_debuglog_host.c")
target_link_libraries(stdio_debuglog_host INTERFACE UdonLibC::stdio_debuglog)
target_compile_definitions(stdio_debuglog_host INTERFACE
                           UDONLIBC_STDIO_DEBUGLOG_LINE_BYTES=128)
udoncl_add_unity_library(stdio_debuglog_unity
                         HOST_LIBRARIES stdio_debuglog_host)

# A Host that links both backends has two definitions of the hooks.
udoncl_add_host_library(stdio_backends_host
                        "${CMAKE_CURRENT_SOURCE_DIR}/stdio_debuglog_host.c")
target_link_libraries(stdio_backends_host INTERFACE UdonLibC::stdio_buffer
                      UdonLibC::stdio_debuglog)
udoncl_add_unity_library(stdio_backends_unity
                         HOST_LIBRARIES stdio_backends_host)

# malloc over the arena of UdonLibC::heap: the Host's UDONLIBC_HEAP_BYTES sets
# its size (default 65536 bytes), so the same Host with the default arena
# has exactly 65536 - 4096 bytes more raw heap. A Host that links only
# UdonLibC::libc has no arena, and one that calls malloc without an sbrk
# does not link.
udoncl_add_host_library(malloc_host "${CMAKE_CURRENT_SOURCE_DIR}/malloc_host.c")
target_link_libraries(malloc_host INTERFACE UdonLibC::heap)
target_compile_definitions(malloc_host INTERFACE UDONLIBC_HEAP_BYTES=4096)
udoncl_add_unity_library(malloc_unity HOST_LIBRARIES malloc_host)
udoncl_add_host_library(malloc_default_host
                        "${CMAKE_CURRENT_SOURCE_DIR}/malloc_host.c")
target_link_libraries(malloc_default_host INTERFACE UdonLibC::heap)
udoncl_add_unity_library(malloc_default_unity
                         HOST_LIBRARIES malloc_default_host)
udoncl_add_host_library(malloc_missing_host
                        "${CMAKE_CURRENT_SOURCE_DIR}/malloc_host.c")
target_link_libraries(malloc_missing_host INTERFACE UdonLibC::libc)
udoncl_add_unity_library(malloc_missing_unity
                         HOST_LIBRARIES malloc_missing_host)
