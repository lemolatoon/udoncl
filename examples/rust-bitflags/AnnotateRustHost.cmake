# Add only the example's explicit Host ABI annotations to the typed module.
file(READ "${INPUT}" _host)
string(FIND "${_host}" "\n" _line_end)
if(_line_end LESS 0)
  message(FATAL_ERROR "Expected a printed Host MLIR module in ${INPUT}")
endif()
string(SUBSTRING "${_host}" 0 ${_line_end} _header)
if(NOT _header MATCHES "^module attributes [{].+[}] [{]$" OR
   _header MATCHES "udoncl[.](host_annotations|program)")
  message(FATAL_ERROR "Expected an unannotated Host MLIR module in ${INPUT}")
endif()

set(_prefix "module attributes {")
set(_annotations
    [=[udoncl.host_annotations = {program = "rust_bitflags", exports = ["toggle_mode"], parameter_names = {toggle_mode = ["mode"]}}]=])
string(LENGTH "${_prefix}" _prefix_length)
string(SUBSTRING "${_host}" ${_prefix_length} -1 _remainder)
file(WRITE "${OUTPUT}" "${_prefix}${_annotations}, ${_remainder}")
