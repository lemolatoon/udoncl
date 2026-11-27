# What UdonHostUtils compiles: the C sources of its Host link library and
# the include directories they and their consumers are compiled with.
# libraries/udonhostutils builds the sources into udonhostutils.mlirbc; the
# native UdonHostUtils tests compile the same sources.

# The C sources, relative to libraries/udonhostutils.
set(UDONHOSTUTILS_SOURCES
  src/array.c
  src/utf.c)

# The public headers (<udonhost/...>), relative to the repository root.
# Consumers that link UdonHostUtils::utils compile their Host C with them;
# the UdonCL headers (<udoncl/array.h>, <udoncl/string.h>) are those every
# Host sees.
set(UDONHOSTUTILS_INCLUDE_DIRECTORIES
  libraries/udonhostutils/include)
