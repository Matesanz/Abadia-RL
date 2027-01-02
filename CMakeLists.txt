cmake_minimum_required(VERSION 3.18)
project(abadia_rl LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

# The engine is not copied into this repository: it is downloaded at a fixed commit and patched.
include(FetchContent)
FetchContent_Declare(engine
  GIT_REPOSITORY https://github.com/LaAbadIAdelCrimen/VigasocoSDL-AI.git
  GIT_TAG bdf2d1ba948f50748fb3cfa1e9610736b1e8b211
  PATCH_COMMAND git apply --whitespace=nowarn ${CMAKE_CURRENT_SOURCE_DIR}/patches/engine.patch
  UPDATE_DISCONNECTED TRUE
  SOURCE_SUBDIR does-not-exist  # it has no CMakeLists.txt of its own
)
FetchContent_MakeAvailable(engine)

file(GLOB ENGINE_SOURCES CONFIGURE_DEPENDS
  ${engine_SOURCE_DIR}/core/*.cpp
  ${engine_SOURCE_DIR}/core/abadia/*.cpp
  ${engine_SOURCE_DIR}/core/systems/*.cpp)

# Operations.cpp holds templates already included by Operations.h.
list(FILTER ENGINE_SOURCES EXCLUDE REGEX "/Operations\\.cpp$")

add_library(engine STATIC ${ENGINE_SOURCES})
target_include_directories(engine SYSTEM PUBLIC
  ${engine_SOURCE_DIR}/core ${engine_SOURCE_DIR}/core/util
  ${CMAKE_CURRENT_SOURCE_DIR}/cpp/compat)
target_compile_definitions(engine PUBLIC __abadIA__ __abadIA_FAST__ __abadIA_HEADLESS__)
# -UNDEBUG: the engine's asserts stop it from carrying on with corrupted state.
target_compile_options(engine PUBLIC -UNDEBUG PRIVATE -w)

nanobind_add_module(_engine NB_STATIC cpp/bridge.cpp)
target_link_libraries(_engine PRIVATE engine)
install(TARGETS _engine LIBRARY DESTINATION abadia_rl)
