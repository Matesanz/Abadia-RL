cmake_minimum_required(VERSION 3.18)
project(abadia_rl LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

# El motor no se copia en este repositorio: se descarga en un commit fijo y se parchea.
include(FetchContent)
FetchContent_Declare(motor
  GIT_REPOSITORY https://github.com/LaAbadIAdelCrimen/VigasocoSDL-AI.git
  GIT_TAG bdf2d1ba948f50748fb3cfa1e9610736b1e8b211
  PATCH_COMMAND git apply --whitespace=nowarn ${CMAKE_CURRENT_SOURCE_DIR}/parches/motor.patch
  UPDATE_DISCONNECTED TRUE
  SOURCE_SUBDIR no-existe  # no tiene CMakeLists.txt propio
)
FetchContent_MakeAvailable(motor)

file(GLOB MOTOR_FUENTES CONFIGURE_DEPENDS
  ${motor_SOURCE_DIR}/core/*.cpp
  ${motor_SOURCE_DIR}/core/abadia/*.cpp
  ${motor_SOURCE_DIR}/core/systems/*.cpp)

# Operations.cpp son plantillas que ya incluye Operations.h.
list(FILTER MOTOR_FUENTES EXCLUDE REGEX "/Operations\\.cpp$")

add_library(motor STATIC ${MOTOR_FUENTES})
target_include_directories(motor SYSTEM PUBLIC
  ${motor_SOURCE_DIR}/core ${motor_SOURCE_DIR}/core/util
  ${CMAKE_CURRENT_SOURCE_DIR}/cpp/compat)
target_compile_definitions(motor PUBLIC __abadIA__ __abadIA_FAST__ __abadIA_HEADLESS__)
# -UNDEBUG: los assert del motor evitan seguir con el estado corrompido.
target_compile_options(motor PUBLIC -UNDEBUG PRIVATE -w)

nanobind_add_module(_motor NB_STATIC cpp/puente.cpp)
target_link_libraries(_motor PRIVATE motor)
install(TARGETS _motor LIBRARY DESTINATION abadia_rl)
