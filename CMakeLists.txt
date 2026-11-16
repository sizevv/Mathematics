cmake_minimum_required(VERSION 3.24)
project(ode_integrator LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---- Eigen через FetchContent ----
include(FetchContent)

# Отключаем лишние цели Eigen, чтобы ускорить конфигурацию
set(EIGEN_BUILD_DOC OFF)
set(EIGEN_BUILD_TESTING OFF)
set(EIGEN_BUILD_PKGCONFIG OFF)

FetchContent_Declare(
  Eigen3
  GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
  GIT_TAG        3.4.0
  GIT_SHALLOW    TRUE
  # FIND_PACKAGE_ARGS NAMES Eigen3 CONFIG   ← удалите эту строку
)

FetchContent_MakeAvailable(Eigen3)

# ---- Твоя цель ----
add_executable(ode_integrator
    src/main.cpp
    # сюда добавляй остальные .cpp, если появятся
)

target_include_directories(ode_integrator PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}   # если заголовки лежат рядом с main.cpp
)

target_link_libraries(ode_integrator PRIVATE Eigen3::Eigen)

# ---- Опции компилятора (опционально, но полезно) ----
if (MSVC)
    target_compile_options(ode_integrator PRIVATE /W4)
else()
    target_compile_options(ode_integrator PRIVATE -Wall -Wextra -Wpedantic)
endif()