cmake_minimum_required(VERSION 3.16)
project(gpridge_abi_check C)

find_package(gpr_optim REQUIRED CONFIG)
add_executable(gpridge_abi_check abi_check.c)
target_compile_features(gpridge_abi_check PRIVATE c_std_99)
target_link_libraries(gpridge_abi_check PRIVATE gpr_optim::gpr_optim)
set_target_properties(gpridge_abi_check PROPERTIES
    BUILD_RPATH "$<TARGET_FILE_DIR:gpr_optim::gpr_optim>"
)
