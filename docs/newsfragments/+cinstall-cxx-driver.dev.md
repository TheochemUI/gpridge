A C program that links a library built with clang and `-fsanitize=undefined` needs the C++ driver, which links the C++ part of the UBSan runtime.
The install smoke test now links its C example with the C++ driver.
