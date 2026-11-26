The EasyBuild test step of the CUDA recipes drops the driver stub directory from the library path, so tests run against the driver of the node and no longer stop at their first CUDA call.
