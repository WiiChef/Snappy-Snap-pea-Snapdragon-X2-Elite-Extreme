@echo off
rem Builds Qualcomm's llama.cpp fork (D:\llm\src\llama-qc-latest, branch qc-latest-nov28 = opencl/x2-unified-everything
rem + qwen4exp QSA skip) for the Adreno X2 GPU (OpenCL, Adreno + bin kernels). Same options as D:\llm\build\qc-q38-perf.
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" arm64 >nul
set V=<path-to-your-vcpkg>
set B=D:\llm\build\qc-latest
cmake -S D:\llm\src\llama-qc-latest -B %B% -G Ninja -DCMAKE_MAKE_PROGRAM=ninja ^
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl ^
  -DOpenCL_INCLUDE_DIR=%V%/installed/arm64-windows/include -DOpenCL_LIBRARY=%V%/installed/arm64-windows/lib/OpenCL.lib ^
  -DGGML_OPENCL=ON -DGGML_OPENCL_USE_ADRENO_KERNELS=ON -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=ON -DGGML_OPENCL_EMBED_KERNELS=ON ^
  -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_USE_PREBUILT_UI=ON || exit /b 1
cmake --build %B% --target llama-bench llama-server llama-cli test-backend-ops -j 12
