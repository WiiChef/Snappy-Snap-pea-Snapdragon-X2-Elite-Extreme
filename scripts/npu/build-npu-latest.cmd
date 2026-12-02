@echo off
rem Builds upstream llama.cpp (D:\llm\src\llama-npu-latest = origin/master 2026-11-28) with the CPU and Hexagon NPU
rem backends into D:\llm\build\npu-latest, then signs libggml-htp.cat with the GGML.HTP.v1 test cert (CurrentUser\My).
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" arm64 >nul
set S=D:\llm\sdk\Hexagon_SDK\6.7.0.0\6.7.0.0
set B=D:\llm\build\npu-latest
set K=C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0
cmake -S D:\llm\src\llama-npu-latest -B %B% -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl ^
  -DGGML_HEXAGON=ON -DHEXAGON_SDK_ROOT=%S% -DHEXAGON_TOOLS_ROOT=%S%\tools\HEXAGON_Tools\21.0.04 -DPREBUILT_LIB_DIR=windows_aarch64 ^
  -DGGML_NATIVE=ON -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF || exit /b 1
cmake --build %B% --target llama-server llama-bench llama-cli llama-perplexity llama-eval-callback test-backend-ops htp-v73 htp-v75 htp-v79 htp-v81 htp-v85 -j 12 || exit /b 1
set H=%B%\ggml\src\ggml-hexagon
copy /y D:\llm\src\llama-npu-latest\ggml\src\ggml-hexagon\libggml-htp.inf %H% >nul
"%K%\x86\Inf2Cat.exe" /driver:%H% /os:10_25H2_ARM64 || exit /b 1
"%K%\arm64\signtool.exe" sign /fd sha256 /sha1 <YOUR_TEST_CERT_SHA1> /s My %H%\libggml-htp.cat || exit /b 1
copy /y %H%\libggml-htp-v*.so %B%\bin >nul
copy /y %H%\libggml-htp.cat %B%\bin >nul
echo BUILD_OK
