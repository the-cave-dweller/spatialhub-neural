/* mock_upscaler.cu — the kernel tests/hold_test.cpp launches where a game launches DLSS's. It does nothing: what the test
   needs from it is the launch itself, with the image views' handles among its parameters, as DLSS's kernels have them.
   Built by hand into mock_upscaler.ptx (kept in the repository so that the test builds without the CUDA toolkit):
       nvcc -ptx tests/mock_upscaler.cu -o tests/mock_upscaler.ptx */
extern "C" __global__ void mock_upscaler(unsigned long long a, unsigned long long b, unsigned long long c, unsigned long long d, int width, int height) {
  (void)a, (void)b, (void)c, (void)d, (void)width, (void)height;
}
