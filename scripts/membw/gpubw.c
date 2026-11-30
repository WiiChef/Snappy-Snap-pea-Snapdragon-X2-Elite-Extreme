// OpenCL DRAM read bandwidth test for the Adreno GPU (Windows on ARM64).
// Usage: gpubw [MiB] [seconds] [print-interval-ms] [vec: 4|8|16] [gws per CU, x1024] [lws]
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x) do { cl_int e_ = (x); if (e_ != CL_SUCCESS) { printf("%s failed: %d (line %d)\n", #x, e_, __LINE__); exit(1); } } while (0)

static const char * src =
"__kernel void rd4(__global const uint4 * restrict a, __global uint * out, uint n) {\n"
"    uint gid = get_global_id(0), gsz = get_global_size(0);\n"
"    uint4 s = (uint4)(0);\n"
"    for (uint i = gid; i < n; i += gsz) s += a[i];\n"
"    uint r = s.x ^ s.y ^ s.z ^ s.w;\n"
"    if (r == 0x12345678u) out[0] = r;\n"
"}\n"
"__kernel void rd8(__global const uint8 * restrict a, __global uint * out, uint n) {\n"
"    uint gid = get_global_id(0), gsz = get_global_size(0);\n"
"    uint8 s = (uint8)(0);\n"
"    for (uint i = gid; i < n; i += gsz) s += a[i];\n"
"    uint r = s.s0 ^ s.s1 ^ s.s2 ^ s.s3 ^ s.s4 ^ s.s5 ^ s.s6 ^ s.s7;\n"
"    if (r == 0x12345678u) out[0] = r;\n"
"}\n"
"__kernel void rd16(__global const uint16 * restrict a, __global uint * out, uint n) {\n"
"    uint gid = get_global_id(0), gsz = get_global_size(0);\n"
"    uint16 s = (uint16)(0);\n"
"    for (uint i = gid; i < n; i += gsz) s += a[i];\n"
"    uint r = s.s0 ^ s.s5 ^ s.sa ^ s.sf;\n"
"    if (r == 0x12345678u) out[0] = r;\n"
"}\n"
"__kernel void rdimg(__read_only image1d_buffer_t img, __global uint * out, uint n) {\n"
"    uint gid = get_global_id(0), gsz = get_global_size(0);\n"
"    uint4 s = (uint4)(0);\n"
"    for (uint i = gid; i < n; i += gsz) s += read_imageui(img, (int) i);\n"
"    uint r = s.x ^ s.y ^ s.z ^ s.w;\n"
"    if (r == 0x12345678u) out[0] = r;\n"
"}\n";

int main(int argc, char ** argv) {
    size_t mib = argc > 1 ? (size_t) atoll(argv[1]) : 1024;
    double secs = argc > 2 ? atof(argv[2]) : 3.0;
    int iv = argc > 3 ? atoi(argv[3]) : 0;
    int vec = argc > 4 ? atoi(argv[4]) : 4;
    size_t bytes = mib << 20;

    cl_platform_id plat; cl_device_id dev; cl_uint np;
    CHECK(clGetPlatformIDs(1, &plat, &np));
    CHECK(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL));
    char name[256]; clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(name), name, NULL);
    cl_uint cus; clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cus), &cus, NULL);
    cl_int err;
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err); CHECK(err);
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, NULL, &err); CHECK(err);
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, NULL, &err); CHECK(err);
    if (clBuildProgram(prog, 1, &dev, "-cl-std=CL2.0", NULL, NULL) != CL_SUCCESS) {
        char log[8192]; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL);
        printf("build failed:\n%s\n", log); return 1;
    }
    const char * kn = vec == 1 ? "rdimg" : vec == 16 ? "rd16" : vec == 8 ? "rd8" : "rd4";
    cl_kernel k = clCreateKernel(prog, kn, &err); CHECK(err);
    cl_mem a = clCreateBuffer(ctx, CL_MEM_READ_ONLY, bytes, NULL, &err); CHECK(err);
    cl_mem o = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, 64, NULL, &err); CHECK(err);
    cl_uint pat = 0x01010101u;
    CHECK(clEnqueueFillBuffer(q, a, &pat, sizeof(pat), 0, bytes, 0, NULL, NULL));
    CHECK(clFinish(q));
    cl_uint n = (cl_uint) (bytes / ((vec == 1 ? 4 : vec) * 4));
    cl_mem arg0 = a;
    if (vec == 1) {  // RGBA32UI texels through the texture path
        size_t maxpx; clGetDeviceInfo(dev, CL_DEVICE_IMAGE_MAX_BUFFER_SIZE, sizeof(maxpx), &maxpx, NULL);
        if (n > maxpx) { printf("image limited to %zu texels\n", maxpx); n = (cl_uint) maxpx; bytes = (size_t) n * 16; }
        cl_image_format fmt = { CL_RGBA, CL_UNSIGNED_INT32 };
        cl_image_desc d = { 0 }; d.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER; d.image_width = n; d.buffer = a;
        arg0 = clCreateImage(ctx, CL_MEM_READ_ONLY, &fmt, &d, NULL, &err); CHECK(err);
    }
    CHECK(clSetKernelArg(k, 0, sizeof(arg0), &arg0));
    CHECK(clSetKernelArg(k, 1, sizeof(o), &o));
    CHECK(clSetKernelArg(k, 2, sizeof(n), &n));
    size_t lws = argc > 6 ? (size_t) atoll(argv[6]) : 256;
    size_t gws = (size_t) cus * 1024 * (argc > 5 ? (size_t) atoll(argv[5]) : 8);  // work-items in flight
    if (gws > n) gws = n;

    printf("device %s, %u CUs, %zu MiB, kernel %s, gws %zu\n", name, cus, mib, kn, gws);
    // warm-up
    CHECK(clEnqueueNDRangeKernel(q, k, 1, NULL, &gws, &lws, 0, NULL, NULL)); CHECK(clFinish(q));

    LARGE_INTEGER f, t0, t1, tl; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t0); tl = t0;
    double best = 0, total = 0; int runs = 0; double ib = 0;
    for (;;) {
        LARGE_INTEGER a0, a1; QueryPerformanceCounter(&a0);
        CHECK(clEnqueueNDRangeKernel(q, k, 1, NULL, &gws, &lws, 0, NULL, NULL));
        CHECK(clFinish(q));
        QueryPerformanceCounter(&a1);
        double dt = (double) (a1.QuadPart - a0.QuadPart) / f.QuadPart;
        double bw = bytes / dt / 1e9; if (bw > best) best = bw;
        total += bytes; runs++; ib += bytes;
        double el = (double) (a1.QuadPart - t0.QuadPart) / f.QuadPart;
        if (iv > 0 && (double) (a1.QuadPart - tl.QuadPart) / f.QuadPart * 1000 >= iv) {
            SYSTEMTIME st; GetLocalTime(&st);
            printf("%02d:%02d:%02d.%03d GPU %6.1f GB/s\n", st.wHour, st.wMinute, st.wSecond, st.wMilliseconds,
                   ib / ((double) (a1.QuadPart - tl.QuadPart) / f.QuadPart) / 1e9);
            fflush(stdout); ib = 0; tl = a1;
        }
        if (el >= secs) break;
    }
    QueryPerformanceCounter(&t1);
    double sec = (double) (t1.QuadPart - t0.QuadPart) / f.QuadPart;
    printf("GPU read: avg %.1f GB/s, best run %.1f GB/s (%d runs, %.2f s)\n", total / sec / 1e9, best, runs, sec);
    return 0;
}
