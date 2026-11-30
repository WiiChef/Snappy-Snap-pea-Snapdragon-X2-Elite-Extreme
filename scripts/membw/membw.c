// Multi-threaded DRAM read/write bandwidth test (Windows on ARM64).
// Usage: membw [threads] [MiB] [reps] [mode: r|w|c]
#include <windows.h>
#include <arm_neon.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

static volatile LONG64 g_bytes = 0;
static volatile LONG g_done = 0;

typedef struct { uint8_t * p; size_t n; int reps; char mode; uint64_t sink; HANDLE go; } job_t;

static DWORD WINAPI worker(LPVOID arg) {
    job_t * j = (job_t *) arg;
    WaitForSingleObject(j->go, INFINITE);
    uint64x2_t a0 = vdupq_n_u64(0), a1 = a0, a2 = a0, a3 = a0;
    for (int r = 0; r < j->reps; r++) {
        if (j->mode == 'r') {
            const uint64_t * q = (const uint64_t *) j->p;
            for (size_t i = 0; i < j->n / 8; i += 16) {
                uint64x2x4_t x = vld1q_u64_x4(q + i);
                uint64x2x4_t y = vld1q_u64_x4(q + i + 8);
                a0 = vaddq_u64(a0, x.val[0]); a1 = vaddq_u64(a1, x.val[1]);
                a2 = vaddq_u64(a2, x.val[2]); a3 = vaddq_u64(a3, x.val[3]);
                a0 = vaddq_u64(a0, y.val[0]); a1 = vaddq_u64(a1, y.val[1]);
                a2 = vaddq_u64(a2, y.val[2]); a3 = vaddq_u64(a3, y.val[3]);
            }
        } else {
            uint64x2_t v = vdupq_n_u64((uint64_t) r);
            uint64x2x4_t x = { { v, v, v, v } };
            uint64_t * q = (uint64_t *) j->p;
            for (size_t i = 0; i < j->n / 8; i += 8) vst1q_u64_x4(q + i, x);
        }
        InterlockedAdd64(&g_bytes, (LONG64) j->n);
    }
    a0 = vaddq_u64(vaddq_u64(a0, a1), vaddq_u64(a2, a3));
    InterlockedIncrement(&g_done);
    j->sink = vgetq_lane_u64(a0, 0) + vgetq_lane_u64(a0, 1);
    return 0;
}

int main(int argc, char ** argv) {
    int nt = argc > 1 ? atoi(argv[1]) : 18;
    size_t mib = argc > 2 ? (size_t) atoll(argv[2]) : 4096;
    int reps = argc > 3 ? atoi(argv[3]) : 5;
    char mode = argc > 4 ? argv[4][0] : 'r';
    size_t per = ((mib << 20) / nt) & ~(size_t) 4095;
    HANDLE go = CreateEvent(NULL, TRUE, FALSE, NULL);
    job_t * jobs = calloc(nt, sizeof(job_t));
    HANDLE * th = calloc(nt, sizeof(HANDLE));
    for (int t = 0; t < nt; t++) {
        jobs[t].p = VirtualAlloc(NULL, per, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!jobs[t].p) { printf("alloc failed\n"); return 1; }
        memset(jobs[t].p, t + 1, per);  // fault pages in
        jobs[t].n = per; jobs[t].reps = reps; jobs[t].mode = mode; jobs[t].go = go;
        th[t] = CreateThread(NULL, 0, worker, &jobs[t], 0, NULL);
    }
    Sleep(200);
    LARGE_INTEGER f, t0, t1;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t0);
    SetEvent(go);
    int iv = argc > 5 ? atoi(argv[5]) : 0;  // print interval ms (0 = off)
    if (iv > 0) {
        LONG64 last = 0; LARGE_INTEGER tl = t0, tn;
        while (g_done < nt) {
            Sleep(iv);
            QueryPerformanceCounter(&tn);
            LONG64 b = g_bytes; double dt = (double) (tn.QuadPart - tl.QuadPart) / f.QuadPart;
            SYSTEMTIME st; GetLocalTime(&st);
            printf("%02d:%02d:%02d.%03d %6.1f GB/s\n", st.wHour, st.wMinute, st.wSecond, st.wMilliseconds, (b - last) / dt / 1e9);
            fflush(stdout); last = b; tl = tn;
        }
    }
    WaitForMultipleObjects(nt, th, TRUE, INFINITE);
    QueryPerformanceCounter(&t1);
    double sec = (double) (t1.QuadPart - t0.QuadPart) / f.QuadPart;
    double bytes = (double) per * nt * reps;
    uint64_t s = 0; for (int t = 0; t < nt; t++) s += jobs[t].sink;
    printf("mode %c threads %2d  %.0f MiB x %d  %.2f s  %.1f GB/s  (sink %llu)\n", mode, nt,
           (double) per * nt / (1 << 20), reps, sec, bytes / sec / 1e9, (unsigned long long) (s & 1));
    return 0;
}
