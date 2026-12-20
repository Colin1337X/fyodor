/* Sample through one read-only process handle, including after process exit.
 * The JS reader adds NVIDIA data and writes the final JSON lines. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t ticks(FILETIME t) {
    return ((uint64_t)t.dwHighDateTime << 32) | t.dwLowDateTime;
}

static void counter(const char *key, BOOL valid, uint64_t value) {
    printf(",\"%s\":", key);
    if (valid) printf("%llu", (unsigned long long)value);
    else printf("null");
}

static void sample(HANDLE h, BOOL done) {
    FILETIME start, end, system, user;
    if (GetProcessTimes(h, &start, &end, &system, &user)) {
        double u = ticks(user) / 1e7, k = ticks(system) / 1e7;
        printf(",\"cpu_s\":%.7f,\"user_s\":%.7f,\"kernel_s\":%.7f", u+k, u, k);
    } else printf(",\"cpu_s\":null,\"user_s\":null,\"kernel_s\":null");
    IO_COUNTERS io = {0};
    BOOL ok = GetProcessIoCounters(h, &io);
    counter("io_read_bytes", ok, io.ReadTransferCount);
    counter("io_write_bytes", ok, io.WriteTransferCount);
    counter("io_read_ops", ok, io.ReadOperationCount);
    counter("io_write_ops", ok, io.WriteOperationCount);
    PROCESS_MEMORY_COUNTERS_EX m = {0};
    m.cb = sizeof(m);
    ok = GetProcessMemoryInfo(h, (PROCESS_MEMORY_COUNTERS *)&m, sizeof(m));
    counter("peak_working_set_bytes", ok, m.PeakWorkingSetSize);
    counter("peak_private_commit_bytes", ok, m.PeakPagefileUsage);
    counter("page_faults", ok, m.PageFaultCount);
    if (done) {
        DWORD code = 0;
        ok = GetExitCodeProcess(h, &code);
        counter("exit_code", ok, code);
    } else {
        counter("working_set_bytes", ok, m.WorkingSetSize);
        counter("private_commit_bytes", ok, m.PrivateUsage);
        MEMORYSTATUSEX ram = {0};
        ram.dwLength = sizeof(ram);
        ok = GlobalMemoryStatusEx(&ram);
        counter("ram_total_bytes", ok, ram.ullTotalPhys);
        counter("ram_available_bytes", ok, ram.ullAvailPhys);
    }
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    DWORD pid = strtoul(argv[1], NULL, 10), interval = strtoul(argv[2], NULL, 10);
    /* compare.mjs samples once a second. The split benchmark keeps 10..20 s. */
    if (!pid || (interval != 1 && (interval < 10 || interval > 20))) return 2;
    HANDLE h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) { fprintf(stderr, "OpenProcess failed (%lu)\n", GetLastError()); return 1; }
    LARGE_INTEGER start, now, freq;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&start);
    DWORD wait = 0;
    int status = 1;
    for (;;) {
        DWORD rc = WaitForSingleObject(h, wait);
        if (rc != WAIT_TIMEOUT && rc != WAIT_OBJECT_0) break;
        QueryPerformanceCounter(&now);
        BOOL done = rc == WAIT_OBJECT_0;
        printf("{\"event\":\"%s\",\"elapsed_s\":%.6f", done ? "exit" : "sample",
               (now.QuadPart-start.QuadPart)/(double)freq.QuadPart);
        sample(h, done);
        puts("}");
        if (fflush(stdout) != 0) break;
        if (done) { status = 0; break; }
        wait = interval * 1000;
    }
    CloseHandle(h);
    return status;
}
