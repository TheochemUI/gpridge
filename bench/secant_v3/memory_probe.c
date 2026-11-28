#define _GNU_SOURCE

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static atomic_int probe_running;
static pthread_t probe_thread;
static long rss_anon_peak_kb;
static long vmhwm_peak_kb;
static int probe_started;

static void sample_status(void)
{
    FILE *stream = fopen("/proc/self/status", "r");
    if (stream == NULL) return;
    char line[256];
    while (fgets(line, sizeof(line), stream) != NULL) {
        long value = 0;
        if (sscanf(line, "RssAnon: %ld kB", &value) == 1) {
            if (value > rss_anon_peak_kb) rss_anon_peak_kb = value;
        } else if (sscanf(line, "VmHWM: %ld kB", &value) == 1) {
            if (value > vmhwm_peak_kb) vmhwm_peak_kb = value;
        }
    }
    fclose(stream);
}

static void *sample_loop(void *unused)
{
    (void)unused;
    const struct timespec pause = {.tv_sec = 0, .tv_nsec = 20000000};
    while (atomic_load_explicit(&probe_running, memory_order_relaxed)) {
        sample_status();
        nanosleep(&pause, NULL);
    }
    sample_status();
    return NULL;
}

__attribute__((constructor)) static void start_probe(void)
{
    atomic_store_explicit(&probe_running, 1, memory_order_relaxed);
    sample_status();
    probe_started = pthread_create(&probe_thread, NULL, sample_loop, NULL) == 0;
}

__attribute__((destructor)) static void stop_probe(void)
{
    atomic_store_explicit(&probe_running, 0, memory_order_relaxed);
    if (probe_started) pthread_join(probe_thread, NULL);
    sample_status();
    fprintf(stderr, "Benchmark RssAnon peak kB: %ld\n", rss_anon_peak_kb);
    fprintf(stderr, "Benchmark VmHWM peak kB: %ld\n", vmhwm_peak_kb);
}
