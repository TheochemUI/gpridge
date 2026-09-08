The `[gp_oie]` outer-iteration line carries `rss_mb=`, the resident size of
the process, `rss_peak_mb=` with `rss_peak_phase=` (the largest resident size
seen at the end of any timed GP phase since the previous line, and which
phase), and the heap is trimmed at each outer boundary on glibc. The
dense temporaries of a refit were being kept mapped by the allocator, so a
long run's resident size read fragmentation rather than live data: 17_claisen
sat at 18 GB at 165 rows and now at 2.2 GB at 117, with refit-time spikes.
