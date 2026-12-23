"""
resource_monitor.py

===================
Implemented : Mamadou S.
Date : 2026, April 03
Definition: System resource monitoring during SVM solver execution.
Role:
        Collected metrics:
          - RAM     : peak and average (RSS in MB)
          - CPU     : average and maximum percentage, CPU time (user + sys)
          - Energy  : estimated via CPU_time * TDP (Joules), and normalized energy
          - Network : packets sent/received, bytes sent/received (delta during execution)

        Standalone usage:
            monitor = ResourceMonitor(interval=0.05)
            monitor.start()
            ... code to monitor ...
            monitor.stop()
            report = monitor.report()
"""

import os
import time
import threading
import resource as _resource

import numpy as np
import psutil

# Estimated processor TDP in watts (Xeon @ 2.80GHz, typical server)
CPU_TDP_W = 150.0


class ResourceMonitor:
    """
    Resource monitor based on a background thread.

    Parameters
    ----------
    interval : float
        Sampling interval in seconds (default 50 ms).
    name : str
        Optional label for the report.
    """

    def __init__(self, interval: float = 0.05, name: str = ""):
        self.interval = interval
        self.name = name
        self._pid = os.getpid()
        self._proc = psutil.Process(self._pid)
        self._running = False
        self._thread = None
        self._samples: list[dict] = []

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self):
        """Starts background collection."""
        self._samples = []
        self._running = True
        self._net_start = psutil.net_io_counters()
        self._t_start = time.perf_counter()
        self._r_start = _resource.getrusage(_resource.RUSAGE_SELF)
        # First call to initialize the cpu_percent counter (always 0.0)
        self._proc.cpu_percent()
        self._thread = threading.Thread(target=self._collect, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        """Stops collection and captures final counters."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._t_end = time.perf_counter()
        self._r_end = _resource.getrusage(_resource.RUSAGE_SELF)
        self._net_end = psutil.net_io_counters()
        return self

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.stop()

    # ------------------------------------------------------------------
    # Internal collection
    # ------------------------------------------------------------------

    def _collect(self):
        while self._running:
            try:
                mem = self._proc.memory_info()
                cpu = self._proc.cpu_percent()  # % since last call
                self._samples.append({
                    "t":   time.perf_counter(),
                    "rss": mem.rss,
                    "cpu": cpu,
                })
            except psutil.NoSuchProcess:
                break
            time.sleep(self.interval)

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------

    def report(self) -> dict:
        """
        Returns a dictionary of aggregated metrics.

        Keys:
            wall_time_s         Elapsed wall time (s)
            cpu_time_s          Total CPU time (user+sys) (s)
            ram_peak_MB         Peak RSS RAM (MB)
            ram_mean_MB         Average RSS RAM (MB)
            cpu_mean_pct        Average CPU % (can exceed 100 if multi-core)
            cpu_max_pct         Maximum CPU %
            energy_J            Estimated energy (J) = cpu_frac * TDP * wall_time
            energy_kWh          Same in kWh
            net_packets_sent    Network packets sent during execution
            net_packets_recv    Network packets received during execution
            net_bytes_sent      Bytes sent
            net_bytes_recv      Bytes received
        """
        t_elapsed = self._t_end - self._t_start
        cpu_time = (
            (self._r_end.ru_utime - self._r_start.ru_utime)
            + (self._r_end.ru_stime - self._r_start.ru_stime)
        )

        rss_vals = [s["rss"] for s in self._samples] or [0]
        cpu_vals = [s["cpu"] for s in self._samples] or [0]

        avg_cpu_frac = np.mean(cpu_vals) / 100.0
        energy_J = avg_cpu_frac * CPU_TDP_W * t_elapsed

        ns = self._net_start
        ne = self._net_end

        return {
            "wall_time_s":       t_elapsed,
            "cpu_time_s":        cpu_time,
            "ram_peak_MB":       max(rss_vals) / 1e6,
            "ram_mean_MB":       np.mean(rss_vals) / 1e6,
            "cpu_mean_pct":      float(np.mean(cpu_vals)),
            "cpu_max_pct":       float(max(cpu_vals)),
            "energy_J":          energy_J,
            "energy_kWh":        energy_J / 3_600_000,
            "net_packets_sent":  ne.packets_sent  - ns.packets_sent,
            "net_packets_recv":  ne.packets_recv  - ns.packets_recv,
            "net_bytes_sent":    ne.bytes_sent    - ns.bytes_sent,
            "net_bytes_recv":    ne.bytes_recv    - ns.bytes_recv,
        }

    def summary(self) -> str:
        """Returns a human-readable string of the report."""
        r = self.report()
        label = f"[{self.name}] " if self.name else ""
        return (
            f"{label}Duration        : {r['wall_time_s']:.3f} s\n"
            f"{label}CPU Time        : {r['cpu_time_s']:.3f} s\n"
            f"{label}RAM peak/avg    : {r['ram_peak_MB']:.1f} / {r['ram_mean_MB']:.1f} MB\n"
            f"{label}CPU avg/max     : {r['cpu_mean_pct']:.1f}% / {r['cpu_max_pct']:.1f}%\n"
            f"{label}Energy          : {r['energy_J']:.4f} J  ({r['energy_kWh']:.2e} kWh)\n"
            f"{label}Network packets : ↑{r['net_packets_sent']} packets / "
            f"↓{r['net_packets_recv']} packets  "
            f"({r['net_bytes_sent']/1024:.1f} KB sent, "
            f"{r['net_bytes_recv']/1024:.1f} KB received)\n"
        )

