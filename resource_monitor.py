"""
resource_monitor.py
===================

Cree par Mamadou SOW
Date : 04/05/2026

Monitoring des ressources systèmes pendant l'exécution des solveurs SVM.

Métriques collectées :
  - RAM  : pic et moyenne (RSS en Mo)
  - CPU  : pourcentage moyen et maximum, temps CPU (user + sys)
  - Énergie : estimation via CPU_time * TDP (Joules), et énergie normalisée
  - Réseau : paquets envoyés/reçus, octets envoyés/reçus (delta pendant l'exécution)

Usage autonome :
    monitor = ResourceMonitor(interval=0.05)
    monitor.start()
    ... code à surveiller ...
    monitor.stop()
    report = monitor.report()
"""

import os
import time
import threading
import resource as _resource

import numpy as np
import psutil

# TDP estimée du processeur en watts (Xeon @ 2.80GHz, serveur typique)
CPU_TDP_W = 150.0


class ResourceMonitor:
    """
    Moniteur de ressources basé sur un thread de fond.

    Parameters
    ----------
    interval : float
        Intervalle d'échantillonnage en secondes (défaut 50 ms).
    name : str
        Étiquette optionnelle pour le rapport.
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
    # Cycle de vie
    # ------------------------------------------------------------------

    def start(self):
        """Démarre la collecte en arrière-plan."""
        self._samples = []
        self._running = True
        self._net_start = psutil.net_io_counters()
        self._t_start = time.perf_counter()
        self._r_start = _resource.getrusage(_resource.RUSAGE_SELF)
        # Premier appel pour initialiser le compteur cpu_percent (toujours 0.0)
        self._proc.cpu_percent()
        self._thread = threading.Thread(target=self._collect, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        """Arrête la collecte et capture les compteurs finaux."""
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
    # Collecte interne
    # ------------------------------------------------------------------

    def _collect(self):
        while self._running:
            try:
                mem = self._proc.memory_info()
                cpu = self._proc.cpu_percent()  # % depuis le dernier appel
                self._samples.append({
                    "t":   time.perf_counter(),
                    "rss": mem.rss,
                    "cpu": cpu,
                })
            except psutil.NoSuchProcess:
                break
            time.sleep(self.interval)

    # ------------------------------------------------------------------
    # Rapport
    # ------------------------------------------------------------------

    def report(self) -> dict:
        """
        Retourne un dictionnaire de métriques agrégées.

        Clés :
            wall_time_s         Durée réelle (s)
            cpu_time_s          Temps CPU total (user+sys) (s)
            ram_peak_MB         Pic RAM RSS (Mo)
            ram_mean_MB         Moyenne RAM RSS (Mo)
            cpu_mean_pct        % CPU moyen (peut dépasser 100 si multi-cœur)
            cpu_max_pct         % CPU maximal
            energy_J            Énergie estimée (J) = cpu_frac * TDP * wall_time
            energy_kWh          Idem en kWh
            net_packets_sent    Paquets réseau émis pendant l'exécution
            net_packets_recv    Paquets réseau reçus pendant l'exécution
            net_bytes_sent      Octets émis
            net_bytes_recv      Octets reçus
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
        """Retourne une chaîne lisible du rapport."""
        r = self.report()
        label = f"[{self.name}] " if self.name else ""
        return (
            f"{label}Durée         : {r['wall_time_s']:.3f} s\n"
            f"{label}Temps CPU     : {r['cpu_time_s']:.3f} s\n"
            f"{label}RAM pic/moy   : {r['ram_peak_MB']:.1f} / {r['ram_mean_MB']:.1f} Mo\n"
            f"{label}CPU moy/max   : {r['cpu_mean_pct']:.1f}% / {r['cpu_max_pct']:.1f}%\n"
            f"{label}Énergie       : {r['energy_J']:.4f} J  ({r['energy_kWh']:.2e} kWh)\n"
            f"{label}Paquets réseau: ↑{r['net_packets_sent']} paquets / "
            f"↓{r['net_packets_recv']} paquets  "
            f"({r['net_bytes_sent']/1024:.1f} Ko envoyés, "
            f"{r['net_bytes_recv']/1024:.1f} Ko reçus)\n"
        )
