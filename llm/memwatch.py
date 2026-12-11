"""
Measure the peak RAM a run actually uses (this Python process only), sampled twice a second.

    from llm.memwatch import PeakRAM
    with PeakRAM() as ram:
        train(...)
    print(ram.peak_gb)
"""
import threading
import time

import psutil


class PeakRAM:
    def __init__(self, interval=0.5):
        self.interval = interval
        self.proc = psutil.Process()
        self.peak = 0
        self._stop = threading.Event()

    def _watch(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(self.interval)

    def __enter__(self):
        self.start_rss = self.proc.memory_info().rss
        self.peak = self.start_rss
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self.proc.memory_info().rss)
        return False

    @property
    def peak_gb(self):
        return self.peak / 2**30

    @property
    def start_gb(self):
        return self.start_rss / 2**30


def free_ram_gb():
    return psutil.virtual_memory().available / 2**30
