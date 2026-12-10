"""
Run logs: everything a script prints is also written to logs/<name>.txt, with the date,
command, versions and machine at the top, so each result can be checked later.

    from llm.runlog import RunLog
    with RunLog("compare_with_gpt2"):
        ...
"""
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

LOGS_DIR = Path(__file__).resolve().parent.parent / "logs"


class _Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.stream.flush()
        if not self.log.closed:            # some libraries still write after the run ends
            self.log.write(text)
            self.log.flush()
        return len(text)

    def flush(self):
        self.stream.flush()
        if not self.log.closed:
            self.log.flush()

    def close(self):                       # TensorFlow's logging calls close() at exit
        pass

    def isatty(self):
        return False


class RunLog:
    def __init__(self, name):
        LOGS_DIR.mkdir(exist_ok=True)
        self.path = LOGS_DIR / f"{name}.txt"
        self.name = name

    def __enter__(self):
        self.log = open(self.path, "w", encoding="utf-8")
        self._out, self._err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(self._out, self.log), _Tee(self._err, self.log)
        self.start = time.time()
        import torch
        try:
            import psutil
            ram = f", {psutil.virtual_memory().total / 2**30:.1f} GB RAM"
        except ImportError:
            ram = ""
        print(f"# {self.name}  {datetime.now():%Y-%m-%d %H:%M}  |  python {platform.python_version()}, "
              f"torch {torch.__version__}  |  {os.cpu_count()} CPU threads{ram}")
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            import traceback
            self.log.write("".join(traceback.format_exception(exc_type, exc, tb)))
        print(f"# done in {(time.time() - self.start) / 60:.2f} min  ->  logs/{self.path.name}")
        sys.stdout, sys.stderr = self._out, self._err
        self.log.close()
        return False
