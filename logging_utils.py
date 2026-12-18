"""Tee stdout/stderr of the DDP main process into a log file."""

import os
import sys


def is_main_process():
    """True on DDP local rank 0."""
    return int(os.environ.get("LOCAL_RANK", "0")) == 0


class OutputCapture:
    """Context manager mirroring stdout and stderr into `log_file` on rank 0."""

    def __init__(self, log_file):
        self.log_file = log_file
        self.terminal_stdout = sys.stdout
        self.terminal_stderr = sys.stderr

    def __enter__(self):
        if is_main_process():
            os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
            self.log_file_handle = open(self.log_file, "w", buffering=8192)
            sys.stdout = self.TeeOutput(self.terminal_stdout, self.log_file_handle)
            sys.stderr = self.TeeOutput(self.terminal_stderr, self.log_file_handle)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if is_main_process():
            sys.stdout = self.terminal_stdout
            sys.stderr = self.terminal_stderr
            self.log_file_handle.close()

    class TeeOutput:
        def __init__(self, terminal, file_handle):
            self.terminal = terminal
            self.file_handle = file_handle

        def write(self, message):
            self.terminal.write(message)
            self.file_handle.write(message)
            if "\n" in message:  # flush per line, not per tqdm partial write
                self.file_handle.flush()

        def flush(self):
            self.terminal.flush()
            self.file_handle.flush()
