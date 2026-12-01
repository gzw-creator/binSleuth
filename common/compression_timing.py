"""Wall-clock time for compression stages, excluding nested double counting."""
from contextlib import contextmanager
from functools import wraps
import time

STAGES = ('chunk_time_sec', 'selection_time_sec', 'formatting_time_sec')


class CompressionTiming:
    def __init__(self):
        self.seconds = dict.fromkeys(STAGES, 0.)
        self.stack = []
        self.started = 0.

    @contextmanager
    def stage(self, name):
        now = time.perf_counter()
        if self.stack:
            self.seconds[self.stack[-1]] += now-self.started
        self.stack.append(name)
        self.started = now
        try:
            yield
        finally:
            now = time.perf_counter()
            self.seconds[self.stack.pop()] += now-self.started
            self.started = now

    def result(self):
        return dict(self.seconds, compress_time_sec=sum(self.seconds.values()))


def start_timing(compressor):
    """Wrap active implementations once, including subclass scoring methods."""
    compressor.compression_timing = CompressionTiming()
    if getattr(compressor, '_timing_installed', False):
        return

    def wrap(owner, name, stage):
        original = getattr(owner, name)
        @wraps(original)
        def measured(*args, **kwargs):
            with compressor.compression_timing.stage(stage):
                return original(*args, **kwargs)
        setattr(owner, name, measured)

    wrap(compressor.chunker, 'chunk_text_adaptive', 'chunk_time_sec')
    for name in ('build_query', 'allocate_token_budget', 'compress_function'):
        wrap(compressor, name, 'selection_time_sec')
    compressor._timing_installed = True


def format_code(compressor, code, normalize):
    with compressor.compression_timing.stage('formatting_time_sec'):
        return normalize(code)
