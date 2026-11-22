"""Torch-free work claims shared by two-ended decode and its simulator."""
from bisect import bisect_right
from itertools import accumulate
import threading


class TwoEndedClaims:
    """Hand out disjoint work: CPU from the front, GPU from the back.

    Offsets count selected tokens across sorted runs, so the ends meet at the
    split where each side has run for the same time, to within one tile.
    """
    def __init__(self, runs):
        self.runs = [(begin, end) for begin, end in runs if begin < end]
        self.offsets = list(accumulate((end - begin for begin, end in self.runs), initial=0))
        self.front = 0
        self.back = self.offsets[-1]
        self.stopped = False
        self._lock = threading.Lock()

    def _spans(self, begin, end):
        index = bisect_right(self.offsets, begin) - 1
        spans = []
        while begin < end:
            stop = min(end, self.offsets[index + 1])
            base = self.runs[index][0] - self.offsets[index]
            spans.append((base + begin, base + stop))
            begin = stop
            index += 1
        return spans

    def claim_front(self, limit):
        with self._lock:
            if self.stopped or self.front >= self.back:
                return None
            begin = self.front
            self.front = min(self.back, begin + limit)
            end = self.front
        return self._spans(begin, end)

    def claim_back(self, limit):
        with self._lock:
            if self.stopped or self.front >= self.back:
                return None
            end = self.back
            self.back = max(self.front, end - limit)
            begin = self.back
        return self._spans(begin, end)

    def stop(self):
        with self._lock:
            self.stopped = True
