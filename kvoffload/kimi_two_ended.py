"""Torch-free work claims shared by two-ended decode and its simulator."""
from bisect import bisect_right
from itertools import accumulate
from math import ceil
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

    def progress(self):
        with self._lock:
            return self.front, self.back

    def stop(self):
        with self._lock:
            self.stopped = True


class PacedGpuClaims:
    """Size GPU claims so both sides are predicted to finish together.

    With R tokens unclaimed, U tokens already queued on the GPU and I tokens left
    in the CPU's current tile (on average half a tile), a claim of x solves
    (U + x)/g = (R + I - x)/c + h. The rates g and c are measured in this layer,
    from the first completed GPU tile onward, so CPU start-up is not counted.
    ``host_tail`` (h) is the host time needed after the CPU finishes to queue the
    merge, which can overlap the GPU's last tile when the merge is asynchronous.
    ``unfinished_tiles`` is how many claimed tiles are still running at each claim.
    A one-CPU-tile minimum keeps the GPU taking work if the CPU stalls after a claim.
    """
    def __init__(self, claims, max_tile, cpu_tile, unfinished_tiles, host_tail=0.):
        if max_tile < 1 or cpu_tile < 1 or unfinished_tiles < 0 or host_tail < 0:
            raise ValueError('Paced claims need positive tiles and a non-negative host tail')
        self.host_tail = host_tail
        self.claims = claims
        self.max_tile = max_tile
        self.cpu_tile = cpu_tile
        self.min_tile = min(cpu_tile, max_tile)
        self.unfinished_tiles = unfinished_tiles
        self.sizes = []
        self.anchor = None

    def _limit(self, now):
        finished = len(self.sizes) - self.unfinished_tiles
        done = sum(self.sizes[:max(finished, 0)])
        if done == 0:
            return self.max_tile
        front, back = self.claims.progress()
        if self.anchor is None:
            self.anchor = now, done, front
            return self.max_tile
        began, done_before, front_before = self.anchor
        elapsed = now - began
        if elapsed <= 0 or done <= done_before:
            return self.max_tile
        gpu_rate = (done - done_before)/elapsed
        cpu_rate = (front - front_before)/elapsed
        queued = sum(self.sizes) - done
        cpu_work = back - front + self.cpu_tile/2
        balanced = (gpu_rate*cpu_work + gpu_rate*cpu_rate*self.host_tail
                    - cpu_rate*queued)/(gpu_rate + cpu_rate)
        return max(self.min_tile, min(self.max_tile, ceil(balanced)))

    def claim(self, now):
        spans = self.claims.claim_back(self._limit(now))
        if spans is not None:
            self.sizes.append(sum(end - begin for begin, end in spans))
        return spans
