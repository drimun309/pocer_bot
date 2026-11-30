"""Street-stratified reservoir sampling: retain early decisions without changing labels.

Every information set belongs to one street, so sampling streets equally changes
loss emphasis, not the conditional advantage/average-strategy targets at that set.
"""
import numpy as np
from open_spiel.python.pytorch.deep_cfr import ReservoirBuffer


class StreetReplay:
    def __init__(self, capacity):
        if capacity < 4: raise ValueError('Street replay needs capacity >= 4')
        self.capacity = np.array(capacity); self.buffers = [None] * 4

    def __len__(self): return sum(len(b) for b in self.buffers if b is not None)

    def append(self, data):
        street = int(np.asarray(data.info_state)[285:289].argmax())
        if self.buffers[street] is None:
            capacity = int(self.capacity) // 4 + int(street < int(self.capacity) % 4)
            self.buffers[street] = ReservoirBuffer.init(capacity, data)
        self.buffers[street].append(data)

    def sample(self, count):
        available = [b for b in self.buffers if b is not None and len(b)]
        collected = {}
        kind = type(available[0].experience)
        for i, buffer in enumerate(available):
            n = count // len(available) + int(i < count % len(available))
            indices = np.random.choice(len(buffer), size=n, replace=n > len(buffer))
            for name, array in buffer.experience._asdict().items():
                collected.setdefault(name, []).append(array[indices])
        permutation = np.random.permutation(count)
        return kind(**{name: np.concatenate(arrays)[permutation] for name, arrays in collected.items()})

    @property
    def experience(self):
        available = [b for b in self.buffers if b is not None and len(b)]
        kind = type(available[0].experience)
        return kind(**{name: np.concatenate([getattr(b.experience, name)[:len(b)] for b in available])
                       for name in available[0].experience._fields})
