"""A public reversible batched XOR lookup for the band-grid audit.

Each gate is (target, *positive_controls) with at most two controls.
Registers are little-endian. The gate list depends only on capacities.
The data simulator can pack independent computational-basis tests into
bits of Python integers. There is no indexed quantum read in the circuit.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Record:
    key: tuple
    data: tuple
    inactive: int
    query: int

    @property
    def sort_key(self):
        # At one active address its unique table row precedes all queries.
        return (self.query,) + self.key + (self.inactive,)

    @property
    def wires(self):
        return self.sort_key + self.data


class Lookup:
    """T table rows and Q queries, with arbitrary XOR answer registers.

    Active table keys must be unique. Absent keys and inactive queries
    read zero. The other input words, including inactive payloads, can
    be arbitrary. Query tags and all internal work start and end at zero.
    """

    def __init__(self, table_size, queries, key_bits, value_bits, *, unsafe_alias=False):
        if min(table_size, queries) < 0 or min(key_bits, value_bits) < 1:
            raise ValueError("invalid dimensions")
        self.gates = []
        self.width = 0
        count = table_size + queries
        size = 1 << (max(1, count)-1).bit_length()
        rows = [Record(self._alloc(key_bits), self._alloc(value_bits),
                       *self._alloc(2)) for _ in range(size)]
        self.table = rows[:table_size]
        # The answer words must never enter the sorting network. At copy
        # time the old physical query slots may contain sorted table rows.
        # The unsafe option is only a negative control for the audit.
        self.queries = [Record(r.key, r.data if unsafe_alias else self._alloc(value_bits),
                               r.inactive, r.query) for r in rows[table_size:count]]
        # The only free input wires are these keys, flags and payloads.
        self.inputs = tuple(i for r in self.table+self.queries for i in r.wires if i != r.query)
        for r in self.queries:
            self._emit(r.query)
        for r in rows[count:]:
            self._emit(r.inactive)

        # Fixed bitonic sorting with a saved switch bit for every comparator.
        switches = []
        span = 2
        while span <= size:
            gap = span // 2
            while gap:
                for i in range(size):
                    j = i ^ gap
                    if i < j:
                        a, b = (rows[j], rows[i]) if i & span else (rows[i], rows[j])
                        flag = self._greater(a.sort_key, b.sort_key)
                        self._swap(flag, a.wires, b.wires)
                        switches.append((flag, i, j))
                gap //= 2
            span *= 2

        # Never overwrite a table word, a query address or the initial answer.
        # In sorted order, duplicate queries copy the preceding scan result.
        values = []
        for i, r in enumerate(rows):
            dest = self._alloc(value_bits)
            live, = self._alloc(1)
            self._emit(r.query)
            self._emit(r.inactive)
            self._emit(live, r.query, r.inactive)
            self._emit(r.inactive)
            self._emit(r.query)
            for x, y in zip(r.data, dest):
                self._emit(y, live, x)
            if i:
                equal = self._equal(r.key+(r.inactive,), rows[i-1].key+(rows[i-1].inactive,))
                carry, = self._alloc(1)
                self._emit(carry, equal, r.query)
                for x, y in zip(values[-1], dest):
                    self._emit(y, carry, x)
            values.append(dest)

        # Move payloads back by the retained comparator bits. Copy at fixed
        # output locations, then reverse the *whole* forward computation.
        for flag, i, j in reversed(switches):
            self._swap(flag, values[i], values[j])
        forward = len(self.gates)
        for i, r in enumerate(self.queries, table_size):
            for src, dst in zip(values[i], r.data):
                self._emit(dst, src)
        self.gates.extend(reversed(self.gates[:forward]))

    def _alloc(self, n):
        lo = self.width
        self.width += n
        return tuple(range(lo, self.width))

    def _emit(self, target, *controls):
        self.gates.append((target,)+controls)

    def _swap(self, flag, a, b):
        for x, y in zip(a, b):
            self._emit(y, x)
            self._emit(x, flag, y)
            self._emit(y, x)

    def _greater(self, a, b):
        # Carry of a + complement(b) with zero incoming carry means a>b.
        # A majority bit is the XOR of its three pair products.
        bit, = self._alloc(1)
        for x, y in zip(a, b):
            new, = self._alloc(1)
            self._emit(y)
            self._emit(new, x, y)
            self._emit(new, x, bit)
            self._emit(new, y, bit)
            self._emit(y)
            bit = new
        return bit

    def _equal(self, a, b):
        bit, = self._alloc(1)
        self._emit(bit)
        for x, y in zip(a, b):
            eq, new = self._alloc(2)
            self._emit(eq)
            self._emit(eq, x)
            self._emit(eq, y)
            self._emit(new, bit, eq)
            bit = new
        return bit

    def simulate(self, words, mask=1):
        """Each bit lane runs the literal X, CNOT, Toffoli gate sequence."""
        values = list(words)
        if len(values) != self.width:
            raise ValueError("wrong number of wires")
        for dst, *controls in self.gates:
            toggle = mask
            for i in controls:
                toggle &= values[i]
            values[dst] ^= toggle
        return values
