"""Additional unrounded reference rows. Run inside the pinned RRZ v1 environment."""
import csv
from importlib.metadata import version
import sys

from snqft import costs


def main():
    if version("snqft-resources") != "1.0.0" or version("qualtran") != "0.7.0":
        raise RuntimeError("use the published RRZ v1.0.0 environment")
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(("n", "rrz_class", "rrz_qubits", "fixed_rotations"))
    for n in (100, 500, 1000, 2000, 4000, 5000, 6000, 7500, 8191, 8192,
              8500, 9000, 9500, 9800, 9999, 10000):
        result = costs.estimate(n, 1e-3)
        output.writerow((n, result["toffoli_class"], result["qubits"], result["fixed_rotations"]))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
