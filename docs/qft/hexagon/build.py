"""Build the Hexagon PDF and one-file source archive with pdfLaTeX."""

from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parents[2] / "output" / "pdf" / "young-qft-hexagon"


def main():
    def section(match):
        return (HERE / (match[1] + ".tex")).read_text(encoding="utf-8").rstrip()

    source = (HERE / "main.tex").read_text(encoding="utf-8")
    source = re.sub(r"^\\input\{([\w-]+)\}$", section, source, flags=re.MULTILINE)
    with TemporaryDirectory() as directory:
        work = Path(directory)
        tex = work / "main.tex"
        tex.write_text(source, encoding="utf-8")
        for _ in range(3):
            subprocess.run(
                ["pdflatex", "-no-shell-escape", "-halt-on-error",
                 "-interaction=nonstopmode", "-file-line-error", tex.name],
                cwd=work, check=True,
            )
        log = (work / "main.log").read_text(errors="replace")
        if "undefined references" in log or "undefined citations" in log:
            raise RuntimeError("Unresolved references in the manuscript")

        with ZipFile(work / "main.zip", "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr(tex.name, tex.read_bytes())
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        for ext in (".tex", ".pdf", ".zip"):
            shutil.copyfile(tex.with_suffix(ext), OUTPUT.with_suffix(ext))


if __name__ == "__main__":
    main()
