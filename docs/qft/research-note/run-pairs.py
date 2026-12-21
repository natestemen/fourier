"""Draw the partial matching in the note. Regenerate with Python and ReportLab."""
from pathlib import Path

from reportlab import rl_config
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas


def draw(path):
    # Zero-based (image, position) pairs. Each occupied run pair has one edge.
    edges = [(0, 3), (2, 13), (4, 6), (7, 9), (8, 12), (10, 1), (13, 5), (15, 10)]
    runs = [(i // 4, j // 4) for i, j in edges]
    assert len(set(runs)) == len(edges)
    assert all(len(set(axis)) == len(edges) for axis in zip(*edges))

    ink, line = HexColor("#15334A"), HexColor("#ADC5CE")
    teal, pale = HexColor("#00756B"), HexColor("#D9F2EC")
    rl_config.useA85 = False  # Keep the vector artwork in a binary compressed stream.
    canvas = Canvas(str(path), pagesize=(226, 98), invariant=True, initialFontName="Helvetica")
    canvas.setTitle("A partial matching grouped into runs of four")
    canvas.setAuthor("")
    for left, count, points in [(1, 16, edges), (129, 4, runs)]:
        step = 96 / count
        canvas.setFillColor(pale)
        canvas.rect(left + 48, 49, 24, 24, stroke=0, fill=1)
        for i in range(count + 1):
            major = (i * step) % 24 == 0
            canvas.setStrokeColor(ink if major else line)
            canvas.setLineWidth(0.75 if major else 0.36)
            canvas.line(left + i * step, 1, left + i * step, 97)
            canvas.line(left, 1 + i * step, left + 96, 1 + i * step)
        canvas.setStrokeColor(teal)
        canvas.setLineWidth(1.4)
        canvas.rect(left + 48, 49, 24, 24, stroke=1, fill=0)
        for i, j in points:
            highlight = i * step // 24 == 1 and j * step // 24 == 2
            canvas.setFillColor(teal if highlight else ink)
            canvas.circle(left + (j + 0.5) * step, 97 - (i + 0.5) * step,
                          2.2 if count == 16 else 4.1, stroke=0, fill=1)
    canvas.setStrokeColor(teal)
    canvas.setLineWidth(1.35)
    canvas.line(103, 49, 122, 49)
    canvas.line(117, 54, 122, 49)
    canvas.line(117, 44, 122, 49)
    canvas.save()


if __name__ == "__main__":
    draw(Path(__file__).with_suffix(".pdf"))
