"""Keep the QFT reading guide and its local references usable after moves."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "qft" / "README.md"


def local_targets(page):
    """Resolve inline Markdown links relative to the file containing them."""
    for link in re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8")):
        url = urlsplit(link)
        if url.path and not url.scheme and not url.netloc:
            yield (page.parent / unquote(url.path)).resolve()


def test_guide_indexes_each_qft_note():
    notes = set(GUIDE.parent.rglob("*.md")) - {GUIDE}
    missing = notes.difference(local_targets(GUIDE))
    assert not missing, sorted(path.relative_to(ROOT) for path in missing)


def test_research_links_resolve():
    pages = [ROOT / name for name in ("README.md", "RESULTS.md", "NEW_METHODS.md")]
    pages.append(ROOT / "lean" / "README.md")
    pages.extend((ROOT / "docs").rglob("*.md"))
    pages.extend((ROOT / "gi").rglob("*.md"))
    broken = [
        f"{page.relative_to(ROOT)} -> {target}"
        for page in pages
        for target in local_targets(page)
        if not target.exists()
    ]
    assert not broken, "\n".join(broken)
