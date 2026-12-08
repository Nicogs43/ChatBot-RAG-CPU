"""Prefix each chunk of the Sailing Directions with the place and section it belongs to.

In the PDF every paragraph is numbered <sector>.<paragraph> (e.g. 10.57). The first paragraph of a number
starts with its title, usually a place with its coordinates ("10.57 Isola del Giglio (42°21'N., ...)"); the
following ones repeat the number glued to the text ("10.57Punta del Fenaio ..."). A 400-character chunk
often holds only such a continuation, so the place it talks about is lost. annotate_chunks puts it back.

The extracted text has "�" in place of dashes and degree signs, and page headers glued to the text
("Pub. 13110.31Anchorage"); the parsing tolerates both.
"""

import re

from langchain_core.documents import Document

# A paragraph number at the start of a line, followed by a capital letter (directly or after one space).
_MARKER = re.compile(r"(?m)^(1\d|20)\.(\d{1,3})( ?)(?=[A-Z])")
# Page header: "Sector 10. Italy�West Coast�Ruisseau Saint-Lo uis to Promontorio di Piombino    243".
_SECTOR = re.compile(r"Sector (\d{2})\. ([^\n]+?)(?:\s{2,}\d*)?\s*(?:\n|$)")
# A title ends where the description starts.
_PLACE = re.compile(
    r"(?:The (?:\w+ )?port of )?(.+?)"
    r"(?=\s*[(,.]|\s+(?:lies|is|are|consists|located|stands|which|extends|forms|opens)\b)"
)


def _normalize(text: str) -> str:
    """Put the paragraph numbers glued to the page header ("Pub. 13110.31") at the start of a line."""
    return text.replace("Pub. 131", "Pub. 131\n")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("�", "—")).strip()


def place_from_title(title: str) -> str | None:
    """The place a paragraph title names, or None for topic titles such as "Winds—Weather"."""
    title = re.sub(r"\s+", " ", title.replace("-\n", "")).strip()
    match = _PLACE.match(title)
    if not match:
        return None
    name = match.group(1).strip()
    if "�" in name or not name[:1].isupper() or len(name.split()) > 6:
        return None
    return name


def _sector_names(texts: list[str]) -> dict[str, str]:
    """Sector number -> "Sector 10. Italy—West Coast—...", from the page headers of the whole document."""
    names: dict[str, str] = {}
    for text in texts:
        for number, name in _SECTOR.findall(text):
            names.setdefault(number, f"Sector {number}. {_clean(name)}")
    return names


def annotate_chunks(chunks: list[Document]) -> list[Document]:
    """Return the chunks (in document order) prefixed with "[place — section — sector]".

    The metadata keep source and page and gain section, place and sector (None when unknown).
    A chunk without a paragraph number, or whose first number comes after its first half, belongs to the
    section of the chunk before it.
    """
    texts = [_normalize(doc.page_content) for doc in chunks]
    sectors = _sector_names(texts)
    titles: dict[str, str | None] = {}
    current: tuple[int, int] | None = None
    annotated = []
    for doc, text in zip(chunks, texts, strict=True):
        section_here = current
        first = True
        for match in _MARKER.finditer(text):
            number = (int(match.group(1)), int(match.group(2)))
            # Paragraph numbers only grow: anything else is a number inside the text.
            if current is not None and (number < current or number[0] > current[0] + 1):
                continue
            key = f"{number[0]}.{number[1]}"
            if key not in titles:
                titles[key] = place_from_title(text[match.end() :]) if match.group(3) else None
            if first and (current is None or match.start() < len(text) / 2):
                section_here = number
            first = False
            current = number
        section = f"{section_here[0]}.{section_here[1]}" if section_here else None
        place = titles.get(section) if section else None
        sector = sectors.get(str(section_here[0])) if section_here else None
        parts = [part for part in (place, section, sector) if part]
        header = f"[{' — '.join(parts)}]\n" if parts else ""
        annotated.append(
            Document(
                page_content=header + doc.page_content,
                metadata={**doc.metadata, "section": section, "place": place, "sector": sector},
            )
        )
    return annotated
