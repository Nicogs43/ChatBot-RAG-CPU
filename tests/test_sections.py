from langchain_core.documents import Document

from sections import annotate_chunks

# Fragments of the real PDF text: "�" stands for the dashes and degree signs lost in extraction.
SECTOR_10_HEADER = "Sector 10. Italy�West Coast�Ruisseau Saint-Lo uis to Promontorio di Piombino    243\nPub. 131"
GIGLIO_TITLE = "10.57 Isola del Giglio (42�21'N., 10�55'E.) lies 8 miles SE of Isola di Montecristo.\n"
GIGLIO_MARINA = "Giglio Marina (42�22'N., 10�55'E.), a village, is situated on the E side of the island."
FENAIO = "10.57Punta del Fenaio is the NW extremity of the island. A light is shown from a structure."


def chunk(text, page=43):
    return Document(page_content=text, metadata={"source": "ports.pdf", "page": page})


def test_continuation_paragraph_inherits_the_title():
    first, second = annotate_chunks([chunk(GIGLIO_TITLE + GIGLIO_MARINA), chunk(FENAIO)])
    assert first.metadata["section"] == "10.57"
    assert second.metadata["section"] == "10.57"
    assert second.metadata["place"] == "Isola del Giglio"
    assert second.page_content.startswith("[Isola del Giglio — 10.57")
    assert second.page_content.endswith(FENAIO)


def test_chunk_without_paragraph_number_inherits_from_previous():
    _, second = annotate_chunks([chunk(GIGLIO_TITLE), chunk("Anchorage can be taken off the village in 20m.")])
    assert second.metadata["section"] == "10.57"
    assert second.metadata["place"] == "Isola del Giglio"


def test_sector_comes_from_the_page_header():
    (annotated,) = annotate_chunks([chunk(SECTOR_10_HEADER + "10.31Anchorage.� Anchorage can be taken.")])
    assert annotated.metadata["section"] == "10.31"
    assert annotated.metadata["sector"].startswith("Sector 10. Italy—West Coast")
    assert not annotated.metadata["sector"].endswith("243")


def test_sector_is_known_for_chunks_before_its_page_header():
    title, later = annotate_chunks([chunk(GIGLIO_TITLE), chunk(SECTOR_10_HEADER, page=44)])
    assert title.metadata["sector"].startswith("Sector 10.")


def test_first_chunk_before_any_section_has_no_header():
    text = "221\nPub. 131SECTOR 10 \nITALY�WEST COAST"
    (annotated,) = annotate_chunks([chunk(text, page=0)])
    assert annotated.page_content == text
    assert annotated.metadata["section"] is None
    assert annotated.metadata["place"] is None


def test_place_is_taken_from_titles_without_coordinates():
    titles = {
        "10.4 The port of San Remo lies 2.5 miles ENE of Capo Nero.": "San Remo",
        "10.17 Genova, the principal commercial port of Italy, lies at the head.": "Genova",
        "10.10 Porto di Alassio  (Luca Ferrari) (44�00'N., 8�10'E.), a small port.": "Porto di Alassio",
    }
    for text, place in titles.items():
        (annotated,) = annotate_chunks([chunk(text)])
        assert annotated.metadata["place"] == place, text


def test_topic_titles_are_not_places():
    (annotated,) = annotate_chunks([chunk("10.1 Winds�Weather.� In the Ligurian Sea the wind is NW.")])
    assert annotated.metadata["section"] == "10.1"
    assert annotated.metadata["place"] is None


def test_numbers_in_the_text_are_not_sections():
    first, second = annotate_chunks([chunk(GIGLIO_TITLE), chunk("depths of\n10.5 m alongside the quay.")])
    assert second.metadata["section"] == "10.57"


def test_source_and_page_are_kept():
    (annotated,) = annotate_chunks([chunk(GIGLIO_TITLE, page=43)])
    assert annotated.metadata["source"] == "ports.pdf"
    assert annotated.metadata["page"] == 43
