from tutor_agent.rag.documents import chunk_sections, content_hash, extract_sections
from tutor_agent.rag.tags import (
    KnowledgeTags,
    format_source_label,
    infer_document_tags,
    infer_query_filters,
)


def test_text_document_is_extracted_and_chunked(tmp_path):
    source = tmp_path / "grammar.md"
    source.write_text("Title\n\n" + "Japanese grammar sentence. " * 100, encoding="utf-8")

    sections = extract_sections(source)
    chunks = chunk_sections(sections, chunk_size=180, overlap=30)

    assert len(sections) == 1
    assert len(chunks) > 1
    assert chunks[0].location == "Text"
    assert content_hash(sections) == content_hash(sections)



def test_document_tags_are_inferred_and_manual_tags_override_auto_values(tmp_path):
    source = tmp_path / "\u65e5\u8bed_N5_\u7b2c1\u8bfe_\u8bed\u6cd5.txt"
    tags = infer_document_tags(
        path=source,
        text=(
            "\u7b2c1\u8bfe \u65e5\u8bed\u8bed\u6cd5 "
            "\u301c\u3066\u3044\u308b\u306e\u4f7f\u3044\u65b9"
        ),
    )
    override = KnowledgeTags(
        level="N4",
        lesson="\u7b2c 8 \u8bfe",
        topics=["\u301c\u3066\u3044\u308b"],
    )
    merged = tags.merge_override(override)

    assert tags.language == "ja"
    assert tags.content_type == "grammar"
    assert tags.lesson == "\u7b2c 1 \u8bfe"
    assert merged.level == "N4"
    assert merged.lesson == "\u7b2c 8 \u8bfe"
    assert merged.topics == ["\u301c\u3066\u3044\u308b"]


def test_query_filters_detect_language_level_lesson_and_content_type():
    filters = infer_query_filters("\u65e5\u8bed N5 \u7b2c1\u8bfe \u8bed\u6cd5")

    assert filters == {
        "language": "ja",
        "level": "N5",
        "lesson": "\u7b2c 1 \u8bfe",
        "content_type": "grammar",
    }


def test_source_label_includes_structured_lesson_when_available():
    label = format_source_label(
        "\u65e5\u8bed\u6559\u6750.pdf",
        "Page 42",
        {"lesson": "\u7b2c 6 \u8bfe", "level": "N5"},
    )

    assert "\u7b2c 6 \u8bfe" in label
    assert "Page 42" in label
