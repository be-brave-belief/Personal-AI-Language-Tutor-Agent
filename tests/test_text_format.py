from tutor_agent.services.text_format import to_plain_text


def test_model_markdown_is_converted_to_feishu_plain_text():
    value = to_plain_text(
        "# \u8bed\u6cd5\u89e3\u91ca\n\n**\u91cd\u70b9**\uff1a`\u3066\u3044\u308b`\n"
        "- \u7b2c\u4e00\u70b9\n- [\u53c2\u8003\u8d44\u6599](https://example.com)"
    )

    assert "#" not in value
    assert "**" not in value
    assert "`" not in value
    assert "[" not in value
    assert "\u91cd\u70b9" in value
    assert "\u2022 \u7b2c\u4e00\u70b9" in value
    assert "\u53c2\u8003\u8d44\u6599\uff08https://example.com\uff09" in value
