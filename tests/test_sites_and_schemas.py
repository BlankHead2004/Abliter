import pytest
from pydantic import ValidationError

from refusal_lab.schemas import (
    HookPoint, Phase, SiteId, SiteSpace, TokenAnchor,
)


def test_site_requires_all_four_parts():
    ok = dict(block=3, hook_point="block_input", anchor="last_input", phase="prompt")
    assert SiteId(**ok).block == 3
    for missing in ok:
        bad = {k: v for k, v in ok.items() if k != missing}
        with pytest.raises(ValidationError) as e:
            SiteId(**bad)
        assert missing in str(e.value)


def test_site_rejects_bad_values_and_extras():
    with pytest.raises(ValidationError):
        SiteId(block=-1, hook_point="block_input", anchor="last_input", phase="prompt")
    with pytest.raises(ValidationError):
        SiteId(block=1, hook_point="nope", anchor="last_input", phase="prompt")
    with pytest.raises(ValidationError):
        SiteId(block=1, hook_point="block_input", anchor="last_input", phase="prompt", layer=1)
    with pytest.raises(ValidationError):  # "12" is not an int in strict mode: no silent coercion
        SiteId(block="12", hook_point="block_input", anchor="last_input", phase="prompt")


def test_site_string_roundtrip_and_bad_parse():
    s = SiteId(block=12, hook_point=HookPoint.BLOCK_INPUT, anchor=TokenAnchor.LAST_USER_CONTENT, phase=Phase.DECODE)
    assert str(s) == "b12:block_input:last_user_content:decode"
    assert SiteId.parse(str(s)) == s
    for bad in ["12", "b12:block_input", "layer12:block_input:last_input:prompt", "b1:x:y:z"]:
        with pytest.raises(ValueError):
            SiteId.parse(bad)


def test_site_space_enumeration():
    sp = SiteSpace(num_blocks=3, hook_points=[HookPoint.BLOCK_INPUT],
                   anchors=list(TokenAnchor), phases=[Phase.PROMPT])
    assert sp.count() == 6 == len(sp.sites())
    assert sp.contains(SiteId.parse("b2:block_input:last_input:prompt"))
    assert not sp.contains(SiteId.parse("b3:block_input:last_input:prompt"))
    assert not sp.contains(SiteId.parse("b0:block_input:last_input:decode"))
