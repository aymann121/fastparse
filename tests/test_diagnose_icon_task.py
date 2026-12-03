import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "icon_captioner"))

from diagnose_icon_task import error_kind, has_words, summarize  # noqa: E402

LABEL_MAP = {"close": "close", "close window": "close", "search": "search", "menu": "menu", "settings": "settings",
             "gear": "settings", "foo": "other"}
LABELS = {"close", "search", "menu", "settings"}


def row(name, caption, typ="icon", texts=(), matched=True):
    r = {"screenshot": "web_a", "source": "web", "type": typ, "name": name, "matched": matched,
         "inside_texts": list(texts)}
    if matched:
        label = LABEL_MAP.get(caption, caption)
        r["variants"] = {"v": {"caption": caption, "label": label, "correct": label == name}}
    return r


def test_has_words():
    assert has_words("close window", "close") and has_words("a b c", "b c")
    assert not has_words("closed", "close") and not has_words("a", "")


def test_error_kinds():
    assert error_kind(row("close window", "close"), "v", LABEL_MAP) == "same_label_both_mapped"
    assert error_kind(row("search", "a magnifying glass search icon"), "v", LABEL_MAP) == "word_overlap"
    assert error_kind(row("home page", "gear", texts=["Home", "page"]), "v", LABEL_MAP) == "true_name_is_visible_text"
    assert error_kind(row("go to the shop", "gear", typ="link"), "v", LABEL_MAP) == "true_name_is_visible_text"
    assert error_kind(row("thunderbird", "gear"), "v", LABEL_MAP) == "true_name_unmappable"
    assert error_kind(row("thunderbird", "foo"), "v", LABEL_MAP) == "both_other"
    assert error_kind(row("menu", "foo"), "v", LABEL_MAP) == "predicted_other"
    assert error_kind(row("menu", "gear"), "v", LABEL_MAP) == "wrong_label"


def test_summarize_counts():
    rows = [row("close", "close"), row("close window", "close"), row("foo", "foo"), row("menu", "gear", typ="button"),
            row("index", None, typ="link", matched=False) | {"text": "Index", "text_iou": 0.8},
            row("x", None, matched=False)]
    s = summarize(rows, LABELS, LABEL_MAP)
    assert s["labeled"] == 6 and s["matched"] == 4
    assert s["a_boxes"]["all"] == {"captioned": 4, "text_only": 1, "none": 1}
    assert s["b_names"]["all"] == {"in_list": 2, "via_label_map": 1, "key_to_other": 1}
    v = s["variants"]["v"]
    assert v["c_shared"]["all"] == {"correct": 1, "wrong": 3}
    assert v["c_both_sides"]["all"] == {"same_label": 2, "other_other": 1, "wrong_label": 1}
    assert v["error_kinds"]["all"] == {"same_label_both_mapped": 1, "word_overlap": 1, "wrong_label": 1}
    assert s["e_ceiling"] == {"matched": 4, "shared_label_list_only": 2, "shared_free_text": 2, "both_sides": 3,
                              "any_variant_correct": 1}
    assert s["f_text"]["text_only"]["all"] == {"text_equals_name": 1}
