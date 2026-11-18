import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))



"""Tests for evidence_router. No models, no Qdrant.

The calibration cases use the real cross-encoder scores from 9 labelled runs
of one document (see CASES). They guard the thresholds: if someone changes a
default, these show which question flips.
"""
from evidence_router import (
    RouterSettings, covered_terms, question_terms, route_evidence, visual_hint,
)

S = RouterSettings()

LAMP = "XAXIS FWD AXIS SPEED MANUAL PEEL TEST X-AXIS SET POSITION(mm) ACTUAL WEIGHT(N)"
SCREEN12 = "Z-AXIS DN PEELTEST LAP N SHEAR X-AXIS SET POSITION(mm) GRAPH NEXT"
SCREEN8 = "X-AXIS FWD Z-AXIS UP PEEL TEST LAP N SHEAR X-AXIS SET"
IMG = lambda a, score, text="": {"document": "peel", "asset_id": a, "rerank_score": score, "ocr_text": text}

# (name, expected, text_best, text_texts, terms, visual, images)
CASES = [
    ("pass criteria", "text_only", 0.9794, ["pas criteria peel strength eva glas"],
     ["pas", "criteria", "peel", "strength", "eva", "glas"], False,
     [IMG("image5", 0.00108, "Cemented joint Top glass thickness"), IMG("image8", 0.00092, SCREEN8)]),
    ("force readings", "text_only", 0.0174, ["force recorded"],
     ["force", "reading", "recorded"], False,
     [IMG("image8", 0.00018, SCREEN8), IMG("image12", 0.00015, SCREEN12)]),
    ("safety shoes", "text_and_image", 0.0980, ["safety shoe"],
     ["say", "wearing", "safety", "shoe"], False,
     [IMG("image1", 0.0534, "General Safety Procedures Safety Shoes must be worn"),
      IMG("image3", 0.0000375, "Cemented joint")]),
    ("clamp positions", "image_only", 0.00448, ["clamp sample"],
     ["clamp", "position", "sample", "top", "left", "right", "bottom"], False,
     [IMG("image4", 0.3409, "left Top right Left top Right top Left bottom Right bottom Bottom left Top"),
      IMG("image12", 0.00053, SCREEN12)]),
    ("direction of peel", "image_only", 0.0136, ["peel"],
     ["direction", "peel", "release", "sheet"], False,
     [IMG("image3", 0.03536, "Cemented joint width under investigation Release sheet Encapsulant"),
      IMG("image8", 0.00341, SCREEN8)]),
    ("cemented joint", "image_only", 0.2289, ["lap shear sample"],
     ["cemented", "joint", "size", "lap", "shear", "sample"], False,
     [IMG("image5", 0.4002, "Cemented joint 12,5 + 0,25 Side view Top glass thickness"),
      IMG("image12", 0.1154, SCREEN12), IMG("image8", 0.0345, SCREEN8)]),
    ("tensile speed", "text_and_image", 0.9872, ["tensile speed peel test"],
     ["tensile", "speed", "peel", "test"], False,
     [IMG("image7", 0.5881, LAMP), IMG("image8", 0.4224, SCREEN8), IMG("image12", 0.0083, SCREEN12)]),
    ("lap shear buttons", "text_and_image", 0.6009, ["start lap shear test"],
     ["button", "start", "lap", "shear", "test"], True,
     [IMG("image8", 0.1978, SCREEN8 + " CYCLE START"), IMG("image12", 0.1468, SCREEN12),
      IMG("image4", 0.00049, "left Top right")]),
    ("warranty", "text_only", 0.0071, ["module"],
     ["warranty", "period", "module"], False,
     [IMG("image8", 0.00148, SCREEN8), IMG("image1", 0.00034, "Warning Symbols")]),
]


def test_calibration_cases():
    for name, expected, text_best, texts, terms, visual, images in CASES:
        got = route_evidence(
            text_best=text_best, text_texts=texts, images=images,
            terms=terms, visual=visual, settings=S,
        )["mode"]
        assert got == expected, f"{name}: expected {expected}, got {got}"


def test_only_the_best_neighbourhood_of_images_is_kept():
    name, _, text_best, texts, terms, visual, images = CASES[5]  # cemented joint
    r = route_evidence(text_best=text_best, text_texts=texts, images=images,
                       terms=terms, visual=visual, settings=S)
    assert [i["asset_id"] for i in r["relevant_images"]] == ["image5"]
    name, _, text_best, texts, terms, visual, images = CASES[7]  # buttons
    r = route_evidence(text_best=text_best, text_texts=texts, images=images,
                       terms=terms, visual=visual, settings=S)
    assert [i["asset_id"] for i in r["relevant_images"]] == ["image8", "image12"]


def test_no_scores_is_unknown_not_a_guess():
    r = route_evidence(text_best=None, text_texts=[], images=[IMG("a", None)],
                       terms=[], visual=False, settings=S)
    assert r["mode"] == "unknown"


def test_visual_hint_only_lowers_the_floor():
    low = [IMG("a", 0.015, "x")]
    assert route_evidence(text_best=0.9, text_texts=[], images=low, terms=[],
                          visual=False, settings=S)["mode"] == "text_only"
    assert route_evidence(text_best=0.9, text_texts=[], images=low, terms=[],
                          visual=True, settings=S)["mode"] == "text_and_image"
    tiny = [IMG("a", 0.001, "x")]
    assert route_evidence(text_best=0.9, text_texts=[], images=tiny, terms=[],
                          visual=True, settings=S)["mode"] == "text_only"


def test_helpers():
    assert covered_terms(["mitigat"], "Mitigation plan") == ["mitigat"]
    assert visual_hint("What does the diagram show?", ["diagram"]) is True
    assert visual_hint("What is the speed?", ["diagram"]) is False
    assert question_terms(["Cemented", "joints", "of"]) == ["cemented", "joint"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
