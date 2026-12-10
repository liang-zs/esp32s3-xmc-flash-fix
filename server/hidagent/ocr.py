"""Text on the current frame from Apple's Vision framework, on this Mac: no model call, no cost.

Used before the model to find a thing named by its visible text (tapon, press). It answers only when the
text shows exactly once; anything else (not found, several matches, no Vision here) is left to the model,
whose exact-text rule (Notes is not rednote) stays the stricter check.
"""

import logging
import re
import unicodedata

log = logging.getLogger(__name__)

try:  # macOS only (pyobjc-framework-Vision, the "ocr" extra)
    import Foundation
    import Vision
except ImportError:  # pragma: no cover - other systems, or the extra not installed
    Vision = None

LANGUAGES = ["en-US", "ja-JP", "zh-Hans"]
MIN_CONFIDENCE = 0.5
# words that describe a thing rather than being its label: "the General row", "Notes app icon at lower right"
_TAIL = re.compile(r"\s+(?:(?:at|in|on|near|under|above|below|next to|to the)\b.*"
                   r"|(?:app\s+)?(?:icon|button|row|tab|key|link|label|cell|item|option|entry|result|text)s?\b.*)$",
                   re.IGNORECASE)
_HEAD = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)
# a place in the description ("Notes app icon under Siri Suggestions") picks one of several same-named things,
# which a text match cannot honour: on 2026-11-19..12-10 it found the Top Hit instead, 8 times out of 8
_PLACE = re.compile(r"\b(?:at|in|on|near|under|above|below|beside|next to|left|right|top|bottom|first|second|last)\b",
                    re.IGNORECASE)
ICON_LIFT = 51  # 0-1000: an app's name sits this far below its icon (median of 49 recorded taps, 41-61)


def available() -> bool:
    return Vision is not None


def read(jpeg: bytes) -> list[tuple[str, float, float, float]]:
    """(text, x, y, confidence) for each line of text, x/y its centre as screen fractions from the top left."""
    if Vision is None or not jpeg:
        return []
    data = Foundation.NSData.dataWithBytes_length_(jpeg, len(jpeg))
    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setRecognitionLanguages_(LANGUAGES)
    request.setUsesLanguageCorrection_(False)  # labels are names, not prose: "AC" must stay "AC"
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
    ok, error = handler.performRequests_error_([request], None)
    if not ok:
        log.warning("ocr failed: %s", error)
        return []
    lines = []
    for obs in request.results() or []:
        cand = obs.topCandidates_(1)
        if not cand:
            continue
        box = obs.boundingBox()  # normalised, origin bottom left
        x = box.origin.x + box.size.width / 2
        y = 1 - (box.origin.y + box.size.height / 2)
        lines.append((str(cand[0].string()), x, y, float(cand[0].confidence())))
    return lines


def _norm(s: str) -> str:
    # case kept: on 2026-11-20 "Settings app" (the Top Hit) would have matched a "settings app" web suggestion
    return " ".join(unicodedata.normalize("NFKC", s).split())


def label(what: str) -> str:
    """The visible text a description names: a quoted part, else the description without its trailing words.
    "the 'General' row" -> General, "メルカリ app icon at lower right" -> メルカリ, "Wi-Fi" -> Wi-Fi."""
    quoted = re.findall(r"[\"'“‘「](.+?)[\"'”’」]", what)
    if quoted:
        return quoted[0].strip()
    return _HEAD.sub("", _TAIL.sub("", what.strip())).strip(" .")


def target(lines: list[tuple[str, float, float, float]], what: str) -> tuple[int, int] | None:
    """Where to tap for a tapon description, or None to ask the model: no place words, one exact text match;
    an app icon is tapped on the icon, above its name."""
    if _PLACE.search(what):
        return None
    spot = find(lines, label(what))
    if spot and re.search(r"\bicon\b", what, re.IGNORECASE):
        spot = (spot[0], max(spot[1] - ICON_LIFT, 0))
    return spot


KEY_TOP = 0.38  # keypads and keyboards sit below this; a calculator's display above it can show the same digit


def find(lines: list[tuple[str, float, float, float]], text: str, key: bool = False) -> tuple[int, int] | None:
    """Centre (0-1000) of the one line that reads exactly `text`; None when there is none or more than one.
    key: only text in the lower part of the screen counts (2026-12-10: '3' was found in the calculator's display,
    the key itself was not read)."""
    want = _norm(text)
    if not want:
        return None
    hits = [(x, y) for t, x, y, c in lines
            if c >= MIN_CONFIDENCE and _norm(t) == want and (not key or y >= KEY_TOP)]
    if len(hits) != 1:
        return None
    x, y = hits[0]
    return round(x * 1000), round(y * 1000)
