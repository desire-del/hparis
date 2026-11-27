# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Guard-rail (rules, Art. 7): no pretrained model and no model API key in the code."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = re.compile(
    r"\b(transformers|sentence_transformers|huggingface_hub|openai|anthropic|"
    r"mistralai|from_pretrained|API_KEY|gensim\.downloader)\b"
)


def test_no_pretrained_models_or_api_keys():
    """Fails if a file under src/ or scripts/ mentions a forbidden resource."""
    offenders = [
        str(p.relative_to(ROOT))
        for d in ["src", "scripts"]
        for p in (ROOT / d).rglob("*.py")
        if FORBIDDEN.search(p.read_text(encoding="utf-8"))
    ]
    assert not offenders, f"Forbidden resources in: {offenders}"
