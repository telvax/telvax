"""The Python side of the translator benchmark (#408): the English sentences of a file translated to Spanish by the
repository's own code (services/translation_service.py), end to end. `python translate_python.py sentences.txt`,
with the repository's src/ in PYTHONPATH."""
import sys

from services.text_sanitizer import TextSanitizer
from services.translation_service import TranslationService

n = 0
for line in open(sys.argv[1]):
    text = TextSanitizer.sanitize_text(line)
    if text:
        TranslationService.translate_text(text, "English to Spanish")
        n += 1
print(f"{n} sentences translated")
