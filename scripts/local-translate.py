#!/usr/bin/env python3
"""Translates changed documentation sections locally, with no external service or credentials.

Backends (all free, no login, run on the self-hosted ARM64 server):
  pt-br, es : NLLB-200 distilled 600M int8 via CTranslate2  (~3 s/sentence, ~1 GB RAM)
  zh-cn     : Qwen3 1.7B Q4 via local Ollama HTTP API       (~40 s/sentence, follows technical rules)

Code spans, commands, flags, paths, file names and identifiers are shielded with placeholders before
translation and restored afterwards; a line whose backtick balance changes is left in English.
Translations are cached by SHA-256 of the source paragraph in ~/.local/telvax-translate/cache/.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

BASE = Path(os.environ.get("TELVAX_TRANSLATE_HOME", "/home/ubuntu/.local/telvax-translate"))
NLLB = BASE / "nllb-600m"
CACHE = BASE / "cache"
OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11435")
TARGET = {"pt-br": "por_Latn", "es": "spa_Latn", "zh-cn": "zho_Hans"}
LANG_NAME = {"pt-br": "Brazilian Portuguese", "es": "Spanish", "zh-cn": "Simplified Chinese"}

TOKEN = re.compile(
    r"(?P<code>`[^`]+`)"
    r"|(?P<env>\bTELVAX_[A-Z0-9_]+\b|\bTVPM_[A-Z0-9_]+\b)"
    r"|(?P<path>~/\S+)"
    r"|(?P<file>\b[\w.-]+\.(?:tvx|deb|rpm|pkg\.tar\.zst|toml|json|yaml|sh|ps1|md|zip|tar\.gz)\b|\bPKGBUILD\b)"
    r"|(?P<flag>--[a-z][a-z0-9-]*)"
    r"|(?P<ident>\btelvaxup\b|\btelvax\b|\btvpm\b|\bLLVM\b|\bCUDA\b|\bONNX\b|\bARROW\b|\bPATH\b"
    r"|\bSHA-256\b|\bx86_64\b|\barm64\b|\baarch64\b|\bx86-64\b|\[OK\]|\[WARN\]|@endpoint)"
)

GLOSSARY = {
    "pt-br": [
        (r"\bbolas de alquitr[áa]n\b|\bbolas de tarball\b", "arquivos compactados"),
        (r"\bgerente de pacotes\b", "gerenciador de pacotes"),
    ],
    "es": [
        (r"\bbolas de alquitr[áa]n\b|\bbolas de tarball\b|\btarballes\b", "archivos comprimidos"),
        (r"\badministrador de paquetes\b", "gestor de paquetes"),
    ],
    "zh-cn": [],
}

RULES = (
    "Rules: keep product names (Telvax, telvax, tvpm, telvaxup), identifiers, flags, environment variables, "
    "file names and extensions, paths, code in backticks, and literal status words in backticks unchanged. "
    "'release' means a software version, 'tarball' means a compressed archive, 'tensor' means a "
    "multidimensional array, 'backend' means a compiler/runtime backend. Do not translate these into "
    "unrelated words."
)


def shield(text):
    """Replaces technical tokens with ASCII placeholders that survive both backends."""
    saved = []

    def sub(m):
        saved.append(m.group(0))
        return f"ZTVX{len(saved) - 1}Z"

    return TOKEN.sub(sub, text), saved


def restore(text, saved):
    for i, original in enumerate(saved):
        text = text.replace(f"ZTVX{i}Z", original)
    for pattern, repl in GLOSSARY.get(current_lang, []):
        text = re.sub(pattern, repl, text, flags=re.IGNORECASE)
    # A translation must not break inline code formatting.
    if text.count("`") != sum(s.count("`") for s in saved):
        raise ValueError("unbalanced backticks")
    return text


def load_cache(lang):
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{lang}.json"
    if p.is_file():
        try:
            return json.loads(p.read_text())
        except Exception:
            pass
    return {}


def save_cache(lang, cache):
    (CACHE / f"{lang}.json").write_text(json.dumps(cache, ensure_ascii=False))


class NllbBackend:
    def __init__(self):
        import ctranslate2
        import sentencepiece as spm

        self.tr = ctranslate2.Translator(str(NLLB), device="cpu", compute_type="int8", intra_threads=2)
        self.sp = spm.SentencePieceProcessor(model_file=str(NLLB / "sentencepiece.bpe.model"))

    def translate(self, sentences, lang):
        code = TARGET[lang]
        toks = [["eng_Latn"] + self.sp.encode(s, out_type=str) + ["</s>"] for s in sentences]
        out = self.tr.translate_batch(
            toks,
            beam_size=1,
            target_prefix=[[code]] * len(sentences),
            batch_type="tokens",
            max_batch_size=512,
        )
        result = []
        for h in out:
            pieces = [t for t in h.hypotheses[0] if t not in ("</s>", "<pad>", "<unk>", code)]
            result.append(self.sp.decode(pieces))
        return result


class QwenBackend:
    def translate(self, lines, lang):
        prompt = (
            f"Translate the following {len(lines)} numbered lines of technical documentation into {LANG_NAME[lang]}.\n"
            f"{RULES}\n"
            f"Output exactly {len(lines)} lines in the same order, without numbering or explanations.\n\n"
            + "\n".join(f"{i + 1}. {line}" for i, line in enumerate(lines))
        )
        body = {
            "model": "qwen3:1.7b",
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "num_ctx": 4096},
        }
        req = urllib.request.Request(
            OLLAMA + "/api/generate",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=3600) as r:
            text = json.loads(r.read())["response"].strip()
        out = [re.sub(r"^\s*\d+[.)]\s*", "", l).strip() for l in text.splitlines() if l.strip()]
        if len(out) != len(lines):
            raise ValueError(f"line count mismatch: expected {len(lines)}, got {len(out)}")
        return out


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z`Z])", text.strip())
    return [p for p in parts if p] or [text]


def translate_section(section, lang, backend, cache):
    """Translates prose blocks of one section, leaving code fences, tables, headings and links alone."""
    blocks = re.split(r"(\n\s*\n)", section)
    out = []
    in_fence = False
    for block in blocks:
        if not block.strip() and not block:
            out.append(block)
            continue
        if re.fullmatch(r"\s*\n\s*", block):
            out.append(block)
            continue
        stripped = block.lstrip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            out.append(block)
            continue
        if in_fence or stripped.startswith(("#", "|", ">", "<!--", "- [")):
            out.append(block)
            continue
        if TOKEN.sub("", block).strip() in ("", ".", ",", ":"):
            out.append(block)
            continue
        # Single line that is a standalone link or command needs no translation.
        if "\n" not in block and TOKEN.sub("", block).strip().startswith(("http", "/", "~", "ZTVX")):
            out.append(block)
            continue
        paragraph = " ".join(block.split())
        key = hashlib.sha256((f"{lang}|{type(backend).__name__}\n{paragraph}").encode()).hexdigest()
        if key in cache:
            translated = cache[key]
        else:
            shielded, saved = shield(paragraph)
            if isinstance(backend, QwenBackend):
                translated = backend.translate([shielded], lang)[0]
            else:
                translated = " ".join(backend.translate(split_sentences(shielded), lang))
            translated = restore(" ".join(translated.split()), saved)
            cache[key] = translated
        out.append(translated)
    return "".join(out)


current_lang = "pt-br"


def main():
    global current_lang
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=sorted(TARGET), required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", choices=["auto", "nllb", "qwen"], default="auto")
    args = ap.parse_args()
    current_lang = args.lang

    data = json.loads(Path(args.input).read_text())
    sections = data["sections"]
    cache = load_cache(args.lang)
    backend = None
    if any(s for s in sections):
        if args.model == "qwen" or (args.model == "auto" and args.lang == "zh-cn"):
            backend = QwenBackend()
            model = "qwen3:1.7b"
        else:
            backend = NllbBackend()
            model = "nllb-200-distilled-600M-int8"

    t0 = time.monotonic()
    translated = []
    failures = 0
    for section in sections:
        if not section.strip():
            translated.append(section)
            continue
        try:
            translated.append(translate_section(section, args.lang, backend, cache))
        except Exception as e:
            failures += 1
            print(f"[local-translate] section failed, keeping English: {e}", file=sys.stderr)
            translated.append(section)
    save_cache(args.lang, cache)
    Path(args.output).write_text(
        json.dumps({"translations": translated, "model": model if backend else "none", "failures": failures, "elapsed_s": round(time.monotonic() - t0, 2)}, ensure_ascii=False)
    )
    print(f"[local-translate] {args.lang}: {len(sections)} sections, {failures} failed, {time.monotonic() - t0:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
