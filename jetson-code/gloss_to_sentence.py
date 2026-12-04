"""Turn a short list of recognised ASL glosses into one plain English sentence with a local Ollama model.

Standalone on purpose: it only needs Ollama running (default http://127.0.0.1:11434) and the Python
standard library, so it can be tried on a PC and then copied to the Jetson unchanged.

    python gloss_to_sentence.py water want          # one sentence
    python gloss_to_sentence.py --demo              # a set of examples with timings
    python gloss_to_sentence.py --model qwen2.5:1.5b doctor want

Safety: the model may only rephrase the glosses it is given. If Ollama is unreachable, slow or returns
something empty, the plain gloss text is returned instead, so a failure never invents a sentence.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import List, Sequence

DEFAULT_HOST = os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")

# Label -> words as a person would say them.
SPOKEN = {
    "cant": "can't",
    "dont_understand": "don't understand",
    "thank_you": "thank you",
    "i_me": "I / me",
}

SYSTEM_PROMPT = (
    "You help a deaf patient communicate. You receive a short list of words recognised from American Sign "
    "Language, in the order they were signed. Write ONE short, natural English sentence from the patient's "
    "point of view that says exactly what those words mean.\n"
    "Rules:\n"
    "- EVERY given word must appear in the sentence (as the word itself or its plain meaning). Never leave a "
    "word out, and keep the words in the order they were signed.\n"
    "- Use only the given words. Do not add symptoms, body parts, people, numbers, times or any other fact "
    "that is not in the list.\n"
    "- Keep it under 14 words. No quotes, no explanations, no extra lines.\n"
    "- If the words do not form a clear message, just write them in order separated by spaces."
)

FEW_SHOT = [
    (["water", "want"], "I want water."),
    (["doctor", "wait"], "I am waiting for the doctor."),
    (["head", "dizzy"], "My head is dizzy."),
    (["bathroom", "want"], "I want the bathroom."),
    (["cold", "cough"], "I am cold and I have a cough."),
    (["stomach", "vomit", "fever"], "My stomach, vomit, fever."),
    (["chest", "cough", "breathe"], "My chest, cough, breathe."),
]


def speak_word(label: str) -> str:
    return SPOKEN.get(label, label.replace("_", " "))


def plain_text(glosses: Sequence[str]) -> str:
    return " ".join(speak_word(g) for g in glosses)


def _messages(glosses: Sequence[str]) -> List[dict]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for words, sentence in FEW_SHOT:
        msgs.append({"role": "user", "content": plain_text(words)})
        msgs.append({"role": "assistant", "content": sentence})
    msgs.append({"role": "user", "content": plain_text(glosses)})
    return msgs


def _chat_request(
    messages: List[dict],
    *,
    model: str = DEFAULT_MODEL,
    host: str = DEFAULT_HOST,
    timeout: float = 20.0,
) -> dict | None:
    """Use the same model/context for preload and generation; retain failure status."""
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": "30m",  # keep the model loaded between calls
            "options": {
                "temperature": 0, "num_predict": 40,
                "num_ctx": int(os.environ.get("OLLAMA_NUM_CTX", "2048")),
            },
        }
    ).encode()
    request = urllib.request.Request(
        host.rstrip("/") + "/api/chat", data=body, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.load(response)
            if not isinstance(result, dict) or result.get("error"):
                raise ValueError(f"Invalid Ollama response: {result}")
    except urllib.error.HTTPError as error:
        # HTTPError is also a URLError. Read its response before the generic handler
        # so model-loading failures and other server errors retain their explanation.
        try:
            detail = error.read(4096).decode("utf-8", errors="replace")
            try:
                detail = json.loads(detail).get("error", detail)
            except (ValueError, AttributeError):
                pass
            detail = " ".join(str(detail).split())
        except (OSError, ValueError):
            detail = "(could not read error response)"
        finally:
            error.close()
        print(
            f"[gloss_to_sentence] Ollama HTTP {error.code} at {host}, model={model}: "
            f"{detail or error.reason}; using plain words.",
            file=sys.stderr,
        )
        return None
    except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError) as error:
        print(f"[gloss_to_sentence] Ollama unavailable ({error}); using plain words.", file=sys.stderr)
        return None
    return result


def preload_ollama(
    *, model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST, timeout: float = 20.0,
) -> bool:
    """An empty chat loads the model without asking it to generate a sentence."""
    result = _chat_request([], model=model, host=host, timeout=timeout)
    return result is not None and result.get("done") is True


def gloss_to_sentence(
    glosses: Sequence[str],
    *, model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST, timeout: float = 20.0,
) -> str:
    """Return a sentence for the glosses, or the plain gloss text if anything goes wrong."""
    glosses = [g for g in glosses if g and g != "_idle"]
    if not glosses:
        return ""
    fallback = plain_text(glosses)
    result = _chat_request(_messages(glosses), model=model, host=host, timeout=timeout)
    if result is None:
        return fallback
    try:
        text = result["message"]["content"].strip()
    except (KeyError, TypeError, AttributeError):
        print("[gloss_to_sentence] Invalid Ollama message; using plain words.", file=sys.stderr)
        return fallback
    if text:
        print("[gloss_to_sentence] Ollama generation completed")
    text = text.splitlines()[0].strip().strip('"') if text else ""
    return text or fallback


# None of these appear in FEW_SHOT, so they test the prompt and not memory.
DEMO = [
    ["doctor", "want"],
    ["bathroom"],
    ["cold", "chest", "cough"],
    ["hot", "head", "dizzy"],
    ["family", "wait"],
    ["thank_you", "doctor"],
    ["fever", "stomach", "vomit"],
    ["help", "dont_understand"],
    ["leg", "arm", "sick"],
    ["want", "water", "hot"],
]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("glosses", nargs="*", help="recognised words in the order signed")
    parser.add_argument("--demo", action="store_true", help="run a set of example sequences")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--host", default=DEFAULT_HOST)
    args = parser.parse_args(argv)

    sequences = DEMO if args.demo else [args.glosses]
    if not args.demo and not args.glosses:
        parser.error("give some words, or use --demo")
    for glosses in sequences:
        started = time.perf_counter()
        sentence = gloss_to_sentence(glosses, model=args.model, host=args.host)
        elapsed = time.perf_counter() - started
        print(f"{plain_text(glosses):32} -> {sentence}   ({elapsed:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
