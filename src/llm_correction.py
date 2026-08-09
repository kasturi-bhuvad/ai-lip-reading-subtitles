"""
llm_correction.py (Groq version - free tier, no credit card needed)

Post-processes noisy lip-reading model output using Groq's free LLM API. Uses a
strict, minimal-edit prompt with few-shot examples and temperature=0 so the model
corrects only what's actually wrong, rather than freely rewriting the sentence.
"""

import os
import re
from groq import Groq

MODEL = "llama-3.1-8b-instant"

GRID_GRAMMAR_HINT = """
GRID corpus sentences always follow this exact 6-word structure:
  <command> <color> <preposition> <letter> <digit> <adverb>

  command:      bin, lay, place, set
  color:        blue, green, red, white
  preposition:  at, by, in, with
  letter:       a-z (excluding w)
  digit:        zero-nine
  adverb:       again, now, please, soon
"""

FEWSHOT_EXAMPLES = """
Example 1:
Input: bin blue in f three soon
Output: bin blue in f three soon

Example 2:
Input: set white it n sit again
Output: set white at n six again

Example 3:
Input: place blue an z fouo now
Output: place blue at z four now
"""

_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY environment variable not set.")
        _client = Groq(api_key=api_key)
    return _client


def _extract_answer(raw_response: str, fallback: str) -> str:
    """
    Robustly pulls just the corrected sentence out of the model's response, even if
    it echoes extra formatting (labels, explanations, quotes) despite instructions.
    """
    text = raw_response.strip()

    # If the model prefixed with "Output:", take everything after the LAST occurrence
    # (in case it echoed the few-shot examples' "Output:" labels too).
    if "Output:" in text:
        text = text.split("Output:")[-1]

    # Take only the first line -- cuts off any trailing explanation in parentheses etc.
    text = text.splitlines()[0].strip()

    # Strip surrounding quotes and trailing punctuation/parenthetical remnants.
    text = text.strip('"').strip()
    text = re.sub(r"\s*\(.*$", "", text).strip()

    return text if text else fallback


def correct_prediction(raw_text: str) -> str:
    if not raw_text or not raw_text.strip():
        return raw_text

    client = _get_client()

    prompt = f"""You correct noisy lip-reading output using the SMALLEST possible number
of word edits.
{GRID_GRAMMAR_HINT}
Rules:
- If a word is already valid for its position, keep it EXACTLY as is.
- Only replace a word if it is not a valid word for its position.
- Never change word count, order, or add words.

{FEWSHOT_EXAMPLES}
Respond with ONLY the corrected sentence on a single line. No labels, no quotes,
no explanation, no "Output:" prefix, nothing else -- just the sentence itself.

Input: {raw_text}
Output:"""

    try:
        response = client.chat.completions.create(
            model=MODEL,
            max_tokens=30,
            temperature=0,
            stop=["\n", "Example", "Input:"],
            messages=[{"role": "user", "content": prompt}],
        )
        raw_response = response.choices[0].message.content
        corrected = _extract_answer(raw_response, raw_text)
        return corrected
    except Exception as e:
        print(f"[llm_correction] API call failed, falling back to raw text: {e}")
        return raw_text
