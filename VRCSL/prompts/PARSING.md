# Rationale generation and parsing rules

## Generator

| Setting | Value |
|---|---|
| Model | `meta-llama/Llama-3.2-11B-Vision-Instruct` (fixed weights, no fine-tuning) |
| Decoding | greedy (`do_sample=False`) |
| Precision | bfloat16 (A100/H100) or float16 (V100) |
| Max new tokens | 160 |
| Image size | long side resized to 560 px |
| Post text | truncated to 1,000 characters |
| Prompt | [`rationale_prompt_v2.txt`](rationale_prompt_v2.txt); `{text}` is replaced by the post text, and the image is passed as the single image input |

The exact settings of a run are written to `<out_dir>/generation_config.json`.

## Output format

The model is asked for one JSON object:

```json
{"attribution": "text|image|both",
 "rationale": "one sentence",
 "damage_concepts": ["...", "..."],
 "support_concepts": ["...", "..."]}
```

## Deterministic parsing (`scripts/generate_rationales.py: parse`)

1. **Extract the JSON.** Take the first `{ ... }` span in the output and parse it with `json.loads`. Success sets `parse_ok = true`.
2. **Attribution → (τ, ν).** Lower-case the `attribution` field and map it:

   | Value | τ | ν |
   |---|---|---|
   | `text`, `text-led` | +1 | 1 |
   | `image`, `image-led`, `visual` | −1 | 1 |
   | `both`, `balanced`, `joint`, `jointly` | 0 | 1 |
   | anything else, or missing | 0 | 0 |

   If JSON parsing fails, the parser falls back to the regular expression `attribution\W+(text|image|both|balanced|joint)`.
3. **Rationale.** Use the `rationale` field. If it is empty or JSON parsing failed, use the raw output.
4. **Concepts.**
   - Take at most 2 damage and 2 support phrases, lower-cased and stripped.
   - A phrase in {`""`, `none`, `n/a`, `na`, `null`, `nothing`, `no`, `-`} becomes an empty slot (`n_k = 1`).
   - Missing slots are padded as empty.
   - Slots 1–2 form the damage group D and slots 3–4 the support group S.

