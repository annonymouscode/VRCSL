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

## Statistics (CrisisMMD, 7,265 posts)

| Statistic | Value |
|---|---|
| JSON parse failures | 2.5% |
| No explicit attribution (ν = 0) | 0.6% |
| Attribution text / image / both | 64.0% / 17.8% / 17.5% |
| Empty damage / support slots | 47.6% / 71.8% |

## Note on prompt design

An earlier prompt (v1) gave example phrases ("collapsed building", "flooded road", "rescue team", "donation drive"). The model copied them in roughly half of all outputs, and labelled 89% of posts as "both". The v2 prompt contains no example phrases, explicitly forbids copying from the instructions, and allows "both" only when each modality conveys the information on its own. Check concept-frequency statistics after generation (`scripts/analyze_rationales.py`) to catch template copying.
