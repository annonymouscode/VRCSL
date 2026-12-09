# VRCSL: Contradiction-Aware Choquet–Symbolic Learning for Multimodal Crisis Informatics

Code for **"When Signals Disagree: Contradiction-Aware Choquet–Symbolic Learning for Interpretable Multimodal Crisis Informatics"** (ICASSP 2027 submission).

VRCSL classifies crisis-related social-media posts (text + image). It combines:

- **Choquet neural fusion:** a per-post Sugeno λ-measure over text, image and a VLM-generated rationale. λ is the closed-form root of the normalization condition, so μ(M) = 1 exactly.
- **A parameter-free fuzzy-symbolic stream:** eleven named predicates built from calibrated CLIP concept similarities, including the rationale–evidence disagreement κ and reliability ρ.
- **Predicate-gated coupling:** the symbolic truth values gate and shift the neural representation, and a soft predicate head is trained by distillation.




