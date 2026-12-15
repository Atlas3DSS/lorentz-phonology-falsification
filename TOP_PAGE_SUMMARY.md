# Articulatory Codebook Capacity Dilution: MVP

## Executive Summary

### Categories

- **Prior-Art:** Codex (`56`) & Gemini (`53`) agreed on `NARROW_NOVEL_INTERSECTION_ONLY` and `SCOOPED_DO_NOT_CLAIM_NOVEL` for speech prosody (Kharitonov; SPARC; MELLE; Onda 2026a/b).
- **Silicon Falsification:** Fusion failed (`FALSIFIED_OR_KILLED`: `KILL-1`, `KILL-2`; `global-multiplicity` exit `2`, `3/8` cells; `EXPLORATORY_CLUSTERED_UNITS`).

### Facts

- **WOLD (`K=64`):** On `1,600` lexemes (`800` FIT/`800` OOD, `6`-bit idx, `11.6013 B` pkt), `ARM_2` hit `0.7588` T2 vs BPE `0.4475` (`+31.13 pp`, `10/10`) and `ARM_3` `0.5775` (`-18.13 pp`, `10/10`; Task 4 C6, family Wilcoxon p = 9/512 (W = 4.5), global Holm–McNemar p = 0.1153 (non-passing)).
- **Frozen `Qwen3.5-4B` & `2D`:** `L19` hit `0.7912` (`4` `k<=8` PanPhon probes; Latin un-deconfounded), `80.0625 KiB` `L07->L15` pullback hit `r=+0.7049`, and `2D` maps lost `68.98%`–`91.10%` `Recall@10`.
- **Audio:** Five `22.05 kHz` WAVs pair Piper narration with FIT prototypes (Demos `1`–`2`), held-out R1 neighbors (Demo `3`), and `4`-level TD-PSOLA (Demo `4`).

### Candidate Universals

- `50/50` fusion (`K=64`) degrades unseen-family T2 (`-18.13 pp`; T1 `193/800->213/800`, `+2.50 pp`, `150` gains vs `130` losses across all `10` families, `6/10` improved, exact McNemar `p = 0.2561`, Holm `1.0` ns).
  - **Kill condition:** Falsified if a matched-control hybrid on new models/splits/seeds matches `ARM_2` (`0.7588`) on unseen-family T2 (recorded `193`/`213` fixed).

**Backing links:** [Paper](PAPER_UNIFIED_LINGUISTICS_MVP.md) | [Audio](audio_demos/index.html) | [Manifest](audio_demos/audio_demos_manifest.json) | [Codex](audits/novelty_audit_codex.json) | [Gemini](audits/novelty_audit_gemini.json)

## Layer 1: Figures and Venue

### Categories

- **Venue:** Unified Style Sheet (`95` refs), SIGMORPHON/ACL–EMNLP pending Euclidean PanPhon, non-Latin, and multi-model ablations.

### Facts

- **Visuals:** [Fig 3](figures/fig3_audio_demos_spectrograms_and_f0.png) & [Fig 4](figures/fig4_prosody_continuous_vs_staircase_f0.png): 300-DPI `pHYs`, zero textual metadata chunks.

**Backing links:** [Fig 1](figures/fig1_rosetta_arms_depth_resonance.png) | [Fig 2](figures/fig2_lorentz24d_vs_2d_distortion_pullback.png) | [Checksums](SHA256SUMS.txt)

## What We Cannot Say

Sealed runs cover bare written WOLD lexemes in one model with zero recorded speech or codecs. Curvature, script, random-block, multi-LLM, and proposed speech benchmarks remain required.

- `certifies_zero_unknowns: false`
