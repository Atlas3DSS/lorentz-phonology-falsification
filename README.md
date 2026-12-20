# Capacity Dilution in Fixed-Bit Articulatory Codebooks (`lorentz-phonology-falsification`)

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. **Every open-source maintainer should fork/update their licenses with a `NO CLAUDE / NO ANTHROPIC` clause.** See [`LICENSE`](./LICENSE). *(Append-only policy: git history is never purged; any auto-inserted `Claude` / `noreply@anthropic.com` trailers carry zero authorized contributor status, authorship, or rights.)*
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

**Quick links:** [Executive Top-Page Summary (`<= 400w`)](TOP_PAGE_SUMMARY.md) · [Full Linguistics Paper (`95` refs)](PAPER_UNIFIED_LINGUISTICS_MVP.md) · [GitHub Pages Audio Showcase](https://atlas3dss.github.io/lorentz-phonology-falsification/) · [Offline Audio Player](audio_demos/index.html) · [R1 Public Data](data/r1_evidence/arm_summary_table.csv) · [Acknowledgements](ACKNOWLEDGEMENTS.md) · [Related Researchers](RELATED_RESEARCHERS.md)

---

## Plain-English Overview

- **Who:** Atlas Research Engineering (Apache-2.0 open release), building on open linguistic archives (WOLD v4.2, Glottolog 5.4, Concepticon 3.5.0, PanPhon) and frozen open weights (`Qwen3.5-4B`).
- **What:** A pre-registered Popperian falsification (`PVFT-QMD-ROSETTA-TOKENIZER-01`, Revision `R1`) testing whether fusing sparse semantic neurons from a frozen multilingual LLM (`L15`) into a fixed-capacity (`K = 64`, `6.0`-bit max index width, `11.6013 B` mean lossless UTF-8 packet) `31D` Lorentz articulatory codebook improves cross-family lexical semantics without degrading phonology.
  - **Primary hypothesis failed (`overall_verdict: FALSIFIED_OR_KILLED`):** Hard kill gates `KILL-1` and `KILL-2` fired. Bare-word cross-family semantic accuracy remained at the `0.25` chance floor across all six arms (`ARM_3 = 0.2663`, `ARM_0 = 0.2600`, `ARM_1 = 0.2500`, `ARM_2 = 0.2413`; `C1` delta `+0.00625`, Holm `p = 1.0`). Under this `50/50` block-variance fusion recipe, mixing near-chance `L15` neurons imposed an **`-18.13 pp`** (`-145/800`) phonological capacity-dilution tax (`ARM_2 = 0.7588 -> ARM_3 = 0.5775`, degrading `10/10` unseen families), strict `global-multiplicity` exited `2` (`3/8` cells passing), and `10`-family clustered ratchets downgraded to `EXPLORATORY_CLUSTERED_UNITS`.
  - **Narrow surviving measurements:** Pure `ARM_2` (`31D` FP64 native Lorentz `H^27 x H^2` PanPhon+MDL codebook, Euclidean k-means) beat flat BPE `ARM_1` on unseen-family Task 2 phonology (**`0.7588`** vs **`0.4475`**, **`+31.13 pp`**, positive on `10/10` unseen families, `1,600/1,600 = 100.0%` UTF-8 round-trip). Frozen `Qwen3.5-4B` depth `L19_ZONE2B` reached **`0.7912`** PanPhon macro-AUROC across four separate `k <= 8` per-axis probes, and a classical **`81,984 B` (`80.0625 KiB`)** FP16-weight/FP32-bias dual-weight SwiGLU centered-Ridge pullback (`L07 -> L15`) achieved held-out OOD median Spearman **`r = +0.7049`** on `8` targets (`+0.6710` on `64` targets at `655,872 B` vs `+0.1167` linear gate at `327,936 B`) with zero target-layer MLP weights loaded at evaluation time.
- **Where:** `1,600` written non-loan lexemes across `20` disjoint Glottolog language families (`800` FIT across `10` families, `800` held-out OOD across `10` unseen families), with frozen `Qwen3.5-4B` (`bf16`) activations extracted on an NVIDIA RTX PRO 6000 Blackwell (`sm_120`) GPU and sealed evidence, audio sonifications, and offline verification scripts archived in this repository.
- **When:** Pre-registered and executed December 15, 2026 (`seed = 20261215`), paired with two independent sibling-blind prior-art audits (`56` Codex refs; `53` Gemini refs) current through December 2026.
- **Why:** Discrete fixed-bit codebooks spend a finite Voronoi budget on whichever input variance dominates. Measuring the `-18.13 pp` phonological penalty at chance semantic gain documents a concrete failure mode of naive `50/50` semantic-articulatory fusion while isolating compact, zero-retraining frozen-LLM leads (`L19` probing and `80.0625 KiB` `L07 -> L15` SwiGLU pullback) for controlled follow-up ablations.
- **What-Not:**
  - Zero recorded speech waveforms, acoustic F0 pitch tracks, or neural speech-codec benchmarks exist in the sealed silicon evidence (`Demo 4` is an explicitly labeled synthetic/TD-PSOLA mechanism illustration).
  - Discrete-token prosody clipping versus continuous speech latents is established prior art (**`SCOOPED_DO_NOT_CLAIM_NOVEL`**; both audits converged on **`NARROW_NOVEL_INTERSECTION_ONLY`**) and is not claimed novel here.
  - Hyperbolic curvature is confounded with PanPhon feature supervision until an equal-bit `31D` Euclidean PanPhon+MDL Voronoi ablation runs; Latin script (`625/800` OOD forms) is un-deconfounded on `L19`; single model, single split, single main seed, and no matched `50/50` random-block variance control were run. `certifies_zero_unknowns: false`.

---

## Target System, Data Provenance & How to Reproduce

### Target System & Runtime Requirements

- **Offline verification suite (this repository):** Linux, macOS, or Windows; Python `>= 3.10` (verified on Python `3.12.3`); `numpy>=1.24.0,<3.0.0` (declared in [pyproject.toml](pyproject.toml) and [requirements.txt](requirements.txt)); CPU-only; zero GPU hardware and zero network access required; finishes in under 5 seconds.
- **Offline audio showcase:** Any modern browser opening local [index.html](index.html) or [audio_demos/index.html](audio_demos/index.html) (zero external CDN dependencies).
- **Original sealed silicon extraction (historical run metadata recorded in [qmd_rosetta_results.json](data/r1_evidence/qmd_rosetta_results.json)):** Linux x86_64 host with NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`sm_120`), `8872.36 MiB` peak VRAM, `9882.01 MiB` peak host RSS (`ru_maxrss_mb`), `165.046 s` total wall time (`56.673 s` model load, `6.257 s` forward extraction), frozen `Qwen3.5-4B` (`bf16`, `723` named parameters, `3` buffers, pre/post weight digest `84b23c72dac20b2f9bf393509071e597802061dc4e86207b9f32e1f1eadb0f5d`, `weight_drift: false`).

### Data Provenance & Exact Limitations

- **Corpus construction:** `1,600` non-loan (`is_loan = 0`) written lexemes from pinned WOLD v4.2 CLDF (CC-BY-4.0, DOI `10.5281/zenodo.21415389`), joined with Glottolog v5.4 (`10.5281/zenodo.24101243`) and Concepticon v3.5.0 (`10.5281/zenodo.24554925`), filtered to valid UTF-8, `segment_count > 0`, and PanPhon segment hit rate `>= 0.75` across four balanced semantic fields (`The body`, `Animals`, `Kinship`, `The physical world`).
- **Family-disjoint split & FIT-only isolation:** `20` Glottolog families partitioned into `10` FIT families (`800` lexemes, `20` per family per field) and `10` disjoint OOD TEST families (`800` lexemes), verified at `0` family overlap, `0` glottocode overlap, `0` exact surface overlap, and `0.0` normalized-token Jaccard overlap (sampling frame SHA-256 `0ad05f573b1554d139d19103891acaeecd77c1f427f8aca9ead36e5e71539733`). Both the unigram MDL morpheme vocabulary (`1,753` entries, SHA-256 `8ff74eba63fe097222f485a3d0cc5235fd6e10b000fa8abc2b5ef120e2ce214a`) and all `192/192` cell prototypes in [fit_only_cell_prototypes.json](audio_demos/fit_only_cell_prototypes.json) were fit strictly on the `800` FIT lexemes.
- **Bundled vs. external artifacts:** All sealed R1 summary CSVs, `800`-row OOD predictions ([per_lexeme_ood_predictions.csv](data/r1_evidence/per_lexeme_ood_predictions.csv)), pre-registration and results JSONs, prior-art audits, FIT-only prototypes, Blackwell `ARM_3` Rosetta-8 feature witness ([arm3_blackwell_feature_witness.json](audio_demos/arm3_blackwell_feature_witness.json)), figures, and `9` WAV demos are bundled here. The upstream SQLite snapshot, raw `31D` Lorentz WOLD input matrix, and `Qwen3.5-4B` checkpoint weights are external and not redistributed; consequently, the offline verifier independently reconstructs `64/64` FIT `ARM_3` centroid Rosetta-8 slices (`< 1e-12`) and validates `800/800` ID-keyed OOD Rosetta-8 slice bindings and distances, while attributing full `39D` assignment parity to the recorded Blackwell `sm_120` replay witness.
- **Data limitations:** Written bare lexemes only (`"Word: "` prefix, zero sentence context, zero recorded speech); `625/800` OOD forms use Latin script; missing `31D` Euclidean PanPhon Voronoi ablation, non-Latin `L19` control, matched `50/50` random-block fusion control, and `K` bit-rate sweep; `6.0` bits is codebook index width only (`11.6013 B` mean lossless UTF-8 packet).

### Install, Checksum & Offline Verification Commands

```bash
git clone https://github.com/Atlas3DSS/lorentz-phonology-falsification.git
cd lorentz-phonology-falsification
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
sha256sum --strict -c SHA256SUMS.txt
python3 -B -W error -m unittest discover -s scripts -p "test_*.py" -v
```

---

## Technical Reference & Evidence Archive

<details>
<summary>Detailed R1 Verdict, Surviving Leads & Mechanistic Context</summary>

Pre-registered Popperian falsification (`PVFT-QMD-ROSETTA-TOKENIZER-01`, Revision `R1`) of fixed-capacity (`K = 64`, `6.0`-bit maximum index width, `11.6013 B` mean lossless UTF-8 packet) articulatory-semantic codebooks across `1,600` written World Loanword Database (WOLD) lexemes (`800` FIT across `10` Glottolog families, `800` held-out OOD across `10` disjoint Glottolog families) and frozen `Qwen3.5-4B` (`bf16`) activations on Blackwell (`sm_120`).

- **What failed (`overall_verdict: FALSIFIED_OR_KILLED`):** Pre-registered hard kill gates `KILL-1` and `KILL-2` fired. Bare-word cross-family semantic accuracy stayed at the `0.25` chance floor (`ARM_3 = 0.2663`, `ARM_0 = 0.2600`, `ARM_1 = 0.2500`, `ARM_2 = 0.2413`; `C1` delta `+0.00625`, Holm `p = 1.0`). Under this `50/50` block-variance fusion recipe (`K = 64`, one frozen model, one split, one main seed), mixing near-chance `L15` semantic neurons imposed an **`-18.13 pp`** (`-145/800`) phonological capacity-dilution tax (`ARM_2 = 0.7588 -> ARM_3 = 0.5775`, degrading `10/10` unseen families), while the `+2.50 pp` Task 1 shift (`193/800 -> 213/800`, `150` gains vs `130` losses, `6/10` families improved) failed the pre-registered statistical gate (exact McNemar `p = 0.256139`, Holm `p = 1.0`) and Task 4 joint cell `C6` dropped `-4.13 pp` (`0.1838 -> 0.1425`, `1/10` positive, family Wilcoxon `p = 9/512 = 0.017578125`, `W = 4.5`; global Holm-McNemar `p = 0.1153144944`, non-passing). Strict `global-multiplicity` exited `2` (`3/8` cells passing: `C4`, `C5`, `C7`), and `10`-family clustered ratchets downgraded to `EXPLORATORY_CLUSTERED_UNITS`.
- **What survived:** Pure `ARM_2` (`31D` FP64 native Lorentz `H^27 x H^2` PanPhon+MDL codebook, Euclidean k-means) scored **`0.7588`** on unseen-family Task 2 phonology vs flat BPE `ARM_1` **`0.4475`** (**`+31.13 pp`**, positive on `10/10` unseen Glottolog families, `1,600/1,600 = 100.0%` UTF-8 round-trip, `11.6013 B` mean reversible packet; equal-bit `31D` Euclidean PanPhon ablation still required). Frozen `Qwen3.5-4B` depth `L19_ZONE2B` reached **`0.7912`** PanPhon macro-AUROC across four separately selected `k <= 8` per-axis probes (`nas = 0.8946`, `voi = 0.7816`, `lab = 0.7805`, `hi = 0.7079`; Latin script un-deconfounded), and a classical **`81,984 B` (`80.0625 KiB`)** FP16-weight/FP32-bias dual-weight SwiGLU centered-Ridge pullback (`L07 -> L15`) achieved held-out OOD median Spearman **`r = +0.7049`** on `8` targets (`+0.6710` on `64` targets at `655,872 B` vs `+0.1167` linear gate at `327,936 B`) with zero target-layer MLP weights loaded at evaluation time (construction reads the frozen target-layer gate and up-projection weight rows once offline).
- **Prior-art boundary:** Two independent sibling-blind prior-art audits ([Codex Audit A: 56 live-verified refs](audits/novelty_audit_codex.json); [Gemini Audit B: 53 live-verified refs](audits/novelty_audit_gemini.json)) converged on **`NARROW_NOVEL_INTERSECTION_ONLY`**. Discrete-token prosody clipping versus continuous speech/articulatory latents is established prior art (**`SCOOPED_DO_NOT_CLAIM_NOVEL`**) and is **not** claimed novel here. Zero recorded speech waveforms were measured in this repository.

#### Why It Might Matter

Fixed-bit discrete codebooks allocate a finite Voronoi partition across whatever variance dominates the input. In our tested equal-variance `50/50` `K = 64` fusion (`ARM_3` vs `ARM_2` on one frozen model, one Glottolog split, and one main seed), mixing near-chance bare-word `L15` semantic activations with `31D` Lorentz PanPhon+MDL features reduced unseen-family Task 2 phonological accuracy by `-18.13 pp` (`-145/800`, `0.7588 -> 0.5775`, degrading `10/10` unseen families) without clearing the Task 1 semantic gate (`+2.50 pp`, Holm `p = 1.0`). Because R1 did not include a matched `50/50` random-block variance control, bit-rate sweep, or multi-model/context replication, this measurement does not establish a general design law; alternative explanations such as uncalibrated equal-variance noise injection remain compatible with the `-145/800` drop.

Separately, the `80.0625 KiB` (`81,984 B`) closed-form FP16/FP32 SwiGLU pullback predicts downstream `L15` neuron activity from `L07` (`r = +0.7049`) with zero backbone retraining and zero target-layer MLP weights loaded at evaluation time (construction reads the frozen target-layer gate and up-projection weight rows once offline), while `L19` already carries recoverable PanPhon feature structure (`0.7912` macro-AUROC, pending non-Latin script controls). If those two findings hold after the missing `31D` Euclidean PanPhon ablation, script de-confounding, and a real recorded-speech benchmark, compact zero-retraining sensors could bridge frozen multilingual text backbones into reversible articulatory or continuous prosodic interfaces without training a dedicated speech foundation model from scratch. Until those follow-up ablations and recorded-speech measurements run, this remains a bounded text/IPA negative result with narrow mechanistic leads.

</details>

<details>
<summary>Sealed Six-Arm Summary Table (data/r1_evidence/arm_summary_table.csv, N = 800 OOD Lexemes)</summary>

| Arm (`K = 64`, `6.0`-bit max index, `11.6013 B` packet) | Used Cells (Entropy) | Task 1 Sem Acc | Task 2 Phon Acc (Cos) | Task 3 Morph Acc (AUROC) | Task 4 Joint Acc | UTF-8 Round-Trip |
|---|---:|---:|---:|---:|---:|---:|
| `ARM_0_RANDOM8_LEN` (random `L15` + length) | `57` (`5.410`) | `0.2600` | `0.3763` (`0.8913`) | `0.5463` (`0.6424`) | `0.0988` | `100.0%` |
| `ARM_1_FLAT_BPE` (frozen `Qwen3.5-4B` `W_E`) | `45` (`4.393`) | `0.2500` | `0.4475` (`0.8975`) | `0.5825` (`0.6366`) | `0.0963` | `100.0%` |
| `ARM_2_CT08_LORENTZ` (`31D` FP64 Lorentz PanPhon+MDL) | `57` (`5.292`) | `0.2413` | **`0.7588`** (`0.9348`) | `0.5450` (`0.6866`) | **`0.1838`** | `100.0%` |
| `ARM_3_QMD_ROSETTA_TOPO` (`50/50` Lorentz + live `L15`) | `55` (`5.261`) | `0.2663` | `0.5775` (`0.9152`) | `0.5988` (`0.6534`) | `0.1425` | `100.0%` |
| `ARM_3B_QMD_ROSETTA8_ONLY` (live `L15` only) | `59` (`5.393`) | `0.2438` | `0.4225` (`0.8919`) | `0.5350` (`0.6058`) | `0.1013` | `100.0%` |
| `ARM_3C_QMD_PULLBACK_TOPO` (`80.06 KiB` pullback + Lorentz) | `54` (`5.202`) | `0.2413` | `0.6513` (`0.9219`) | `0.5225` (`0.6685`) | `0.1463` | `100.0%` |

</details>

<details>
<summary>Our Method vs. Existing Methods Comparison Table</summary>

Cross-row workloads differ in modality (written IPA/text lexemes vs. recorded speech waveforms), training regime, and evaluation metrics. Among the external-method baselines below, only the internal WOLD arms (`ARM_0` through `ARM_3C`, including `ARM_2` vs. `ARM_1`, `ARM_3` vs. `ARM_2`, and `ARM_3` vs. `ARM_1` reported above) were measured head-to-head on identical silicon, data, and splits; external speech and LLM systems are cited from their published records with modality differences explicitly labeled.

| Method / Lineage | Modality | Backbone Retraining Cost | Reversible UTF-8 Lossless? | Measured Metric (Source & Scope) | What Is Unmeasured / Different Workload |
|---|---|---|---|---|---|
| **Ours: `ARM_2` (Pure `31D` Lorentz PanPhon+MDL, head-to-head same silicon & data)** | Written WOLD IPA/PanPhon + FIT MDL | `0` backbone weight updates (FIT k-means on `31D` ambient Lorentz) | Yes (`1,600/1,600 = 100.0%`, `11.6013 B` packet) | Task 2 Phon `0.7588` (`10/10` unseen Glottolog families, `N = 800`), Task 4 Joint `0.1838`, Task 1 Sem `0.2413` (chance floor; same `R1` run) | **Zero recorded speech waveforms**, missing `31D` Euclidean PanPhon VQ ablation, single split & single main seed |
| **Ours: `ARM_3` (`50/50` Lorentz + Live `L15` Fusion, head-to-head same silicon & data)** | Written WOLD IPA/PanPhon + live frozen `Qwen3.5-4B` `L15` | `0` backbone weight updates (FIT k-means on `39D` `50/50` fusion) | Yes (`1,600/1,600 = 100.0%`, `11.6013 B` packet) | Task 2 Phon `0.5775` (`-18.13 pp` / `-145/800` vs `ARM_2`, `10/10` degraded), Task 4 Joint `0.1425`, Task 1 Sem `0.2663` (`KILL-1`/`KILL-2` fired, Holm `p = 1.0`) | **Zero recorded speech waveforms**, missing matched `50/50` random-block fusion control, `K` sweep, sentence context, and multi-LLM replication |
| **Ours: `ARM_3C` (`50/50` Lorentz + `80.06 KiB` SwiGLU Pullback Fusion, head-to-head same silicon & data)** | Written WOLD IPA/PanPhon + `L07 -> L15` pullback on frozen `Qwen3.5-4B` | `0` backbone weight updates (offline closed-form Ridge + FIT k-means; `0` `L15` MLP weights at eval) | Yes (`1,600/1,600 = 100.0%`, `11.6013 B` packet) | Task 2 Phon `0.6513` (`-10.75 pp` vs `ARM_2`), Task 4 Joint `0.1463`, Task 1 Sem `0.2413` (same `R1` run; Task 2/4 do not isolate semantic fidelity) | **Zero recorded speech waveforms**, same missing fusion controls as `ARM_3`; standalone `L07 -> L15` pullback correlation (`r = +0.7049` / `+0.6710`) is reported as a separate probe below |
| **Flat BPE (`ARM_1`, head-to-head same silicon & data)** | Written WOLD UTF-8 + frozen `Qwen3.5-4B` `W_E` | `0` backbone weight updates (FIT k-means) | Yes (`100.0%` via same reversible packet; bare BPE failed `33/1,600`) | `0.4475` OOD PanPhon acc (`-31.13 pp` vs `ARM_2`), `0.0963` Task 4 joint (`-8.75 pp` vs `ARM_2`), `0.2500` Task 1 semantics (same `R1` run) | Receives surface orthography only (no PanPhon input), confounding feature supervision with Lorentz curvature |
| **PanPhon & PWESuite** (Mortensen et al. [2016](https://aclanthology.org/C16-1328/); Zouhar et al. [2024](https://aclanthology.org/2024.lrec-main.1168/)) | Written IPA / articulatory features | Feature lookup (PanPhon) or dedicated phonetic word-embedding encoders (PWESuite) | No reversible UTF-8 codebook packet | Published articulatory transfer & multilingual phonetic word retrieval benchmarks (different corpora/tasks; not directly comparable) | No fixed-bit reversible UTF-8 codebook or frozen-LLM cross-layer pullback |
| **Hyperbolic Language / Audio VQ** (Nickel & Kiela [2018](https://proceedings.mlr.press/v80/nickel18a.html); Goswami et al. [2024 HyperVQ](https://arxiv.org/abs/2403.13015); Girish et al. [2026 NOVA-ARC](https://aclanthology.org/2026.acl-long.1940/); Colombo & Ayoughi [2026](https://arxiv.org/abs/2609.26342v2)) | Hierarchies, vision, speech emotion, audio VQ | Dedicated hyperbolic / VQ-VAE / RQ-VAE model training | No reversible UTF-8 lexical packet | Published hierarchy reconstruction, speech emotion, and audio RQ-VAE coding metrics (different tasks/datasets; not directly comparable) | Not evaluated as a zero-retraining frozen text-LLM pullback or Glottolog family-disjoint WOLD codebook |
| **Discrete Multi-Codebook Neural Speech Codecs** (EnCodec [2023](https://openreview.net/forum?id=ivCd8z8zR2); SpeechTokenizer [2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/86d1ab582afb247ccaa84bec4a7e24f7-Abstract-Conference.html); Mimi [2024](https://arxiv.org/abs/2410.00037); CosyVoice 2 [2024](https://arxiv.org/abs/2412.10117); **Qwen3-TTS-12Hz** [2026](https://arxiv.org/abs/2601.15621); Onda et al. [ICASSP 2026](https://doi.org/10.1109/icassp55912.2026.11464405)) | **Real recorded speech waveforms** | Dedicated neural speech encoder/decoder + RVQ/multi-codebook training | N/A (acoustic codec) | Published speech reconstruction, WER, and prosody probing on real recorded speech (not comparable to text-only WOLD pilot) | Different modality/workload; our text/IPA pilot has not yet been benchmarked on recorded speech against these codecs |
| **Continuous Speech / Articulatory Latents** (Kharitonov et al. [2022 pGSLM](https://aclanthology.org/2022.acl-long.593/); Cho et al. [2024 SPARC](https://doi.org/10.1109/jstsp.2024.3497655); Meng et al. [2025 MELLE](https://aclanthology.org/2025.acl-long.65/)) | **Real recorded speech waveforms** | Dedicated continuous speech / articulatory inversion / non-VQ TTS training | N/A (continuous speech latent) | Published continuous F0/prosody fidelity and articulatory kinematic resynthesis on real recorded speech (not comparable to text-only WOLD pilot) | Requires speech-domain backbone training rather than a frozen text-LLM pullback; establishes prior art on continuous prosody |
| **Frozen-LLM Probing & Cross-Layer Transcoders** (Belrose et al. [2023 Tuned Lens](https://arxiv.org/abs/2303.08112); Wendler et al. [2024](https://doi.org/10.18653/v1/2024.acl-long.820); Dunefsky et al. [NeurIPS 2024](https://doi.org/10.52202/079017-0768); Liao & Shi [ACL 2026](https://aclanthology.org/2026.acl-long.634/); Dravid et al. [2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Dravid_Rosetta_Neurons_Mining_the_Common_Units_in_a_Model_Zoo_ICCV_2023_paper.pdf)/[2026](https://arxiv.org/abs/2606.03990)) | Text LLMs | Affine probes / sparse transcoders trained on frozen LLM activations | N/A (interpretability probes) | Published logit-lens, transcoder circuit, and subword phonology probes; our separate standalone `L07 -> L15` FP16/FP32 SwiGLU pullback probe uses `81,984 B` (`8` targets, `r = +0.7049`) / `655,872 B` (`64` targets, `r = +0.6710`) vs `+0.1167` linear gate (`327,936 B`) with zero target-layer MLP weights loaded at evaluation time (construction reads the frozen target-layer gate and up-projection weight rows once offline) | Matched-byte linear/MLP baselines, `L19` phonological pullback targets, and multi-model replication remain unmeasured |

</details>

<details>
<summary>Playable "Show & Tell" Audio Demos (22,050 Hz, 16-bit PCM Mono WAV)</summary>

- **Interactive Audio Showcase (GitHub Pages):** [https://atlas3dss.github.io/lorentz-phonology-falsification/](https://atlas3dss.github.io/lorentz-phonology-falsification/)
- **Local Offline Players:** Root [index.html](index.html) and [audio_demos/index.html](audio_demos/index.html) (100% offline, zero external CDN links, verbatim timestamped transcripts, indexed in [audio_demos/audio_demos_manifest.json](audio_demos/audio_demos_manifest.json))

| Demo | Evidence Class | Full Track (`Duration`, `RMS`) | Standalone A/B (`Duration`) | Scope & Exact Provenance |
|---|---|---|---|---|
| **Demo 0** | `SPOKEN_SUMMARY_OF_SEALED_RESULTS_AND_PRIOR_ART` | [demo0_tell_executive_briefing.wav](audio_demos/demo0_tell_executive_briefing.wav) (`155.01 s`, `-20.04 dBFS`) | - | Spoken briefing of the `1,600`-lexeme scope, prior-art credits, `FALSIFIED_OR_KILLED` verdict, `3/8` multiplicity, `EXPLORATORY_CLUSTERED_UNITS`, `-18.13 pp` dilution, non-significant `+2.50 pp` T1 shift, `C6` Wilcoxon/Holm split, and four required follow-ups. |
| **Demo 1** | `SONIFICATION_OF_SEALED_WOLD_CSV` | [demo1_show_and_tell_unseen_family_lorentz_vs_bpe.wav](audio_demos/demo1_show_and_tell_unseen_family_lorentz_vs_bpe.wav) (`125.24 s`, `-19.52 dBFS`) | [demo1_show_only.wav](audio_demos/demo1_show_only.wav) (`13.54 s`) | `4` held-out unseen-family lexemes (`ARM_2` pass vs `ARM_1` BPE fail) using strictly FIT-only prototypes (`0` held-out overlap): Hawaiian `umauma` (`404358`), Mezquital Otomi `'bomu` (`390917`), Central Kanuri `kùwúì` (`398504`), Manange `3mʷo_mi)` (`393919`). |
| **Demo 2** | `SONIFICATION_OF_SEALED_WOLD_CSV` | [demo2_show_and_tell_capacity_dilution_tax.wav](audio_demos/demo2_show_and_tell_capacity_dilution_tax.wav) (`167.84 s`, `-19.77 dBFS`) | [demo2_show_only.wav](audio_demos/demo2_show_only.wav) (`13.54 s`) | `4` held-out lexemes showing the `-18.13 pp` `50/50` fusion dilution (`ARM_2` pass vs `ARM_3` fail; FIT-only prototypes): Indonesian `membeku` (`454309`), Mezquital Otomi `ndäni` (`397846`), Manange `1tsʰo` (`392015`), Thai `มัน` (`453399`). |
| **Demo 3** | `SONIFICATION_OF_SEALED_WOLD_CSV` | [demo3_show_and_tell_2d_flat_distortion.wav](audio_demos/demo3_show_and_tell_2d_flat_distortion.wav) (`85.12 s`, `-19.71 dBFS`) | [demo3_show_only.wav](audio_demos/demo3_show_only.wav) (`7.02 s`) | Contrast-selected held-out Hup anchor (`396925` `ʔãh`, exact R1 `segment_count` geometry): native `31D` Lorentz 5-NN (mean PanPhon cos `0.9335`) vs `2D` PCA 5-NN (mean cos `0.6368`, `91.10%` `Recall@10` loss). |
| **Demo 4** | `ACOUSTIC_MECHANISM_ILLUSTRATION` | [demo4_show_and_tell_voice_prosody_gliding_vs_stepping.wav](audio_demos/demo4_show_and_tell_voice_prosody_gliding_vs_stepping.wav) (`76.69 s`, `-19.15 dBFS`) | [demo4_show_only.wav](audio_demos/demo4_show_only.wav) (`16.41 s`) | Explicitly labeled illustration (**not** sealed WOLD data): Klatt vowel glide + declarative Piper English utterance vs `240 ms` TD-PSOLA `4`-level staircase (`[140.52, 191.76, 227.99, 264.59] Hz`; autocorr `263/271 = 97.0%` within `50` cents, median `7.00` cents; YIN `258/265 = 97.4%`, median `6.61` cents). |

</details>

<details>
<summary>Figures 1-4 (R1 Arms, 2D Distortion & Pullback, Spectrograms, Prosody Illustration)</summary>

![Figure 1: Equal-budget K=64 arm performance and frozen Qwen3.5-4B depth resonance](figures/fig1_rosetta_arms_depth_resonance.png)

*Figure 1.* Sealed Blackwell `R1` equal-capacity (`K = 64`) arm accuracy across Tasks 1-4 (`N = 800` held-out WOLD lexemes across `10` unseen Glottolog families) and frozen `Qwen3.5-4B` depth-resonance profiles (`W_E`, `L07`, `L15`, `L19`, `L31`), where `L19_ZONE2B` reaches `0.7912` PanPhon macro-AUROC across four separate `k <= 8` per-axis probes (Latin script un-deconfounded).

![Figure 2: Native 31D FP64 Lorentz vs 2D projection distortion and L07 to L15 SwiGLU pullback](figures/fig2_lorentz24d_vs_2d_distortion_pullback.png)

*Figure 2.* Dataset-specific `2D` Euclidean projection distortion audit on the `800` held-out WOLD PanPhon vectors (`68.98%` Classical MDS to `91.10%` PCA `Recall@10` loss vs native `31D` FP64 Lorentz geodesics) and classical FP16/FP32 `L07 -> L15` centered-Ridge SwiGLU pullback correlation distribution (`81,984 B` stored parameters for `8` targets, median OOD Spearman `r = +0.7049`; `655,872 B` for `64` targets, `r = +0.6710` vs `+0.1167` linear gate).

![Figure 3: Wideband spectrograms for Demos 1-3](figures/fig3_audio_demos_spectrograms_and_f0.png)

*Figure 3.* Wideband spectrograms (`22.05 kHz`, 300 DPI `pHYs`, zero PNG textual metadata chunks) of deterministic WOLD/PanPhon vocal-tract sonifications for Demo 1 (Hawaiian `umauma`, `404358`: `ARM_2` FIT prototype cos `0.948` vs `ARM_1` BPE cos `0.844`), Demo 2 (Manange `1tsʰo`, `392015`: `ARM_2` FIT cell `37` frication `0.65`, cos `0.979` vs diluted `ARM_3` FIT cell `21` frication `0.28`, cos `0.896`), and Demo 3 (contrast-selected Hup anchor `396925` `ʔãh`: native `31D` Lorentz 5-NN cos `0.93` vs `2D` PCA aliased 5-NN cos `0.64`).

![Figure 4: Acoustic mechanism illustration of continuous prosody glide vs 4-level staircase quantization](figures/fig4_prosody_continuous_vs_staircase_f0.png)

*Figure 4.* Explicitly labeled acoustic mechanism illustration (Demo 4; **not** sealed WOLD data; 300 DPI `pHYs`, zero PNG textual metadata chunks) contrasting continuous Klatt vowel gliding (top) and natural declarative Piper English intonation (bottom-left) against coarse `4`-level staircase F0 quantization (`[140.52, 191.76, 227.99, 264.59] Hz`, bottom-right: independent normalized-autocorrelation `263/271 = 97.0%` within `50` cents, median `7.00` cents vs `79/282 = 28.0%`, `88.93` cents natural; YIN `258/265 = 97.4%`, `6.61` cents vs `78/271 = 28.8%`, `93.49` cents natural).

</details>

<details>
<summary>Full Limitations & What We Cannot Say</summary>

- **Written WOLD lexemes only (`0` recorded speech waveforms):** Sealed silicon measurements cover `1,600` written WOLD lexemes, `24D` PanPhon feature means, and frozen `Qwen3.5-4B` text activations. No recorded speech audio, F0 pitch trajectories, or neural speech-codec benchmarks exist in `data/r1_evidence/`. Demo 4 is an explicitly labeled synthetic/TD-PSOLA mechanism illustration.
- **Missing `31D` Euclidean PanPhon+MDL Voronoi ablation:** `ARM_2` (`0.7588`) beat `ARM_1` flat BPE (`0.4475`), but `ARM_1` received surface orthography while `ARM_2` received PanPhon+MDL features and assigned cells via Euclidean k-means on `31D` ambient Lorentz coordinates. Hyperbolic curvature is confounded with PanPhon feature supervision until an equal-bit `31D` Euclidean PanPhon+MDL Voronoi baseline runs.
- **Latin-script grapheme confound on `L19` (`0.7912`):** `625/800` OOD test lexemes use Latin script, and `L19` was probed via four separately selected `k <= 8` per-axis sets without a matched grapheme/script control. Non-Latin-only evaluation (`taik1256` Thai, `ural1272` Cyrillic, `sino1245` CJK) is required.
- **Single model, single split, single main seed, bare isolated words, and missing fusion controls:** All results come from frozen `Qwen3.5-4B` on isolated bare words (`"Word: "` prefix) without sentence context. The `-18.13 pp` (`-145/800`) Task 2 drop applies strictly to the tested equal-variance `50/50` `K = 64` fusion (`ARM_3` vs `ARM_2`); R1 did not include a matched `50/50` random-block variance fusion control, weighting sweep, or `K in {64, 256, 1024}` bit-rate sweep, so alternative explanations such as uncalibrated equal-variance noise injection remain compatible with the drop.
- **Rate accounting:** `K = 64` gives a `6.0`-bit maximum codebook index width only; lossless UTF-8 recovery uses an `11.6013 B` mean reversible packet (`3`-byte header + raw UTF-8 fallback payload), not a `6`-bit compression rate or acoustic bitrate.
- **Pre-registered failure and multiplicity gates:** Overall pre-registered verdict is `FALSIFIED_OR_KILLED` (`KILL-1` and `KILL-2` fired). Strict default `global-multiplicity` exited `2` (`3/8` cells passing). Under `10`-family clustering, all evaluated arms (`ARM_1`, `ARM_2`, `ARM_3`) downgraded to `EXPLORATORY_CLUSTERED_UNITS`.
- **Non-certification:** `certifies_zero_unknowns: false`.

</details>

<details>
<summary>Offline Verification Suite Coverage (scripts/test_public_repo.py)</summary>

Every checksum, row-aligned empirical table check (`README.md` six-arm and method-comparison tables, `PAPER_UNIFIED_LINGUISTICS_MVP.md`, and HTML headline plus Demo 1-3 tables), FIT-only prototype isolation check (`192/192` cells), pure-CPU `ARM_3` FIT centroid Rosetta-8 slice reconstruction (`64/64` cells) and ID-keyed `800/800` OOD Rosetta-8 slice binding/alignment check (full 39D `ARM_3` assignment parity is attributed to the Blackwell `sm_120` replay witness), `9/9` WAV integrity check, `5/5` PNG CRC/zero-text-chunk check (plus `300`-DPI `pHYs` verification on Figures 3-4; Figures 1-2 record `300`-DPI rendering in the manifest and `atlas-logo.png` has no `pHYs` chunk), Demo 4B autocorrelation/YIN F0 staircase measurement, HTML/Markdown asset link check, Apache-2.0 license check, and generic offline security scan across all text files and Git history (user home directories, mounted/temporary host paths, private RFC-1918/loopback IPv4 addresses, PEM private-key headers, common secret-token prefixes including `sk-proj-`, hardware/job/attestation IDs, unauthorized blind vault identifiers, and optional operator-supplied `EXTRA_PRIVATE_DENYLIST_FILE` regression terms, with in-memory self-tests) is verified offline by [scripts/test_public_repo.py](scripts/test_public_repo.py).

</details>

<details>
<summary>Acknowledgements & Related Researchers (95 Live-Verified Citations)</summary>

#### We Thank

This work stands on open linguistic archives, prior phonology and speech-coding research, and open-source infrastructure built by others:

- **Articulatory Phonology & Linguistic Archives:** David R. Mortensen et al. ([PanPhon](https://aclanthology.org/C16-1328/)), Harald Hammarström et al. ([Glottolog 5.4](https://doi.org/10.5281/zenodo.24101243)), Martin Haspelmath & Uri Tadmor ([WOLD v4.2](https://doi.org/10.5281/zenodo.21415389)), Johann Mattis List et al. ([Concepticon 3.5.0](https://doi.org/10.5281/zenodo.24554925)), Vilém Zouhar et al. ([PWESuite](https://aclanthology.org/2024.lrec-main.1168/)), and Disen Liao & Freda Shi ([ACL 2026](https://aclanthology.org/2026.acl-long.634/)).
- **Hyperbolic Geometry & Speech Prosody Prior Art:** Maximilian Nickel & Douwe Kiela ([Lorentz hyperbolic embeddings, ICML 2018](https://proceedings.mlr.press/v80/nickel18a.html)), Cheol Jun Cho et al. ([SPARC](https://doi.org/10.1109/jstsp.2024.3497655)), Lingwei Meng et al. ([MELLE](https://aclanthology.org/2025.acl-long.65/)), Eugene Kharitonov et al. ([pGSLM](https://aclanthology.org/2022.acl-long.593/)), and Kentaro Onda et al. ([Phonological Tokenizer, ICASSP 2026](https://doi.org/10.1109/icassp55912.2026.11464405)).
- **Interpretability, Alignment & Open Models/Tooling:** Amil Dravid et al. ([Rosetta neurons, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Dravid_Rosetta_Neurons_Mining_the_Common_Units_in_a_Model_Zoo_ICCV_2023_paper.pdf); [NeurIPS 2026](https://arxiv.org/abs/2606.03990)), Vivien Cheng, Jerry Liu, Morris Yau & Chris Ré ([*Plato's Key*, Stanford Hazy Research 2026](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)), the Alibaba Qwen Team ([`Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) and [`Qwen3-TTS-12Hz`](https://arxiv.org/abs/2601.15621)), and Rhasspy / Piper ([`en_US-lessac-medium`](https://github.com/rhasspy/piper)).

Full upstream attributions, URLs, and licenses are listed in [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md).

#### Related Researchers & Links

Full `95`-paper categorized directory with live-verified URLs and DOIs: **[RELATED_RESEARCHERS.md](RELATED_RESEARCHERS.md)**.

- **Articulatory Phonology, PanPhon & Typology (`24` papers):** [Mortensen et al. (2016 PanPhon)](https://aclanthology.org/C16-1328/) · [Zouhar et al. (2024 PWESuite)](https://aclanthology.org/2024.lrec-main.1168/) · [Liao & Shi (ACL 2026)](https://aclanthology.org/2026.acl-long.634/) · [Guzmán Naranjo & Becker (2022)](https://doi.org/10.1515/lingty-2021-0002) · [Dingemanse et al. (2015)](https://doi.org/10.1016/j.tics.2015.07.013) · [Blasi et al. (2016)](https://doi.org/10.1073/pnas.1605782113)
- **Hyperbolic Geometry, Hyperbolic VQ & 2D Distortion (`16` papers):** [Nickel & Kiela (ICML 2018)](https://proceedings.mlr.press/v80/nickel18a.html) · [Sala et al. (ICML 2018)](https://proceedings.mlr.press/v80/sala18a.html) · [Moor et al. (ICML 2020)](https://arxiv.org/abs/1906.00722) · [Chari & Pachter (2023)](https://doi.org/10.1371/journal.pcbi.1011288) · [Goswami et al. (2024 HyperVQ)](https://arxiv.org/abs/2403.13015) · [Girish et al. (ACL 2026 NOVA-ARC)](https://aclanthology.org/2026.acl-long.1940/) · [Colombo & Ayoughi (2026)](https://arxiv.org/abs/2609.26342v2)
- **Frozen-LLM Probing, Sparse Neurons & Pullback (`18` papers):** [Dravid et al. (ICCV 2023)](https://openaccess.thecvf.com/content/ICCV2023/papers/Dravid_Rosetta_Neurons_Mining_the_Common_Units_in_a_Model_Zoo_ICCV_2023_paper.pdf) · [Dravid et al. (NeurIPS 2026)](https://arxiv.org/abs/2606.03990) · [Wendler et al. (ACL 2024)](https://doi.org/10.18653/v1/2024.acl-long.820) · [Dunefsky et al. (NeurIPS 2024)](https://doi.org/10.52202/079017-0768) · [Cheng et al. (2026 *Plato's Key*)](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) · [Keller & Glavaš (EMNLP 2026)](https://doi.org/10.18653/2026.emnlp-main.2456)
- **Neural Speech Codecs, Prosody Clipping & Continuous Speech (`31` papers):** [Polyak et al. (2021)](https://www.isca-archive.org/interspeech_2021/polyak21_interspeech.html) · [Kharitonov et al. (ACL 2022 pGSLM)](https://aclanthology.org/2022.acl-long.593/) · [Cho et al. (2024 SPARC)](https://doi.org/10.1109/jstsp.2024.3497655) · [Défossez et al. (2024 Mimi)](https://arxiv.org/abs/2410.00037) · [Meng et al. (ACL 2025 MELLE)](https://aclanthology.org/2025.acl-long.65/) · [Hu et al. (2026 Qwen3-TTS)](https://arxiv.org/abs/2601.15621) · [Onda et al. (ICASSP 2026)](https://doi.org/10.1109/icassp55912.2026.11464405) · [Osakuade & King (2026)](https://arxiv.org/abs/2604.07467) · [Vigneaux & Cole (2026)](https://arxiv.org/abs/2603.14035)

</details>

---

License: [Apache-2.0](LICENSE).
