# Capacity Dilution in Fixed-Bit Articulatory Codebooks: A Pre-Registered Falsification on Unseen Glottolog Language Families

**Author:** Atlas Research Engineering (Automated Experimental Dossier)  
**Date:** December 15, 2026  
**Target Venue Fit:** SIGMORPHON / Findings of ACL–EMNLP (immediate fit for text/IPA and frozen-LLM silicon evidence, subject to §6 ablations); Interspeech / *Journal of Phonetics* (conditional on the §6 proposed recorded-speech benchmark)  
**Formatting Standard:** Unified Style Sheet for Linguistics (*Language* / *Phonology* / SIGMORPHON / TACL conventions)  
**Sealed Empirical Source (Read-Only):** [data/r1_evidence/](data/r1_evidence/qmd_rosetta_results.json) (`PVFT-QMD-ROSETTA-TOKENIZER-01`, Revision `R1`)  
**Playable Audio Companion:** [Audio Listening Showcase (`audio_demos/index.html`)](audio_demos/index.html) | [Audio Manifest (`audio_demos/audio_demos_manifest.json`)](audio_demos/audio_demos_manifest.json)

---

## Abstract

We report a pre-registered falsification study (`PVFT-QMD-ROSETTA-TOKENIZER-01`, `R1`) evaluating equal-capacity (`K = 64`, 6.0-bit max index width) reversible codebooks on `1,600` written World Loanword Database (WOLD) lexemes (`800` FIT, `10` Glottolog families; `800` OOD, `10` disjoint families) with frozen `Qwen3.5-4B` (`bf16`) activations on Blackwell (`sm_120`). The semantic hypothesis failed (`FALSIFIED_OR_KILLED`): `KILL-1`/`KILL-2` fired at near-chance bare-word OOD semantic accuracy (`ARM_0 = 0.2600`, `ARM_1 = 0.2500`, `ARM_2 = 0.2413`, `ARM_3 = 0.2663`), `global-multiplicity` exited `2` (`3/8` cells), and `10`-family clustered ratchets downgraded to `EXPLORATORY_CLUSTERED_UNITS`. Under this `50/50` fusion recipe (one model, split, and main seed, no matched random-block control), adding near-chance `L15` neurons cut Task 2 accuracy by `-18.13` pp (`-145/800`, `0.7588 -> 0.5775`, `10/10` families), while the `+2.50` pp Task 1 shift (`193/800 -> 213/800`, McNemar `p = 0.2561`, Holm `p = 1.0`) failed its gate and Task 4 (`C6`) dropped `-4.13` pp (`1/10` positive, Wilcoxon `p = 0.0176`, Holm `p = 0.1153` non-passing). Pure `ARM_2` (`31D` FP64 Lorentz PanPhon+MDL, Euclidean k-means) beat BPE `ARM_1` (`0.7588` vs `0.4475`, `+31.13` pp, `10/10` families, `1,600/1,600` UTF-8 round-trips, `11.6013 B` mean packet), pending an equal-bit Euclidean PanPhon ablation. Four `2D` maps lost `68.98%–91.10%` `Recall@10`. Depth `L19` reached `0.7912` PanPhon macro-AUROC across four `k <= 8` axis probes (Latin un-deconfounded), and an `81,984 B` (`80.0625 KiB`) `L07 -> L15` Ridge SwiGLU pullback hit `r = +0.7049`. Zero recorded speech was measured; companion audio provides FIT-prototype sonifications (Demos 1–2), held-out R1 neighbor chains (Demo 3), and a labeled prosody illustration (Demo 4).

**Keywords:** computational phonology, PanPhon articulatory features, Lorentz hyperboloid quantization, capacity dilution, Glottolog family holdout, SwiGLU cross-layer pullback, negative result

---

> **Two Independent Prior-Art Audits & Scope Box (Codex Audit A: `56` Live-Verified Refs; Gemini Audit B: `53` Live-Verified Refs)**
>
> - **Independent Novelty Rulings:** Both sibling-blind audits converged on `NARROW_NOVEL_INTERSECTION_ONLY` and classified Claim 5 as `SCOOPED_DO_NOT_CLAIM_NOVEL` ([novelty_audit_codex.json](audits/novelty_audit_codex.json), [novelty_audit_gemini.json](audits/novelty_audit_gemini.json)). The two audits differed on Claim 2 (Codex: `PARTIALLY_PRIOR_ART_REFRAME`; Gemini: `SCOOPED_DO_NOT_CLAIM_NOVEL`).
> - **Claim 5 Ruling (`SCOOPED_DO_NOT_CLAIM_NOVEL`):** Discrete speech-token prosody loss, pitch/tone clipping, and continuous articulatory or latent alternatives are established prior art (Polyak et al. 2021; Kharitonov et al. 2022; Cho et al. 2024; Meng et al. 2025; Onda et al. 2026a, 2026b; Osakuade & King 2026; Vigneaux & Cole 2026). The sealed dossier `blind_qmd_rosetta_tokenizer_toy_20261215` contains **zero** recorded speech waveforms, F0 pitch trajectories, or audio-codec benchmarks.
> - **What This Paper Does Not Claim:** We do not claim the first articulatory feature representation (Mortensen et al. 2016), phonetic word embedding (Zouhar et al. 2024), hyperbolic phoneme, audio, or prosody representation (Nickel & Kiela 2018; Petermann et al. 2023; Tan et al. 2024; Girish et al. 2026; Colombo & Ayoughi 2026), 2D neighborhood-distortion proof (Venna & Kaski 2007; Sala et al. 2018; Moor et al. 2020; Espadoto et al. 2021; Chari & Pachter 2023), linguistic arbitrariness finding (Dingemanse et al. 2015; Blasi et al. 2016; Pimentel et al. 2021), or quantum mechanics in classical cross-layer pullback (`QMD` denotes classical dual-weight centered Ridge pullback projection only).
> - **Publishable Narrow Scope:** (1) Pre-registered equal-capacity (`K = 64`, 6.0-bit max index width, `11.6013 B` mean lossless packet) falsification quantifying the `-18.13` percentage-point (`-145/800`) phonological degradation for this `50/50` fusion recipe on one frozen model, Glottolog split, and main seed; (2) dataset-specific `2D` projection diagnostic on `800` WOLD lexemes; and (3) exact stored-parameter (`81,984 B`) classical FP16-weight/FP32-bias `L07 -> L15` SwiGLU centered-Ridge pullback paired with `L19` per-axis depth probing in `Qwen3.5-4B`.

---

## 1. Introduction

Standard subword tokenizers such as byte-pair encoding (BPE; Sennrich et al. 2016) segment surface orthography by corpus frequency, splitting phonological regularities across character merges and limiting phonological knowledge representation in language models (Liao & Shi 2026). A recurring engineering hypothesis is that augmenting an articulatory-phonological codebook with sparse semantic neurons extracted from a frozen multilingual large language model (LLM) can yield a single compact discrete token that simultaneously preserves articulatory neighborhood structure and cross-family lexical semantics.

We tested that hypothesis under an asymmetric Popperian falsification design (`ASSUME_CRAP_S0`: default null prior until pre-registered kill gates, exact paired multiplicity controls, and hardware integrity checks clear). All inputs, scripts, model digests, and statistical gates were frozen read-only (`0o444`) prior to execution on an NVIDIA RTX PRO 6000 Blackwell (`sm_120`) GPU using `1,600` non-loan WOLD lexemes partitioned into `10` FIT and `10` held-out Glottolog language families (`800` FIT, `800` OOD test, `0` family overlap, `0.0` normalized-token Jaccard overlap).

The headline semantic fusion hypothesis failed. Bare-lexeme four-way semantic classification on unseen language families remained at the `0.25` chance floor across all six arms (`ARM_3 = 0.2663`, `C1` delta `+0.00625` over random-neuron length baseline `ARM_0`, Holm `p = 1.0`), firing hard kill gates `KILL-1` and `KILL-2` and yielding `overall_verdict: FALSIFIED_OR_KILLED`. Strict default `global-multiplicity` (`m = 8`, Russo–Zou floor `0.043301`, `8/8` cells required) exited `2` (`PARTIAL_CELL_CHERRY_PICK`), passing only `3/8` cells (`C4`, `C5`, `C7`).

Under this `50/50` block-variance fusion recipe (`K = 64`, one frozen model, one Glottolog split, and one main seed), adding near-chance bare-word `L15` semantic features reduced unseen-family Task 2 phonological accuracy by `-18.13` percentage points (`-145/800`) relative to the pure `31D` FP64 Lorentz PanPhon+MDL codebook (`ARM_2`: `0.7588` vs `ARM_3`: `0.5775`, degrading all `10/10` unseen families), while the observed `+2.50` percentage-point Task 1 shift (`193/800 = 0.2413 -> 213/800 = 0.2663`, `150` gains vs `130` losses, `6/10` families positive) failed the pre-registered statistical gate (exact McNemar `p = 0.256139`, Holm `p = 1.0`); R1 did not include a matched random-block fusion arm at the same weighting, so alternative explanations such as uncalibrated noise injection at equal block variance remain compatible with the measurement (§6). Because the failed primary arm (`ARM_3`) used live `L15` states directly, no pullback approximation error entered `ARM_3`. In the pullback fusion arm (`ARM_3C`, `80.0625 KiB` stored parameters), Task 1 accuracy dropped slightly from `0.2663` to `0.2413` while Task 2 scored `0.6513` and Task 4 scored `0.1463`; `ARM_3C`'s Task 2 and Task 4 scores do not isolate semantic fidelity.

All sealed silicon measurements in this paper cover `1,600` written WOLD lexemes (`800` FIT + `800` OOD test), PanPhon `24D` articulatory feature vectors, and frozen `Qwen3.5-4B` text activations. No recorded audio waveforms, acoustic pitch measurements, or neural speech-codec benchmarks exist in `blind_qmd_rosetta_tokenizer_toy_20261215`. Section 5 documents five playable offline audio tracks: Demo 0 provides a spoken briefing, Demos 1–2 provide deterministic Klatt vocal-tract sonifications of sealed WOLD FIT-only cell prototypes, Demo 3 sonifies a contrast-selected held-out anchor and its actual held-out neighbors under exact registered R1 geometry, and Demo 4 is an explicitly labeled acoustic mechanism illustration motivating the proposed recorded-speech follow-up in Section 6.

---

## 2. Prior Art and Independent Novelty Separation

Two independent sibling-blind prior-art audits (`audits/novelty_audit_codex.json`, `56` live-verified citations; `audits/novelty_audit_gemini.json`, `53` live-verified citations) evaluated every claim across ACL Anthology, ISCA Archive, IEEE Xplore, Crossref, OpenAlex, and arXiv through December 2026. Both converged on `NARROW_NOVEL_INTERSECTION_ONLY` and classified Claim 5 as `SCOOPED_DO_NOT_CLAIM_NOVEL`, while differing on Claim 2 (Codex: `PARTIALLY_PRIOR_ART_REFRAME`; Gemini: `SCOOPED_DO_NOT_CLAIM_NOVEL`).

### 2.1 Articulatory Phonology, PanPhon, and Typological Controls

Hierarchical phonological feature organization dates to Clements (1985), and overlapping continuous articulatory gestures form the core of Articulatory Phonology (Browman & Goldstein 1986, 1992; Iskarous & Pouplier 2022). Computationally, Mortensen et al. (2016) introduced PanPhon to map IPA segments into `24`-dimensional articulatory vectors and demonstrated cross-lingual transfer gains over orthographic characters (see also Bharadwaj et al. 2016). Johny et al. (2019) measured cross-lingual consistency of PanPhon and PHOIBLE features on held-out languages, Zouhar et al. (2024) released PWESuite for multilingual articulatory word retrieval, and Xue et al. (2022) studied token-free byte-level modeling. Direct phonological limits of subword BPE in language models are documented by Liao & Shi (2026), while Witzl et al. (2026) evaluated phonologically informed versus standard tokenization across German ASR domains, finding in-domain parity and conditional gains under domain shift.

In linguistic typology, genealogical and areal autocorrelation inflate naive cross-language accuracy unless evaluation enforces family-disjoint splits or phylogenetic bias controls (Ponti et al. 2019; Guzmán Naranjo & Becker 2022; Bjerva 2024). Meanwhile, form–meaning mappings in isolated bare lexemes are predominantly arbitrary across unrelated families, with only modest concept-specific sound-symbolism biases (Dingemanse et al. 2015, 2016; Blasi et al. 2016; de Varda & Strapparava 2021; Pimentel et al. 2021). Our near-chance four-way Task 1 result (`193/800 = 0.2413` in `ARM_2` vs `213/800 = 0.2663` in `ARM_3`, `+2.50` percentage points, `150` gains vs `130` losses, `6/10` families positive, exact McNemar `p = 0.256139`, Holm `p = 1.0`) cannot distinguish limitations of this frozen-LLM bare-word codebook probe from the underlying form–meaning relationship, and we make no claim to confirm or extend lexical arbitrariness.

### 2.2 Hyperbolic Geometry, Vector Quantization, and 2D Projection Distortion

Nickel & Kiela (2017, 2018) established Poincaré and Lorentz hyperboloid embeddings for hierarchical data, including historical language-family trees; Tifrea et al. (2019) extended hyperbolic geometry to word embeddings, Petermann et al. (2023) applied hyperbolic representations to audio source separation, and Tan et al. (2024) decoded phonemes with hyperbolic neural networks. Discrete hyperbolic vector quantization and residual quantization already exist in HyperVQ (Goswami et al. 2024), NOVA-ARC's `256`-entry multilingual Poincaré prosody codebook (Girish et al. 2026), and geometry-aware hyperbolic RQ-VAEs evaluated on audio coding (Colombo & Ayoughi 2026). Likewise, floating-point precision constraints on hyperbolic manifolds were analyzed by Sala et al. (2018) and Mishne et al. (2023).

Evaluating dimensionality reduction via k-nearest-neighbor retrieval and rank criteria is standard (Venna & Kaski 2007; Lee & Verleysen 2009), as are demonstrations of severe `2D` neighborhood and Betti-0 topological collapse across PCA, MDS, Isomap, and Spectral maps (Moor et al. 2020; Espadoto et al. 2021; Chari & Pachter 2023). Multidimensional scaling and low-dimensional phonetic manifolds have been studied directly on measured articulator kinematics and pitch contours (Mielke 2012; Wang et al. 2013; Plummer & Reidy 2018; Gerazov & Wagner 2021). Accordingly, our `KILL-4` `2D` distortion table (`68.98%–91.10%` `Recall@10` loss) is reported strictly as a dataset-specific diagnostic confirming that the CT-08 Lorentz phonological block and the native geometry used for the projection diagnostic stayed in `31D` FP64 ambient Lorentz space prior to arm-specific Euclidean k-means codebook assignment (`ARM_1` clusters `2,560`-D row-normalized embedding vectors, `ARM_2` clusters standardized `31D` Lorentz vectors, and `ARM_3` clusters `39D` fused `[31D Lorentz + 8D L15]` vectors, with zero `2D` projection entering any code assignment), not as a general theorem about dimensionality reduction.

### 2.3 Phonological Probing and Cross-Layer Prediction in Frozen LLMs

Text-only LLMs encode recoverable phonological and subphonemic structure across depths, documented in PhonologyBench (Suvarna et al. 2024), LLaMA 3.2 rhyme-head probes (McLaughlin et al. 2025), subphonemic morphology probes (Astrach & Pinter 2025), allomorph-selection interventions (Kim & Lee 2026), and multilingual phonological evaluations exposing script confounds (Keller & Glavaš 2026; Li et al. 2026); separately, English et al. (2022) probed self-supervised speech encoders (wav2vec 2.0) for phonetic features. Sparse language-specific MLP/SwiGLU neurons are established in Tang et al. (2024), whereas Wendler et al. (2024) analyzed latent-language stages in evolving token representations across transformer depth. Dravid et al. (2023) coined "Rosetta neurons" for cross-model activation matching, and Dravid et al. (2026) analyzed how neuron selectivity diverges with model scale (note our within-model semantic selection uses a narrower single-model criterion).

Cross-layer prediction of downstream MLP activity is likewise established via Deja Vu contextual sparsity (Liu et al. 2023), linear layer shortcuts (Yom Din et al. 2024), transcoders and cross-layer transcoders (Dunefsky et al. 2024; Ameisen et al. 2025; Harrasse et al. 2025), bilinear/gated-MLP weight analysis (Pearce et al. 2025), and closed-form scaled orthogonal Procrustes alignment in Cheng et al. (2026, *Plato's Key*). Inspired by closed-form cross-layer alignment, our registered runner instead fits a centered unconstrained linear Ridge map with an explicit intercept (`W_eff`, `bias_y`), yielding an exact stored-parameter (`10,248 B/neuron`, `81,984 B` total for 8 targets) FP16-weight/FP32-bias dual-weight (`g_tilde`, `u_tilde`) SwiGLU pullback from `L07` to `L15` across unseen language families, replicating internal experiment `#1111` (`+0.7049` median Spearman `r` on 8 targets; `+0.6710` vs `+0.1167` linear gate on 64 targets).

### 2.4 Discrete Speech Tokenization, Capacity Conflict, and Continuous Prosody

Finite-rate vector quantization allocates codebook cells according to its distortion criterion (Gray & Neuhoff 1998). In neural speech coding, semantic-versus-acoustic capacity conflict inside shared discrete codebooks is already well documented and directly motivated split or factorized codecs, including SoundStream (Zeghidour et al. 2022), EnCodec (Défossez et al. 2023), SpeechTokenizer (Zhang et al. 2024), FACodec (Ju et al. 2024), Mimi/Moshi (Défossez et al. 2024), CosyVoice and CosyVoice 2 (Du et al. 2024a, 2024b), DualCodec (Li et al. 2025a), and Qwen3-TTS-12Hz (Hu et al. 2026). Probing studies confirm that discrete self-supervised and codec tokens (HuBERT, Hsu et al. 2021; WavLM, Chen et al. 2022; Mimi) systematically degrade or complicate suprasegmental F0 pitch, duration, lexical tone, and nuclear tunes (Polyak et al. 2021; Kharitonov et al. 2022; Onda et al. 2025, 2026a, 2026b; Sanders et al. 2025; Ballier et al. 2026; Choi et al. 2026; Liang et al. 2026; Osakuade & King 2026; Shi et al. 2026; Vigneaux & Cole 2026; Yang et al. 2026). Continuous alternatives—hierarchical continuous prosody (Kenter et al. 2019), articulatory vocal-tract kinematics in SPARC and source-filter TTS (Aryal & Gutierrez-Osuna 2013; Cho et al. 2024; Bandekar et al. 2026), continuous speech tokenizers (Li et al. 2025b), non-VQ autoregressive synthesis in MELLE (Meng et al. 2025), hyperbolic audio source separation (Petermann et al. 2023), and hyperbolic speech fusion in HYFuse (Phukan et al. 2025)—are already published. We therefore explicitly classify continuous-versus-discrete voice prosody as prior art (`CLAIM_5 = SCOOPED_DO_NOT_CLAIM_NOVEL`) and treat it solely as motivation for the proposed recorded-speech benchmark in Section 6.

---

## 3. Materials, Genealogical Split, and Experimental Design

### 3.1 Corpus and Family-Disjoint Split

All `1,600` lexemes come from the pinned WOLD v4.2 CLDF release (Haspelmath & Tadmor 2009; DOI `10.5281/zenodo.21415389`), joined against Glottolog v5.4 (Hammarström et al. 2026; `10.5281/zenodo.24101243`) and Concepticon v3.5.0 (List et al. 2026; `10.5281/zenodo.24554925`) inside a read-only SQLite snapshot (`multilingual_topology_toy.sqlite`). Filtering kept non-loan (`is_loan = 0`) WOLD forms with valid UTF-8, `segment_count > 0`, and PanPhon segment hit rate `>= 0.75` across four balanced semantic fields (`The body`, `Animals`, `Kinship`, `The physical world`).

To control genealogical family membership and exact surface overlap (Guzmán Naranjo & Becker 2022), `20` Glottolog families were partitioned into `10` FIT families (`afro1255`, `atla1278`, `cari1283`, `indo1319`, `japo1237`, `maya1287`, `nakh1245`, `tung1282`, `turk1311`, `utoa1244`) and `10` held-out OOD TEST families (`arau1255`, `aust1307`, `mata1289`, `nada1235`, `otom1299`, `saha1256`, `sino1245`, `taik1256`, `ural1272`, `yeni1252`), sampling `20` lexemes per `(family, semantic_field)` cell (`800` FIT, `800` TEST; sampling frame SHA-256 `0ad05f57...`). Sealed `frm_experiment_gate.py split-disjointness` verified `0` Glottolog family overlap, `0` glottocode overlap, `0` exact surface overlap, and `0.0` normalized-token Jaccard overlap. Shared writing scripts (`625/800` OOD forms use Latin script), language contact, and unknown model-pretraining exposure remain unblocked by a genealogical split.

The unigram minimum-description-length (MDL; Creutz & Lagus 2007) morpheme vocabulary (`1,753` entries, SHA-256 `8ff74eba63fe0972...`) was trained exclusively on the `800` FIT lexemes (`0` held-out family rows, `0` test surface overlap, upstream table unused).

### 3.2 Native 31D FP64 Lorentz Manifold (`H^27 x H^2`), Codebook Clustering, and Reversible Packet Codec

For each lexeme, the `24` PanPhon articulatory feature means (`syl`, `son`, `cons`, `cont`, `delrel`, `lat`, `nas`, `strid`, `voi`, `sg`, `cg`, `ant`, `cor`, `distr`, `lab`, `hi`, `lo`, `back`, `round`, `velaric`, `tense`, `long`, `hitone`, `hireg`) were concatenated with `3` FIT-only MDL/phonological structural scalars (`n_morphemes`, `mdl_bits_per_char`, `segment_count`, matching the frozen `R1` runner specification in `data/r1_evidence/PREREGISTRATION_QMD_ROSETTA_TOKENIZER_01_R1.json`) to form a `27D` tangent vector `v` standardized strictly on FIT. Unlike flat 2D projections, the `CT-08` encoder embeds each lexeme into the product manifold `H^27 x H^2` represented in `28 + 3 = 31` FP64 ambient Lorentz coordinates:

1. **Continuous sheet `H^27` (`28D` ambient):** Intrinsic exponential map at the origin `exp_0(v / sqrt(27))` with smooth radial compression `r = 3.0 * tanh(||v|| / 3.0)` and Minkowski renormalization `-x_0^2 + ||x_{1:27}||^2 = -1`.
2. **Discrete hierarchy `H^2` (`3D` ambient):** Unsupervised divisive k-means tree (`59` leaves, `0%` semantic or family labels) embedded via exact `SO+(2,1)` boosts and rotations (`tau = 0.80`, `max_radius = 6.0`).

Across all `1,600` lexemes, the maximum hyperboloid constraint residual `|⟨x, x⟩_L + 1|` was `7.11e-15` (`3.55e-15` on the `800` OOD test lexemes, strictly below the `1e-12` tolerance), with programmatic AST verification confirming zero `2D` projection calls in tokenizer code.

While product-geodesic distances on `H^27 x H^2` are used in the `KILL-4` `2D` projection diagnostic (§4.3), all six codebook arms assign `K = 64` Voronoi cells via ordinary Euclidean k-means (`n_init = 10`, `seed = 20261215`) fit strictly on the `800` FIT lexemes (frozen `R1` k-means codebook pipeline). Specifically, `ARM_2` clusters column-standardized concatenated `31D` ambient Lorentz coordinates via Euclidean k-means; `ARM_1` clusters row-L2-normalized `W_E` vectors without column standardization; `ARM_0` and `ARM_3B` cluster column-standardized inputs; and `ARM_3`/`ARM_3C` cluster equal-variance `50/50` block-standardized concatenations without re-standardization. This Euclidean k-means assignment step matters both for designing the matched `31D` Euclidean PanPhon ablation and for interpreting any curvature contribution.

Maximum codebook index width is `log2(64) = 6.0` bits. Lossless UTF-8 recovery uses a reversible packet `struct.pack("<BH", cell_id, len(raw_utf8)) + raw_utf8` (`1`-byte cell ID, `2`-byte raw-length header, plus exact raw UTF-8 fallback payload). Consequently, `6.0` bits is strictly the maximum width of one of `64` codebook indices—not a `6`-bit-per-word compression rate or acoustic bitrate. Mean lossless test packet length is `11.6013` bytes (`9,281` bytes across `800` test lexemes) in every arm.

### 3.3 Frozen `Qwen3.5-4B` Extraction, SwiGLU Pullback, and Six Experimental Arms

Frozen `Qwen3.5-4B` (`bf16`, `723` named parameter tensors and `3` buffers, `d_model = 2560`, `d_mlp = 9216`, offline local cache of `Qwen/Qwen3.5-4B`, `0` network downloads) ran on an NVIDIA RTX PRO 6000 Blackwell (`sm_120`) under the label-free prefix `"Word: "` pooled across each lexeme's token span. Peak VRAM was `8872.36 MiB`, host VmHWM `9882.01 MiB` (sealed JSON key `host_rss_mb`, converted from Linux KiB by dividing by `1024`; `0 B` swap), total wall time `165.046 s` (`56.673 s` load, `6.257 s` forward). Pre- and post-run parameter/buffer SHA-256 digests matched byte-for-byte (`84b23c72dac20b2f...`, `weight_drift: false`), and executed null-toggle replays across `64` OOD lexemes on GPU plus all `800` OOD lexemes across five codebook arms yielded `max_null_toggle_diff_overall = 0.0`. Bare `Qwen3.5-4B` BPE `decode(encode(s))` failed exact string identity on `33/1600` WOLD forms (`1567/1600`), whereas our reversible packet codec achieved `1600/1600` (`100.0%`) across all arms.

Five depths were probed (`W_E`, `L07_EARLY`, `L15_ZONE2A`, `L19_ZONE2B`, `L31_MOUTH`). On `L15_ZONE2A` FIT activations, `Rosetta-8` selected `2` semantic-domain neurons per field (`1150, 7196` Body; `6321, 1658` Animals; `1745, 136` Kinship; `6044, 1177` Physical world) enforcing all-pairs correlation `|r_ij| < 0.50` across all `28/28` pairs (`max_abs_r_all28 = 0.3257`, `max_abs_r_cross = 0.1846`). The `H_P1` register-saturation guard evaluated `16` random `8`-neuron seeds per depth (ceiling `<= 0.72`).

Unlike Cheng et al.'s (2026) scaled orthogonal Procrustes rotation, our classical dual-weight SwiGLU pullback (`L07_EARLY -> L15_ZONE2A`) fits a centered unconstrained linear Ridge regression with an explicit intercept (`W_eff`, `bias_y`, exact `+1/n` leverage LOOCV selecting `lambda_rel = 0.1`) on FIT residual states, then right-multiplies by target `L15` `W_gate` and `W_up` rows to produce compact FP16 dual weights (`2 * 2560 * 2 = 10,240 B`) plus FP32 biases (`2 * 4 = 8 B`) totaling `10,248 B/neuron` (`81,984 B = 80.0625 KiB` stored parameters for `Rosetta-8`; `655,872 B = 640.50 KiB` for Top-64), requiring zero target-layer MLP weights loaded at evaluation time (construction reads the frozen target-layer gate and up-projection weight rows once offline).

Six equal-capacity (`K = 64`) arms were compared on four OOD tasks (`Task 1`: 4-way semantic majority vote; `Task 2`: PanPhon cosine `>= 0.917432` FIT median threshold against FIT cell prototype; `Task 3`: binary MDL complexity above FIT median `4.673658` bits/char; `Task 4`: joint `Task 1 & Task 2`):
- `ARM_0_RANDOM8_LEN`: `8` canonical random `L15` neurons + `4` surface/tokenization columns (`utf8_byte_len`, `char_len`, `bpe_token_count`, `utf8_bytes_per_bpe_token`), column-standardized on FIT (confound control).
- `ARM_1_FLAT_BPE`: `Qwen3.5-4B` `W_E` BPE subword embedding baseline, row-L2-normalized without column standardization (surface orthography).
- `ARM_2_CT08_LORENTZ`: Pure native `31D` FP64 ambient Lorentz (`H^27 x H^2`) PanPhon+MDL coordinates, column-standardized on FIT and clustered by Euclidean k-means.
- `ARM_3_QMD_ROSETTA_TOPO`: Equal-variance `50/50` block-standardized concatenation of `31D` ambient Lorentz coordinates and live `L15` `Rosetta-8` neurons.
- `ARM_3B_QMD_ROSETTA8_ONLY`: Live `L15` `Rosetta-8` neurons alone, column-standardized on FIT (ablation without Lorentz).
- `ARM_3C_QMD_PULLBACK_TOPO`: `80.0625 KiB` stored-parameter classical `L07 -> L15` SwiGLU centered-Ridge pullback fused `50/50` with `31D` ambient Lorentz coordinates.

### 3.4 Pre-Registered Statistical Gates and Hard Kill Conditions

Eight paired cells (`C1`–`C8`) were evaluated on `N = 800` OOD lexemes using exact two-sided rational McNemar tests, global Holm–Bonferroni correction (Holm 1979), magnitude-only Russo–Zou floors (`0.043301`; Russo & Zou 2020), separated directional checks, and exact `2^m` integer-difference tied-rank Wilcoxon signed-rank permutations across the `10` disjoint Glottolog families. Hard gates `KILL-1` through `KILL-5` were pre-registered in `PREREGISTRATION_QMD_ROSETTA_TOKENIZER_01_R1.json` before GPU launch.

---

## 4. Empirical Results

### 4.1 Equal-Capacity (`K = 64`) Codebook Results and Capacity-Dilution Measurement

Table 1 reports all six arms on the `N = 800` held-out OOD lexemes (`arm_summary_table.csv` and `qmd_rosetta_results.json`).

**Table 1.** *Equal-capacity (`K = 64`, 6.0-bit maximum index width) OOD codebook performance (`N = 800` held-out lexemes, `10` unseen Glottolog families; `800` FIT lexemes used for clustering; all arms `100.0%` UTF-8 round-trip, `11.6013 B` mean lossless packet).*

| Arm | Used Cells (Entropy Bits) | Task 1 Sem Acc | Task 1 CB AUROC | Task 1 Cont AUROC | Task 2 Phon Acc (Cos) | Task 3 Morph Acc (AUROC) | Task 4 Joint Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ARM_0_RANDOM8_LEN` | `57` (`5.410`) | `0.2600` | `0.4840` | `0.5172` | `0.3763` (`0.8913`) | `0.5463` (`0.6424`) | `0.0988` |
| `ARM_1_FLAT_BPE` | `45` (`4.393`) | `0.2500` | `0.5001` | `0.5397` | `0.4475` (`0.8975`) | `0.5825` (`0.6366`) | `0.0963` |
| `ARM_2_CT08_LORENTZ` | `57` (`5.292`) | `0.2413` | `0.5044` | `0.5340` | **`0.7588`** (`0.9348`) | `0.5450` (`0.6866`) | **`0.1838`** |
| `ARM_3_QMD_ROSETTA_TOPO` | `55` (`5.261`) | `0.2663` | `0.5303` | `0.5432` | `0.5775` (`0.9152`) | `0.5988` (`0.6534`) | `0.1425` |
| `ARM_3B_QMD_ROSETTA8_ONLY` | `59` (`5.393`) | `0.2438` | `0.5107` | `0.5344` | `0.4225` (`0.8919`) | `0.5350` (`0.6058`) | `0.1013` |
| `ARM_3C_QMD_PULLBACK_TOPO` | `54` (`5.202`) | `0.2413` | `0.5152` | `0.5484` | `0.6513` (`0.9219`) | `0.5225` (`0.6685`) | `0.1463` |

1. **Pre-registered semantic falsification (`KILL-1`, `KILL-2` FIRED):** Four-way semantic OOD accuracy stayed near the `0.25` chance floor across all arms (`ARM_3 = 0.2663`, `95%` Wilson CI `[0.2368, 0.2979]`; `ARM_0` `16`-seed median `0.2556`, range `0.2288–0.2900`). In `C1`, `ARM_3 - ARM_0 = +0.00625` (exact McNemar `p = 0.8165`, Holm `p = 1.0`, `5/10` families positive, exact Wilcoxon `W = 27.0, p = 251/256 = 0.9805`). Note that `p = 1.0` leaves equivalence to exact `0.25` untested, and `H_P1` remained unsaturated (`0.5068 <= 0.72`).
2. **Measured 50/50 fusion degradation (`ARM_3` vs `ARM_2`):** For this `50/50` block-variance fusion recipe on one frozen model (`Qwen3.5-4B`), one Glottolog split, and one main seed (`20261215`), combining live `L15` `Rosetta-8` semantic neurons with the fixed `K = 64` codebook reduced unseen-family Task 2 phonological accuracy by **`-18.13` percentage points** (`-145/800`, `0.7588 -> 0.5775`, degrading `10/10` unseen Glottolog families; `0/10` positive for `ARM_3`), while the observed `+2.50` percentage-point Task 1 shift in `C3` (`193/800 = 0.2413 -> 213/800 = 0.2663`, `150` gains vs `130` losses, `6/10` families positive) failed the pre-registered statistical gate (exact McNemar `p = 0.256139`, Holm `p = 1.0`). On pre-registered cell `C6` (Task 4 joint accuracy), `ARM_3` trailed `ARM_2` by **`-4.13` percentage points** (`-0.04125`, `0.1838 -> 0.1425`, `1/10` families positive, exact integer Wilcoxon `W = 4.5, p = 9/512 = 0.017578125`, exact McNemar `p = 0.023063`, non-passing global Holm-adjusted McNemar `p = 0.1153144944`). R1 evaluated `16` random-control seeds only for `ARM_0` and did not include a matched random-block fusion arm at the same `50/50` weighting, so alternative mechanisms remain compatible with this observation (§6). Because `ARM_3` used live `L15` states directly, no pullback approximation entered `ARM_3`; in the pullback arm `ARM_3C`, Task 1 moved from `0.2663` to `0.2413` while Task 2 scored `0.6513` and Task 4 scored `0.1463`, so `ARM_3C`'s Task 2/4 results do not isolate semantic fidelity.
3. **Articulatory Lorentz codebook vs flat BPE (`KILL-3` CLEARED):** `ARM_2` beat `ARM_1_FLAT_BPE` on Task 2 by **`+31.13` percentage points** (`0.7588` vs `0.4475`, `10/10` unseen Glottolog families positive in Table 3). Even after `50/50` fusion, `ARM_3` outperformed `ARM_1` on `C7` Task 2 (`+13.00` points, `9/10` families positive, exact McNemar `p = 2.37e-12`, Holm `p = 1.89e-11`, exact Wilcoxon `W = 1.5, p = 3/512 = 0.0059`) and `C5` Task 4 (`+4.63` points, `7` positive / `2` zero / `1` negative, Holm `p = 0.0341`, exact Wilcoxon `W = 1.0, p = 1/64 = 0.0156`). Because `ARM_2` receives PanPhon articulatory inputs (and assigns cells via Euclidean k-means on `31D` ambient Lorentz coordinates) whereas `ARM_1` receives surface BPE subwords, this contrast confounds PanPhon feature supervision with Lorentz curvature until an equal-bit `31D` Euclidean PanPhon+MDL Voronoi baseline is evaluated (§6).

**Table 2.** *Pre-registered `8`-cell paired statistical matrix (`N = 800`, `alpha = 0.05`, Russo–Zou floor `0.043301`; strict `global-multiplicity` exited `2` with `3/8` cells passing).*

| Cell ID | Comparison | `a / b / c / d` | Delta | Exact McNemar `p` | Holm Adj `p` | Dir | RZ | Pass | Fam Pos | Exact Int Wilcoxon `W` (`p`) |
|---|---|---|---:|---:|---:|---|---|---|---:|---:|
| `C1_ARM3_vs_ARM0_TASK1_SEM` | `ARM_3` vs `ARM_0` | `62 / 151 / 146 / 441` | `+0.00625` | `0.816506` | `1.000000` | T | F | F | `5/10` | `27.0` (`251/256 = 0.9805`) |
| `C2_ARM3_vs_ARM1_TASK1_SEM` | `ARM_3` vs `ARM_1` | `48 / 165 / 152 / 435` | `+0.01625` | `0.500381` | `1.000000` | T | F | F | `5/10` | `16.5` (`65/128 = 0.5078`) |
| `C3_ARM3_vs_ARM2_TASK1_SEM` | `ARM_3` vs `ARM_2` | `63 / 150 / 130 / 457` | `+0.02500` | `0.256139` | `1.000000` | T | F | F | `6/10` | `12.5` (`33/128 = 0.2578`) |
| `C4_ARM3_vs_ARM0_TASK4_JOINT` | `ARM_3` vs `ARM_0` | `23 / 91 / 56 / 630` | `+0.04375` | `0.004872` | `0.034102` | T | T | **T** | `9/10` | `9.5` (`35/512 = 0.0684`) |
| `C5_ARM3_vs_ARM1_TASK4_JOINT` | `ARM_3` vs `ARM_1` | `12 / 102 / 65 / 621` | `+0.04625` | `0.005185` | `0.034102` | T | T | **T** | `7/10` | `1.0` (`1/64 = 0.0156`) |
| `C6_ARM3_vs_ARM2_TASK4_JOINT` | `ARM_3` vs `ARM_2` | `31 / 83 / 116 / 570` | `-0.04125` | `0.023063` | `0.115314` | F | F | F | `1/10` | `4.5` (`9/512 = 0.0176`) |
| `C7_ARM3_vs_ARM1_TASK2_PHON` | `ARM_3` vs `ARM_1` | `298 / 164 / 60 / 278` | `+0.13000` | `2.37e-12` | `1.89e-11` | T | T | **T** | `9/10` | `1.5` (`3/512 = 0.0059`) |
| `C8_ARM3_vs_ARM1_TASK3_MORPH` | `ARM_3` vs `ARM_1` | `303 / 176 / 163 / 158` | `+0.01625` | `0.514622` | `1.000000` | T | F | F | `7/10` | `7.0` (`9/64 = 0.1406`) |

**Table 3.** *Per-family held-out OOD breakdown across all `10` disjoint Glottolog families (`80` lexemes per family; verbatim from `family_ood_breakdown.csv`, including `ARM_1` Task 2 and exact script labels).*

| Family (`ID`) | Scripts | `ARM_1` T2 | `ARM_2` T2 | `ARM_3` T2 | `ARM_3C` T2 | `ARM_0` T4 | `ARM_1` T4 | `ARM_2` T4 | `ARM_3` T4 | `ARM_3C` T4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Austronesian (`aust1307`) | `LATIN` | `0.6000` | `0.9750` | `0.8000` | `0.9250` | `0.1375` | `0.1250` | `0.3125` | `0.1750` | `0.2750` |
| Otomanguean (`otom1299`) | `LATIN` | `0.3875` | `0.8125` | `0.6250` | `0.7125` | `0.0875` | `0.1000` | `0.1625` | `0.1000` | `0.1750` |
| Tai-Kadai (`taik1256`) | `SE_ASIAN_UNSPACED` | `0.2250` | `0.4375` | `0.2500` | `0.3750` | `0.0250` | `0.0625` | `0.1250` | `0.1125` | `0.1125` |
| Sino-Tibetan (`sino1245`) | `CJK,IPA_PHONETIC,LATIN` | `0.4500` | `0.7750` | `0.5250` | `0.6875` | `0.1250` | `0.0875` | `0.2500` | `0.1750` | `0.2250` |
| Uralic (`ural1272`) | `CYRILLIC` | `0.4250` | `0.4875` | `0.4125` | `0.4125` | `0.1625` | `0.0625` | `0.0750` | `0.0625` | `0.1125` |
| Yeniseian (`yeni1252`) | `IPA_PHONETIC,LATIN` | `0.2750` | `0.5750` | `0.4375` | `0.5375` | `0.0875` | `0.0625` | `0.1500` | `0.1750` | `0.0625` |
| Saharan (`saha1256`) | `LATIN` | `0.5500` | `0.9375` | `0.7500` | `0.7500` | `0.0875` | `0.0875` | `0.2125` | `0.1625` | `0.1375` |
| Araucanian (`arau1255`) | `LATIN` | `0.5500` | `0.8875` | `0.7125` | `0.7750` | `0.1000` | `0.0875` | `0.1750` | `0.1250` | `0.1125` |
| Mataguayan (`mata1289`) | `LATIN` | `0.5875` | `0.9500` | `0.8250` | `0.8250` | `0.1375` | `0.1625` | `0.2500` | `0.2375` | `0.1500` |
| Naduhup (`nada1235`) | `IPA_PHONETIC,LATIN` | `0.4250` | `0.7500` | `0.4375` | `0.5125` | `0.0375` | `0.1250` | `0.1250` | `0.1000` | `0.1000` |

**Table 4.** *Pre-registered hard kill-gate ledger (`PVFT-QMD-ROSETTA-TOKENIZER-01`, `R1`).*

| Kill Gate | Status | Measured Evidence |
|---|---|---|
| `KILL_1_CONFOUND_OR_H_P1_SATURATION` | **FIRED** | `C1` failed (`+0.00625`, Holm `p = 1.0`); `H_P1` stayed unsaturated (`0.5068 <= 0.72`); `C4` passed (`+0.04375`, Holm `p = 0.0341`). |
| `KILL_2_GLOTTOLOG_FAMILY_OOD_COLLAPSE` | **FIRED** | `ARM_3` Task 1 `0.2663 <= 0.30` and codebook macro AUROC `0.5303 < 0.60`. |
| `KILL_3_FLAT_BPE_DOMINANCE` | **CLEARED** | `ARM_3` beat `ARM_1` on `C5` Task 4 (`+0.04625`, Holm `p = 0.0341`); supporting observation `C7` Task 2 (`+0.1300`, Holm `p = 1.89e-11`, `9/10` families). |
| `KILL_4_2D_PROJECTION_DISTORTION_TRAP` | **CLEARED** | `two_d_used_in_tokenizer_math = false`, max residual `7.11e-15 < 1e-12`, minimum `2D` `Recall@10` loss `68.98%`. |
| `KILL_5_UTF8_OR_WEIGHT_DRIFT_INTEGRITY` | **CLEARED** | `1600/1600` (`100.0%`) UTF-8 round-trip on all arms, `weight_drift = false`, executed `max_null_toggle_diff = 0.0`. |

Under the dual-scope FRM ratchet, lexeme-level (`N = 800`) pairing gave `PASS_LOCAL_ONLY` over `ARM_0` for `ARM_2` (`+0.0850`) and `ARM_3` (`+0.04375`) and `FAIL_INVARIANT` for `ARM_1` (`-0.0025`). Under `10`-family clustering, all evaluated arms (`ARM_1`, `ARM_2`, `ARM_3`) downgraded to `EXPLORATORY_CLUSTERED_UNITS`.

![Figure 1: Equal-budget K=64 arm performance and depth resonance](figures/fig1_rosetta_arms_depth_resonance.png)

*Figure 1.* Sealed Blackwell `R1` arm accuracy across Tasks 1–4 and `Qwen3.5-4B` depth-resonance profiles (byte-identical copy from `figures/fig1_rosetta_arms_depth_resonance.png`, zero textual metadata chunks; 300-DPI rendering documented by sealed `plot_manifest.json`).

### 4.2 Frozen-LLM Depth Resonance and Classical SwiGLU Pullback

Across the five sampled depths in frozen `Qwen3.5-4B` (Table 5), `L19_ZONE2B` achieved the highest macro-AUROC across four separately selected `k <= 8` low-correlation feature sets—one per text-derived PanPhon target (`nas = 0.8946`, `voi = 0.7816`, `lab = 0.7805`, `hi = 0.7079`, macro-AUROC `0.7912`; frozen `R1` depth-probe evaluation)—compared with `W_E` (`0.6762`), `L07` (`0.6272`), `L15` (`0.6223`), and `L31` (`0.6844`). Because up to `8` features were selected independently for each of the four axes, the run does not establish a single shared 8-neuron set. On the separate four-way bare-word semantic task, `L19` reached only `0.5561` at `k = 8` (`0.5671` at `k = 32`). Because `625/800` OOD test lexemes use Latin script and no matched script/grapheme control was run, whether or how much Latin grapheme identity contributes to `L19` `0.7912` is undetermined (§6).

**Table 5.** *Depth-resolved OOD probing in frozen `Qwen3.5-4B` (`N = 800` held-out lexemes; `depth_resonance_and_pullback.csv`; PanPhon column averages four separate `k <= 8` per-axis selections).*

| Depth | Dim | Sem `k = 1` | Sem `k = 8` | Sem `k = 32` | `Random-8` Med (Max) | `k8 - Rand8` | PanPhon `k <= 8`/axis (`nas` / `voi` / `lab` / `hi`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `W_E` | `2560` | `0.5054` | `0.5229` | `0.5390` | `0.5110` (`0.5334`) | `+0.0118` | `0.6762` (`0.7209` / `0.6531` / `0.6489` / `0.6818`) |
| `L07_EARLY` | `9216` | `0.5315` | `0.5327` | `0.5484` | `0.5126` (`0.5565`) | `+0.0201` | `0.6272` (`0.6569` / `0.6829` / `0.5744` / `0.5944`) |
| `L15_ZONE2A` | `9216` | `0.5253` | `0.5303` | `0.5375` | `0.5068` (`0.5576`) | `+0.0235` | `0.6223` (`0.7040` / `0.6005` / `0.6040` / `0.5807`) |
| `L19_ZONE2B` | `9216` | `0.5178` | `0.5561` | `0.5671` | `0.5101` (`0.5352`) | `+0.0460` | **`0.7912`** (`0.8946` / `0.7816` / `0.7805` / `0.7079`) |
| `L31_MOUTH` | `9216` | `0.5249` | `0.5271` | `0.5284` | `0.5015` (`0.5241`) | `+0.0256` | `0.6844` (`0.7668` / `0.6913` / `0.6182` / `0.6612`) |

Table 6 reports the classical `L07_EARLY -> L15_ZONE2A` centered-Ridge SwiGLU pullback targeting the `L15` semantic-domain neurons (not applied to `L19` articulatory targets; the `64`-target linear gate baseline uses half the stored weight budget of the dual-weight SwiGLU sensor, and `8`-vs-`64` quotations differ in denominator and budget).

**Table 6.** *Classical `L07_EARLY -> L15_ZONE2A` centered-Ridge SwiGLU cross-layer pullback on `N = 800` OOD lexemes (`10,240 B` FP16 weights + `8 B` FP32 biases = `10,248 B/neuron` stored learned parameters, zero target-layer MLP weights loaded at evaluation time; construction reads the frozen target-layer gate and up-projection weight rows once offline).*

| Method | Target Set (`L15`) | Stored Sensor Parameters* | Held-Out OOD Median Spearman `r` |
|---|---:|---:|---:|
| Classical FP16/FP32 SwiGLU Pullback (`Rosetta-8`) | `8` neurons | `81,984 B` (`80.0625 KiB`) | **`+0.7049`** |
| Classical FP16/FP32 SwiGLU Pullback (Top-64) | `64` neurons | `655,872 B` (`640.50 KiB`) | `+0.6710` |
| Linear Gate Pre-Activation Pullback (Top-64) | `64` neurons | `327,936 B` (`320.25 KiB`) | `+0.1167` |
| Naive Raw Index Transfer (`L07` Same Index) | `64` neurons | `0 B` | `-0.0358` |
| Matched Random Direction Baseline | `64` neurons | `0 B` (seed-reconstructible) | `-0.0158` |

*\*Stored learned sensor parameter bytes only—not comparable runtime memory. At evaluation time, the scorer materializes a `2560 x 64` float64 random projection matrix (`1,310,720 B` before output) for the random-direction baseline.*

### 4.3 Dataset-Specific `2D` Projection Distortion Diagnostic (`KILL-4`)

Table 7 tabulates the four `2D` Euclidean diagnostic projections against native `31D` FP64 `H^27 x H^2` product-geodesic distances on the `800` OOD WOLD lexemes (`projection_2d_distortion_audit.csv`). Classical MDS preserved the highest pairwise rank correlation (`0.8952`) yet still lost `68.98%` of `k = 10` nearest neighbors (`Recall@10 = 0.3103`) and incurred `111` Betti-0 `L1` distortion; `2D` PCA lost `91.10%` (`Recall@10 = 0.0890`). Native `Recall@10 = 1.0000` reflects self-comparison against the reference geodesic metric, and the `68.98%–91.10%` range applies strictly to these four Euclidean maps on these `800` vectors (not a theorem over all `2D` embeddings, and distinct from temporal speech-codec quantization).

**Table 7.** *Dataset-specific `2D` projection distortion audit on `N = 800` held-out WOLD PanPhon vectors (`KILL-4`).*

| Geometry | Dim | `Recall@10` | `Recall@10` Loss | `Recall@20` | Geodesic Spearman `r` | Gromov `2*delta/diam` | Betti-0 (`q02,q05,q10,q20`) | Betti-0 `L1` | Tokenizer Math |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| `Native_FP64_Lorentz24D` | `31` | `1.0000` | `0.0000` | `1.0000` | `1.0000` | `0.2127` | `106, 30, 8, 2` | `0` | `true` |
| `2D_Classical_MDS` | `2` | `0.3103` | `0.6898` | `0.4038` | `0.8952` | `0.3121` | `22, 7, 5, 1` | `111` | `false` |
| `2D_Isomap` | `2` | `0.2775` | `0.7225` | `0.3766` | `0.5572` | `0.3133` | `95, 19, 7, 5` | `26` | `false` |
| `2D_Spectral` | `2` | `0.1141` | `0.8859` | `0.1649` | `0.6089` | `0.0944` | `80, 30, 21, 11` | `48` | `false` |
| `2D_PCA` | `2` | `0.0890` | `0.9110` | `0.1319` | `0.5150` | `0.1698` | `57, 22, 10, 4` | `61` | `false` |

![Figure 2: Native 31D FP64 Lorentz vs 2D projection distortion and SwiGLU pullback](figures/fig2_lorentz24d_vs_2d_distortion_pullback.png)

*Figure 2.* Sealed Blackwell `R1` `2D` projection distortion audit and `L07 -> L15` classical SwiGLU pullback correlation distribution (byte-identical copy from `figures/fig2_lorentz24d_vs_2d_distortion_pullback.png`, zero textual metadata chunks; 300-DPI rendering documented by sealed `plot_manifest.json`).

---

## 5. Audio Demonstrations ("Show and Tell") and Acoustic Illustration

To make the sealed FIT-only codebook prototypes, registered `KILL-4` geometry, and motivating prosody mechanism directly inspectable by ear, we generated five offline `22.05 kHz`, `16`-bit PCM mono WAV tracks (plus four standalone `show_only` A/B tracks) using deterministic Klatt-style source-filter vocal-tract synthesis, pure-NumPy/SciPy YIN and normalized-autocorrelation F0 tracking, TD-PSOLA 4-level staircase resynthesis, and local offline neural Piper narration (`en_US-lessac-medium.onnx`; verified standalone by [scripts/test_public_repo.py](scripts/test_public_repo.py)). All tracks are playable offline with complete timestamped verbatim transcripts in [audio_demos/index.html](audio_demos/index.html) and indexed with exact SHA-256 checksums, FIT-only cell member lists, and RMS/peak loudness in [audio_demos/audio_demos_manifest.json](audio_demos/audio_demos_manifest.json).

**Epistemic Labeling & Zero-Leakage Disclosure:** Demos 1–2 are **deterministic vocal-tract sonifications** (`SONIFICATION_OF_SEALED_WOLD_CSV`) using strictly **FIT/train-split cell prototypes** (`audio_demos/fit_only_cell_prototypes.json`, `0` held-out family or lexeme overlap, `192/192` FIT-only prototypes across `ARM_1`, `ARM_2`, and `ARM_3`), paired with the native Blackwell `sm_120` `L15` Rosetta-8 feature and centroid witness (`audio_demos/arm3_blackwell_feature_witness.json`, Blackwell `sm_120` replay witness). Verification separates pure-CPU checks from the recorded Blackwell replay summary explicitly: pure-CPU verification pins `data/r1_evidence/per_lexeme_ood_predictions.csv` (strictly `800` held-out OOD lexemes and zero FIT rows) by exact SHA-256, reconciles all arm/family aggregates plus individual Demo 1–2 rows from that CSV, verifies `192/192` FIT-only prototypes, reconstructs `64/64` `ARM_3` FIT centroid Rosetta-8 slices (`< 1e-12`), and verifies exact float64 ID-keyed `800/800` OOD Rosetta-8 vector binding/alignment; full 39D `ARM_3` k-means assignment parity (`800/800` FIT and `800/800` OOD) requires the external unbundled 31D Lorentz WOLD vectors and is attributed to the recorded Blackwell `sm_120` replay summary in `audio_demos/arm3_blackwell_feature_witness.json`, with vocal-tract standardization computed strictly on FIT. Demo 3 sonifies the held-out anchor and actual held-out 5-nearest neighbors under the exact registered `R1` `segment_count` geometry (`2D PCA Recall@10 = 0.0890`, `91.10%` loss; individual OOD vectors scaled with FIT statistics, not cell prototypes) using a disclosed contrast-selected Latin-script anchor (`396925` Hup `ʔãh`, maximizing the native-31D vs 2D-PCA mean PanPhon cosine gap subject to disjoint 5-NN sets). Demo 4 is an **explicitly labeled acoustic mechanism illustration** (`ACOUSTIC_MECHANISM_ILLUSTRATION`) of continuous pitch gliding versus 4-level staircase quantization; it is **not** a measurement from `blind_qmd_rosetta_tokenizer_toy_20261215`.

**Table 8.** *Playable offline Show-and-Tell audio demos (`22,050 Hz`, `16`-bit PCM mono WAV).*

| Demo | Evidence Class | Full Track (`duration`, `RMS`) | Standalone A/B (`duration`) | Contents & Exact Provenance |
|---|---|---|---|---|
| **Demo 0** | `SPOKEN_SUMMARY_OF_SEALED_RESULTS_AND_PRIOR_ART` | [demo0_tell_executive_briefing.wav](audio_demos/demo0_tell_executive_briefing.wav) (`155.01 s`, `-20.04 dBFS`) | — | Spoken briefing leading directly with `1,600`-lexeme scope (`800` FIT + `800` OOD), prior-art credits, `KILL-1/2` falsification, `3/8` multiplicity, `EXPLORATORY_CLUSTERED_UNITS`, `6`-bit index vs `11.6013 B` packet, `-18.13 pp` Task 2 delta, `+2.50 pp` non-significant Task 1 shift (`193/800 -> 213/800`, `150` gains vs `130` losses across all `10` families, `6/10` improved, McNemar `0.256139`, Holm `1.0`), Task 4 `C6` paired Wilcoxon (`W = 4.5, p = 9/512 = 0.017578125`) and non-passing Holm (`0.1153144944`), and four required follow-ups. |
| **Demo 1** | `SONIFICATION_OF_SEALED_WOLD_CSV` | [demo1_show_and_tell_unseen_family_lorentz_vs_bpe.wav](audio_demos/demo1_show_and_tell_unseen_family_lorentz_vs_bpe.wav) (`125.24 s`, `-19.52 dBFS`) | [demo1_show_only.wav](audio_demos/demo1_show_only.wav) (`13.54 s`) | `4` unseen-family lexemes (`arm2_t2 = 1`, `arm1_t2 = 0`; strictly FIT-only prototypes): `404358` Hawaiian (`hawa1245`, `aust1307`, `umauma`, FIT `c2=15` cos `0.9480` vs `c1=43` cos `0.8436`), `390917` Mezquital Otomi (`mezq1235`, `otom1299`, `'bomu`, `c2=25` `0.9278` vs `c1=50` `0.7816`), `398504` Central Kanuri (`cent2050`, `saha1256`, `kùwúì`, `c2=38` `0.9790` vs `c1=57` `0.7220`), `393919` Manange (`mana1288`, `sino1245`, `3mʷo_mi)`, `c2=15` `0.9689` vs `c1=13` `0.8350`). |
| **Demo 2** | `SONIFICATION_OF_SEALED_WOLD_CSV` | [demo2_show_and_tell_capacity_dilution_tax.wav](audio_demos/demo2_show_and_tell_capacity_dilution_tax.wav) (`167.84 s`, `-19.77 dBFS`) | [demo2_show_only.wav](audio_demos/demo2_show_only.wav) (`13.54 s`) | `4` unseen-family lexemes (`arm2_t2 = 1`, `arm3_t2 = 0`; strictly FIT-only prototypes): `454309` Indonesian (`indo1316`, `aust1307`, `membeku`, FIT `c2=25` cos `0.9624` vs `c3=7` cos `0.8957`), `397846` Mezquital Otomi (`mezq1235`, `otom1299`, `ndäni`, `c2=1` `0.9622` vs `c3=11` `0.8900`), `392015` Manange (`mana1288`, `sino1245`, `1tsʰo`, `c2=37` `0.9790` vs `c3=21` `0.8959`), `453399` Thai (`thai1261`, `taik1256`, `มัน`, `c2=46` `0.9497` vs `c3=45` `0.8182`). |
| **Demo 3** | `SONIFICATION_OF_SEALED_WOLD_CSV` | [demo3_show_and_tell_2d_flat_distortion.wav](audio_demos/demo3_show_and_tell_2d_flat_distortion.wav) (`85.12 s`, `-19.71 dBFS`) | [demo3_show_only.wav](audio_demos/demo3_show_only.wav) (`7.02 s`) | Contrast-selected Latin anchor `396925` Hup (`hupd1244`, `nada1235`, `ʔãh`, exact R1 `segment_count` geometry): native `31D` Lorentz 5-NN (`397396, 391753, 399293, 395835, 452788`, mean PanPhon cos `0.9335`) vs `2D` PCA 5-NN (`401472, 397567, 403268, 396900, 400312`, mean cos `0.6368`). |
| **Demo 4** | `ACOUSTIC_MECHANISM_ILLUSTRATION` | [demo4_show_and_tell_voice_prosody_gliding_vs_stepping.wav](audio_demos/demo4_show_and_tell_voice_prosody_gliding_vs_stepping.wav) (`76.69 s`, `-19.15 dBFS`) | [demo4_show_only.wav](audio_demos/demo4_show_only.wav) (`16.41 s`) | Pair A: Klatt `/a/->/i/->/u/->/a/` smooth F0 glide vs `220 ms` `4`-level staircase. Pair B: declarative Piper English phrase natural prosody vs `240 ms` TD-PSOLA `4`-level staircase (`140.52, 191.76, 227.99, 264.59 Hz`; independent autocorrelation `263/271 = 97.0%` within `50` cents, median error `7.00` cents vs `79/282 = 28.0%`, `88.93` cents natural; YIN `258/265 = 97.4%`, `6.61` cents vs `78/271 = 28.8%`, `93.49` cents natural). |

![Figure 3: Wideband spectrograms for Demos 1-3](figures/fig3_audio_demos_spectrograms_and_f0.png)

*Figure 3.* Wideband spectrograms (`22.05 kHz`, 300 DPI via `pHYs` chunk, zero textual metadata chunks) for Demo 1 (Hawaiian `umauma`, `lex_id=404358`: `ARM_2` FIT prototype `F1/F2 = 491/1079 Hz`, cos `0.948` vs `ARM_1` FIT prototype `557/1545 Hz`, cos `0.844`), Demo 2 (Manange `1tsʰo`, `lex_id=392015`: `ARM_2` FIT cell 37 preserves high-frequency frication `0.65`, cos `0.979` while `ARM_3` FIT cell 21 drops frication to `0.28`, cos `0.896`), and Demo 3 (contrast-selected Hup anchor `396925` `ʔãh` under exact R1 `segment_count` geometry: consistent glottal/nasal native `31D` neighborhood cos `0.93` vs abrupt `2D` PCA aliasing drop cos `0.64`).

![Figure 4: Acoustic mechanism illustration of continuous prosody glide vs staircase stepping](figures/fig4_prosody_continuous_vs_staircase_f0.png)

*Figure 4.* Acoustic mechanism illustration (`Demo 4`, not sealed WOLD data; 300 DPI via `pHYs` chunk, zero textual metadata chunks) contrasting continuous Klatt vocal-tract gliding (top) and natural declarative Piper spoken intonation (bottom-left) against coarse `4`-level staircase F0 quantization on `[140.52, 191.76, 227.99, 264.59] Hz` (TD-PSOLA bottom-right: independent normalized-autocorrelation `263/271 = 97.0%` of voiced frames within `50` cents, median error `7.00` cents vs `79/282 = 28.0%`, `88.93` cents natural; YIN `258/265 = 97.4%`, `6.61` cents vs `78/271 = 28.8%`, `93.49` cents natural).

---

## 6. Limitations, Required Ablations, and Proposed Recorded-Speech Next Step

Both independent audits identified methodological confounds that bound our claims and define the required experimental backlog before higher-tier venue submission:

1. **Equal-bit `31D` Euclidean PanPhon+MDL Voronoi ablation (required to separate curvature from PanPhon supervision):** `ARM_2` (`0.7588`) beat `ARM_1` (`0.4475`), but `ARM_1` used surface BPE orthography rather than PanPhon vectors, and `ARM_2` assigned cells via Euclidean k-means on `31D` ambient Lorentz coordinates. Isolating whether negative Lorentz curvature adds value over Euclidean quantization requires a matched `K = 64` `31D` Euclidean PanPhon+MDL Voronoi arm under identical scoring and family splits.
2. **Script and grapheme de-confounding of `L19` (`0.7912`):** Because `625/800` OOD test lexemes are written in Latin script and no matched control was evaluated, whether or how much Latin grapheme-to-phoneme regularities contribute to `L19` per-axis selectivity is undetermined. Next runs must evaluate `L19` strictly on non-Latin scripts (`taik1256` Thai, `ural1272` Cyrillic, `sino1245` CJK) and control for surface character identity.
3. **Pullback scope and matched linear budget:** The `81,984 B` stored-parameter classical SwiGLU centered-Ridge pullback targeted `L15` semantic-domain neurons within a single model (`Qwen3.5-4B`), and the `64`-target linear gate baseline (`327,936 B`) used half the stored weight bytes of the `655,872 B` `64`-target dual-weight SwiGLU sensor (and `4x` the `81,984 B` `8`-target sensor). Future work should test matched-byte linear/MLP baselines, apply the sensor directly to `L19` phonological targets, and replicate across multiple LLM families and seeds.
4. **Context, bit-rate sweep, and random-block fusion controls:** The `-18.13` percentage-point (`-145/800`) degradation was measured at one codebook size (`K = 64`), one `50/50` block weighting, one frozen model, one Glottolog split, one main seed, and bare isolated words. Sweeping `K in {64, 256, 1024}`, varying block weights, adding a matched random-block variance control, testing sentence-contextualized prompts, and replicating across LLM families are required to separate capacity crowding from bare-word semantic noise.
5. **Proposed recorded-speech prosody benchmark (required for Interspeech / *Journal of Phonetics*; no dated speech registration or freeze exists yet):** Any claim about voice prosody continuity requires a separately registered benchmark on recorded speech waveforms across tonal and intonational languages (e.g., Mandarin, Yorùbá, English nuclear tunes), evaluated at strictly matched bitrates and decoders against SPARC (Cho et al. 2024), MELLE (Meng et al. 2025), Mimi (Défossez et al. 2024), EnCodec (Défossez et al. 2023), and Phonological Tokenizer (Onda et al. 2026a) on voiced F0 RMSE, voicing-boundary F1, phone duration error, articulator-trajectory error, and blind ABX perceptual listening tests.

---

## 7. References

*(All `95` entries below are deduplicated, alphabetized word-by-word, and formatted to the Unified Style Sheet for Linguistics: `89` live-verified records from [novelty_audit_codex.json](audits/novelty_audit_codex.json) and/or [novelty_audit_gemini.json](audits/novelty_audit_gemini.json), `1` primary coinage record [Dravid et al. 2023], plus `5` statistical and dataset references pinned in sealed `L5`.)*

Ameisen, Emmanuel, Jack Lindsey, Adam Pearce, Wes Gurnee, Nicholas L. Turner, Brian Chen, Craig Citro, David Abrahams, Shan Carter, Basil Hosmer, Jonathan Marcus, Michael Sklar, Adly Templeton, Trenton Bricken, Callum McDougall, Hoagy Cunningham, Thomas Henighan, Adam Jermyn, Andy Jones, Andrew Persic, Zhenyi Qi, T. Ben Thompson, Sam Zimmerman, Kelley Rivoire, Thomas Conerly, Chris Olah & Joshua Batson. 2025. Circuit tracing: Revealing computational graphs in language models. *Transformer Circuits Thread*, Anthropic. https://transformer-circuits.pub/2025/attribution-graphs/methods.html.

Aryal, Sandesh & Ricardo Gutierrez-Osuna. 2013. Articulatory inversion and synthesis: Towards articulatory-based modification of speech. In *Proceedings of the 2013 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*. 7952–7956. https://doi.org/10.1109/icassp.2013.6639213.

Astrach, Gal & Yuval Pinter. 2025. Probing subphonemes in morphology models. In *Findings of the Association for Computational Linguistics: ACL 2025*. 12954–12961. https://aclanthology.org/2025.findings-acl.672/.

Ballier, Nicolas, Artem Saloev, Erin Pacquetet & Taylor Arnold. 2026. Is prosody encoded in the neural audio codec Mimi? In *Proceedings of Speech Prosody 2026*. 569–573. https://www.isca-archive.org/speechprosody_2026/ballier26_speechprosody.html.

Bandekar, Jesuraj, Shinji Watanabe & Prasanta Kumar Ghosh. 2026. Articulatory source-filter TTS: Physically grounded control through vocal tract kinematics. arXiv preprint. https://arxiv.org/abs/2610.00735.

Bharadwaj, Akash, David Mortensen, Chris Dyer & Jaime Carbonell. 2016. Phonologically aware neural model for named entity recognition in low resource transfer settings. In *Proceedings of the 2016 Conference on Empirical Methods in Natural Language Processing (EMNLP 2016)*. 1462–1472. https://doi.org/10.18653/v1/D16-1153.

Bjerva, Johannes. 2024. The role of typological feature prediction in NLP and linguistics. *Computational Linguistics* 50(2). 781–794. https://aclanthology.org/2024.cl-2.8/.

Blasi, Damián E., Søren Wichmann, Harald Hammarström, Peter F. Stadler & Morten H. Christiansen. 2016. Sound–meaning association biases evidenced across thousands of languages. *Proceedings of the National Academy of Sciences* 113(39). 10818–10823. https://doi.org/10.1073/pnas.1605782113.

Browman, Catherine P. & Louis M. Goldstein. 1986. Towards an articulatory phonology. *Phonology Yearbook* 3. 219–252. https://www.cambridge.org/core/journals/phonology/article/abs/towards-an-articulatory-phonology/0DD9DFF7A4E34DB2F9DD651F1FD6FDBC.

Browman, Catherine P. & Louis Goldstein. 1992. Articulatory phonology: An overview. *Phonetica* 49(3–4). 155–180. https://doi.org/10.1159/000261913.

Chari, Tara & Lior Pachter. 2023. The specious art of single-cell genomics. *PLOS Computational Biology* 19(8). e1011288. https://doi.org/10.1371/journal.pcbi.1011288.

Chen, Sanyuan, Chengyi Wang, Zhengyang Chen, Yu Wu, Shujie Liu, Zhuo Chen, Jinyu Li, Naoyuki Kanda, Takuya Yoshioka, Xiong Xiao, Jian Wu, Long Zhou, Shuo Ren, Yanmin Qian, Yao Qian, Jian Wu, Michael Zeng, Xiangzhan Yu & Furu Wei. 2022. WavLM: Large-scale self-supervised pre-training for full stack speech processing. *IEEE Journal of Selected Topics in Signal Processing* 16(6). 1505–1518. https://doi.org/10.1109/jstsp.2022.3188113.

Cheng, Vivien, Jerry Liu, Morris Yau & Chris Ré. 2026. Plato's Key. Stanford Hazy Research, public research note, 25 November 2026. https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key.

Cho, Cheol Jun, Peter Wu, Tejas S. Prabhune, Dhruv Agarwal & Gopala K. Anumanchipalli. 2024. Coding speech through vocal tract kinematics. *IEEE Journal of Selected Topics in Signal Processing* 18(8). 1427–1440. https://doi.org/10.1109/jstsp.2024.3497655.

Choi, Jeongsoo, Ji-Hoon Kim, Shujie Hu & Joon Son Chung. 2026. ProsoCodec: Prosody-oriented speech codec for voice conversion. In *Proceedings of Interspeech 2026*. 1985–1990. https://www.isca-archive.org/interspeech_2026/choi26d_interspeech.html.

Clements, G. N. 1985. The geometry of phonological features. *Phonology Yearbook* 2. 225–252. https://www.cambridge.org/core/journals/phonology/article/abs/geometry-of-phonological-features/B9DC449706DDB5ACCA43AA885929B22C.

Colombo, Alessio & Melika Ayoughi. 2026. Geometry-aware hyperbolic residual-quantized variational autoencoders. *Beyond Euclidean Workshop, ECCV 2026* (arXiv preprint). https://arxiv.org/abs/2609.26342v2.

Creutz, Mathias & Krista Lagus. 2007. Unsupervised models for morpheme segmentation and morphology learning. *ACM Transactions on Speech and Language Processing* 4(1). 1–34. https://doi.org/10.1145/1187415.1187418.

de Varda, Andrea Gregor & Carlo Strapparava. 2021. A layered bridge from sound to meaning: Investigating cross-linguistic phonosemantic correspondences. In *Proceedings of the 43rd Annual Meeting of the Cognitive Science Society*. 1029–1035. https://escholarship.org/uc/item/30n278w5.

Défossez, Alexandre, Jade Copet, Gabriel Synnaeve & Yossi Adi. 2023. High fidelity neural audio compression. *Transactions on Machine Learning Research*. https://openreview.net/forum?id=ivCd8z8zR2.

Défossez, Alexandre, Laurent Mazaré, Manu Orsini, Amélie Royer, Patrick Pérez, Hervé Jégou, Edouard Grave & Neil Zeghidour. 2024. Moshi: A speech-text foundation model for real-time dialogue. arXiv preprint. https://arxiv.org/abs/2410.00037.

Dingemanse, Mark, Damián E. Blasi, Gary Lupyan, Morten H. Christiansen & Padraic Monaghan. 2015. Arbitrariness, iconicity, and systematicity in language. *Trends in Cognitive Sciences* 19(10). 603–615. https://doi.org/10.1016/j.tics.2015.07.013.

Dingemanse, Mark, Will Schuerman, Eva Reinisch, Sylvia Tufvesson & Holger Mitterer. 2016. What sound symbolism can and cannot do: Testing the iconicity of ideophones from five languages. *Language* 92(2). e117–e133. https://doi.org/10.1353/lan.2016.0034.

Dravid, Amil, Yossi Gandelsman, Alexei A. Efros & Assaf Shocher. 2023. Rosetta neurons: Mining the common units in a model zoo. In *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV 2023)*. 1934–1943. https://openaccess.thecvf.com/content/ICCV2023/papers/Dravid_Rosetta_Neurons_Mining_the_Common_Units_in_a_Model_Zoo_ICCV_2023_paper.pdf.

Dravid, Amil, Yasaman Bahri, Alexei A. Efros & Yossi Gandelsman. 2026. Neuron populations exhibit divergent selectivity with scale. *NeurIPS 2026* (arXiv preprint). https://arxiv.org/abs/2606.03990.

Du, Zhihao, Qian Chen, Shiliang Zhang, Kai Hu, Heng Lu, Yexin Yang, Hangrui Hu, Siqi Zheng, Yue Gu, Ziyang Ma, Zhifu Gao & Zhijie Yan. 2024a. CosyVoice: A scalable multilingual zero-shot text-to-speech synthesizer based on supervised semantic tokens. arXiv preprint. https://arxiv.org/abs/2407.05407.

Du, Zhihao, Yuxuan Wang, Qian Chen, Xian Shi, Xiang Lv, Tianyu Zhao, Zhifu Gao, Yexin Yang, Changfeng Gao, Hui Wang, Fan Yu, Huadai Liu, Zhengyan Sheng, Yue Gu, Chong Deng, Wen Wang, Shiliang Zhang, Zhijie Yan & Jingren Zhou. 2024b. CosyVoice 2: Scalable streaming speech synthesis with large language models. arXiv preprint. https://arxiv.org/abs/2412.10117.

Dunefsky, Jacob, Philippe Chlenski & Neel Nanda. 2024. Transcoders find interpretable LLM feature circuits. In *Advances in Neural Information Processing Systems* 37 (NeurIPS 2024). 24375–24410. https://doi.org/10.52202/079017-0768.

English, Patrick Cormac, John Kelleher & Julie Carson-Berndsen. 2022. Domain-informed probing of wav2vec 2.0 embeddings for phonetic features. In *Proceedings of the 19th SIGMORPHON Workshop on Computational Research in Phonetics, Phonology, and Morphology*. 83–91. https://aclanthology.org/2022.sigmorphon-1.9/.

Espadoto, Mateus, Rafael M. Martins, Andreas Kerren, Nina S. T. Hirata & Alexandru C. Telea. 2021. Toward a quantitative survey of dimension reduction techniques. *IEEE Transactions on Visualization and Computer Graphics* 27(3). 2153–2173. https://doi.org/10.1109/TVCG.2019.2944182.

Gerazov, Branislav & Michael Wagner. 2021. ProsoBeast prosody annotation tool. In *Proceedings of Interspeech 2021*. 2621–2625. https://www.isca-archive.org/interspeech_2021/gerazov21_interspeech.html.

Girish (mononymous), Mohd Mujtaba Akhtar & Muskaan Singh. 2026. Prosody as supervision: Bridging the non-verbal–verbal for multilingual speech emotion recognition. In *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*. 41881–41893. https://aclanthology.org/2026.acl-long.1940/.

Goswami, Nabarun, Yusuke Mukuta & Tatsuya Harada. 2024. HyperVQ: MLR-based vector quantization in hyperbolic space. arXiv preprint. https://arxiv.org/abs/2403.13015.

Gray, Robert M. & David L. Neuhoff. 1998. Quantization. *IEEE Transactions on Information Theory* 44(6). 2325–2383. https://doi.org/10.1109/18.720541.

Guzmán Naranjo, Matías & Laura Becker. 2022. Statistical bias control in typology. *Linguistic Typology* 26(3). 605–670. https://doi.org/10.1515/lingty-2021-0002.

Hammarström, Harald, Robert Forkel, Martin Haspelmath & Sebastian Bank. 2026. *Glottolog database 5.4 as CLDF*. Leipzig: Max Planck Institute for Evolutionary Anthropology. https://doi.org/10.5281/zenodo.24101243.

Harrasse, Abir, Florent Draye, Punya Syon Pandey, Zhijing Jin & Bernhard Schölkopf. 2025. Tracing multilingual representations in LLMs with cross-layer transcoders. arXiv preprint. https://arxiv.org/abs/2511.10840.

Haspelmath, Martin & Uri Tadmor (eds.). 2009. *World Loanword Database* (WOLD v4.2 CLDF archive, 2026). Leipzig: Max Planck Institute for Evolutionary Anthropology. https://doi.org/10.5281/zenodo.21415389.

Holm, Sture. 1979. A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2). 65–70. https://www.jstor.org/stable/4615733.

Hsu, Wei-Ning, Benjamin Bolte, Yao-Hung Hubert Tsai, Kushal Lakhotia, Ruslan Salakhutdinov & Abdelrahman Mohamed. 2021. HuBERT: Self-supervised speech representation learning by masked prediction of hidden units. *IEEE/ACM Transactions on Audio, Speech, and Language Processing* 29. 3451–3460. https://doi.org/10.1109/taslp.2021.3122291.

Hu, Hangrui, Xinfa Zhu, Ting He, Dake Guo, Bin Zhang, Xiong Wang, Zhifang Guo, Ziyue Jiang, Hongkun Hao, Zishan Guo, Xinyu Zhang, Pei Zhang, Baosong Yang, Jin Xu, Jingren Zhou & Junyang Lin. 2026. Qwen3-TTS technical report. arXiv preprint. https://arxiv.org/abs/2601.15621.

Iskarous, Khalil & Marianne Pouplier. 2022. Advancements of phonetics in the 21st century: A critical appraisal of time and space in Articulatory Phonology. *Journal of Phonetics* 95. 101195. https://doi.org/10.1016/j.wocn.2022.101195.

Johny, Cibu, Alexander Gutkin & Martin Jansche. 2019. Cross-lingual consistency of phonological features: An empirical study. In *Proceedings of Interspeech 2019*. 1741–1745. https://www.isca-archive.org/interspeech_2019/johny19_interspeech.html.

Ju, Zeqian, Yuancheng Wang, Kai Shen, Xu Tan, Detai Xin, Dongchao Yang, Eric Liu, Yichong Leng, Kaitao Song, Siliang Tang, Zhizheng Wu, Tao Qin, Xiangyang Li, Wei Ye, Shikun Zhang, Jiang Bian, Lei He, Jinyu Li & Sheng Zhao. 2024. NaturalSpeech 3: Zero-shot speech synthesis with factorized codec and diffusion models. In *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*, PMLR 235. 22605–22623. https://proceedings.mlr.press/v235/ju24b.html.

Keller, Lennart & Goran Glavaš. 2026. mPhonBench: Evaluating LLMs on multilingual phonology. In *Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP 2026)*. 55752–55783. https://doi.org/10.18653/2026.emnlp-main.2456.

Kenter, Tom, Vincent Wan, Chun-An Chan, Rob Clark & Jakub Vit. 2019. CHiVE: Varying prosody in speech synthesis with a linguistically driven dynamic hierarchical conditional variational network. In *Proceedings of the 36th International Conference on Machine Learning (ICML 2019)*, PMLR 97. 3331–3340. https://proceedings.mlr.press/v97/kenter19a.html.

Kharitonov, Eugene, Ann Lee, Adam Polyak, Yossi Adi, Jade Copet, Kushal Lakhotia, Tu Anh Nguyen, Morgane Riviere, Abdelrahman Mohamed, Emmanuel Dupoux & Wei-Ning Hsu. 2022. Text-free prosody-aware generative spoken language modeling. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*. 8666–8681. https://aclanthology.org/2022.acl-long.593/.

Kim, Sangwoo & Sangah Lee. 2026. How do language models represent and use phonological information for allomorph selection? In *Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP 2026)*. 52622–52639. https://aclanthology.org/2026.emnlp-main.2316/.

Lee, John A. & Michel Verleysen. 2009. Quality assessment of dimensionality reduction: Rank-based criteria. *Neurocomputing* 72(7–9). 1431–1443. https://doi.org/10.1016/j.neucom.2008.12.017.

Li, Jiaqi, Xiaolong Lin, Zhekai Li, Shixi Huang, Yuancheng Wang, Chaoren Wang, Zhenpeng Zhan & Zhizheng Wu. 2025a. DualCodec: A low-frame-rate, semantically-enhanced neural audio codec for speech generation. In *Proceedings of Interspeech 2025*. 4883–4887. https://arxiv.org/abs/2505.13000.

Li, Yixing, Ruobing Xie, Xingwu Sun, Yu Cheng & Zhanhui Kang. 2025b. Continuous speech tokenizer in text to speech. In *Findings of the Association for Computational Linguistics: NAACL 2025*. 3341–3347. https://aclanthology.org/2025.findings-naacl.184/.

Li, Qi, Peida Miao, Tao Ji, Tao Gui, Qi Zhang, Xipeng Qiu & Xuanjing Huang. 2026. Cross-lingual equity in LLM phonological competence: G2P and IPA comprehension. arXiv preprint. https://arxiv.org/abs/2612.22457.

Liang, Mingrui, Kentaro Onda & Shinji Watanabe. 2026. PhonoVoxtLM: Exploring single-codebook phonological tokens for speech understanding and generation. arXiv preprint. https://arxiv.org/abs/2610.18469.

Liao, Disen & Freda Shi. 2026. How tokenization limits phonological knowledge representation in language models and how to improve them. In *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*. 13921–13938. https://aclanthology.org/2026.acl-long.634/.

List, Johann Mattis, Annika Tjuka, Frederic Blum, Alžběta Kučerová, Carlos Barrientos Ugarte, Mira Ahmedović, Christoph Rzymski, Simon J. Greenhill & Robert Forkel. 2026. *CLLD Concepticon 3.5.0*. Leipzig: Max Planck Institute for Evolutionary Anthropology. https://doi.org/10.5281/zenodo.24554925.

Liu, Zichang, Jue Wang, Tri Dao, Tianyi Zhou, Binhang Yuan, Zhao Song, Anshumali Shrivastava, Ce Zhang, Yuandong Tian, Christopher Re & Beidi Chen. 2023. Deja Vu: Contextual sparsity for efficient LLMs at inference time. In *Proceedings of the 40th International Conference on Machine Learning (ICML 2023)*, PMLR 202. 22137–22176. https://proceedings.mlr.press/v202/liu23am.html.

McLaughlin, Oliver, Arjun Khurana & Jack Merullo. 2025. I have no mouth, and I must rhyme: Uncovering internal phonetic representations in LLaMA 3.2. arXiv preprint. https://arxiv.org/abs/2508.02527.

Meng, Lingwei, Long Zhou, Shujie Liu, Sanyuan Chen, Bing Han, Shujie Hu, Yanqing Liu, Jinyu Li, Sheng Zhao, Xixin Wu, Helen M. Meng & Furu Wei. 2025. Autoregressive speech synthesis without vector quantization. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*. 1287–1300. https://aclanthology.org/2025.acl-long.65/.

Mielke, Jeff. 2012. A phonetically based metric of sound similarity. *Lingua* 122(2). 145–163. https://doi.org/10.1016/j.lingua.2011.04.006.

Mishne, Gal, Zhengchao Wan, Yusu Wang & Sheng Yang. 2023. The numerical stability of hyperbolic representation learning. In *Proceedings of the 40th International Conference on Machine Learning (ICML 2023)*, PMLR 202. 24925–24949. https://arxiv.org/abs/2211.00181.

Moor, Michael, Max Horn, Bastian Rieck & Karsten Borgwardt. 2020. Topological autoencoders. In *Proceedings of the 37th International Conference on Machine Learning (ICML 2020)*, PMLR 119. 7045–7054. https://arxiv.org/abs/1906.00722.

Mortensen, David R., Patrick Littell, Akash Bharadwaj, Kartik Goyal, Chris Dyer & Lori Levin. 2016. PanPhon: A resource for mapping IPA segments to articulatory feature vectors. In *Proceedings of COLING 2016, the 26th International Conference on Computational Linguistics: Technical Papers*. 3475–3484. https://aclanthology.org/C16-1328/.

Nickel, Maximilian & Douwe Kiela. 2017. Poincaré embeddings for learning hierarchical representations. In *Advances in Neural Information Processing Systems* 30 (NeurIPS 2017). 6338–6347. https://arxiv.org/abs/1705.08039.

Nickel, Maximilian & Douwe Kiela. 2018. Learning continuous hierarchies in the Lorentz model of hyperbolic geometry. In *Proceedings of the 35th International Conference on Machine Learning (ICML 2018)*, PMLR 80. 3779–3788. https://proceedings.mlr.press/v80/nickel18a.html.

Onda, Kentaro, Satoru Fukayama, Daisuke Saito & Nobuaki Minematsu. 2025. Benchmarking prosody encoding in discrete speech tokens. In *Proceedings of the 2025 IEEE Automatic Speech Recognition and Understanding Workshop (ASRU)*. 1–8. https://doi.org/10.1109/asru65441.2025.11434685.

Onda, Kentaro, Hayato Futami, Yosuke Kashiwagi, Emiru Tsunoo & Shinji Watanabe. 2026a. Phonological Tokenizer: Prosody-aware phonetic token via multi-objective fine-tuning with differentiable k-means. In *Proceedings of the 2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*. 17817–17821. https://doi.org/10.1109/icassp55912.2026.11464405.

Onda, Kentaro, Satoru Fukayama, Daisuke Saito & Nobuaki Minematsu. 2026b. Leveraging soft distributions of SSL-derived discrete speech tokens for downstream inference. In *Proceedings of Interspeech 2026*. 4312–4317. https://www.isca-archive.org/interspeech_2026/onda26_interspeech.html.

Osakuade, Opeyemi & Simon King. 2026. Lexical tone is hard to quantize: Probing discrete speech units in Mandarin and Yorùbá. In *Proceedings of Speech Prosody 2026*. 38–42. https://arxiv.org/abs/2604.07467.

Pearce, Michael T., Thomas Dooms, Alice Rigg, Jose M. Oramas & Lee Sharkey. 2025. Bilinear MLPs enable weight-based mechanistic interpretability. In *Proceedings of the International Conference on Learning Representations (ICLR 2025)*. https://arxiv.org/abs/2410.08417.

Petermann, Darius, Gordon Wichern, Aswin Shanmugam Subramanian & Jonathan Le Roux. 2023. Hyperbolic audio source separation. In *Proceedings of the 2023 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP 2023)*. 1–5. https://doi.org/10.1109/icassp49357.2023.10094943.

Phukan, Orchid Chetia, Girish, Mohd Mujtaba Akhtar, Swarup Ranjan Behera, Pailla Balakrishna Reddy, Arun Balaji Buduru & Rajesh Sharma. 2025. HYFuse: Aligning heterogeneous speech pre-trained representations in hyperbolic space for speech emotion recognition. In *Proceedings of Interspeech 2025*. 131–135. https://www.isca-archive.org/interspeech_2025/phukan25b_interspeech.html.

Pimentel, Tiago, Brian Roark, Søren Wichmann, Ryan Cotterell & Damián Blasi. 2021. Finding concept-specific biases in form–meaning associations. In *Proceedings of NAACL-HLT 2021*. 4416–4425. https://doi.org/10.18653/v1/2021.naacl-main.349.

Plummer, Andrew R. & Patrick F. Reidy. 2018. Computing low-dimensional representations of speech from socio-auditory structures for phonetic analyses. *Journal of Phonetics* 71. 355–375. https://doi.org/10.1016/j.wocn.2018.09.008.

Polyak, Adam, Yossi Adi, Jade Copet, Eugene Kharitonov, Kushal Lakhotia, Wei-Ning Hsu, Abdelrahman Mohamed & Emmanuel Dupoux. 2021. Speech resynthesis from discrete disentangled self-supervised representations. In *Proceedings of Interspeech 2021*. 3615–3619. https://www.isca-archive.org/interspeech_2021/polyak21_interspeech.html.

Ponti, Edoardo Maria, Helen O'Horan, Yevgeni Berzak, Ivan Vulić, Roi Reichart, Thierry Poibeau, Ekaterina Shutova & Anna Korhonen. 2019. Modeling language variation and universals: A survey on typological linguistics for natural language processing. *Computational Linguistics* 45(3). 559–601. https://doi.org/10.1162/coli_a_00357.

Russo, Daniel & James Zou. 2020. How much does your data exploration overfit? Controlling bias via information usage. *IEEE Transactions on Information Theory* 66(1). 302–323. https://doi.org/10.1109/TIT.2019.2945779.

Sala, Frederic, Christopher De Sa, Albert Gu & Christopher Ré. 2018. Representation tradeoffs for hyperbolic embeddings. In *Proceedings of the 35th International Conference on Machine Learning (ICML 2018)*, PMLR 80. 4460–4469. https://proceedings.mlr.press/v80/sala18a.html.

Sanders, Nicholas, Yuanchao Li, Korin Richmond & Simon King. 2025. Segmentation-variant codebooks for preservation of paralinguistic and prosodic information. In *Proceedings of Interspeech 2025*. 5403–5407. https://www.isca-archive.org/interspeech_2025/sanders25_interspeech.html.

Sennrich, Rico, Barry Haddow & Alexandra Birch. 2016. Neural machine translation of rare words with subword units. In *Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*. 1715–1725. https://aclanthology.org/P16-1162/.

Shi, Xuan, Chang Zeng, Tiantian Feng, Shih-Heng Wang, Jianbo Ma & Shrikanth Narayanan. 2026. Speech codec probing from semantic and phonetic perspectives. In *Proceedings of Interspeech 2026*. 1287–1291. https://www.isca-archive.org/interspeech_2026/shi26g_interspeech.html.

Suvarna, Ashima, Harshita Khandelwal & Nanyun Peng. 2024. PhonologyBench: Evaluating phonological skills of large language models. arXiv preprint. https://arxiv.org/abs/2404.02456.

Tan, Xianhan, Qi Lian, Junming Zhu, Jianmin Zhang, Yueming Wang & Yu Qi. 2024. Effective phoneme decoding with hyperbolic neural networks for high-performance speech BCIs. *IEEE Transactions on Neural Systems and Rehabilitation Engineering* 32. 3432–3441. https://doi.org/10.1109/tnsre.2024.3457313.

Tang, Tianyi, Wenyang Luo, Haoyang Huang, Dongdong Zhang, Xiaolei Wang, Wayne Xin Zhao, Furu Wei & Ji-Rong Wen. 2024. Language-specific neurons: The key to multilingual capabilities in large language models. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*. 5701–5715. https://doi.org/10.18653/v1/2024.acl-long.309.

Tifrea, Alexandru, Gary Bécigneul & Octavian-Eugen Ganea. 2019. Poincaré GloVe: Hyperbolic word embeddings. In *Proceedings of the International Conference on Learning Representations (ICLR 2019)*. https://arxiv.org/abs/1810.06546.

Venna, Jarkko & Samuel Kaski. 2007. Nonlinear dimensionality reduction as information retrieval. In *Proceedings of the Eleventh International Conference on Artificial Intelligence and Statistics (AISTATS 2007)*, PMLR 2. 572–579. https://proceedings.mlr.press/v2/venna07a.html.

Vigneaux, Juan Pablo & Jennifer Cole. 2026. Probing neural audio codecs for distinctions among English nuclear tunes. In *Proceedings of Speech Prosody 2026*. 23–27. https://arxiv.org/abs/2603.14035.

Wang, Jun, Jordan R. Green, Ashok Samal & Yana Yunusova. 2013. Articulatory distinctiveness of vowels and consonants: A data-driven approach. *Journal of Speech, Language, and Hearing Research* 56(5). 1539–1551. https://doi.org/10.1044/1092-4388(2013/12-0030).

Wendler, Chris, Veniamin Veselovsky, Giovanni Monea & Robert West. 2024. Do Llamas work in English? On the latent language of multilingual transformers. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*. 15366–15394. https://doi.org/10.18653/v1/2024.acl-long.820.

Witzl, Christopher, Tobias Bocklet & Korbinian Riedhammer. 2026. Phonologically informed tokenization for German speech recognition: A cross-domain study. In *Findings of the Association for Computational Linguistics: EMNLP 2026*. 43267–43281. https://aclanthology.org/2026.findings-emnlp.2033/.

Xue, Linting, Aditya Barua, Noah Constant, Rami Al-Rfou, Sharan Narang, Mihir Kale, Adam Roberts & Colin Raffel. 2022. ByT5: Towards a token-free future with pre-trained byte-to-byte models. *Transactions of the Association for Computational Linguistics* 10. 291–306. https://aclanthology.org/2022.tacl-1.17/.

Yang, Jie-Shiang, Ya-Tse Wu & Chi-Chun Lee. 2026. Pitch-injected residual adapter for tonal language in neural audio codec. In *Proceedings of Interspeech 2026*. 1074–1078. https://www.isca-archive.org/interspeech_2026/yang26g_interspeech.html.

Yom Din, Alexander, Taelin Karidi, Leshem Choshen & Mor Geva. 2024. Jump to conclusions: Short-cutting transformers with linear transformations. In *Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024)*. 9615–9625. https://aclanthology.org/2024.lrec-main.840/.

Zeghidour, Neil, Alejandro Luebs, Ahmed Omran, Jan Skoglund & Marco Tagliasacchi. 2022. SoundStream: An end-to-end neural audio codec. *IEEE/ACM Transactions on Audio, Speech, and Language Processing* 30. 495–507. https://doi.org/10.1109/taslp.2021.3129994.

Zhang, Xin, Dong Zhang, Shimin Li, Yaqian Zhou & Xipeng Qiu. 2024. SpeechTokenizer: Unified speech tokenizer for speech language models. In *Proceedings of the International Conference on Learning Representations (ICLR 2024)*. 31798–31818. https://proceedings.iclr.cc/paper_files/paper/2024/hash/86d1ab582afb247ccaa84bec4a7e24f7-Abstract-Conference.html.

Zouhar, Vilém, Kalvin Chang, Chenxuan Cui, Nate B. Carlson, Nathaniel Romney Robinson, Mrinmaya Sachan & David R. Mortensen. 2024. PWESuite: Phonetic word embeddings and tasks they facilitate. In *Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024)*. 13344–13355. https://aclanthology.org/2024.lrec-main.1168/.

---

- `certifies_zero_unknowns: false`
