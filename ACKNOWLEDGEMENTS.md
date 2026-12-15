# Acknowledgements — We Thank

This repository builds on, tests against, and owes its empirical grounding to open linguistic archives, prior phonology and speech-coding scholarship, and open-source software released by other researchers. Academic and independent contributors are listed first, public linguistic archives follow, and open-source tooling and large model releases are listed at the bottom. Upstream licenses and attribution travel with every referenced artifact; this repository itself is released under [Apache-2.0](LICENSE).

---

## Primary Linguistic, Phonology, Hyperbolic & Interpretability Credits

- **David R. Mortensen, Patrick Littell, Akash Bharadwaj, Kartik Goyal, Chris Dyer & Lori Levin — PanPhon (2016)** — `24`-dimensional articulatory feature system mapping IPA segments into phonological feature vectors, providing the exact articulatory representation encoded in `ARM_2` and scored in Task 2.
  - Paper (`COLING 2016`): https://aclanthology.org/C16-1328/
  - Upstream package (`MIT`): https://github.com/dmort27/panphon
- **Vilém Zouhar, Kalvin Chang, Chenxuan Cui, Nate B. Carlson, Nathaniel Romney Robinson, Mrinmaya Sachan & David R. Mortensen — PWESuite (2024)** — multilingual phonetic word embeddings and articulatory retrieval benchmarks establishing prior cross-lingual phonological word-embedding baselines.
  - Paper (`LREC-COLING 2024`): https://aclanthology.org/2024.lrec-main.1168/
- **Disen Liao & Freda Shi (ACL 2026)** — direct demonstration of how subword BPE tokenization limits phonological knowledge representation in language models and phonologically aligned tokenization remedies.
  - Paper (`ACL 2026`): https://aclanthology.org/2026.acl-long.634/
- **Maximilian Nickel & Douwe Kiela (2017, 2018)** — Poincaré ball (`NeurIPS 2017`) and Lorentz hyperboloid (`ICML 2018`) models of hyperbolic geometry for continuous hierarchies, alongside floating-point precision and distortion analyses by **Frederic Sala, Christopher De Sa, Albert Gu & Christopher Ré (ICML 2018)** and **Gal Mishne, Zhengchao Wan, Yusu Wang & Sheng Yang (ICML 2023)**.
  - Lorentz model (`ICML 2018`): https://proceedings.mlr.press/v80/nickel18a.html
  - Poincaré model (`NeurIPS 2017`): https://arxiv.org/abs/1705.08039
  - Hyperbolic tradeoffs (`ICML 2018`): https://proceedings.mlr.press/v80/sala18a.html
  - Numerical stability (`ICML 2023`): https://arxiv.org/abs/2211.00181
- **Nabarun Goswami, Yusuke Mukuta & Tatsuya Harada — HyperVQ (2024)**, **Girish, Mohd Mujtaba Akhtar & Muskaan Singh — NOVA-ARC (ACL 2026)**, and **Alessio Colombo & Melika Ayoughi (ECCV 2026 Workshop)** — prior discrete hyperbolic vector quantization, Poincaré prosody codebooks, and geometry-aware hyperbolic RQ-VAEs.
  - HyperVQ: https://arxiv.org/abs/2403.13015
  - NOVA-ARC (`ACL 2026`): https://aclanthology.org/2026.acl-long.1940/
  - Hyperbolic RQ-VAE: https://arxiv.org/abs/2609.26342v2
- **Cheol Jun Cho, Peter Wu, Tejas S. Prabhune, Dhruv Agarwal & Gopala K. Anumanchipalli — SPARC (2024)** — continuous articulatory vocal-tract kinematic speech coding (`IEEE JSTSP 2024`), establishing continuous articulatory speech representations prior to our proposed recorded-speech benchmark.
  - Paper: https://doi.org/10.1109/jstsp.2024.3497655
- **Lingwei Meng, Long Zhou, Shujie Liu, Sanyuan Chen, Bing Han, Shujie Hu, Yanqing Liu, Jinyu Li, Sheng Zhao, Xixin Wu, Helen M. Meng & Furu Wei — MELLE (ACL 2025)** — autoregressive continuous-latent speech synthesis without vector quantization.
  - Paper (`ACL 2025`): https://aclanthology.org/2025.acl-long.65/
- **Eugene Kharitonov, Ann Lee, Adam Polyak, Yossi Adi, Jade Copet, Kushal Lakhotia, Tu Anh Nguyen, Morgane Riviere, Abdelrahman Mohamed, Emmanuel Dupoux & Wei-Ning Hsu — pGSLM (ACL 2022)** and **Adam Polyak et al. (Interspeech 2021)** — foundational discrete speech resynthesis and prosody-aware generative spoken language modeling demonstrating suprasegmental prosody loss in discrete units.
  - pGSLM (`ACL 2022`): https://aclanthology.org/2022.acl-long.593/
  - Speech Resynthesis (`Interspeech 2021`): https://www.isca-archive.org/interspeech_2021/polyak21_interspeech.html
- **Kentaro Onda, Hayato Futami, Yosuke Kashiwagi, Emiru Tsunoo, Satoru Fukayama, Daisuke Saito, Nobuaki Minematsu & Shinji Watanabe (ASRU 2025; ICASSP 2026 Phonological Tokenizer; Interspeech 2026)** — systematic prosody benchmarks for discrete speech tokens, differentiable k-means phonological tokenizers, and soft-distribution inference.
  - ASRU 2025: https://doi.org/10.1109/asru65441.2025.11434685
  - Phonological Tokenizer (`ICASSP 2026`): https://doi.org/10.1109/icassp55912.2026.11464405
  - Soft distributions (`Interspeech 2026`): https://www.isca-archive.org/interspeech_2026/onda26_interspeech.html
- **Opeyemi Osakuade & Simon King (Speech Prosody 2026)** and **Juan Pablo Vigneaux & Jennifer Cole (Speech Prosody 2026)** — direct demonstrations that discrete speech units struggle to quantize lexical tone (Mandarin, Yorùbá) and English nuclear tunes.
  - Lexical tone quantization: https://arxiv.org/abs/2604.07467
  - English nuclear tunes: https://arxiv.org/abs/2603.14035
- **Amil Dravid, Yossi Gandelsman, Alexei A. Efros, Assaf Shocher & Yasaman Bahri (ICCV 2023; NeurIPS 2026)** — original coinage of "Rosetta neurons" (`ICCV 2023`) for cross-model unit matching and scale-dependent neuron selectivity analysis (`NeurIPS 2026`).
  - Rosetta Neurons (`ICCV 2023`): https://openaccess.thecvf.com/content/ICCV2023/papers/Dravid_Rosetta_Neurons_Mining_the_Common_Units_in_a_Model_Zoo_ICCV_2023_paper.pdf
  - Divergent selectivity (`NeurIPS 2026`): https://arxiv.org/abs/2606.03990
- **Vivien Cheng, Jerry Liu, Morris Yau & Chris Ré — *Plato's Key* (Stanford Hazy Research, 2026)** — closed-form cross-model subspace alignment framework inspiring our investigation of closed-form cross-layer sensors (implemented here as a centered linear Ridge SwiGLU pullback).
  - Research note: https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key
- **Mechanistic Interpretability, Probing & Typology Foundations** — **G. N. Clements (1985)**, **Catherine P. Browman & Louis M. Goldstein (1986, 1992)**, **Mark Dingemanse et al. (2015, 2016)**, **Damián E. Blasi et al. (2016)**, **Matías Guzmán Naranjo & Laura Becker (2022)**, **Johannes Bjerva (2024)**, **Nora Belrose et al. (2023, Tuned Lens, https://arxiv.org/abs/2303.08112)**, **Chris Wendler et al. (ACL 2024)**, **Jacob Dunefsky, Philippe Chlenski & Neel Nanda (NeurIPS 2024)**, **Emmanuel Ameisen et al. (2025)**, **Abir Harrasse et al. (2025)**, **Sture Holm (1979)**, and **Daniel Russo & James Zou (2020)**. See [RELATED_RESEARCHERS.md](RELATED_RESEARCHERS.md) for all `95` organized paper references.

---

## Public Linguistic Archives & Open Datasets

- **World Loanword Database (WOLD v4.2 CLDF) — Martin Haspelmath & Uri Tadmor (eds., 2009 / 2026 CLDF release)** — `1,600` non-loan lexemes across four balanced semantic fields (`The body`, `Animals`, `Kinship`, `The physical world`).
  - Archive (`CC-BY-4.0`): https://doi.org/10.5281/zenodo.21415389
  - Project: https://wold.clld.org/
- **Glottolog 5.4 CLDF — Harald Hammarström, Robert Forkel, Martin Haspelmath & Sebastian Bank (2026)** — genealogical language-family classification enforcing `10` FIT vs. `10` strictly disjoint held-out OOD families (`0` family overlap, `0` glottocode overlap).
  - Archive (`CC-BY-4.0`): https://doi.org/10.5281/zenodo.24101243
  - Project: https://glottolog.org/
- **CLLD Concepticon 3.5.0 — Johann Mattis List, Annika Tjuka, Frederic Blum et al. (2026)** — standardized cross-linguistic concept metadata paired with WOLD glosses.
  - Archive (`CC-BY-4.0`): https://doi.org/10.5281/zenodo.24554925
  - Project: https://concepticon.clld.org/

---

## Open-Source Speech Tooling, Neural Audio Codecs & Model Releases

- **Alibaba / Qwen Team — `Qwen3.5-4B` & `Qwen3-TTS-12Hz`** — frozen open-weight `Qwen3.5-4B` (`Apache-2.0`, `bf16`, `0` weight updates) used for all depth-probing and `L07 -> L15` SwiGLU pullback evaluations, and `Qwen3-TTS-12Hz` (Hu et al. 2026) cited as a modern multi-codebook neural speech codec comparator.
  - `Qwen3.5-4B` (`Apache-2.0`): https://huggingface.co/Qwen/Qwen3.5-4B
  - `Qwen3-TTS` technical report: https://arxiv.org/abs/2601.15621
- **Rhasspy / Piper (`en_US-lessac-medium`)** — offline local neural TTS engine and voice checkpoint used solely to synthesize the spoken narrator tracks (`Demo 0`–`Demo 4`) and the natural declarative speech stimulus in the `Demo 4` acoustic mechanism illustration.
  - Piper engine (`MIT`): https://github.com/rhasspy/piper
  - Piper voice models (`en_US-lessac-medium`, `MIT`): https://huggingface.co/rhasspy/piper-voices
- **Neural Speech Codec Lineage Authors** — **Neil Zeghidour et al. (SoundStream, 2022)**, **Alexandre Défossez et al. (EnCodec, 2023; Moshi / Mimi, 2024)**, **Xin Zhang et al. (SpeechTokenizer, 2024)**, **Zeqian Ju et al. (NaturalSpeech 3 / FACodec, 2024)**, **Zhihao Du et al. (CosyVoice & CosyVoice 2, 2024)**, and **Jiaqi Li et al. (DualCodec, 2025)**.
- **Core Scientific Python Ecosystem** — **Python Standard Library**, **NumPy** (`BSD-3-Clause`, https://numpy.org/), **PyTorch** (`BSD-3-Clause`, https://pytorch.org/), **scikit-learn** (`BSD-3-Clause`, https://scikit-learn.org/), **Matplotlib** (`PSF-based`, https://matplotlib.org/), and **Pillow** (`MIT-CMU`, https://python-pillow.org/).
