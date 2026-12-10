![logo5v1](https://user-images.githubusercontent.com/20357655/104316876-2be04600-54ee-11eb-93ed-f9835fde1527.jpg)

# Deep Learning for Audio (DLA)

- Lecture and seminar materials for each week are in `./week*` folders, see `README.md` for materials and instructions
- Any technical issues, ideas, bugs in course materials, contribution ideas - add an issue
- The current version of the course is conducted in **autumn 2026** at the [CS Faculty](https://cs.hse.ru/en/) of [HSE](https://www.hse.ru/en/).

For previous years versions, see [Past Versions](#past-versions) section.

# Syllabus

- [**week01**](./week01) Introduction to Course

  - Lecture: Introduction to Course + Inspiration
  - Seminar: Free talk
  - Self-Study: Introduction to `PyTorch` and basic devOps

- [**week02**](./week02) Introduction to Digital Signal Processing

  - Lecture: Signals, Fourier Transform, spectrograms, MelScale, MFCC
  - Seminar: DSP in practice, spectrogram creation, IRF, frequency filtering

- [**week03**](./week03) Automatic Speech Recognition I

  - Lecture: Metrics, Datasets, Connectionist Temporal Classification (CTC), DeepSpeech2, Conformer, Beam Search, Language models
  - Seminar: Audio Augmentations, WER and CER, CTC Decoding

- [**week04**](./week04) Automatic Speech Recognition II

  - Lecture: LAS, Hybrid CTC/Attention, OpenAI Whisper, RNN-T, Streaming ASR, Decoder-only ASR
  - Seminar: Whisper: greedy decoding, prompting, alignment in cross-attention, language forcing

- [**week05**](./week05) Automatic Speech Recognition III and Audio SSL

  - Lecture: Self-Supervised Learning for Speech, wav2vec 2.0, HuBERT, BEST-RQ, GigaAM, LLM-based ASR, Delayed Streams Modeling, Encoder-free Architectures

- [**week06**](./week06) Source Separation I

  - Lecture: A review of general Source Separation and Denoising, Encoder-Decoder-Separator architectures, Demucs family, DCCRN, FullSubNet+, BandSplitRNN
  - Seminar: Metrics

- [**week07**](./week07) Source Separation II

  - Lecture: Speech separation, Blind and Target Separation, Recurrent(TasNet, DPRNN, VoiceFilter) and CNN(ConvTasNet, SpEx+)
  - Seminar: Wiener Filter, DEMUCS; streaming processing and performance metrics

- [**week08**](./week08) Audio-Visual Deep Learning

  - Lecture: Audio-Visual Fusion, Source Separation, Speech Recognition, and Self-Supervised Models. Wav2Lip and joint audio-visual generation (Diffusion and LLM-based).

- [**week09**](./week09) Text to Speech (TTS) I -- Acoustic Models

  - Lecture: Tacotron, DeepVoice, GST, FastSpeech, GlowTTS, GradTTS, Datasets
  - Seminar: Text-to-speech alignment and prosody: framewise argmax, monotonic alignment search, and duration prediction

- [**week10**](./week10) Text to Speech (TTS) -- Vocoders and End-to-End

  - Lecture: WORLD, WaveNet, WaveRNN, LPCNet, WaveGlow, MelGAN and HiFiGAN, Vocos; Diffuision (WaveGrad, DiffWave); VITS; Neural Codecs
  - Seminar: Experiments with HiFi-GAN: mel preprocessing, upsampling artifacts, periodicity, and comparison with Griffin-Lim

- [**week11**](./week11) Voice Biometry I

  - Lecture: Introduction. Reverberation. CMs for recorded and synthesized speech detection (LCNN, RawNet2, AASIST). GNNs
  - Seminar: ASVspoof, Sinc-layer, GNN

- [**week12**](./week12) Voice Biometry II

  - Lecture : ASV systems. SASV systems. Streaming
  - Seminar: Review of ASVSpoof Challenge 2025 program committee report

- [**week13**](./week13) Music Analysis and Generation

  - Lecture : Forms of music pieces (sheet music, piano roll, MIDI), music theory (measures, time signature, notes, sheet music notation), STFT Vs MIDI, Chroma features, chords and Automatic Chord Recognition, review of music generation and challenges
  



TBA
<!--

- [**week14**](./week14) AI for Music

  - Lecture: Tasks overview, Music Information Retrieval, Music Generation

-->

# Homeworks and Projects

TBA

See our [project template](https://github.com/Blinorot/pytorch_project_template).

# Resources

- [Lecture recordings on YouTube (in russian)](https://youtube.com/playlist?list=PLCLteRYcj8es&si=Evu1pKv_cAgr42Pk)

Some of the weeks have English recordings. See the corresponding sub-directories.

# Contributors & course staff

Course materials and teaching (in different years) were delivered by:

- [Maxim Kaledin](https://t.me/XuMuK_MK)
- [Georgy Gospodinov](TBA)
- [Georgiy Pistsov](https://t.me/GoshaNice)
- [Aibek Alanov (previously)](https://t.me/aibrain)
- [Petr Grinberg (previously)](https://t.me/Blinorot)
- [Grigory Fedorov(previously)](https://t.me/fedorovgv)
- [Assel Yermekova (previously)](https://t.me/Allessyer)
- [Alexander Markovich (previously)](https://t.me/markovka17)
- [Daniil Ivanov (previously)](https://t.me/the_longest_id_in_the_world)
- [Ilya Lewin (previously)](https://t.me/levensons)
- [Timofey Smirnov (previously)](https://t.me/timothyxp)
- [Alexander Mamaev (previously)](https://t.me/alxmamaev)

# Past Versions

- [2025](https://github.com/markovka17/dla/tree/2025)
- [2024](https://github.com/markovka17/dla/tree/2024)
- [2023](https://github.com/markovka17/dla/tree/2023)
- [2022](https://github.com/markovka17/dla/tree/2022)
- [2021](https://github.com/markovka17/dla/tree/2021)
- [2020](https://github.com/markovka17/dla/tree/2020)
