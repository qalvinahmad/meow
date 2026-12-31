# Ngeong (Meow) documentation

Voice dictation for cats. Record a meow and Ngeong sorts it into one of three situations (being brushed, waiting for food, left alone) and answers with a chat message. The model runs entirely in the browser. The project also documents how its first 97.6% accuracy turned out to be a data leak: on cats it has never heard, the browser model scores 44.5%.

## Contents

- [Try it](#try-it)
- [Features](#features)
- [Platforms and technology](#platforms-and-technology)
- [Source code](#source-code)

## Try it

- Open the [live demo](https://qalvinahmad.github.io/meow/) in a browser.
- Watch the [promo video](../docs/media/demo.mp4).
- See the screenshots in the [README](../readme.md).

## Features

- Record, upload or play an example meow and read a best guess as a message
- Runs in the browser: audio never leaves the device
- Shows the spectrogram, 80 audio features and three scores behind each guess
- Honest evaluation on the CatMeows dataset (440 clips, 21 cats): 72.0% on new recordings from known cats, 44.5% on unseen cats
- Leakage check script that compares the original split with a split by cat
- The same features in Python and JavaScript, kept equal by a test
- HTTP API for the original CNN
- English and Indonesian, keyboard and reduced-motion support

## Platforms and technology

| | |
|---|---|
| Version | 1.0.0 |
| Category | AI |
| Platforms | Web |
| Built with | React, Vite, JavaScript, Web Audio API, Python, scikit-learn, TensorFlow, librosa, FastAPI |

## Source code

The source code is in this repository. [How it works](../readme.md#how-it-works) explains the main steps.

Changes are listed in the [changelog](../CHANGELOG.md).
