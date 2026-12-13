<div align="center">

<img src="web/public/favicon.svg" width="88" alt="Ngeong logo: the face of an orange cat">

# Ngeong

**Voice dictation, but for cats.**<br>
Your cat meows. You read the message.

[![Live demo](https://img.shields.io/badge/Live_demo-ngeong.vercel.app-1e1a45?logo=vercel&logoColor=white)](https://ngeong.vercel.app)
[![React](https://img.shields.io/badge/React-19-1e1a45?logo=react)](web/package.json)
[![Vite](https://img.shields.io/badge/Vite-8-1e1a45?logo=vite)](web/vite.config.ts)
[![Python](https://img.shields.io/badge/Python-3.11-1e1a45?logo=python&logoColor=white)](requirements.txt)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18-1e1a45?logo=tensorflow)](requirements.txt)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-1e1a45?logo=scikitlearn)](browser_model/train.py)

[Live demo](https://ngeong.vercel.app) | [Watch with sound](docs/media/demo.mp4) | [The finding](#the-finding-97-accuracy-was-wrong) | [Run it](#run-it-locally) | [Contribute](#contribute)

<a href="docs/media/demo.mp4"><img src="docs/media/demo.gif" width="800" alt="Demo: a meow plays, the stripes on an orange cat follow the sound, and the message 'My bowl is empty. Could I have some food?' appears"></a>

<sub>The video has sound. Click it to hear the cats.</sub>

</div>

Ngeong ("meow" in Indonesian) listens to a meow, guesses which of three situations it came from, and writes it up as a chat message. Everything runs in the browser, so the sound never leaves the device.

## In one minute

| If you are | Look at |
| --- | --- |
| Hiring | [The live demo](https://ngeong.vercel.app), then [how I found that my 97% accuracy was wrong](#the-finding-97-accuracy-was-wrong) |
| An ML engineer | [`browser_model/`](browser_model) and [`leakage_check.py`](leakage_check.py) |
| A front-end engineer | [`web/src/`](web/src): signal processing, an SVM and the animation, with React as the only runtime package |
| A contributor | [Contribute](#contribute) |

**What this project shows**

- **Machine learning:** audio features, cross-validation by group, calibration, and finding a data leak
- **Front end:** Web Audio, Canvas, SVG text on a path, two languages, keyboard and reduced-motion support
- **Engineering:** one model in two languages with a test that keeps them equal, plus an HTTP API

## Features

<table>
<tr>
<td width="50%" valign="top">
<img src="docs/media/hero.png" alt="Landing page. Raw meows loop in from the left, pass through the cat, and leave as clean sentences on a dark ribbon to the right"><br>
<b>Meows in, sentences out</b><br>
Rough meows flow in from the left and leave as clean text on the right. The cat's stripes are the waveform.
</td>
<td width="50%" valign="top">
<img src="docs/media/feature-demo.png" alt="Six example recordings beside a chat window that reads 'Food. Now.'"><br>
<b>Record, upload or play an example</b><br>
Pick a sweet or a bossy tone. The page tells you when the guess is wrong.
</td>
</tr>
<tr>
<td valign="top">
<img src="docs/media/feature-pipeline.png" alt="A spectrogram, a chart of 80 features and three score bars for the last meow"><br>
<b>See what the model saw</b><br>
The spectrogram, the 80 features and the three scores for the last meow.
</td>
<td valign="top">
<img src="docs/media/feature-accuracy.png" alt="Three long cats as bars: 97.6%, 72.0% and 44.5% accuracy"><br>
<b>Honest accuracy</b><br>
The old score, the real score, and the score for cats it has never heard.
</td>
</tr>
</table>

<details>
<summary>On a phone</summary>
<br>
<img src="docs/media/feature-mobile.png" width="300" alt="The landing page on a phone, in Indonesian">
</details>

## The finding: 97% accuracy was wrong

The first version of this project reported 97.6% accuracy. It made 16 versions of every recording (pitch, speed, noise) and only then split the data into training and test sets. Copies of the same meow landed on both sides, so the score measured memory.

I split the data first and measured again:

| Model | Tested on | Accuracy | Balanced accuracy |
| --- | --- | --- | --- |
| Original CNN, as first reported | Leaked random split | 97.6% | not recorded |
| Original CNN, 30 epochs | Leaked random split | 84.1% | 84.5% |
| Original CNN, 30 epochs | Cats it has never heard | 51.8% | 45.7% |
| Browser SVM | New recordings from known cats | 72.0% | 68.2% |
| Browser SVM | Cats it has never heard | 44.5% | 44.0% |
| Always answer "alone" | All clips | 50.2% | 33.3% |

- **The browser model learns something real.** On new cats its balanced accuracy is 44%, where guessing gives 33%.
- **It does not generalise yet.** On plain accuracy for new cats, always answering "alone" does better.
- **More cats would help more than a bigger model.** The dataset has 21 cats, and the models mostly learn how those cats sound.

Run `python leakage_check.py` to reproduce the CNN rows. The browser rows are averages over five runs of 5-fold cross-validation, saved in [metrics.json](web/public/model/metrics.json).

## How it works

```mermaid
flowchart LR
  A[Microphone, file or example] --> B[Decode to 8 kHz mono]
  B --> C[Spectrogram]
  C --> D[80 features]
  D --> E[RBF SVM]
  E --> F[Three scores]
  F --> G[Hand-written sentence]
```

1. The browser converts the recording to 8 kHz, the dataset's own sample rate.
2. [`features.js`](web/src/features.js) turns it into 80 numbers: MFCC statistics, spectral centroid, bandwidth, dominant pitch, flatness and duration.
3. [`classifier.js`](web/src/classifier.js) runs a support vector machine and turns its output into three scores.
4. The page shows a sentence for the winning situation. We wrote the sentences. The model only picks the situation.

Training uses the same features in Python ([`features.py`](browser_model/features.py)), and a test checks that both versions agree.

## Run it locally

**The landing page** needs Node 22 or newer:

```bash
cd web
npm install
npm run dev
```

**The Python side** needs Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

| Task | Command |
| --- | --- |
| Predict one file with the CNN | `python predict.py path/to/meow.wav` |
| Start the API on port 8000 | `python api.py` |
| Retrain the browser model | `python -m browser_model.train` |
| Evaluate the CNN without replacing it | `python main.py --no-save` |
| Retrain the CNN and replace the saved model | `python main.py` |
| Run the Python tests | `python -m pytest tests` |
| Run the JavaScript tests | `npm --prefix web test` |

### API

```bash
curl -F "audio=@web/public/samples/I_NUL01_MC_MI_SIM01_304.wav" http://localhost:8000/predict
```

```json
{
  "mood": "I",
  "description": "Isolation: suara kucing saat sendirian di tempat asing",
  "confidence": 99.93,
  "scores": { "B": 0.0006, "F": 0.0001, "I": 0.9993 }
}
```

Files over 10 MB return 413. Silent or unreadable audio returns 422. Interactive docs are at `/docs`. After `npm run build`, the API also serves the landing page at `/`.

The API uses the saved CNN from the original, leaked training run. Do not trust its confidence: it has already heard versions of nearly every clip in the dataset.

### Deploy

The site is live at **https://ngeong.vercel.app**. Vercel builds the `web/` folder with the Vite preset and deploys every push to `main`. To host your own copy, import the repository in Vercel and set the root directory to `web`. The microphone needs HTTPS or `localhost`.

## Packages

| Package | Used for |
| --- | --- |
| [React](https://react.dev) | The flowing text |
| [Vite](https://vite.dev) | Development server and build |
| [Aceternity UI](https://ui.aceternity.com) | Starting point for the flowing text, added with `npx shadcn@latest add @aceternity/wispr-flow-text-animation` |
| [scikit-learn](https://scikit-learn.org) | Training the browser model |
| [TensorFlow](https://www.tensorflow.org) and Keras 3 | The original CNN |
| [librosa](https://librosa.org) | Audio features for the CNN |
| [FastAPI](https://fastapi.tiangolo.com) | The prediction API |

Versions are pinned in [`requirements.txt`](requirements.txt) and [`web/package-lock.json`](web/package-lock.json).

## Project layout

```text
web/                 Landing page and demo
  src/blocks/        The flowing text, based on Aceternity UI
  public/model/      Browser model and its metrics
browser_model/       Trains and exports the browser model
main.py, train.py    Train the CNN, with every cat in only one split
leakage_check.py     Scores the CNN with and without the leak
api.py, predict.py   HTTP API and command line for the CNN
scripts/             Draws the headings as SVG
tests/               Python and JavaScript tests
meow/dataset/        440 labelled clips
archive/original/    The project before this rewrite
```

## Contribute

Issues and pull requests are welcome. Good places to start:

- **Recordings from more cats.** This would improve the model most.
- **Detect sounds that are not a cat.** Right now every sound is forced into one of three answers.
- **Adapt to one cat** from a few labelled recordings.
- **More languages.** All text lives in [`copy.js`](web/src/copy.js) and [`index.html`](web/index.html).

Before you open a pull request:

1. Run both test commands above.
2. If you change `features.py`, change `features.js` too, then retrain. The test fails if they differ.
3. If you report accuracy, test on cats that are not in the training set.
4. To change a heading, follow [`build_headings.py`](scripts/build_headings.py). Never commit the Coolvetica font file.

## Dataset

[CatMeows](https://doi.org/10.5281/zenodo.4007940) by Ludovico, Ntalampiras, Presti, Cannas, Battini and Mattiello (University of Milan, 2020): 440 meows from 21 cats.

| Code | Situation | Clips |
| --- | --- | --- |
| `B` | Being brushed | 127 |
| `F` | Waiting for food | 92 |
| `I` | Alone in an unfamiliar place | 221 |

<details>
<summary>How to read the filenames</summary>

`C_NNNNN_BB_SS_OOOOO_RXX.wav`

| Part | Meaning |
| --- | --- |
| `C` | Situation, from the table above |
| `NNNNN` | Cat ID |
| `BB` | Breed: `MC` Maine Coon, `EU` European Shorthair |
| `SS` | Sex: `FI`/`FN` female intact/neutered, `MI`/`MN` male intact/neutered |
| `OOOOO` | Owner ID |
| `R`, `XX` | Recording session (1 to 3) and meow number |

</details>

## Limits

Ngeong knows three situations and forces every sound into one of them, human voices included. Its scores are too confident for cats it has not heard. It is not a health tool. If your cat seems ill, call a vet.

## Credits and licences

The code is under the [MIT License](LICENSE). That does not cover the third-party material below, which keeps its own terms:

- **Recordings:** the CatMeows paper gives the licence as CC BY 4.0, while its Zenodo page limits use to research and non-commercial purposes. Check with the authors before any commercial use, including of the models trained on them.
- **Headings:** Coolvetica by [Typodermic Fonts](https://typodermicfonts.com), used as fixed artwork. The font is not in this repository.
- **Text:** Involve, under the [SIL Open Font License](web/public/fonts/Involve-OFL.txt).
- **Flowing text:** adapted from a component by [Aceternity UI](https://ui.aceternity.com).
- **Inspiration:** the layout nods to [Wispr Flow](https://wisprflow.ai). This project is not affiliated with it.

Made by [Alvin Ahmad](https://github.com/qalvinahmad).
