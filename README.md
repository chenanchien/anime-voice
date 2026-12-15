# Anime Voice Archetypes: Classifying Characters by Voice

Can a model tell what kind of anime character someone is voicing just from the sound of the voice? This project labels 226 characters from 30 anime and games with common character archetypes and trains a model to predict those archetypes from mel-spectrograms of their voice lines.

Course project for **Statistical Learning and Deep Learning** at National Taiwan University (Fall 2020). Team repository by [J-HowHuang](https://github.com/J-HowHuang), with David Sun, proud609 and Kevin Chien.

> This was an early exploration of the link between how characters look, act and sound. I came back to the question six years later with a much larger dataset and generative models in [Seeing Voices](https://github.com/chenanchien/Seeing-Voices-Anime-Image-Conditioned-Voice-Design), which designs a voice from character art.

## The task

Each character gets multi-hot labels over 11 archetypes that fans use to describe anime characters:

| Label | Meaning |
|---|---|
| 蘿莉/妹妹 | little-sister type |
| 御姊/女王 | mature, commanding "big sister" or queen |
| 邪惡/病嬌 | villainous or obsessive (yandere) |
| 天然呆 | airheaded, naive |
| 溫和/媽媽 | gentle, motherly |
| 元氣 | energetic, cheerful |
| 傲嬌 | tsundere |
| 內向/弱氣 | shy, timid |
| 冷/無感情 | cool, emotionless (kuudere) |
| 男性化/英氣 | boyish, gallant |
| 調皮 | mischievous |

The input is a short voice clip; the output is the set of archetypes that fit the character.

## Approach

1. **Data collection.** A labeled character sheet ([`source.csv`](source.csv): name, series, archetype labels, hair color) and several voice clips per character collected from anime and games.
2. **Features.** Clips are loaded with librosa at 22.05 kHz, cut into 5-second windows with a 3-second stride, and converted to 90-band mel-spectrograms (`n_fft` 2048, hop 512).
3. **Model.** A PyTorch dataset (`MelSpecDataset`) turns each window into a spectrogram tensor with a multi-hot archetype target, ready for a CNN classifier with one output per archetype.
4. **Interpretability (planned).** A Grad-CAM and guided backpropagation notebook, set up to show which time and frequency regions of a spectrogram drive a prediction.

## My contribution (Kevin Chien)

- **Data collection and labeling:** gathered the character list and voice clips and built the labeled source sheet.
- **Model implementation:** worked on the spectrogram dataset pipeline and the classifier.

## Where to look

| Path | Contents |
|---|---|
| [`audio_feature.ipynb`](audio_feature.ipynb) | Waveform and mel-spectrogram exploration, the labeled dataframe, `MelSpecDataset` and the training setup |
| [`Untitled.ipynb`](Untitled.ipynb) | Grad-CAM and guided backpropagation code, still on its ResNet-50 image example |
| [`source.csv`](source.csv) | Character sheet: 226 characters, 30 series, archetype labels |
| `voice_source/`, `cheng_Yu-audio/`, `jhow-processed/` | Voice clips per character |

## Notes

- This is a course prototype from 2020. The repository holds the data and the feature pipeline; the training cells in this snapshot are empty, so there are no model results here.
- The voice clips belong to their publishers and studios and are included only for non-commercial course research.
