# Meow Cat Classification

This repository contains a classification model to classify cat vocalizations based on the context of the sound, using a dataset that includes different cat behaviors. The dataset is available on Kaggle and contains audio files of cats in various contexts such as brushing, waiting for food, and isolation in an unfamiliar environment.

## Dataset Overview

The dataset consists of audio recordings from cats with filenames following a specific naming convention:

C_NNNNN_BB_SS_OOOOO_RXX


Where:
- **C**: Emission context (the behavior or condition of the cat during the recording):
  - `B` = Brushing (cat being brushed or groomed)
  - `F` = Waiting for food (cat waiting for food)
  - `I` = Isolation in an unfamiliar environment (cat isolated in an unknown environment)
  
- **NNNNN**: Cat's unique ID (each cat is assigned a unique identifier)

- **BB**: Breed of the cat:
  - `MC` = Maine Coon (long-haired, large breed)
  - `EU` = European Shorthair (short-haired, sturdy breed)

- **SS**: Sex and neutering status of the cat:
  - `FI` = Female, Intact (female cat, not spayed)
  - `FN` = Female, Neutered (female cat, spayed)
  - `MI` = Male, Intact (male cat, not neutered)
  - `MN` = Male, Neutered (male cat, neutered)

- **OOOOO**: Owner's unique ID (identifies the owner of the cat)

- **R**: Recording session (can be 1, 2, or 3, indicating the session number)

- **XX**: Vocalization counter (values from `01` to `99` indicating the order of the vocalization in the session)

## Classes in the Dataset

The dataset contains three primary classes based on the emission context (the behavior of the cat during the vocalization):

1. **Brushing (B)**: Audio recordings of cats being brushed or groomed.
2. **Waiting for Food (F)**: Audio recordings of cats waiting for food.
3. **Isolation (I)**: Audio recordings of cats isolated in an unfamiliar environment.

## Dependencies

This project requires the following Python libraries:
- `tensorflow` (for deep learning)
- `librosa` (for audio feature extraction)
- `numpy` (for data manipulation)
- `scikit-learn` (for data preprocessing and model evaluation)
- `matplotlib` (for plotting training and validation accuracy)

