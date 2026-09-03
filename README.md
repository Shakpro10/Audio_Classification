# Capuchin Bird Call Classification

**Deep learning pipeline for detecting Capuchin bird calls in short audio clips and counting detected calls in longer forest recordings using TensorFlow and spectrogram-based audio classification.**

This project implements an end-to-end audio classification workflow in a Jupyter Notebook. It loads and preprocesses WAV/MP3 recordings, converts audio into spectrograms, trains a convolutional neural network (CNN) to distinguish **Capuchin bird calls** from **non-Capuchin audio**, performs inference on individual clips and longer recordings, post-processes consecutive detections, and exports the final call counts to CSV.

The implementation is based on the accompanying `AudioClassification.ipynb` notebook and follows the structure and presentation style of the provided reference README.

---

## ✨ Features

- **Audio loading and normalization** — WAV and MP3 recordings are loaded as mono audio and resampled to **16 kHz**.
- **Binary audio classification** — classifies audio as either a **Capuchin bird call** or **not a Capuchin bird call**.
- **Spectrogram preprocessing** — converts waveform samples into magnitude spectrograms using TensorFlow's STFT operation.
- **TensorFlow data pipeline** — uses `tf.data` for dataset construction, shuffling, batching, caching, and prefetching.
- **CNN-based classifier** — uses convolutional layers, max pooling, flattening, and dense layers for binary classification.
- **Training and evaluation metrics** — tracks loss, precision, and recall during training.
- **Single-clip inference** — predicts the class of individual audio clips using a probability threshold.
- **Long-recording inference** — splits forest recordings into fixed-length windows and classifies each window.
- **Consecutive-detection grouping** — groups consecutive positive windows to estimate individual bird-call events.
- **Batch processing** — processes all recordings in the forest-recordings directory.
- **CSV export** — saves the number of detected Capuchin calls for each recording to `results.csv`.
- **GPU support** — detects available GPUs and enables TensorFlow memory growth when a GPU is available.
- **Memory-aware caching** — uses RAM caching for smaller datasets and disk caching for larger datasets.

---

## 🧠 How It Works

The pipeline follows these major stages:

```text
                         Audio Dataset
                              │
                 ┌────────────┴────────────┐
                 │                         │
          Capuchin Calls             Non-Capuchin Audio
                 │                         │
                 └────────────┬────────────┘
                              │
                              ▼
                     16 kHz Mono Audio
                              │
                              ▼
                  Fixed 48,000-Sample Clips
                              │
                              ▼
                    STFT Spectrograms
                              │
                              ▼
                     CNN Classifier
                              │
                    ┌─────────┴─────────┐
                    │                   │
                 Positive            Negative
              Capuchin Call        Not Capuchin
                    │
                    ▼
             Forest Recordings
                    │
                    ▼
             3-Second Windows
                    │
                    ▼
            Window-Level Predictions
                    │
                    ▼
          Consecutive Detection Grouping
                    │
                    ▼
          Estimated Capuchin Call Count
                    │
                    ▼
                results.csv
```

### Processing configuration

The notebook uses the following core preprocessing configuration:

| Parameter                  |              Value |
| -------------------------- | -----------------: |
| Sample rate                |          16,000 Hz |
| Audio channels             |               Mono |
| Maximum clip length        |     48,000 samples |
| Approximate clip duration  |          3 seconds |
| STFT frame length          |        320 samples |
| STFT frame step            |         32 samples |
| Training batch size        |                 16 |
| Training epochs            |                 10 |
| Training output            | Binary probability |
| Single-clip threshold      |               0.50 |
| Forest-recording threshold |               0.99 |

Audio shorter than 48,000 samples is zero-padded, while longer clips are truncated to 48,000 samples.

---

## 🏗️ Model Architecture

The classifier is implemented as a Keras `Sequential` model:

```text
Input Spectrogram
      │
      ▼
Conv2D (16 filters, 3×3, ReLU)
      │
      ▼
MaxPooling2D
      │
      ▼
Conv2D (32 filters, 3×3, ReLU)
      │
      ▼
MaxPooling2D
      │
      ▼
Flatten
      │
      ▼
Dense (64, ReLU)
      │
      ▼
Dense (1, Sigmoid)
      │
      ▼
Capuchin Probability
```

The model is compiled with:

- **Optimizer:** Adam
- **Loss:** Binary Cross-Entropy
- **Metrics:** Recall and Precision

The notebook expects spectrogram inputs with the shape:

```text
(1491, 257, 1)
```

---

## 📊 Dataset Structure

The notebook expects the dataset to be organized as follows:

```text
dataset/
└── bird_calls/
    ├── Parsed_Capuchinbird_Clips/
    │   ├── *.wav
    │   └── ...
    │
    ├── Parsed_Not_Capuchinbird_Clips/
    │   ├── *.wav
    │   └── ...
    │
    └── Forest Recordings/
        ├── *.mp3
        └── ...
```

### Dataset classes

| Directory                         | Class                                    | Label |
| --------------------------------- | ---------------------------------------- | ----: |
| `Parsed_Capuchinbird_Clips`     | Capuchin bird call                       | `1` |
| `Parsed_Not_Capuchinbird_Clips` | Non-Capuchin audio                       | `0` |
| `Forest Recordings`             | Unlabelled long recordings for inference |    — |

The notebook creates TensorFlow datasets from the two labelled directories, assigns binary labels, concatenates the positive and negative samples, and then applies the preprocessing pipeline.

---

## 📁 Project Structure

A recommended repository structure is:

```text
Capuchin_Bird_Call_Classification/
│
├── AudioClassification.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── results.csv
│
└── dataset/
    └── bird_calls/
        ├── Parsed_Capuchinbird_Clips/
        ├── Parsed_Not_Capuchinbird_Clips/
        └── Forest Recordings/
```

> **Note:** The dataset is not required to be committed to the repository. For a public GitHub project, keep large audio datasets outside Git and document where users can obtain or place the data.

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/Shakpro10/Audio_Classification.git
cd Audio_Classification
```

### 2. Create a virtual environment

Because the notebook was built around **TensorFlow 2.4.1**, use a Python version compatible with that TensorFlow release.

```bash
python -m venv venv
```

**Windows:**

```powershell
venv\Scripts\activate
```

**macOS/Linux:**

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch Jupyter

```bash
jupyter notebook
```

Open:

```text
AudioClassification.ipynb
```

and run the notebook cells in order.

---

## ▶️ Usage

### 1. Prepare the dataset

Place the labelled WAV files and forest MP3 recordings in the expected directory structure:

```text
dataset/bird_calls/
```

The notebook uses paths such as:

```python
dataset/bird_calls/Parsed_Capuchinbird_Clips/
dataset/bird_calls/Parsed_Not_Capuchinbird_Clips/
dataset/bird_calls/Forest Recordings/
```

### 2. Verify the audio loading pipeline

The notebook loads WAV files using `librosa`, converts them to mono, resamples them to 16 kHz, and converts them to TensorFlow tensors.

### 3. Build the TensorFlow dataset

Positive and negative recordings are labelled as:

```text
Capuchin     → 1
Not Capuchin → 0
```

The resulting dataset is shuffled, preprocessed, cached, batched, and prefetched.

### 4. Train the CNN

The model is trained for 10 epochs:

```python
hist = model.fit(train, epochs=10, validation_data=test)
```

Training history is visualized for:

- Loss
- Precision
- Recall

### 5. Predict a single clip

The trained model can be used to classify a single spectrogram:

```python
yhat = model.predict(X_test)
```

The notebook converts predictions into binary classes using a `0.5` threshold for this single-clip demonstration.

### 6. Analyze longer forest recordings

Forest MP3 recordings are divided into consecutive **48,000-sample windows**. Each window is converted into a spectrogram and passed through the trained CNN.

For long-recording inference, the notebook uses a stricter threshold of:

```text
0.99
```

The resulting binary detections are then grouped using consecutive runs of predictions.

### 7. Export results

The final predictions are written to:

```text
results.csv
```

with the following columns:

```csv
recording,capuchin_calls
```

Example:

```text
recording_00.mp3,3
recording_01.mp3,1
```

The exact values depend on the trained model and input recordings.

---

## 🔬 Inference and Post-Processing

For each forest recording:

1. Load the MP3 file.
2. Convert it to 16 kHz mono audio.
3. Split the waveform into 48,000-sample windows.
4. Convert each window to a magnitude spectrogram.
5. Run the trained CNN on the windows.
6. Apply the `0.99` confidence threshold.
7. Group consecutive positive detections.
8. Count the resulting detection groups.
9. Store the count for the recording.
10. Export all recording-level counts to `results.csv`.

This post-processing step is important because multiple consecutive windows may belong to the same continuous bird call.

---

## 🖥️ GPU Support

The notebook checks for available NVIDIA/compatible TensorFlow GPUs:

```python
gpus = tf.config.list_physical_devices('GPU')
```

When GPUs are available, TensorFlow memory growth is enabled:

```python
tf.config.experimental.set_memory_growth(gpu, True)
```

This helps prevent TensorFlow from immediately reserving all available GPU memory.

You can verify the TensorFlow version and cuDNN version from the notebook:

```python
print(tf.__version__)
print(tf.sysconfig.get_build_info()['cudnn_version'])
```

---

## 💾 Memory-Aware Dataset Caching

The notebook uses a dataset-size-aware caching strategy.

For smaller datasets, the preprocessed dataset is cached in RAM:

```python
data = data.cache()
```

For larger datasets, it uses a disk cache:

```python
data = data.cache("cache_file")
```

The pipeline then uses:

```python
shuffle(...)
batch(16)
prefetch(tf.data.AUTOTUNE)
```

to improve training throughput.

> The disk cache file is generated locally and should not be committed to Git.

---

## 🧪 Evaluation

The training pipeline monitors:

- **Binary Cross-Entropy Loss**
- **Precision**
- **Recall**

The notebook also performs a prediction on a test batch and compares predicted labels with the corresponding test labels.

For a more rigorous model evaluation, additional metrics such as accuracy, F1-score, confusion matrix, ROC-AUC, and PR-AUC can be added independently of the current notebook implementation.

---

## 📦 Dependencies

The implementation uses:

- **TensorFlow** — deep learning, tensors, data pipelines, STFT, and model training
- **TensorFlow I/O** — included in the notebook's dependency installation
- **Librosa** — audio loading, resampling, and mono conversion
- **SoundFile** — audio file handling
- **SciPy** — scientific/audio processing utilities
- **Matplotlib** — waveform, spectrogram, and training-history visualization
- **Jupyter Notebook** — interactive execution environment

See `requirements.txt` for the repository dependency specification.

---

## ⚠️ Important Notes

### TensorFlow version compatibility

The original notebook explicitly installs:

```bash
tensorflow==2.4.1
tensorflow-gpu==2.4.1
tensorflow-io
matplotlib
```

The included `requirements.txt` reflects the TensorFlow 2.4.1-based implementation. TensorFlow 2.4.1 is an older release, so the project should be run in a compatible Python environment rather than assuming compatibility with the latest Python release.

### Dataset paths

The notebook uses relative paths. Run it from the project root so that paths such as:

```text
dataset/bird_calls/...
```

resolve correctly.

### Model weights

The notebook trains the model in memory and uses that trained model for subsequent inference. It does not currently include a separate model-checkpoint/export workflow.

If you later add saved weights, keep large model artifacts out of Git when appropriate and document their location.

### Thresholds

The notebook uses different thresholds for different stages:

- **0.50** for the single-clip prediction example.
- **0.99** for long forest recordings.

These thresholds are part of the current implementation and can be tuned for a different precision/recall trade-off.

---

## 🚀 Potential Extensions

The current notebook provides the complete training-to-inference workflow. Possible future improvements include:

- Saving and loading trained model checkpoints.
- Adding a dedicated validation split.
- Tracking accuracy and F1-score.
- Generating confusion matrices and classification reports.
- Applying data augmentation to improve robustness.
- Using a more specialized audio classification architecture.
- Adding configurable confidence thresholds.
- Supporting real-time microphone inference.
- Building a lightweight deployment API or web interface.
- Exporting the trained model to TensorFlow Lite for edge deployment.

These are suggested extensions rather than components of the current notebook.

---

## 📄 License

MIT License

Copyright (c) 2026 Shakiru Sikiru

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.

---

## 🙏 Acknowledgements

Built as an end-to-end TensorFlow audio-classification workflow for detecting Capuchin bird calls from labelled clips and longer forest recordings.

The project structure and documentation style are adapted from the provided reference README. fileciteturn2file0L9-L15
