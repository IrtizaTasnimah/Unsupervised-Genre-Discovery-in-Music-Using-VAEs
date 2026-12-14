# Unsupervised Music Genre Clustering with VAEs

CSE425 (Neural Networks) project. It learns latent representations of music clips with Variational Autoencoders (VAEs), then clusters them to see how well they recover genre **without using labels during training**.

## Dataset

[GTZAN](http://marsyas.info/downloads/datasets.html): 10 genres (blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock), 100 clips each, 30 s per clip. The saved embeddings cover 999 tracks.

## Repository Structure

```
├── cse425_project_easy_task.py   # Easy: MFCC + dense VAE vs PCA
├── 425_project_medium_tasks.py   # Medium: Conv VAE + lyrics fusion + 3 clusterers
├── 425_hard_tasks.py             # Hard: Beta-VAE + multimodal fusion + baselines
├── Z_audio.npy / Z_lyrics.npy / Z_hybrid.npy   # Saved embeddings
├── track_ids.npy / y_true.npy    # Track IDs and genre labels (evaluation only)
├── features_30_sec.csv / features_3_sec.csv    # Precomputed audio features
├── genres_original/              # Raw .wav clips
└── images_original/              # Spectrogram images
```

## Tasks

**Easy** – Extract 20 MFCCs per clip, train a dense VAE (10-d latent, TensorFlow), cluster with K-Means, and compare against PCA using Silhouette and Calinski-Harabasz scores.

**Medium** – Train a convolutional VAE (32-d latent, TensorFlow) on mel spectrograms, optionally fuse with sentence-transformer lyrics embeddings, and cluster with K-Means, Agglomerative and DBSCAN. Evaluated with ARI, Silhouette and Davies-Bouldin against an MFCC baseline.

**Hard** – Train a Beta-VAE (beta=4, PyTorch) on log-mel spectrograms and fuse its latent with text embeddings and CSV metadata. Evaluated with Silhouette, NMI, ARI and Purity against MFCC, PCA and Conv-Autoencoder baselines, with UMAP visualizations.

## Requirements

```bash
pip install numpy pandas scikit-learn matplotlib tqdm librosa soundfile \
            tensorflow torch sentence-transformers umap-learn
```

`ffmpeg` is also needed for the Medium task's fallback audio loader.

## How to Run

The scripts are Google Colab exports, so the easiest way is to upload the project to Google Drive (`MyDrive/CSE425/PROJECT_DATASET/`), open the scripts in Colab, and run them in order.

To run locally, clone the repo, change the path variables at the top of each script (`DATASET_PATH`, `CSV_PATH`, etc.), remove the Colab-only lines (`!pip`, `drive.mount`), and run:

```bash
python cse425_project_easy_task.py
python 425_project_medium_tasks.py
python 425_hard_tasks.py
```

You can also reuse the saved embeddings directly:

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

Z, y = np.load("Z_hybrid.npy"), np.load("y_true.npy")
pred = KMeans(n_clusters=10, n_init="auto", random_state=42).fit_predict(Z)
print("ARI:", adjusted_rand_score(y, pred))
```

## Notes

- `lyrics.csv` is not included, so the Medium task uses zero lyrics vectors unless you provide one.
- In the Hard task, the "text" input is built from track ID strings, not real lyrics.
- Genre labels are used only for evaluation, never for training.
