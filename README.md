# Natural Scene Classification (Intel Image Classification)

CNN de la zero vs. transfer learning (ResNet50), plus ViT (de la zero și preantrenat),
vizualizare t-SNE/UMAP și aplicație Streamlit.

## Setup
```bash
pip install -r requirements.txt
kaggle datasets download -d puneet6060/intel-image-classification -p data --unzip
# structura așteptată:
# data/seg_train/seg_train/<clasă>/*.jpg
# data/seg_test/seg_test/<clasă>/*.jpg
```

## Rulare (în ordine)
```bash
python train.py --model cnn                # CNN de la zero
python train.py --model resnet50           # transfer: 3 epoci head + 7 fine-tuning
python train.py --model vit_scratch --epochs 40
python train.py --model vit_pretrained
python report.py                           # results/summary.md + figures/*.png
python embeddings.py --models cnn resnet50 vit_pretrained
streamlit run app.py
```
Test rapid (5% din date): adaugă `--subset 0.05 --epochs 2 --head-epochs 1 --ft-epochs 1`.

## Protocol experimental
- Același split train/val (15% din `seg_train`, seed fix), aceeași rezoluție (224), aceeași augmentare.
- `seg_test` e folosit o singură dată, la final, cu cel mai bun checkpoint după acuratețea de validare.
- Pentru intervale de încredere, rulează cu mai multe seed-uri: `--seed 1/2/3`.
- `embeddings.py` folosește seed-ul 42 implicit (`--seed` pentru altul).
- Notă: t-SNE/UMAP sunt doar vizualizări; distanțele dintre clustere și dimensiunea lor nu sunt interpretabile
  cantitativ. De aceea scriptul raportează și silhouette score pe embedding-urile originale.
