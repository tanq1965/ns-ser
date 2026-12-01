"""Speech-to-concept qua pretrained speech representation model (de tai Giai doan 1 muc 2:
"kế thừa speech-to-concept module từ các mô hình speech representation có sẵn").

Song song voi perception/features.py (hand-crafted F0/energy/rate/pause qua librosa) - KHONG
thay the duong cu, de co the so sanh cong bang 2 nguon representation tren cung target
(xem perception/ssl_affect.py, scripts/run_iemocap_ssl_affect_experiment.py).

Model: HuBERT-base-ls960 (facebook/hubert-base-ls960) - theo khao sat literature, HuBERT
nhinh hon wav2vec2-base vai diem tren IEMOCAP speaker-independent va generalize cross-dataset
tot hon (arxiv 2111.02735). Pooling: mean theo thoi gian tren last_hidden_state - HuBERT
khong co token dac biet nhu [CLS] cua BERT, mean-pooling la lua chon pho bien nhat cho SER
qua SSL model.
"""

import numpy as np
import torch
from transformers import HubertModel, Wav2Vec2FeatureExtractor

from perception.audio_io import load_audio

MODEL_NAME = "facebook/hubert-base-ls960"
EMBEDDING_DIM = 768
_SAMPLE_RATE = 16000

_model = None
_feature_extractor = None
_device = None


def _get_model():
    global _model, _feature_extractor, _device
    if _model is None:
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        _feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)
        _model = HubertModel.from_pretrained(MODEL_NAME).to(_device)
        _model.eval()
    return _model, _feature_extractor, _device


def extract_ssl_embedding(audio_path: str) -> np.ndarray:
    """Contract giong perception.features.extract_features ve input (.wav mono), khac ve output:
    tra 1 vector 768-dim (EMBEDDING_DIM) thay vi AcousticFeatures 14 field co ten.

    Không fit/train gì ở đây (model pretrained, frozen) — chỉ forward pass lấy representation,
    giống đúng vai trò của `features.py::extract_features` trong pipeline (bước 1, trước khi
    train regressor ở `ssl_affect.py`).
    """
    model, feature_extractor, device = _get_model()
    signal, sr = load_audio(audio_path, sample_rate=_SAMPLE_RATE)

    inputs = feature_extractor(signal, sampling_rate=sr, return_tensors="pt")
    input_values = inputs["input_values"].to(device)

    with torch.no_grad():
        outputs = model(input_values)
    hidden = outputs.last_hidden_state[0]  # (T, EMBEDDING_DIM)
    return hidden.mean(dim=0).cpu().numpy()
