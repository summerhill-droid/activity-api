from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import joblib
import numpy as np
import warnings
warnings.filterwarnings('ignore')

app = FastAPI(title="ActivitySense API")

# CORS 허용 (Snack/앱에서 호출 가능하게)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 모델 로드
model = joblib.load("final_model_winsorized_tuned.pkl")
CLASSES = ['Baseline', 'Navigation', 'Watching', 'Typing']
EMOJIS  = ['😶', '🚶', '👀', '⌨️']

# ── 요청 형식: 78개 feature 벡터
class FeatureRequest(BaseModel):
    features: List[float]  # 길이 78

# ── 센서 윈도우 통째로 보내는 형식 (선택)
class SensorWindow(BaseModel):
    ax: List[float]; ay: List[float]; az: List[float]
    gx: List[float]; gy: List[float]; gz: List[float]
    pitch: List[float]
    lux: List[float]
    steps: List[float]
    pressure: List[float]

def extract_features(w: SensorWindow):
    ax, ay, az = np.array(w.ax), np.array(w.ay), np.array(w.az)
    gx, gy, gz = np.array(w.gx), np.array(w.gy), np.array(w.gz)
    pitch = np.array(w.pitch)
    lux   = np.array(w.lux)
    steps = np.array(w.steps)
    pres  = np.array(w.pressure)

    acc_mag  = np.sqrt(ax**2 + ay**2 + az**2)
    gyro_mag = np.sqrt(gx**2 + gy**2 + gz**2)

    def jerk(a): return np.diff(a)
    def spectral(a, fs=10):
        n = len(a); x = a - a.mean()
        freqs = np.fft.rfftfreq(n, 1/fs)
        fft = np.fft.rfft(x)
        power = np.abs(fft)**2 / n
        energy = power[1:].sum()
        dom = freqs[1:][np.argmax(power[1:])] if len(power) > 1 else 0
        return energy, dom

    axj, ayj, azj = jerk(ax), jerk(ay), jerk(az)
    gxj, gyj, gzj = jerk(gx), jerk(gy), jerk(gz)

    spax = spectral(ax); spay = spectral(ay); spaz = spectral(az)
    spgx = spectral(gx); spgy = spectral(gy); spgz = spectral(gz)

    from scipy.stats import skew, kurtosis
    def sk(a): return skew(a)
    def kt(a): return kurtosis(a)

    feat = [
        acc_mag.mean(), acc_mag.std(),
        pitch.mean(), pitch.ptp(),
        gyro_mag.var(),
        lux.mean(),
        steps.ptp(),
        pres.ptp(),
        acc_mag.min(), acc_mag.max(), np.median(acc_mag), np.percentile(acc_mag,75)-np.percentile(acc_mag,25),
        gyro_mag.mean(), gyro_mag.std(), gyro_mag.min(), gyro_mag.max(), np.median(gyro_mag), np.percentile(gyro_mag,75)-np.percentile(gyro_mag,25),
        np.abs(ax).mean(), ax.std(),
        np.abs(ay).mean(), ay.std(),
        np.abs(az).mean(), az.std(),
        np.abs(gx).mean(), gx.std(),
        np.abs(gy).mean(), gy.std(),
        np.abs(gz).mean(), gz.std(),
        axj.mean(), axj.std(), ayj.mean(), ayj.std(), azj.mean(), azj.std(),
        gxj.mean(), gxj.std(), gyj.mean(), gyj.std(), gzj.mean(), gzj.std(),
        sk(acc_mag), kt(acc_mag), sk(gyro_mag), kt(gyro_mag),
        sk(ax), kt(ax), sk(ay), kt(ay), sk(az), kt(az),
        sk(gx), kt(gx), sk(gy), kt(gy), sk(gz), kt(gz),
        np.sqrt((acc_mag**2).mean()), np.sqrt((gyro_mag**2).mean()),
        np.sqrt((ax**2).mean()), np.sqrt((ay**2).mean()), np.sqrt((az**2).mean()),
        np.sqrt((gx**2).mean()), np.sqrt((gy**2).mean()), np.sqrt((gz**2).mean()),
        spax[0], spax[1], spay[0], spay[1], spaz[0], spaz[1],
        spgx[0], spgx[1], spgy[0], spgy[1], spgz[0], spgz[1],
    ]
    return feat

@app.get("/")
def root():
    return {"status": "ok", "model": "RandomForestClassifier", "accuracy": "91.36%"}

@app.post("/predict/features")
def predict_features(req: FeatureRequest):
    """78개 feature 벡터로 직접 예측"""
    X = np.array(req.features).reshape(1, -1)
    probs = model.predict_proba(X)[0]
    idx   = int(np.argmax(probs))
    return {
        "class_index":    idx,
        "class_name":     CLASSES[idx],
        "emoji":          EMOJIS[idx],
        "confidence":     float(probs[idx]),
        "probabilities": {CLASSES[i]: float(probs[i]) for i in range(4)},
    }

@app.post("/predict/window")
def predict_window(w: SensorWindow):
    """센서 윈도우 데이터로 예측 (feature 추출 서버에서 처리)"""
    feat = extract_features(w)
    X    = np.array(feat).reshape(1, -1)
    probs = model.predict_proba(X)[0]
    idx   = int(np.argmax(probs))
    return {
        "class_index":    idx,
        "class_name":     CLASSES[idx],
        "emoji":          EMOJIS[idx],
        "confidence":     float(probs[idx]),
        "probabilities": {CLASSES[i]: float(probs[i]) for i in range(4)},
    }
