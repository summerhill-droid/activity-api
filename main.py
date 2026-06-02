from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import joblib
import numpy as np
from scipy.stats.mstats import winsorize
from scipy.stats import skew, kurtosis
import warnings
warnings.filterwarnings('ignore')

app = FastAPI(title="ActivitySense API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("final_model_winsorized_tuned.pkl")
CLASSES = ['Baseline', 'Navigation', 'Watching', 'Typing']
EMOJIS  = ['😶', '🚶', '👀', '⌨️']

class SensorWindow(BaseModel):
    ax: List[float]; ay: List[float]; az: List[float]
    gx: List[float]; gy: List[float]; gz: List[float]
    pitch: List[float]
    lux: List[float]
    steps: List[float]
    pressure: List[float]

def winsorize_signal(a, limits=(0.05, 0.05)):
    """시계열 신호에 winsorize 적용 (이상치 클리핑)"""
    return np.array(winsorize(a, limits=limits))

def spectral(a, fs=10):
    n = len(a)
    x = a - a.mean()
    freqs = np.fft.rfftfreq(n, 1/fs)
    fft   = np.fft.rfft(x)
    power = np.abs(fft)**2 / n
    energy = power[1:].sum()
    dom = freqs[1:][np.argmax(power[1:])] if len(power) > 1 else 0
    return energy, dom

def extract_features(w: SensorWindow):
    # ── 1. 원시 신호 → numpy
    ax_r = np.array(w.ax); ay_r = np.array(w.ay); az_r = np.array(w.az)
    gx_r = np.array(w.gx); gy_r = np.array(w.gy); gz_r = np.array(w.gz)
    pitch_r = np.array(w.pitch)
    lux_r   = np.array(w.lux)
    steps_r = np.array(w.steps)
    pres_r  = np.array(w.pressure)

    # ── 2. Winsorize 적용 (노트북과 동일: limits=[0.05, 0.05])
    ax = winsorize_signal(ax_r); ay = winsorize_signal(ay_r); az = winsorize_signal(az_r)
    gx = winsorize_signal(gx_r); gy = winsorize_signal(gy_r); gz = winsorize_signal(gz_r)
    pitch = winsorize_signal(pitch_r)
    lux   = winsorize_signal(lux_r)
    steps = winsorize_signal(steps_r)
    pres  = winsorize_signal(pres_r)

    # ── 3. Feature 추출
    acc_mag  = np.sqrt(ax**2 + ay**2 + az**2)
    gyro_mag = np.sqrt(gx**2 + gy**2 + gz**2)

    axj = np.diff(ax); ayj = np.diff(ay); azj = np.diff(az)
    gxj = np.diff(gx); gyj = np.diff(gy); gzj = np.diff(gz)

    spax = spectral(ax); spay = spectral(ay); spaz = spectral(az)
    spgx = spectral(gx); spgy = spectral(gy); spgz = spectral(gz)

    iqr = lambda a: np.percentile(a,75) - np.percentile(a,25)

    feat = [
        acc_mag.mean(), acc_mag.std(),                          # 0-1
        pitch.mean(), pitch.ptp(),                              # 2-3
        gyro_mag.var(),                                         # 4
        lux.mean(),                                             # 5
        steps.ptp(),                                            # 6
        pres.ptp(),                                             # 7
        acc_mag.min(), acc_mag.max(),                           # 8-9
        np.median(acc_mag), iqr(acc_mag),                       # 10-11
        gyro_mag.mean(), gyro_mag.std(),                        # 12-13
        gyro_mag.min(), gyro_mag.max(),                         # 14-15
        np.median(gyro_mag), iqr(gyro_mag),                     # 16-17
        np.abs(ax).mean(), ax.std(),                            # 18-19
        np.abs(ay).mean(), ay.std(),                            # 20-21
        np.abs(az).mean(), az.std(),                            # 22-23
        np.abs(gx).mean(), gx.std(),                            # 24-25
        np.abs(gy).mean(), gy.std(),                            # 26-27
        np.abs(gz).mean(), gz.std(),                            # 28-29
        axj.mean(), axj.std(), ayj.mean(), ayj.std(),           # 30-33
        azj.mean(), azj.std(),                                  # 34-35
        gxj.mean(), gxj.std(), gyj.mean(), gyj.std(),           # 36-39
        gzj.mean(), gzj.std(),                                  # 40-41
        skew(acc_mag), kurtosis(acc_mag),                       # 42-43
        skew(gyro_mag), kurtosis(gyro_mag),                     # 44-45
        skew(ax), kurtosis(ax), skew(ay), kurtosis(ay),         # 46-49
        skew(az), kurtosis(az),                                 # 50-51
        skew(gx), kurtosis(gx), skew(gy), kurtosis(gy),         # 52-55
        skew(gz), kurtosis(gz),                                 # 56-57
        np.sqrt((acc_mag**2).mean()),                           # 58
        np.sqrt((gyro_mag**2).mean()),                          # 59
        np.sqrt((ax**2).mean()), np.sqrt((ay**2).mean()),       # 60-61
        np.sqrt((az**2).mean()),                                # 62
        np.sqrt((gx**2).mean()), np.sqrt((gy**2).mean()),       # 63-64
        np.sqrt((gz**2).mean()),                                # 65
        spax[0], spax[1], spay[0], spay[1],                     # 66-69
        spaz[0], spaz[1],                                       # 70-71
        spgx[0], spgx[1], spgy[0], spgy[1],                     # 72-75
        spgz[0], spgz[1],                                       # 76-77
    ]
    return feat

@app.get("/")
def root():
    return {
        "status": "ok",
        "model": "RandomForestClassifier",
        "accuracy": "93.40%",
        "preprocessing": "winsorized (limits=0.05)",
        "n_estimators": 200,
        "n_features": 78,
    }

@app.post("/predict/window")
def predict_window(w: SensorWindow):
    feat  = extract_features(w)
    X     = np.array(feat).reshape(1, -1)
    probs = model.predict_proba(X)[0]
    idx   = int(np.argmax(probs))
    return {
        "class_index":   idx,
        "class_name":    CLASSES[idx],
        "emoji":         EMOJIS[idx],
        "confidence":    float(probs[idx]),
        "probabilities": {CLASSES[i]: float(probs[i]) for i in range(4)},
    }
