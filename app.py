import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from catboost import CatBoostClassifier

st.set_page_config(
    page_title="Prediksi & Mitigasi ISPU Kota Kendari",
    layout="wide",
)

PETA_ZONA_KENDARI = {
    0: "Pesisir_Maritim",
    1: "Pusat_Komersial_Mandonga",
    2: "Pendidikan_Permukiman_Kambu_UHO",
    3: "Penyangga_Barat_Puuwatu",
}
DAFTAR_ZONA = list(PETA_ZONA_KENDARI.values())

NILAI_DEFAULT_PARAM = {
    "nama_zona": "Pesisir_Maritim",
    "bulan": 6,
    "hari_dalam_tahun": 180,
    "is_weekend": 0,
    "pm2_5": 12.28,
    "pm10": 13.74,
    "carbon_monoxide": 261.04,
    "nitrogen_dioxide": 4.11,
    "sulphur_dioxide": 1.71,
    "ozone": 41.17,
    "dust": 0.0,
    "uv_index": 9.95,
    "relative_humidity_2m": 86.0,
    "temperature_2m_mean": 26.4,
    "precipitation_sum": 3.0,
    "wind_speed_10m_max": 10.9,
    "skor_ispu": 39.61,
}

PRESET_SKENARIO = {
    "Manual / Kustom": None,
    "Baik": {
        **NILAI_DEFAULT_PARAM,
        "nama_zona": "Pendidikan_Permukiman_Kambu_UHO",
        "pm2_5": 11.0,
        "pm10": 14.0,
        "ozone": 38.0,
        "skor_ispu": 36.0,
    },
    "Sedang": {
        **NILAI_DEFAULT_PARAM,
        "nama_zona": "Pusat_Komersial_Mandonga",
        "pm2_5": 28.5,
        "pm10": 34.0,
        "ozone": 48.0,
        "skor_ispu": 68.0,
    },
    "Tidak Sehat": {
        **NILAI_DEFAULT_PARAM,
        "nama_zona": "Pesisir_Maritim",
        "pm2_5": 65.0,
        "pm10": 72.0,
        "ozone": 56.0,
        "skor_ispu": 115.0,
    },
}


@st.cache_resource
def muat_model_dan_artefak():
    model_cb = CatBoostClassifier()
    model_cb.load_model("model_catboost_h1.cbm")
    artefak_mlp = joblib.load("artefak_mlp_h1.joblib")
    return model_cb, artefak_mlp


def _gabungkan_cf_positif(cf1, cf2):
    cf1 = float(np.clip(cf1, 0.0, 1.0))
    cf2 = float(np.clip(cf2, 0.0, 1.0))
    return round(cf1 + cf2 * (1.0 - cf1), 4)


def inferensi_fc_cf_baris(fakta):
    pm25 = float(fakta.get("pm2_5", 0.0) or 0.0)
    pm10 = float(fakta.get("pm10", 0.0) or 0.0)
    co = float(fakta.get("carbon_monoxide", 0.0) or 0.0)
    no2 = float(fakta.get("nitrogen_dioxide", 0.0) or 0.0)
    so2 = float(fakta.get("sulphur_dioxide", 0.0) or 0.0)
    o3 = float(fakta.get("ozone", 0.0) or 0.0)
    dust = float(fakta.get("dust", 0.0) or 0.0)
    uv = float(fakta.get("uv_index", 0.0) or 0.0)
    rh = float(fakta.get("relative_humidity_2m", 0.0) or 0.0)
    temp = float(fakta.get("temperature_2m_mean", 0.0) or 0.0)
    precip = float(fakta.get("precipitation_sum", 0.0) or 0.0)
    wind = float(fakta.get("wind_speed_10m_max", 0.0) or 0.0)
    skor_ispu = (
        float(fakta["skor_ispu"])
        if ("skor_ispu" in fakta and pd.notna(fakta["skor_ispu"]))
        else np.nan
    )
    zona = str(fakta.get("nama_zona", "Kota_Kendari"))

    fakta_list = []
    aturan_list = []
    cf_kelas = {"Baik": 0.0, "Sedang": 0.0, "Tidak Sehat": 0.0}

    kondisi_tidak_sehat = (pm25 > 55.4) or (
        not np.isnan(skor_ispu) and skor_ispu > 100
    )
    kondisi_sedang = (
        (15.5 < pm25 <= 55.4) or (not np.isnan(skor_ispu) and 50 < skor_ispu <= 100)
    ) and not kondisi_tidak_sehat

    if kondisi_tidak_sehat:
        fakta_list.append("PM2.5 atau skor ISPU melewati ambang Tidak Sehat")
    elif kondisi_sedang:
        fakta_list.append("PM2.5 atau skor ISPU pada rentang Sedang")
    else:
        fakta_list.append("PM2.5 dan skor ISPU pada rentang Baik")

    if pm10 > 150:
        fakta_list.append(f"PM10 tinggi ({pm10})")
    elif pm10 > 50:
        fakta_list.append(f"PM10 meningkat ({pm10})")

    if o3 > 120:
        fakta_list.append(f"Ozone tinggi ({o3})")
    elif o3 > 60:
        fakta_list.append(f"Ozone meningkat ({o3})")

    if no2 > 80 or so2 > 80 or co > 4000 or dust > 50:
        fakta_list.append("Polutan gas/debu meningkat")

    if wind < 5.0 and rh > 85.0:
        fakta_list.append("Angin lemah & kelembapan tinggi")
    if precip >= 10.0:
        fakta_list.append("Curah hujan cukup tinggi")

    # Basis Aturan & Certainty Factor
    if pm25 <= 15.5 and pm10 <= 50 and (np.isnan(skor_ispu) or skor_ispu <= 50):
        aturan_list.append("R1 (Baik)")
        cf_e = 0.90 if pm25 <= 12.0 else 0.75
        cf_kelas["Baik"] = _gabungkan_cf_positif(cf_kelas["Baik"], 0.85 * cf_e)

    if (15.5 < pm25 <= 55.4) or (not np.isnan(skor_ispu) and 50 < skor_ispu <= 100):
        aturan_list.append("R2 (Sedang)")
        cf_e = 0.85 if pm25 > 25.0 else 0.70
        cf_kelas["Sedang"] = _gabungkan_cf_positif(cf_kelas["Sedang"], 0.80 * cf_e)

    if o3 > 60 or pm10 > 50 or no2 > 40 or so2 > 40 or dust > 50:
        aturan_list.append("R3 (Polutan Pendukung Meningkat)")
        cf_kelas["Sedang"] = _gabungkan_cf_positif(cf_kelas["Sedang"], 0.45)

    if wind < 5.0 and rh > 85.0 and not kondisi_tidak_sehat:
        aturan_list.append("R4 (Kondisi Meteorologi Kurang Dispersif)")
        cf_kelas["Sedang"] = _gabungkan_cf_positif(cf_kelas["Sedang"], 0.25)

    if kondisi_tidak_sehat:
        aturan_list.append("R12 (Ambang Tidak Sehat Terlampaui)")
        cf_e = (
            0.95
            if (pm25 > 65.0 or (not np.isnan(skor_ispu) and skor_ispu > 110))
            else 0.85
        )
        cf_kelas["Tidak Sehat"] = _gabungkan_cf_positif(
            cf_kelas["Tidak Sehat"], 0.92 * cf_e
        )

    if max(cf_kelas.values()) == 0.0:
        aturan_list.append("R_Fallback")
        cf_kelas["Baik"] = 0.50

    status_cf = (
        "Tidak Sehat"
        if cf_kelas["Tidak Sehat"] >= 0.50
        else max(cf_kelas, key=cf_kelas.get)
    )

    if status_cf == "Tidak Sehat":
        rek = (
            f"[{zona}] Peringatan kualitas udara TIDAK SEHAT (Suhu {temp}°C, "
            f"Kelembapan {rh}%, Angin {wind} m/s, UV {uv}): kurangi aktivitas "
            "luar ruangan, gunakan masker KN95/KF94, dan pantau kelompok rentan."
        )
    elif status_cf == "Sedang":
        rek = (
            f"[{zona}] Kualitas udara SEDANG (Suhu {temp}°C, Kelembapan {rh}%, "
            f"Angin {wind} m/s, UV {uv}): kelompok sensitif sebaiknya membatasi "
            "aktivitas berat di luar ruangan saat puncak polutan."
        )
    else:
        rek = (
            f"[{zona}] Kualitas udara BAIK (Suhu {temp}°C, Kelembapan {rh}%, "
            f"Angin {wind} m/s, UV {uv}): aktivitas harian dan luar ruangan dapat "
            "berjalan normal."
        )

    return {
        "status_cf": status_cf,
        "cf_tidak_sehat": cf_kelas["Tidak Sehat"],
        "cf_sedang": cf_kelas["Sedang"],
        "cf_baik": cf_kelas["Baik"],
        "aturan_aktif": ", ".join(aturan_list),
        "fakta": " | ".join(fakta_list),
        "rekomendasi": rek,
    }


def _terapkan_aktivasi(z, nama_aktivasi):
    if nama_aktivasi == "tanh":
        return np.tanh(z)
    if nama_aktivasi == "logistic":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))
    if nama_aktivasi == "identity":
        return z
    return np.maximum(0.0, z)


def prediksi_ml_satuan(fakta, model_cb, artefak_mlp):
    fitur_terpilih = artefak_mlp["fitur_terpilih"]
    fitur_numerik = artefak_mlp["fitur_numerik"]
    imputer = artefak_mlp["imputer"]
    scaler = artefak_mlp["scaler"]
    le_mlp = artefak_mlp["le_mlp"]
    model_mlp = artefak_mlp["model_mlp"]

    # 1. Prediksi CatBoost
    baris_cb = pd.DataFrame([{k: fakta[k] for k in fitur_terpilih}])
    pred_cb = str(model_cb.predict(baris_cb).ravel()[0]).strip()

    # 2. Preprocessing numerik (kompatibel lintas versi scikit-learn & Python 3.14)
    arr_num = np.array([[float(fakta[k]) for k in fitur_numerik]], dtype=np.float64)

    if hasattr(imputer, "statistics_"):
        stats = np.asarray(imputer.statistics_, dtype=np.float64)
        arr_num = np.where(np.isnan(arr_num), stats, arr_num)
    else:
        if not hasattr(imputer, "_fill_dtype"):
            imputer._fill_dtype = np.float64
        arr_num = imputer.transform(arr_num)

    if hasattr(scaler, "mean_") and hasattr(scaler, "scale_"):
        mean_arr = np.asarray(scaler.mean_, dtype=np.float64)
        scale_arr = np.asarray(scaler.scale_, dtype=np.float64)
        scale_safe = np.where(scale_arr == 0.0, 1.0, scale_arr)
        X_mlp_in = (arr_num - mean_arr) / scale_safe
    else:
        X_mlp_in = scaler.transform(arr_num)

    # 3. Prediksi MLP
    try:
        pred_num = model_mlp.predict(X_mlp_in)
        idx_kelas = int(np.asarray(pred_num).ravel()[0])
    except AttributeError:
        aktivasi = X_mlp_in
        fungsi_akt = getattr(model_mlp, "activation", "relu")
        for i in range(len(model_mlp.coefs_) - 1):
            z = aktivasi @ model_mlp.coefs_[i] + model_mlp.intercepts_[i]
            aktivasi = _terapkan_aktivasi(z, fungsi_akt)
        logits = aktivasi @ model_mlp.coefs_[-1] + model_mlp.intercepts_[-1]
        if logits.shape[1] == 1:
            idx_kelas = int(logits.ravel()[0] > 0.0)
        else:
            idx_kelas = int(np.argmax(logits, axis=1)[0])

    pred_mlp = str(le_mlp.classes_[idx_kelas]).strip()
    return pred_cb, pred_mlp


# Inisialisasi nilai awal input
for kunci, val in NILAI_DEFAULT_PARAM.items():
    if f"inp_{kunci}" not in st.session_state:
        st.session_state[f"inp_{kunci}"] = val


def terapkan_preset():
    nama_preset = st.session_state["preset_dd"]
    cfg = PRESET_SKENARIO.get(nama_preset)
    if cfg:
        for k, v in cfg.items():
            st.session_state[f"inp_{k}"] = v


st.title("Prediksi ISPU & Mitigasi Risiko Paparan — Kota Kendari")
st.caption(
    "Prediksi kualitas udara H+1 dan mitigasi risiko berbasis CatBoost, "
    "MLP, serta Forward Chaining + Certainty Factor."
)

if not (
    os.path.exists("model_catboost_h1.cbm")
    and os.path.exists("artefak_mlp_h1.joblib")
):
    st.error(
        "File `model_catboost_h1.cbm` atau `artefak_mlp_h1.joblib` tidak "
        "ditemukan di folder yang sama dengan `app.py`."
    )
    st.stop()

model_cb_final, artefak_mlp = muat_model_dan_artefak()

st.selectbox(
    "Mode / Contoh Data",
    options=list(PRESET_SKENARIO.keys()),
    key="preset_dd",
    on_change=terapkan_preset,
)

st.subheader("1. Zona, Waktu & Skor ISPU")
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    nama_zona = st.selectbox("nama_zona", options=DAFTAR_ZONA, key="inp_nama_zona")
with c2:
    bulan = st.number_input("bulan (1-12)", min_value=1, max_value=12, step=1, key="inp_bulan")
with c3:
    hari_dalam_tahun = st.number_input("hari_dalam_tahun", min_value=1, max_value=366, step=1, key="inp_hari_dalam_tahun")
with c4:
    is_weekend = st.number_input("is_weekend (0/1)", min_value=0, max_value=1, step=1, key="inp_is_weekend")
with c5:
    skor_ispu = st.number_input("skor_ispu", min_value=0.0, step=1.0, key="inp_skor_ispu")

st.subheader("2. Parameter Polutan Udara")
p1, p2, p3, p4, p5, p6, p7 = st.columns(7)
with p1:
    pm2_5 = st.number_input("pm2_5 (µg/m³)", min_value=0.0, step=0.5, key="inp_pm2_5")
with p2:
    pm10 = st.number_input("pm10 (µg/m³)", min_value=0.0, step=0.5, key="inp_pm10")
with p3:
    carbon_monoxide = st.number_input("carbon_monoxide", min_value=0.0, step=10.0, key="inp_carbon_monoxide")
with p4:
    nitrogen_dioxide = st.number_input("nitrogen_dioxide", min_value=0.0, step=0.5, key="inp_nitrogen_dioxide")
with p5:
    sulphur_dioxide = st.number_input("sulphur_dioxide", min_value=0.0, step=0.5, key="inp_sulphur_dioxide")
with p6:
    ozone = st.number_input("ozone", min_value=0.0, step=1.0, key="inp_ozone")
with p7:
    dust = st.number_input("dust", min_value=0.0, step=1.0, key="inp_dust")

st.subheader("3. Parameter Cuaca & Meteorologi")
w1, w2, w3, w4, w5 = st.columns(5)
with w1:
    uv_index = st.number_input("uv_index", min_value=0.0, step=0.5, key="inp_uv_index")
with w2:
    relative_humidity_2m = st.number_input("relative_humidity_2m (%)", min_value=0.0, max_value=100.0, step=1.0, key="inp_relative_humidity_2m")
with w3:
    temperature_2m_mean = st.number_input("temperature_2m_mean (°C)", step=0.5, key="inp_temperature_2m_mean")
with w4:
    precipitation_sum = st.number_input("precipitation_sum (mm)", min_value=0.0, step=0.5, key="inp_precipitation_sum")
with w5:
    wind_speed_10m_max = st.number_input("wind_speed_10m_max (m/s)", min_value=0.0, step=0.5, key="inp_wind_speed_10m_max")

if st.button("Jalankan Prediksi", type="primary", use_container_width=True):
    fakta = {
        "nama_zona": nama_zona,
        "bulan": int(bulan),
        "hari_dalam_tahun": int(hari_dalam_tahun),
        "is_weekend": int(is_weekend),
        "pm2_5": float(pm2_5),
        "pm10": float(pm10),
        "carbon_monoxide": float(carbon_monoxide),
        "nitrogen_dioxide": float(nitrogen_dioxide),
        "sulphur_dioxide": float(sulphur_dioxide),
        "ozone": float(ozone),
        "dust": float(dust),
        "uv_index": float(uv_index),
        "relative_humidity_2m": float(relative_humidity_2m),
        "temperature_2m_mean": float(temperature_2m_mean),
        "precipitation_sum": float(precipitation_sum),
        "wind_speed_10m_max": float(wind_speed_10m_max),
        "skor_ispu": float(skor_ispu),
    }

    pred_cb_murni, pred_mlp_murni = prediksi_ml_satuan(fakta, model_cb_final, artefak_mlp)
    res_cf = inferensi_fc_cf_baris(fakta)

    is_tidak_sehat = (
        str(res_cf.get("status_cf", "")).strip() == "Tidak Sehat"
        or float(res_cf.get("cf_tidak_sehat", 0.0)) >= 0.50
    )

    cb_akhir = "Tidak Sehat" if is_tidak_sehat else pred_cb_murni
    mlp_akhir = "Tidak Sehat" if is_tidak_sehat else pred_mlp_murni

    st.divider()
    st.subheader(f"Hasil Prediksi & Inferensi ({fakta['nama_zona']})")

    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("Prediksi Akhir CatBoost", cb_akhir, f"ML murni: {pred_cb_murni}")
    col_m2.metric("Prediksi Akhir MLP", mlp_akhir, f"ML murni: {pred_mlp_murni}")
    col_m3.metric("Status CF / Aturan", res_cf["status_cf"], f"CF Tidak Sehat: {res_cf['cf_tidak_sehat']:.4f}")

    st.markdown(
        f"- **Rincian Certainty Factor:** Baik = `{res_cf['cf_baik']:.4f}` | "
        f"Sedang = `{res_cf['cf_sedang']:.4f}` | Tidak Sehat = `{res_cf['cf_tidak_sehat']:.4f}`\n"
        f"- **Aturan Aktif:** `{res_cf['aturan_aktif']}`\n"
        f"- **Fakta Terdeteksi:** {res_cf['fakta']}"
    )

    if res_cf["status_cf"] == "Tidak Sehat":
        st.error(res_cf["rekomendasi"])
    elif res_cf["status_cf"] == "Sedang":
        st.warning(res_cf["rekomendasi"])
    else:
        st.success(res_cf["rekomendasi"])

    st.subheader("Rekap Parameter Input")
    st.dataframe(pd.DataFrame([fakta]), use_container_width=True)