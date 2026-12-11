"""Dashboard Analisis dan Prediksi Harga Bitcoin - Muhammad Khairul Ikhsan.
Jalankan: python -m streamlit run app.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Analisis Bitcoin", layout="wide")
FOLDER = Path(__file__).parent
NAMA_FILE = ["btc_harian.csv", "btcusd_1-min_data.csv", "btcusd_1-min_data.csv.gz", "btcusd_1-min_data.csv.zip"]
FITUR = {"ret_1": "Return 1 hari", "ret_7": "Return 7 hari", "ret_30": "Return 30 hari",
         "gap_ma7": "Jarak ke MA7", "gap_ma30": "Jarak ke MA30", "gap_ma200": "Jarak ke MA200",
         "vol_30": "Volatilitas 30 hari", "rentang": "Rentang harian (High-Low)",
         "rsi": "RSI 14 hari", "volume_rel": "Volume relatif 30 hari"}


# ---------- DATA ----------
@st.cache_data(show_spinner="Membaca data per menit (sekali saja, bisa 1 menit)...")
def muat_harian(path, mtime):
    """Membaca CSV per menit secara bertahap lalu meringkasnya menjadi data harian."""
    potongan = []
    for c in pd.read_csv(path, chunksize=1_000_000):
        c.columns = c.columns.str.lower()
        c = c.apply(pd.to_numeric, errors="coerce").dropna(subset=["timestamp", "close"])
        c = c.sort_values("timestamp")
        c["tanggal"] = pd.to_datetime(c["timestamp"], unit="s").dt.floor("D")
        potongan.append(c.groupby("tanggal").agg(
            open=("open", "first"), high=("high", "max"), low=("low", "min"),
            close=("close", "last"), volume=("volume", "sum"), menit=("close", "size")))
    d = pd.concat(potongan).groupby(level=0).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last",
         "volume": "sum", "menit": "sum"}).sort_index()
    if d["menit"].max() > 1 and d["menit"].iloc[-1] < 1400:  # hari terakhir belum lengkap
        d = d.iloc[:-1]
    return d


def tambah_fitur(d):
    d = d.copy()
    c = d["close"]
    d["return"] = c.pct_change()
    for n in (1, 7, 30):
        d[f"ret_{n}"] = np.log(c / c.shift(n))
    for n in (7, 30, 200):
        d[f"ma{n}"] = c.rolling(n).mean()
        d[f"gap_ma{n}"] = c / d[f"ma{n}"] - 1
    d["vol_30"] = d["ret_1"].rolling(30).std()
    d["rentang"] = (d["high"] - d["low"]) / c
    delta = c.diff()
    naik = delta.clip(lower=0).rolling(14).mean()
    turun = (-delta.clip(upper=0)).rolling(14).mean()
    d["rsi"] = 100 * naik / (naik + turun)
    d["volume_rel"] = d["volume"] / d["volume"].rolling(30).mean()
    return d.replace([np.inf, -np.inf], np.nan)


# ---------- MODEL ----------
@st.cache_data(show_spinner="Melatih model...")
def latih(d, h, porsi_uji):
    """Target: perubahan log harga h hari ke depan. Pembagian data berurutan waktu."""
    data = d[list(FITUR) + ["close"]].copy()
    data["target"] = np.log(d["close"].shift(-h) / d["close"])
    lengkap = data.dropna()
    potong = int(len(lengkap) * (1 - porsi_uji))
    latih_ = lengkap.iloc[:potong - h]   # jeda h hari agar data uji tidak bocor
    uji = lengkap.iloc[potong:]
    model = {
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=5, min_samples_leaf=20, random_state=42, n_jobs=-1),
    }
    pred = {"Baseline (harga tetap)": np.zeros(len(uji))}
    kini = data[list(FITUR)].dropna().iloc[[-1]]
    depan, penting = {"Baseline (harga tetap)": 0.0}, None
    for nama, m in model.items():
        m.fit(latih_[list(FITUR)], latih_["target"])
        pred[nama] = m.predict(uji[list(FITUR)])
        m.fit(lengkap[list(FITUR)], lengkap["target"])   # latih ulang untuk masa depan
        depan[nama] = float(m.predict(kini)[0])
        if nama == "Random Forest":
            penting = pd.Series(m.feature_importances_, index=FITUR.values()).sort_values()

    aktual = uji["close"] * np.exp(uji["target"])
    harga = pd.DataFrame({"Aktual": aktual})
    baris, galat = [], {}
    for nama, p in pred.items():
        harga[nama] = uji["close"] * np.exp(p)
        galat[nama] = (uji["target"] - p).quantile([0.1, 0.9]).values
        arah = np.nan if nama.startswith("Baseline") else np.mean(
            np.sign(p) == np.sign(uji["target"])) * 100
        mape = np.mean(np.abs(harga[nama] / aktual - 1)) * 100
        baris.append({"Model": nama,
                      "MAE (USD)": mean_absolute_error(aktual, harga[nama]),
                      "RMSE (USD)": np.sqrt(mean_squared_error(aktual, harga[nama])),
                      "MAPE (%)": mape, "Akurasi harga (100-MAPE, %)": 100 - mape,
                      "R2 harga": r2_score(aktual, harga[nama]),
                      "R2 return": r2_score(uji["target"], p),
                      "Akurasi arah (%)": arah})
    harga.index = harga.index + pd.Timedelta(days=h)   # tanggal yang diprediksi
    return harga, pd.DataFrame(baris).set_index("Model"), depan, galat, penting


# ---------- CHATBOT (NLP berbasis aturan) ----------
BULAN = ["januari", "februari", "maret", "april", "mei", "juni", "juli", "agustus",
         "september", "oktober", "november", "desember"]


def sinyal(d):
    x = d.iloc[-1]
    s = []
    s.append(("Tren jangka panjang", "naik" if x.close > x.ma200 else "turun",
              f"harga {'di atas' if x.close > x.ma200 else 'di bawah'} MA200 (${x.ma200:,.0f})"))
    s.append(("Tren jangka pendek", "naik" if x.ma7 > x.ma30 else "turun",
              f"MA7 {'di atas' if x.ma7 > x.ma30 else 'di bawah'} MA30"))
    kond = "jenuh beli" if x.rsi > 70 else "jenuh jual" if x.rsi < 30 else "netral"
    s.append(("Momentum (RSI)", kond, f"RSI = {x.rsi:.0f}"))
    tinggi = x.vol_30 > d["vol_30"].tail(365).median()
    s.append(("Risiko", "tinggi" if tinggi else "relatif rendah",
              f"volatilitas 30 hari {x.vol_30 * 100:.2f}% per hari, dibanding median 1 tahun"))
    return s


def rekomendasi(d):
    s = sinyal(d)
    panjang, pendek, rsi, risiko = (v[1] for v in s)
    if panjang == "turun" and pendek == "turun":
        saran = "Tren masih lemah. Sikap hati-hati: hindari membeli sekaligus dalam jumlah besar."
    elif panjang == "naik" and pendek == "naik" and rsi != "jenuh beli":
        saran = "Tren mendukung. Pembelian bertahap bisa dipertimbangkan, dengan batas kerugian."
    elif rsi == "jenuh beli":
        saran = "Kenaikan sudah cepat. Sebaiknya menunggu koreksi sebelum menambah posisi."
    else:
        saran = "Sinyal campuran. Sebaiknya menunggu arah yang lebih jelas."
    if risiko == "tinggi":
        saran += " Volatilitas sedang tinggi, jadi perkecil ukuran posisi."
    return s, saran


def jawab(tanya, d):
    t = tanya.lower()
    m = re.search(r"(\d{1,2})\s+(" + "|".join(BULAN) + r")\s+(20\d\d)", t)
    iso = re.search(r"20\d\d-\d\d-\d\d", t)
    if m or iso:
        try:
            tgl = pd.Timestamp(iso.group()) if iso else pd.Timestamp(
                int(m[3]), BULAN.index(m[2]) + 1, int(m[1]))
        except ValueError:
            return "Tanggal itu tidak valid."
        if tgl not in d.index:
            return "Tanggal itu tidak ada di data yang sedang dipilih."
        x = d.loc[tgl]
        return (f"Pada {tgl:%d-%m-%Y}: buka ${x.open:,.2f}, tertinggi ${x.high:,.2f}, "
                f"terendah ${x.low:,.2f}, tutup ${x.close:,.2f}, volume {x.volume:,.0f} BTC.")
    th = re.search(r"\b(20\d\d)\b", t)
    sub, ket = d, "periode terpilih"
    if th:
        sub, ket = d[d.index.year == int(th[1])], f"tahun {th[1]}"
        if sub.empty:
            return f"Tidak ada data {ket}."
    if re.search(r"rekomendasi|saran|beli|jual|investasi", t):
        s, saran = rekomendasi(d)
        return saran + " Alasan: " + "; ".join(v[2] for v in s) + ". (Bukan nasihat keuangan.)"
    if re.search(r"prediksi|ramal|perkiraan|besok|depan", t):
        h = 30 if "bulan" in t or "30" in t else 7 if "minggu" in t or "7" in t else 1
        _, ev, depan, _, _ = latih(d, h, 0.2)
        nama = ev["MAE (USD)"].idxmin()
        p = d["close"].iloc[-1] * np.exp(depan[nama])
        return (f"Perkiraan {h} hari setelah {d.index[-1]:%d-%m-%Y}: ${p:,.0f} "
                f"(model {nama}, MAPE uji {ev.loc[nama, 'MAPE (%)']:.2f}%). Ini estimasi, bukan kepastian.")
    if re.search(r"tertinggi|termahal|maksimum", t):
        return f"Harga tertinggi {ket}: ${sub.high.max():,.2f} pada {sub.high.idxmax():%d-%m-%Y}."
    if re.search(r"terendah|termurah|minimum", t):
        return f"Harga terendah {ket}: ${sub.low.min():,.2f} pada {sub.low.idxmin():%d-%m-%Y}."
    if re.search(r"rata", t):
        return f"Rata-rata harga penutupan {ket}: ${sub.close.mean():,.2f}."
    if re.search(r"volatil|risiko", t):
        return f"Volatilitas harian {ket}: {sub['return'].std() * 100:.2f}%."
    if re.search(r"volume", t):
        return f"Total volume {ket}: {sub.volume.sum():,.0f} BTC."
    if re.search(r"naik|turun|return|kinerja|tren", t):
        ubah = (sub.close.iloc[-1] / sub.close.iloc[0] - 1) * 100
        return f"Perubahan harga {ket}: {ubah:+.1f}% (${sub.close.iloc[0]:,.2f} ke ${sub.close.iloc[-1]:,.2f})."
    if re.search(r"harga|terakhir|sekarang", t):
        return f"Harga penutupan terakhir: ${d.close.iloc[-1]:,.2f} ({d.index[-1]:%d-%m-%Y})."
    return ("Saya belum paham. Coba: 'harga tertinggi 2021', 'harga 17 Agustus 2024', "
            "'rata-rata harga 2023', 'prediksi minggu depan', atau 'apa rekomendasinya?'")


# ---------- TAMPILAN ----------
st.title("Analisis dan Prediksi Harga Bitcoin (BTC)")
st.caption("Muhammad Khairul Ikhsan | Data historis BTC/USD interval 1 menit")

path = next((FOLDER / n for n in NAMA_FILE if (FOLDER / n).exists()), None)
if path is None:
    st.error(f"File data belum ada. Letakkan btcusd_1-min_data.csv di folder: {FOLDER}")
    st.stop()

semua = tambah_fitur(muat_harian(str(path), path.stat().st_mtime))
awal, akhir = semua.index[0].date(), semua.index[-1].date()
mulai_def = max(awal, pd.Timestamp("2017-01-01").date())
if mulai_def >= akhir:
    mulai_def = awal
st.sidebar.header("Filter")
rentang = st.sidebar.date_input("Rentang tanggal", (mulai_def, akhir), min_value=awal, max_value=akhir)
if len(rentang) != 2:
    st.stop()
d = semua.loc[str(rentang[0]):str(rentang[1])]
if len(d) < 400:
    st.warning("Pilih rentang minimal 400 hari agar analisis dan model bermakna.")
    st.stop()
st.sidebar.write(f"{len(d):,} hari data")

t1, t2, t3, t4 = st.tabs(["1. Deskriptif", "2. Diagnostik", "3. Prediktif", "4. Kognitif"])

with t1:
    x = d.iloc[-1]
    k = st.columns(5)
    k[0].metric("Harga terakhir", f"${x.close:,.0f}", f"{x['return'] * 100:+.2f}% harian")
    k[1].metric("Perubahan 30 hari", f"{(x.close / d.close.iloc[-31] - 1) * 100:+.1f}%")
    k[2].metric("Harga tertinggi", f"${d.high.max():,.0f}")
    k[3].metric("Volatilitas tahunan", f"{d['return'].std() * np.sqrt(365) * 100:.0f}%")
    k[4].metric("Rata-rata volume/hari", f"{d.volume.mean():,.0f} BTC")

    log = st.toggle("Skala logaritmik")
    fig = px.line(d, y=["close", "ma30", "ma200"], log_y=log, title="Harga penutupan, MA30, MA200")
    st.plotly_chart(fig.update_layout(xaxis_title="", yaxis_title="USD", legend_title=""))
    st.plotly_chart(px.bar(d.resample("W").volume.sum(), title="Volume mingguan (BTC)")
                    .update_layout(showlegend=False, xaxis_title="", yaxis_title="BTC"))

    tahun = d.groupby(d.index.year).agg(
        awal=("close", "first"), akhir=("close", "last"), rata_rata=("close", "mean"),
        tertinggi=("high", "max"), terendah=("low", "min"), volume=("volume", "sum"))
    tahun["perubahan_%"] = (tahun.akhir / tahun.awal - 1) * 100
    tahun.index.name = "tahun"
    st.subheader("Ringkasan per tahun")
    st.dataframe(tahun.style.format("{:,.1f}"))

    a, b = st.columns(2)
    a.subheader("Statistik deskriptif")
    a.dataframe(d[["open", "high", "low", "close", "volume", "return"]].describe().style.format("{:,.4f}"))
    b.plotly_chart(px.histogram(d, x="return", nbins=80, title="Distribusi return harian"))
    bln = d.close.resample("ME").last().pct_change() * 100
    peta = pd.DataFrame({"t": bln.index.year, "b": bln.index.month, "r": bln.values}).pivot(
        index="t", columns="b", values="r")
    st.plotly_chart(px.imshow(peta, text_auto=".0f", color_continuous_scale="RdBu",
                              color_continuous_midpoint=0, aspect="auto",
                              labels={"x": "Bulan", "y": "Tahun", "color": "%"},
                              title="Return bulanan (%)"))
    st.info(f"**Pola umum:** harga berubah {(x.close / d.close.iloc[0] - 1) * 100:+,.0f}% pada periode ini. "
            f"Tahun terbaik {tahun['perubahan_%'].idxmax()} ({tahun['perubahan_%'].max():+.0f}%), "
            f"terburuk {tahun['perubahan_%'].idxmin()} ({tahun['perubahan_%'].min():+.0f}%). "
            f"{(d['return'] > 0).mean() * 100:.0f}% hari ditutup naik.")

with t2:
    st.subheader("Variabel apa yang berkaitan dengan gejolak harga?")
    kor = d[list(FITUR)].rename(columns=FITUR).corr()
    st.plotly_chart(px.imshow(kor, text_auto=".2f", color_continuous_scale="RdBu", zmin=-1, zmax=1,
                              height=650, title="Korelasi antarvariabel"))
    g = d.dropna(subset=["return", "volume_rel"]).copy()
    g["gerak"] = g["return"].abs() * 100
    r = g.gerak.corr(g.volume_rel)
    st.plotly_chart(px.scatter(g, x="volume_rel", y="gerak", opacity=0.4,
                               labels={"volume_rel": "Volume relatif (x rata-rata 30 hari)",
                                       "gerak": "Perubahan harga absolut (%)"},
                               title=f"Volume vs besarnya perubahan harga (korelasi {r:.2f})"))

    st.subheader("Perbandingan antarkelompok")
    g["Kelompok volume"] = pd.qcut(g.volume_rel, 4, labels=["Sepi", "Sedang", "Ramai", "Sangat ramai"])
    g["Kondisi pasar"] = np.where(g.ma200.isna(), None, np.where(g.close > g.ma200, "Di atas MA200", "Di bawah MA200"))
    hari = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
    g["Hari"] = [hari[i] for i in g.index.dayofweek]
    for kol, satu in zip(st.columns(3), ["Kelompok volume", "Kondisi pasar", "Hari"]):
        ring = g.groupby(satu, observed=True).gerak.mean()
        if satu == "Hari":
            ring = ring.reindex(hari)
        kol.plotly_chart(px.bar(ring, title=f"Rata-rata gejolak: {satu}")
                         .update_layout(showlegend=False, yaxis_title="%"))

    st.subheader("10 hari dengan perubahan paling ekstrem")
    top = g.nlargest(10, "gerak")[["close", "return", "volume_rel", "rentang"]]
    st.dataframe(top.style.format({"close": "${:,.0f}", "return": "{:+.1%}",
                                   "volume_rel": "{:.1f}x", "rentang": "{:.1%}"}))
    vol_g = g.groupby("Kelompok volume", observed=True).gerak.mean()
    kondisi = g.groupby("Kondisi pasar").gerak.mean()
    teks = (f"- Hari bervolume **sangat ramai** rata-rata bergerak **{vol_g.iloc[-1]:.2f}%**, "
            f"hari **sepi** hanya **{vol_g.iloc[0]:.2f}%**.\n"
            f"- Pada 10 hari paling ekstrem, volume rata-rata **{top.volume_rel.mean():.1f}x** normal.\n")
    if len(kondisi) == 2:
        teks += (f"- Gejolak di bawah MA200: **{kondisi['Di bawah MA200']:.2f}%**, "
                 f"di atas MA200: **{kondisi['Di atas MA200']:.2f}%**.\n")
    teks += ("\n**Kemungkinan penyebab:** lonjakan volume menandakan banyak pelaku bereaksi bersamaan "
             "(berita, regulasi, likuidasi). Ini hubungan statistik, **bukan bukti sebab-akibat**; "
             "data harga tidak memuat berita.")
    st.markdown(teks)

with t3:
    a, b = st.columns(2)
    h = a.selectbox("Horizon prediksi (hari)", [1, 7, 30])
    porsi = b.slider("Porsi data uji", 0.1, 0.3, 0.2, 0.05)
    harga, ev, depan, galat, penting = latih(d, h, porsi)
    st.markdown(f"**Metode:** model memprediksi perubahan harga {h} hari ke depan dari {len(FITUR)} "
                "indikator teknikal. Data dibagi berurutan menurut waktu (latih = masa lalu, uji = periode terbaru). "
                "Pembanding (*baseline*) menganggap harga tidak berubah.")
    st.dataframe(ev.style.format("{:,.3f}", na_rep="-"))
    terbaik = ev["MAE (USD)"].idxmin()
    if terbaik.startswith("Baseline"):
        st.warning("Tidak ada model yang lebih akurat daripada baseline. Akurasi harga yang tinggi berasal "
                   "dari harga yang berdekatan antarhari, bukan dari kemampuan menebak arah.")
    else:
        st.success(f"{terbaik} memiliki MAE terkecil, selisih "
                   f"{(1 - ev.loc[terbaik, 'MAE (USD)'] / ev.iloc[0]['MAE (USD)']) * 100:.1f}% dari baseline.")
    pilih = st.selectbox("Model yang ditampilkan", list(ev.index), index=2)
    fig = px.line(harga[["Aktual", pilih]], title=f"Data uji: aktual vs prediksi {h} hari sebelumnya")
    st.plotly_chart(fig.update_layout(xaxis_title="", yaxis_title="USD", legend_title=""))

    kini, tgl = d.close.iloc[-1], d.index[-1]
    tujuan = tgl + pd.Timedelta(days=h)
    p = kini * np.exp(depan[pilih])
    bawah, atas = p * np.exp(galat[pilih])
    f = go.Figure(go.Scatter(x=d.index[-120:], y=d.close.iloc[-120:], name="Aktual"))
    f.add_scatter(x=[tgl, tujuan], y=[kini, p], name="Prediksi", line=dict(dash="dash"))
    f.add_scatter(x=[tujuan, tujuan], y=[bawah, atas], name="Rentang 80%", mode="lines+markers")
    st.plotly_chart(f.update_layout(title="Prediksi ke depan", yaxis_title="USD"))
    st.metric(f"Perkiraan harga {tujuan:%d-%m-%Y}", f"${p:,.0f}", f"{(p / kini - 1) * 100:+.2f}%")
    st.caption(f"Rentang 80% berdasarkan sebaran galat data uji: ${bawah:,.0f} - ${atas:,.0f}")
    st.plotly_chart(px.bar(penting, orientation="h", title="Variabel terpenting (Random Forest)")
                    .update_layout(showlegend=False, xaxis_title="Tingkat kepentingan", yaxis_title=""))

with t4:
    st.subheader("Rekomendasi otomatis")
    s, saran = rekomendasi(d)
    for kol, (nama, nilai, alasan) in zip(st.columns(4), s):
        kol.metric(nama, nilai.capitalize())
        kol.caption(alasan)
    st.info(saran)
    st.caption("Untuk keperluan akademik, bukan nasihat keuangan.")
    st.subheader("Tanya data (chatbot bahasa Indonesia)")
    with st.form("tanya", clear_on_submit=True):
        q = st.text_input("Pertanyaan", placeholder="contoh: harga tertinggi tahun 2021")
        kirim = st.form_submit_button("Tanya")
    riwayat = st.session_state.setdefault("chat", [])
    if kirim and q.strip():
        riwayat.append((q, jawab(q, d)))
    for tanya_, balas in reversed(riwayat):
        st.chat_message("user").text(tanya_)
        st.chat_message("assistant").markdown(balas.replace("$", "\\$"))
