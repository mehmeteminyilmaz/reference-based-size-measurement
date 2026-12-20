"""
Referans Nesne Yaklaşımı ve Kontur Analizi ile Otomatik Boyut ve Alan Ölçüm Sistemi
Canlı Demo ve Hata Analizi Web Arayüzü (Streamlit)

Çalıştırma:
    streamlit run app.py
"""
import csv
import glob
import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import main
import sentetik_test

st.set_page_config(
    page_title="Referans Tabanlı Boyut ve Alan Ölçüm Sistemi",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: rgba(120, 140, 170, 0.08);
        border: 1px solid rgba(120, 140, 170, 0.2);
        border-radius: 10px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def bgr_to_rgb(img):
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


@st.cache_data(show_spinner="30 fotoğraf üzerinde doğrulama hesaplanıyor...")
def evaluate_dataset():
    records = []
    if not os.path.exists("ground_truth.csv"):
        return pd.DataFrame()
    with open("ground_truth.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r["gercek_boy_mm"]:
                continue
            path = os.path.join("images", r["dosya"])
            img = cv2.imread(path)
            if img is None:
                continue
            res = main.measure_image(img)
            if res is None:
                continue
            objs = [x for x in res["rows"] if not x[1]]
            if not objs:
                continue
            o = max(objs, key=lambda x: x[4])
            gl, gw = float(r["gercek_boy_mm"]), float(r["gercek_en_mm"])
            el = abs(o[2] - gl) / gl * 100.0
            ew = abs(o[3] - gw) / gw * 100.0
            kategori = "Kalın 3B" if "kalin" in r.get("not", "").lower() else "İnce / Düz"
            pose = "Eğik" if "_egik" in r["dosya"] else ("Dikey" if "_dikey" in r["dosya"] else "Düz")
            records.append({
                "Dosya": r["dosya"],
                "Nesne": r["nesne"],
                "Kategori": kategori,
                "Poz": pose,
                "Gerçek Boy (mm)": round(gl, 1),
                "Ölçülen Boy (mm)": round(o[2], 1),
                "Boy Hata (%)": round(el, 2),
                "Gerçek En (mm)": round(gw, 1),
                "Ölçülen En (mm)": round(o[3], 1),
                "En Hata (%)": round(ew, 2),
                "Ortalama Hata (%)": round(0.5 * (el + ew), 2),
                "Alan (mm²)": round(o[4], 0),
            })
    return pd.DataFrame(records)


st.title("Referans Tabanlı Otomatik Boyut ve Alan Ölçüm Sistemi")
st.caption(
    "Klasik bilgisayarlı görü (OpenCV, Canny, Lab zemin maskesi, minAreaRect) ve "
    "ISO/IEC 7810 ID-1 referans kartı (85,6 × 54,0 mm) ile temassız ölçüm."
)

tab_demo, tab_eval, tab_synth = st.tabs([
    "Canlı Ölçüm",
    "Veri Seti ve Hata Analizi",
    "Sentetik Doğrulama",
])

# ---------------------------------------------------------------------------
# TAB 1: CANLI ÖLÇÜM
# ---------------------------------------------------------------------------
with tab_demo:
    col_ctrl, col_info = st.columns([2, 3])
    with col_ctrl:
        source_mode = st.radio(
            "Görüntü kaynağı",
            ["Veri setinden seç (images/)", "Yeni fotoğraf yükle"],
            horizontal=True,
        )

    image_bgr = None
    image_label = ""

    if source_mode == "Veri setinden seç (images/)":
        files = sorted(
            os.path.basename(p)
            for ext in ("jpg", "jpeg", "png", "bmp")
            for p in glob.glob(os.path.join("images", f"*.{ext}"))
        )
        if not files:
            st.warning("images/ klasöründe görsel bulunamadı.")
        else:
            default_idx = files.index("26_5_tl_duz.jpeg") if "26_5_tl_duz.jpeg" in files else 0
            selected = st.selectbox("Test fotoğrafı seçin", files, index=default_idx)
            image_bgr = cv2.imread(os.path.join("images", selected))
            image_label = selected
    else:
        uploaded = st.file_uploader(
            "Üstten çekilmiş fotoğraf yükleyin (referans kart sol tarafta veya üstte)",
            type=["jpg", "jpeg", "png", "bmp"],
        )
        auto_rotate = st.checkbox("Dikey fotoğrafı otomatik yatay çevir (kart üstteyse)", value=True)
        if uploaded is not None:
            buf = np.frombuffer(uploaded.read(), np.uint8)
            image_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if image_bgr is not None and auto_rotate and image_bgr.shape[0] > image_bgr.shape[1]:
                image_bgr = cv2.rotate(image_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
            image_label = uploaded.name

    if image_bgr is not None:
        res = main.measure_image(image_bgr)
        if res is None:
            st.error("Görüntüde yeterli nesne tespit edilemedi. Referans kart ve hedef nesnelerin net göründüğünden emin olun.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Kalibrasyon", f"{res['px_per_mm']:.2f} px/mm")
            m2.metric("Tespit Edilen Nesne", f"{len(res['rows']) - 1}")
            m3.metric("Referans Tespiti", "Oran + Sol Öncelik" if res["by_ratio"] else "En Soldaki")
            m4.metric("Çözünürlük", f"{image_bgr.shape[1]} × {image_bgr.shape[0]}")

            c_left, c_right = st.columns(2)
            with c_left:
                st.subheader("Orijinal Görüntü")
                st.image(bgr_to_rgb(image_bgr), use_container_width=True)
            with c_right:
                st.subheader("Ölçüm Sonucu")
                st.image(bgr_to_rgb(res["result"]), use_container_width=True)

            df_rows = pd.DataFrame([
                {
                    "No": i,
                    "Tür": "Referans Kart" if is_ref else "Hedef Nesne",
                    "Boy (mm)": round(w, 1),
                    "En (mm)": round(h, 1),
                    "İzdüşüm Alanı (mm²)": round(a, 0),
                }
                for i, is_ref, w, h, a in res["rows"]
            ])

            st.subheader("Ölçüm Tablosu")
            st.dataframe(df_rows, use_container_width=True, hide_index=True)

            csv_bytes = df_rows.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "Bu ölçümü CSV olarak indir",
                data=csv_bytes,
                file_name=f"{os.path.splitext(image_label)[0]}_olcum.csv",
                mime="text/csv",
            )

            with st.expander("Görüntü İşleme Hattı (5 Aşama)", expanded=False):
                s1, s2, s3, s4, s5 = st.columns(5)
                s1.image(bgr_to_rgb(image_bgr), caption="1. Orijinal", use_container_width=True)
                s2.image(res["blurred"], caption="2. Gri + Blur", use_container_width=True)
                s3.image(res["edges"], caption="3. Kenar + Maske", use_container_width=True)
                s4.image(bgr_to_rgb(res["contours_img"]), caption="4. Konturlar", use_container_width=True)
                s5.image(bgr_to_rgb(res["result"]), caption="5. Ölçüm", use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 2: VERİ SETİ VE HATA ANALİZİ
# ---------------------------------------------------------------------------
with tab_eval:
    df_eval = evaluate_dataset()
    if df_eval.empty:
        st.warning("ground_truth.csv içinde değerlendirilecek kayıt bulunamadı.")
    else:
        thin = df_eval[df_eval["Kategori"] == "İnce / Düz"]
        thick = df_eval[df_eval["Kategori"] == "Kalın 3B"]

        thin_err = pd.concat([thin["Boy Hata (%)"], thin["En Hata (%)"]]).mean() if not thin.empty else 0.0
        thick_err = pd.concat([thick["Boy Hata (%)"], thick["En Hata (%)"]]).mean() if not thick.empty else 0.0
        all_err = pd.concat([df_eval["Boy Hata (%)"], df_eval["En Hata (%)"]]).mean()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Toplam Test Fotoğrafı", f"{len(df_eval)}")
        k2.metric("İnce / Düz Ortalama Hata", f"%{thin_err:.1f}", help=f"{len(thin)} fotoğraf")
        k3.metric("Kalın 3B Ortalama Hata", f"%{thick_err:.1f}", help=f"{len(thick)} fotoğraf")
        k4.metric("Genel Ortalama Hata", f"%{all_err:.1f}")

        st.divider()
        g1, g2 = st.columns(2)
        with g1:
            st.subheader("Kategori Bazlı Ortalama Hata (%)")
            cat_df = pd.DataFrame({
                "Ortalama Hata (%)": [round(thin_err, 2), round(thick_err, 2), round(all_err, 2)]
            }, index=["İnce / Düz Nesneler", "Kalın 3B Nesneler", "Genel Ortalama"])
            st.bar_chart(cat_df)

        with g2:
            st.subheader("Düz vs. Eğik Poz Karşılaştırması (%)")
            pose_df = (
                df_eval[df_eval["Poz"].isin(["Düz", "Eğik"])]
                .groupby("Poz")[["Boy Hata (%)", "En Hata (%)"]]
                .mean()
                .round(2)
            )
            st.bar_chart(pose_df)

        st.subheader("Nesne Bazlı Bağıl Hata (%)")
        chart_df = df_eval.set_index("Nesne")[["Boy Hata (%)", "En Hata (%)"]]
        st.bar_chart(chart_df)

        st.subheader("Tam Doğrulama Tablosu")
        filter_cat = st.multiselect(
            "Kategori filtresi",
            options=["İnce / Düz", "Kalın 3B"],
            default=["İnce / Düz", "Kalın 3B"],
        )
        filtered = df_eval[df_eval["Kategori"].isin(filter_cat)]
        st.dataframe(filtered, use_container_width=True, hide_index=True)

        st.download_button(
            "Tam hata analizi tablosunu CSV indir",
            data=df_eval.to_csv(index=False).encode("utf-8-sig"),
            file_name="hata_analizi_raporu.csv",
            mime="text/csv",
        )

# ---------------------------------------------------------------------------
# TAB 3: SENTETİK DOĞRULAMA
# ---------------------------------------------------------------------------
with tab_synth:
    st.markdown(
        "Kamera perspektifi, gölge ve yükseklik farkı olmadan algoritmanın **teorik doğruluğunu** "
        "bilinen ölçekli (`6,000 px/mm`) sanal bir sahne üzerinde doğrular."
    )
    if st.button("Sentetik Testi Çalıştır", type="primary") or True:
        s_out = sentetik_test.run_synthetic_verification(save_outputs=False)
        sm1, sm2, sm3 = st.columns(3)
        sm1.metric("Gerçek Ölçek", f"{sentetik_test.SCALE_PX_PER_MM:.3f} px/mm")
        sm2.metric("Hesaplanan Ölçek", f"{s_out['res']['px_per_mm']:.3f} px/mm")
        sm3.metric("Sentetik Ortalama Hata", f"%{s_out['mean_error_pct']:.2f}")

        sc1, sc2 = st.columns(2)
        with sc1:
            st.image(bgr_to_rgb(s_out["image"]), caption="Üretilen Sanal Sahne", use_container_width=True)
        with sc2:
            st.image(bgr_to_rgb(s_out["res"]["result"]), caption="Algoritma Çıktısı", use_container_width=True)

        df_synth = pd.DataFrame([
            {
                "Nesne": r["nesne"],
                "Gerçek Boy (mm)": round(r["gercek_boy"], 1),
                "Ölçülen Boy (mm)": round(r["olculen_boy"], 2),
                "Boy Hata (%)": round(r["hata_boy"], 2),
                "Gerçek En (mm)": round(r["gercek_en"], 1),
                "Ölçülen En (mm)": round(r["olculen_en"], 2),
                "En Hata (%)": round(r["hata_en"], 2),
                "Alan Hata (%)": round(r["hata_alan"], 2),
            }
            for r in s_out["report"]
        ])
        st.dataframe(df_synth, use_container_width=True, hide_index=True)
