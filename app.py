"""
Referans Nesne Yaklaşımı ve Kontur Analizi ile Otomatik Boyut ve Alan Ölçüm Sistemi
Canlı Demo ve Hata Analizi Web Arayüzü (Streamlit)

Çalıştırma:
    python -m streamlit run app.py
"""
import csv
import glob
import os

import altair as alt
import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import streamlit as st

import main
import evaluate
import sentetik_test

st.set_page_config(
    page_title="Referans Tabanlı Boyut ve Alan Ölçüm Sistemi",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 10px;
        padding: 12px 16px;
    }
    div[data-testid="stMetricLabel"] { opacity: 0.78; font-size: 0.85rem; }
    .gt-banner {
        background-color: rgba(34, 197, 94, 0.10);
        border: 1px solid rgba(34, 197, 94, 0.40);
        border-radius: 10px;
        padding: 12px 16px;
        margin: 8px 0 14px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


N_IMAGES = len(glob.glob(os.path.join("images", "*.jp*g")) + glob.glob(os.path.join("images", "*.png")))
SRC_DATASET = f"Veri setinden seç ({N_IMAGES} fotoğraf)"


def bgr_to_rgb(img):
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def encode_jpg(img_bgr):
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return buf.tobytes() if ok else b""


@st.cache_data
def load_ground_truth_map():
    gt = {}
    if not os.path.exists("ground_truth.csv"):
        return gt
    with open("ground_truth.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["gercek_boy_mm"]:
                gt[r["dosya"]] = {
                    "nesne": r["nesne"],
                    "boy_mm": float(r["gercek_boy_mm"]),
                    "en_mm": float(r["gercek_en_mm"]),
                    "kategori": "Kalın 3B" if "kalin" in r.get("not", "").lower() else "İnce / Düz",
                    "not": r.get("not", ""),
                }
    return gt


@st.cache_data
def load_multi_ground_truth_map():
    gt = {}
    if not os.path.exists("ground_truth_multi.csv"):
        return gt
    with open("ground_truth_multi.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["gercek_boy_mm"]:
                gt.setdefault(r["dosya"], []).append({
                    "nesne": r["nesne"],
                    "boy_mm": float(r["gercek_boy_mm"]),
                    "en_mm": float(r["gercek_en_mm"]),
                    "kategori": "Kalın 3B" if "kalin" in r.get("not", "").lower() else "İnce / Düz",
                })
    return gt


@st.cache_data(show_spinner="Tüm veri seti üzerinde doğrulama hesaplanıyor...")
def evaluate_dataset(use_color_mask, dual_axis_calib, ref_w, ref_h):
    records = evaluate.collect_records(
        use_color_mask=use_color_mask,
        dual_axis_calib=dual_axis_calib,
        ref_w_mm=ref_w,
        ref_h_mm=ref_h,
    )
    for r in records:
        d = r["Dosya"]
        r["Poz"] = ("Çoklu" if "coklu" in d else "Eğik" if "_egik" in d
                    else "Dikey" if "_dikey" in d else "Düz")
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# SIDEBAR: KONTROL PANELİ
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Algoritma Ayarları")
    st.caption("Değişiklikler tüm sekmelerde anlık uygulanır.")

    use_color_mask = st.toggle(
        "CIELAB zemin maskesi (gölge bastırma)",
        value=True,
        help="Kapatıldığında yalnızca klasik Canny kenar tespiti çalışır. Sunumda farkı canlı göstermek için kullanabilirsiniz.",
    )
    dual_axis_calib = st.toggle(
        "Çift eksenli kalibrasyon",
        value=True,
        help="Kartın uzun ve kısa kenar ölçekleri tutarlıysa ortalamasını alarak sistematik sapmayı azaltır.",
    )

    st.divider()
    st.subheader("Referans Kart (ISO ID-1)")
    ref_w = st.number_input("Uzun kenar (mm)", value=85.6, min_value=20.0, max_value=250.0, step=0.1)
    ref_h = st.number_input("Kısa kenar (mm)", value=54.0, min_value=20.0, max_value=250.0, step=0.1)

    st.divider()
    st.subheader("Yükseklik Düzeltmesi (Canlı Ölçüm)")
    st.caption("Kalın nesnelerde üst yüzey kameraya yakın olduğundan büyük ölçülür. "
               "İki değer girilirse ölçümler (H−h)/H oranında düzeltilir. 0 = kapalı.")
    obj_h = st.number_input("Nesne yüksekliği h (mm)", value=0.0, min_value=0.0, max_value=200.0, step=1.0)
    cam_h = st.number_input("Kameranın zemine uzaklığı H (mm)", value=0.0, min_value=0.0, max_value=2000.0, step=10.0)

    st.divider()
    st.subheader("Sistem Özeti")
    st.markdown(
        "- **Yöntem:** Klasik Görüntü İşleme\n"
        "- **Model Eğitimi:** Yok (Deterministik)\n"
        "- **Algoritmalar:** GaussianBlur, Canny, Morfoloji, CIELAB Maske, `minAreaRect`\n"
        "- **Veri Seti:** " + str(N_IMAGES) + " gerçek test fotoğrafı (tek ve çoklu nesneli)"
    )

# ---------------------------------------------------------------------------
# ANA BAŞLIK VE SEKMELER
# ---------------------------------------------------------------------------
st.title("Referans Tabanlı Otomatik Boyut ve Alan Ölçüm Sistemi")
st.caption(
    "Standart kamera görüntüsünden ISO/IEC 7810 ID-1 referans kartı (85,6 × 54,0 mm) ile "
    "temassız en, boy (mm) ve izdüşüm alanı (mm²) ölçümü."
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
    c_src, c_view = st.columns([2, 2])
    with c_src:
        source_mode = st.radio(
            "Görüntü kaynağı",
            [SRC_DATASET, "Yeni fotoğraf yükle"],
            horizontal=True,
        )
    with c_view:
        view_mode = st.radio(
            "Görüntüleme modu",
            ["Yan yana (Orijinal / Ölçüm)", "Büyük görünüm (Sadece Ölçüm)"],
            horizontal=True,
        )

    image_bgr = None
    image_label = ""
    selected_file = None

    if source_mode == SRC_DATASET:
        files = sorted(
            os.path.basename(p)
            for ext in ("jpg", "jpeg", "png", "bmp")
            for p in glob.glob(os.path.join("images", f"*.{ext}"))
        )
        if not files:
            st.warning("images/ klasöründe görsel bulunamadı.")
        else:
            default_name = "34_coklu_euro_iskambil_para.jpeg" if "34_coklu_euro_iskambil_para.jpeg" in files else "26_5_tl_duz.jpeg"
            default_idx = files.index(default_name) if default_name in files else 0
            selected_file = st.selectbox("Test fotoğrafı seçin", files, index=default_idx)
            image_bgr = cv2.imread(os.path.join("images", selected_file))
            image_label = selected_file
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
        res = main.measure_image(
            image_bgr,
            use_color_mask=use_color_mask,
            dual_axis_calib=dual_axis_calib,
            ref_w_mm=ref_w,
            ref_h_mm=ref_h,
            object_height_mm=obj_h,
            camera_height_mm=cam_h,
        )
        if res is None:
            st.error("Görüntüde yeterli nesne tespit edilemedi. Referans kart ve hedef nesnelerin net göründüğünden emin olun.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Kalibrasyon", f"{res['px_per_mm']:.2f} px/mm")
            m2.metric("Tespit Edilen Nesne", f"{len(res['rows']) - 1}")
            m3.metric("Referans Tespiti", "Oran + Sol Öncelik" if res["by_ratio"] else "En Soldaki")
            m4.metric("Çözünürlük", f"{image_bgr.shape[1]} × {image_bgr.shape[0]}")

            if obj_h > 0 and cam_h > obj_h:
                corr_k = (cam_h - obj_h) / cam_h
                st.info(
                    f"Yükseklik düzeltmesi aktif: h = {obj_h:.1f} mm, H = {cam_h:.0f} mm "
                    f"→ (H − h) / H = {corr_k:.3f} ölçek çarpanı hedef nesnelere uygulandı."
                )

            # Seçilen dosya gerçek-değer tablolarındaysa anlık doğruluk karşılaştırması göster
            gt_map = load_ground_truth_map()
            gt_multi_map = load_multi_ground_truth_map()
            objs = [x for x in res["rows"] if not x[1]]
            if selected_file and selected_file in gt_map and objs:
                gt = gt_map[selected_file]
                o = max(objs, key=lambda x: x[4])
                el = abs(o[2] - gt["boy_mm"]) / gt["boy_mm"] * 100.0
                ew = abs(o[3] - gt["en_mm"]) / gt["en_mm"] * 100.0
                st.markdown(
                    f"<div class='gt-banner'>"
                    f"<b>Gerçek Ölçü Karşılaştırması ({gt['nesne']} — {gt['kategori']}):</b> "
                    f"Gerçek: <b>{gt['boy_mm']:.1f} × {gt['en_mm']:.1f} mm</b> &nbsp;|&nbsp; "
                    f"Ölçülen: <b>{o[2]:.1f} × {o[3]:.1f} mm</b> &nbsp;|&nbsp; "
                    f"Bağıl Hata: <b>Boy %{el:.1f}</b> / <b>En %{ew:.1f}</b>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            elif selected_file and selected_file in gt_multi_map and objs:
                gts = gt_multi_map[selected_file]
                cost = np.zeros((len(objs), len(gts)))
                for i, o in enumerate(objs):
                    for j, g in enumerate(gts):
                        cost[i, j] = abs(o[2] - g["boy_mm"]) / g["boy_mm"] + abs(o[3] - g["en_mm"]) / g["en_mm"]
                parts = []
                for i, j in zip(*linear_sum_assignment(cost)):
                    if cost[i, j] <= evaluate.MATCH_COST_LIMIT:
                        o, g = objs[i], gts[j]
                        el = abs(o[2] - g["boy_mm"]) / g["boy_mm"] * 100.0
                        ew = abs(o[3] - g["en_mm"]) / g["en_mm"] * 100.0
                        parts.append(
                            f"<b>{g['nesne']}:</b> {g['boy_mm']:.1f}×{g['en_mm']:.1f} → "
                            f"<b>{o[2]:.1f}×{o[3]:.1f} mm</b> (Boy %{el:.1f} / En %{ew:.1f})"
                        )
                if parts:
                    st.markdown(
                        "<div class='gt-banner'><b>Çoklu Nesne Gerçek Ölçü Karşılaştırması:</b><br>"
                        + " &nbsp;&bull;&nbsp; ".join(parts)
                        + "</div>",
                        unsafe_allow_html=True,
                    )

            if view_mode == "Yan yana (Orijinal / Ölçüm)":
                c_left, c_right = st.columns(2)
                with c_left:
                    st.subheader("Orijinal Görüntü")
                    st.image(bgr_to_rgb(image_bgr), use_column_width=True)
                with c_right:
                    st.subheader("Ölçüm Sonucu")
                    st.image(bgr_to_rgb(res["result"]), use_column_width=True)
            else:
                st.subheader("Ölçüm Sonucu")
                st.image(bgr_to_rgb(res["result"]), use_column_width=True)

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

            dl1, dl2, _ = st.columns([1.2, 1.4, 3])
            base_name = os.path.splitext(image_label)[0]
            with dl1:
                st.download_button(
                    "Tabloyu CSV İndir",
                    data=df_rows.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"{base_name}_olcum.csv",
                    mime="text/csv",
                )
            with dl2:
                st.download_button(
                    "Sonuç Görselini JPG İndir",
                    data=encode_jpg(res["result"]),
                    file_name=f"{base_name}_olcum.jpg",
                    mime="image/jpeg",
                )

            show_pipeline = st.toggle("5 Aşamalı Görüntü İşleme Hattını Göster", value=True)
            if show_pipeline:
                s1, s2, s3, s4, s5 = st.columns(5)
                s1.image(bgr_to_rgb(image_bgr), caption="1. Orijinal", use_column_width=True)
                s2.image(res["blurred"], caption="2. Gri + Blur", use_column_width=True)
                s3.image(res["edges"], caption="3. Kenar + Maske", use_column_width=True)
                s4.image(bgr_to_rgb(res["contours_img"]), caption="4. Temiz Konturlar", use_column_width=True)
                s5.image(bgr_to_rgb(res["result"]), caption="5. Ölçüm Sonucu", use_column_width=True)

# ---------------------------------------------------------------------------
# TAB 2: VERİ SETİ VE HATA ANALİZİ
# ---------------------------------------------------------------------------
with tab_eval:
    df_eval = evaluate_dataset(use_color_mask, dual_axis_calib, ref_w, ref_h)
    if df_eval.empty:
        st.warning("ground_truth.csv içinde değerlendirilecek kayıt bulunamadı.")
    else:
        thin = df_eval[df_eval["Kategori"] == "İnce / Düz"]
        thick = df_eval[df_eval["Kategori"] == "Kalın 3B"]

        thin_err = pd.concat([thin["Boy Hata (%)"], thin["En Hata (%)"]]).mean() if not thin.empty else 0.0
        thick_err = pd.concat([thick["Boy Hata (%)"], thick["En Hata (%)"]]).mean() if not thick.empty else 0.0
        all_err = pd.concat([df_eval["Boy Hata (%)"], df_eval["En Hata (%)"]]).mean()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Toplam Ölçülen Nesne", f"{len(df_eval)}", help=f"{df_eval['Dosya'].nunique()} fotoğraf")
        k2.metric("İnce / Düz Ortalama Hata", f"%{thin_err:.1f}", help=f"{len(thin)} nesne")
        k3.metric("Kalın 3B Ortalama Hata", f"%{thick_err:.1f}", help=f"{len(thick)} nesne")
        k4.metric("Genel Ortalama Hata", f"%{all_err:.1f}")

        st.divider()
        g1, g2 = st.columns(2)
        with g1:
            st.subheader("Kategori Bazlı Ortalama Hata (%)")
            cat_df = pd.DataFrame({
                "Kategori": ["İnce / Düz", "Genel Ortalama", "Kalın 3B"],
                "Hata (%)": [round(thin_err, 2), round(all_err, 2), round(thick_err, 2)],
            })
            cat_chart = (
                alt.Chart(cat_df)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=48)
                .encode(
                    x=alt.X("Kategori:N", sort=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Hata (%):Q", title="Ortalama Bağıl Hata (%)"),
                    color=alt.Color(
                        "Kategori:N",
                        scale=alt.Scale(
                            domain=["İnce / Düz", "Genel Ortalama", "Kalın 3B"],
                            range=["#22C55E", "#38BDF8", "#F59E0B"],
                        ),
                        legend=None,
                    ),
                    tooltip=["Kategori", "Hata (%)"],
                )
                .properties(height=280)
            )
            st.altair_chart(cat_chart, use_container_width=True)

        with g2:
            st.subheader("Düz, Eğik ve Çoklu Sahne Karşılaştırması (%)")
            pose_melt = (
                df_eval[df_eval["Poz"].isin(["Düz", "Eğik", "Çoklu"])]
                .groupby("Poz")[["Boy Hata (%)", "En Hata (%)"]]
                .mean()
                .round(2)
                .reset_index()
                .melt(id_vars="Poz", var_name="Ölçüm", value_name="Hata (%)")
            )
            pose_chart = (
                alt.Chart(pose_melt)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("Poz:N", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Hata (%):Q", title="Ortalama Hata (%)"),
                    color=alt.Color("Ölçüm:N", scale=alt.Scale(range=["#38BDF8", "#A78BFA"])),
                    xOffset="Ölçüm:N",
                    tooltip=["Poz", "Ölçüm", "Hata (%)"],
                )
                .properties(height=280)
            )
            st.altair_chart(pose_chart, use_container_width=True)

        st.subheader("Tüm Nesnelerde Ortalama Bağıl Hata (%)")
        bars = (
            alt.Chart(df_eval)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Nesne:N", sort="y", axis=alt.Axis(labelAngle=-40)),
                y=alt.Y("Ortalama Hata (%):Q", title="Ortalama Bağıl Hata (%)"),
                color=alt.Color(
                    "Kategori:N",
                    scale=alt.Scale(domain=["İnce / Düz", "Kalın 3B"], range=["#22C55E", "#F59E0B"]),
                ),
                tooltip=[
                    "Nesne", "Kategori", "Gerçek Boy (mm)", "Ölçülen Boy (mm)",
                    "Gerçek En (mm)", "Ölçülen En (mm)", "Ortalama Hata (%)",
                ],
            )
            .properties(height=340)
        )
        rule = alt.Chart(pd.DataFrame({"y": [5.0]})).mark_rule(color="#EF4444", strokeDash=[5, 5]).encode(y="y:Q")
        st.altair_chart(bars + rule, use_container_width=True)
        st.caption("Kırmızı kesikli çizgi: %5 hata referans sınırı. Yeşil: İnce/Düz nesneler, Turuncu: Kalın 3B nesneler.")

        b1, b2 = st.columns(2)
        with b1:
            st.subheader("En Yüksek Doğruluk (İlk 5)")
            st.dataframe(
                df_eval.nsmallest(5, "Ortalama Hata (%)")[["Nesne", "Kategori", "Boy Hata (%)", "En Hata (%)", "Ortalama Hata (%)"]],
                use_container_width=True,
                hide_index=True,
            )
        with b2:
            st.subheader("En Zorlayıcı Örnekler (Son 5)")
            st.dataframe(
                df_eval.nlargest(5, "Ortalama Hata (%)")[["Nesne", "Kategori", "Boy Hata (%)", "En Hata (%)", "Ortalama Hata (%)"]],
                use_container_width=True,
                hide_index=True,
            )

        st.subheader("Kontrollü Deney Bulguları (Zemin ve Yükseklik Etkisi)")
        exp_c1, exp_c2 = st.columns(2)
        with exp_c1:
            st.markdown(
                "**Deney 1 — Zemin ve Gölge Etkisi (Beyaz vs. Mavi Mat Zemin)**\n"
                "- **200 TL Banknot:** Beyaz kağıtta sert yan gölge nedeniyle boy hatası **%9,1** iken, mavi mat zeminde **%2,0** seviyesine düşmüştür.\n"
                "- **50 TL Banknot:** Beyaz kağıtta kenar gölgesiyle en hatası **%6,5** iken, mavi mat zeminde **%2,1** seviyesine inmiştir."
            )
        with exp_c2:
            st.markdown(
                "**Deney 2 — Aynı Karede İnce vs. Kalın Nesne (`36_coklu_50tl_hesap_makinesi`)**\n"
                "- Aynı fotoğraf karesinde ince **50 TL** boyda **%1,3** hata verirken, yanındaki kalın **Hesap Makinesi** kameraya daha yakın üst yüzeyi nedeniyle **%8,6** büyük ölçülmüştür.\n"
                "- Bu durum kalın nesne farkının segmentasyon değil **2B perspektif geometrisi** kaynaklı olduğunu kanıtlar."
            )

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
        "bilinen ölçekli sanal bir sahne üzerinde canlı olarak test edin."
    )
    sc_col1, sc_col2 = st.columns(2)
    with sc_col1:
        synth_angle = st.slider("Eğik dikdörtgen açısı (derece)", min_value=0, max_value=85, value=35, step=5)
    with sc_col2:
        synth_scale = st.slider("Sanal kamera ölçeği (px/mm)", min_value=4.0, max_value=8.0, value=6.0, step=0.5)

    s_out = sentetik_test.run_synthetic_verification(
        save_outputs=False,
        angle_deg=float(synth_angle),
        scale=float(synth_scale),
    )
    sm1, sm2, sm3 = st.columns(3)
    sm1.metric("Gerçek Ölçek", f"{synth_scale:.3f} px/mm")
    sm2.metric("Hesaplanan Ölçek", f"{s_out['res']['px_per_mm']:.3f} px/mm")
    sm3.metric("Sentetik Ortalama Hata", f"%{s_out['mean_error_pct']:.2f}")

    sc1, sc2 = st.columns(2)
    with sc1:
        st.image(bgr_to_rgb(s_out["image"]), caption="Üretilen Sanal Sahne", use_column_width=True)
    with sc2:
        st.image(bgr_to_rgb(s_out["res"]["result"]), caption="Algoritma Çıktısı", use_column_width=True)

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
