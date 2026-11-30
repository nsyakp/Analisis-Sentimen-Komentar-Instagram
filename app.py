import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Input, Embedding, Dot, Reshape, Dense, LSTM, Dropout

st.set_page_config(
    page_title="Analisis Sentimen Komentar IG",
    page_icon="💬",
    layout="wide",
)

# --- KAMUS & KONFIGURASI DEFAULT ---
KAMUS_SLANG_DEFAULT = {
    "yg": "yang", "ga": "tidak", "gak": "tidak", "nggak": "tidak", "gk": "tidak",
    "bgt": "banget", "kyk": "kayak", "kek": "kayak", "sdh": "sudah", "udh": "sudah",
    "blm": "belum", "tp": "tapi", "krn": "karena", "jd": "jadi", "jgn": "jangan",
    "org": "orang", "sm": "sama", "dg": "dengan", "dgn": "dengan", "dr": "dari",
    "klo": "kalau", "kl": "kalau", "emg": "memang", "bkn": "bukan", "msh": "masih",
}

KATA_POSITIF_DEFAULT = {
    "bagus", "baik", "keren", "mantap", "setuju", "semangat", "sehat", "kuat",
    "benar", "betul", "hebat", "salut", "dukung", "aman", "lancar", "berkah",
    "indah", "sayang", "cinta", "bahagia", "senang", "syukur", "alhamdulillah",
    "terbaik", "pintar", "cerdas", "jujur", "adil", "peduli", "sabar", "tenang",
}

KATA_NEGATIF_DEFAULT = {
    "parah", "sakit", "sedih", "jahat", "buruk", "jelek", "bodoh", "gila",
    "benci", "marah", "kecewa", "takut", "ngeri", "seram", "bahaya", "rusak",
    "hancur", "korban", "pelaku", "pelecehan", "hukum", "penjara", "mati",
    "salah", "bohong", "munafik", "kasihan", "miris", "prihatin", "astagfirullah",
    "nauzubillah", "minder", "stres", "trauma", "menangis", "nangis", "biadab",
}

KATA_NEGASI = {"tidak", "bukan", "jangan", "belum"}
LABEL_MAP = {"Negatif": 0, "Netral": 1, "Positif": 2}
INV_LABEL_MAP = {0: "Negatif", 1: "Netral", 2: "Positif"}


@st.cache_resource
def get_stopwords():
    factory = StopWordRemoverFactory()
    return set(factory.get_stop_words())


def bersihkan_teks(teks: str, stopwords_id: set, kamus_slang: dict) -> str:
    teks = str(teks).lower()
    teks = re.sub(r"\b\d+[.,]?\d*[km]?\s*(likes?|suka)\b", "", teks)
    teks = re.sub(r"\b\d+[smhdwy]\b", "", teks)
    teks = re.sub(r"\b(edited|diedit|see translation|lihat terjemahan|reply|balas)\b", "", teks)
    teks = re.sub(r"http\S+|www\S+", "", teks)
    teks = re.sub(r"@[A-Za-z0-9_.]+|#[A-Za-z0-9_]+", "", teks)
    teks = re.sub(r"[^a-z\s]", " ", teks)

    kata_list = [kamus_slang.get(k, k) for k in teks.split()]
    kata_bersih = [
        k for k in kata_list
        if (k not in stopwords_id or k in KATA_NEGASI) and len(k) > 1
    ]
    return " ".join(kata_bersih)


def beri_label_sentimen(teks: str, kata_pos: set, kata_neg: set) -> str:
    skor = 0
    for kata in str(teks).split():
        if kata in kata_pos:
            skor += 1
        elif kata in kata_neg:
            skor -= 1
    if skor > 0:
        return "Positif"
    elif skor < 0:
        return "Negatif"
    return "Netral"


def latih_word2vec_skipgram(sequences, vocab_size, embedding_dim, epochs=10, window_size=3):
    target_words, context_words, labels_sg = [], [], []
    for seq in sequences:
        seq_valid = [w for w in seq if w < vocab_size]
        for i, target in enumerate(seq_valid):
            start = max(0, i - window_size)
            end = min(len(seq_valid), i + window_size + 1)
            for j in range(start, end):
                if i != j:
                    target_words.append(target)
                    context_words.append(seq_valid[j])
                    labels_sg.append(1.0)
                    for _ in range(2):
                        target_words.append(target)
                        context_words.append(np.random.randint(1, vocab_size))
                        labels_sg.append(0.0)

    if not target_words:
        return np.random.normal(size=(vocab_size, embedding_dim)).astype("float32")

    t_arr = np.array(target_words, dtype="int32")
    c_arr = np.array(context_words, dtype="int32")
    l_arr = np.array(labels_sg, dtype="float32")

    in_target = Input(shape=(1,), name="target")
    in_context = Input(shape=(1,), name="context")
    emb_layer = Embedding(vocab_size, embedding_dim, name="w2v_embedding")

    vec_t = Reshape((embedding_dim,))(emb_layer(in_target))
    vec_c = Reshape((embedding_dim,))(emb_layer(in_context))
    dot = Dot(axes=1)([vec_t, vec_c])
    out = Dense(1, activation="sigmoid")(dot)

    w2v_model = Model(inputs=[in_target, in_context], outputs=out)
    w2v_model.compile(optimizer="adam", loss="binary_crossentropy")
    w2v_model.fit([t_arr, c_arr], l_arr, batch_size=256, epochs=epochs, verbose=0)
    return w2v_model.get_layer("w2v_embedding").get_weights()[0]


def bangun_model_lstm(vocab_size, embedding_dim, max_len, num_classes=3, weights=None, trainable=True):
    model = Sequential([
        Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            input_length=max_len,
            weights=[weights] if weights is not None else None,
            trainable=trainable,
        ),
        LSTM(64, dropout=0.2, recurrent_dropout=0.2),
        Dense(32, activation="relu"),
        Dropout(0.3),
        Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


# --- INISIALISASI SESSION STATE ---
if "df_clean" not in st.session_state:
    st.session_state.df_clean = None
if "model_lstm" not in st.session_state:
    st.session_state.model_lstm = None
if "tokenizer" not in st.session_state:
    st.session_state.tokenizer = None
if "max_len" not in st.session_state:
    st.session_state.max_len = 50

st.title("💬 Analisis Sentimen Komentar Instagram")
st.caption("Topik: Komentar Instagram terkait kasus/berita pelecehan seksual — *Preprocessing*, Leksikon, Word2Vec Skip-Gram & LSTM")

# --- SIDEBAR INPUT DATA ---
st.sidebar.header("1. Sumber Dataset")
uploaded_file = st.sidebar.file_uploader("Upload file CSV komentar IG", type=["csv"])
default_csv = Path("dataset_komentar_ig.csv")

df_raw = None
if uploaded_file is not None:
    df_raw = pd.read_csv(uploaded_file)
elif default_csv.exists():
    df_raw = pd.read_csv(default_csv)
    st.sidebar.info("Memakai `dataset_komentar_ig.csv` di folder lokal.")

if df_raw is None:
    st.warning("Silakan *upload* file CSV komentar Instagram (minimal memiliki kolom `komentar`) di *sidebar* sebelah kiri.")
else:
    kolom_teks = st.sidebar.selectbox(
        "Pilih kolom teks komentar",
        options=df_raw.columns.tolist(),
        index=df_raw.columns.tolist().index("komentar") if "komentar" in df_raw.columns else 0,
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Eksplorasi & Preprocessing",
        "🧠 Training LSTM & Word2Vec",
        "🔮 Prediksi Komentar",
        "🌐 Catatan Scraping Playwright",
    ])

    # --- TAB 1: EKSPLORASI & PREPROCESSING ---
    with tab1:
        st.subheader("Ringkasan Dataset Awal")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Baris Awal", len(df_raw))
        c2.metric("Missing Value Komentar", int(df_raw[kolom_teks].isnull().sum()))
        c3.metric("Duplikat Komentar", int(df_raw.duplicated(subset=[kolom_teks]).sum()))

        df_eda = df_raw.copy()
        df_eda["panjang_karakter"] = df_eda[kolom_teks].astype(str).apply(len)
        df_eda["jumlah_kata"] = df_eda[kolom_teks].astype(str).apply(lambda x: len(x.split()))

        fig, ax = plt.subplots(figsize=(8, 3.5))
        sns.histplot(df_eda["jumlah_kata"], bins=30, kde=True, color="steelblue", ax=ax)
        ax.set_title("Distribusi Jumlah Kata per Komentar")
        ax.set_xlabel("Jumlah Kata")
        ax.set_ylabel("Frekuensi")
        st.pyplot(fig)

        st.divider()
        st.subheader("Proses Preprocessing & Pelabelan Leksikon")
        if st.button("Jalankan Preprocessing & Pelabelan", type="primary"):
            stopwords_id = get_stopwords()
            df_proc = df_raw.dropna(subset=[kolom_teks]).drop_duplicates(subset=[kolom_teks]).copy()
            df_proc["teks_bersih"] = df_proc[kolom_teks].apply(
                lambda t: bersihkan_teks(t, stopwords_id, KAMUS_SLANG_DEFAULT)
            )
            df_proc = df_proc[df_proc["teks_bersih"].str.strip() != ""].reset_index(drop=True)
            df_proc["sentimen"] = df_proc["teks_bersih"].apply(
                lambda t: beri_label_sentimen(t, KATA_POSITIF_DEFAULT, KATA_NEGATIF_DEFAULT)
            )
            df_proc["label"] = df_proc["sentimen"].map(LABEL_MAP)
            st.session_state.df_clean = df_proc

        if st.session_state.df_clean is not None:
            df_c = st.session_state.df_clean
            st.success(f"Total data bersih siap pakai: **{len(df_c)}** baris")

            col_a, col_b = st.columns([1, 1.4])
            with col_a:
                st.write("**Distribusi Sentimen:**")
                st.dataframe(df_c["sentimen"].value_counts())
                fig2, ax2 = plt.subplots(figsize=(5.5, 3.5))
                sns.countplot(
                    x="sentimen",
                    data=df_c,
                    order=["Negatif", "Netral", "Positif"],
                    palette="viridis",
                    ax=ax2,
                )
                ax2.set_title("Distribusi Label Sentimen")
                st.pyplot(fig2)

            with col_b:
                st.write("**Contoh Hasil Preprocessing:**")
                st.dataframe(df_c[[kolom_teks, "teks_bersih", "sentimen"]].head(15), use_container_width=True)

            csv_bersih = df_c.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download CSV Hasil Preprocessing",
                data=csv_bersih,
                file_name="komentar_ig_bersih.csv",
                mime="text/csv",
            )

    # --- TAB 2: TRAINING MODEL ---
    with tab2:
        st.subheader("Latih Model LSTM")
        if st.session_state.df_clean is None:
            st.info("Jalankan terlebih dahulu **Preprocessing & Pelabelan** di Tab 1.")
        else:
            df_c = st.session_state.df_clean
            p1, p2, p3, p4 = st.columns(4)
            max_words = p1.number_input("Max Words", 1000, 30000, 10000, step=1000)
            max_len = p2.number_input("Max Sequence Length", 10, 200, 50, step=5)
            emb_dim = p3.selectbox("Embedding Dim", [50, 100, 128], index=1)
            epochs_lstm = p4.slider("Epochs LSTM", 3, 30, 10)

            tipe_emb = st.radio(
                "Pilih Representasi Embedding",
                ["Embedding Layer Standar (Dilatih bersama LSTM)", "Word2Vec Skip-Gram"],
                horizontal=True,
            )

            if st.button("Mulai Training Model", type="primary"):
                counts = df_c["label"].value_counts()
                if len(counts) < 2:
                    st.error("Dataset minimal harus memiliki 2 kelas sentimen.")
                else:
                    with st.spinner("Menyiapkan sequence dan melatih model..."):
                        tokenizer = Tokenizer(num_words=int(max_words), oov_token="<OOV>")
                        tokenizer.fit_on_texts(df_c["teks_bersih"])
                        seqs = tokenizer.texts_to_sequences(df_c["teks_bersih"])
                        X = pad_sequences(seqs, maxlen=int(max_len), padding="post", truncating="post")
                        y = to_categorical(df_c["label"], num_classes=3)

                        X_train, X_temp, y_train, y_temp = train_test_split(
                            X, y, test_size=0.2, random_state=42, stratify=df_c["label"]
                        )
                        X_val, X_test, y_val, y_test = train_test_split(
                            X_temp, y_temp, test_size=0.5, random_state=42,
                            stratify=np.argmax(y_temp, axis=1)
                        )

                        vocab_size = min(int(max_words), len(tokenizer.word_index) + 1)
                        w2v_weights = None
                        if tipe_emb == "Word2Vec Skip-Gram":
                            w2v_weights = latih_word2vec_skipgram(seqs, vocab_size, int(emb_dim), epochs=8)

                        model = bangun_model_lstm(
                            vocab_size=vocab_size,
                            embedding_dim=int(emb_dim),
                            max_len=int(max_len),
                            num_classes=3,
                            weights=w2v_weights,
                            trainable=True,
                        )

                        es = tf.keras.callbacks.EarlyStopping(
                            monitor="val_loss", patience=4, restore_best_weights=True
                        )
                        history = model.fit(
                            X_train, y_train,
                            validation_data=(X_val, y_val),
                            epochs=int(epochs_lstm),
                            batch_size=32,
                            callbacks=[es],
                            verbose=0,
                        )

                        st.session_state.model_lstm = model
                        st.session_state.tokenizer = tokenizer
                        st.session_state.max_len = int(max_len)

                        loss_test, acc_test = model.evaluate(X_test, y_test, verbose=0)
                        st.success(f"Training selesai! **Test Accuracy: {acc_test:.4f}** | Test Loss: {loss_test:.4f}")

                        y_pred_probs = model.predict(X_test, verbose=0)
                        y_pred = np.argmax(y_pred_probs, axis=1)
                        y_true = np.argmax(y_test, axis=1)

                        labels_present = sorted(list(set(y_true) | set(y_pred)))
                        target_names = [INV_LABEL_MAP[i] for i in labels_present]

                        st.write("**Classification Report (Data Test):**")
                        st.code(classification_report(y_true, y_pred, labels=labels_present, target_names=target_names, digits=4))

                        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
                        cm = confusion_matrix(y_true, y_pred, labels=labels_present)
                        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names, ax=ax_cm)
                        ax_cm.set_xlabel("Prediksi")
                        ax_cm.set_ylabel("Aktual")
                        ax_cm.set_title("Confusion Matrix")
                        st.pyplot(fig_cm)

    # --- TAB 3: PREDIKSI ---
    with tab3:
        st.subheader("Prediksi Sentimen Komentar")
        teks_input = st.text_area("Masukkan komentar untuk diuji:", placeholder="Contoh: Parah banget sih pelakunya, harus dihukum berat!")

        if st.button("Prediksi Sentimen"):
            if not teks_input.strip():
                st.warning("Masukkan teks komentar terlebih dahulu.")
            else:
                stopwords_id = get_stopwords()
                bersih = bersihkan_teks(teks_input, stopwords_id, KAMUS_SLANG_DEFAULT)
                label_lex = beri_label_sentimen(bersih, KATA_POSITIF_DEFAULT, KATA_NEGATIF_DEFAULT)

                st.write(f"**Teks setelah preprocessing:** `{bersih if bersih else '(kosong setelah dibersihkan)'}`")
                st.info(f"**Prediksi berbasis Leksikon:** **{label_lex}**")

                if st.session_state.model_lstm is not None and st.session_state.tokenizer is not None:
                    seq = st.session_state.tokenizer.texts_to_sequences([bersih])
                    pad = pad_sequences(seq, maxlen=st.session_state.max_len, padding="post", truncating="post")
                    probs = st.session_state.model_lstm.predict(pad, verbose=0)[0]
                    idx_pred = int(np.argmax(probs))
                    st.success(f"**Prediksi Model LSTM:** **{INV_LABEL_MAP[idx_pred]}** (keyakinan: {probs[idx_pred]*100:.2f}%)")
                    prob_df = pd.DataFrame({
                        "Kelas": ["Negatif", "Netral", "Positif"],
                        "Probabilitas": probs,
                    })
                    st.bar_chart(prob_df.set_index("Kelas"))
                else:
                    st.caption("Latih model LSTM di Tab 2 untuk mendapatkan prediksi probabilitas berbasis model *deep learning*.")

    # --- TAB 4: CATATAN SCRAPING ---
    with tab4:
        st.subheader("Menjalankan Scraping Instagram (Playwright)")
        st.markdown(
            """
            *Scraping* Instagram menggunakan Playwright yang terhubung ke Chrome (`--remote-debugging-port=9222`) **lebih baik dijalankan di terminal / notebook secara terpisah** agar tidak memblokir antarmuka Streamlit dan tidak terkena *timeout*.

            **Langkah singkat:**
            1. Buka Chrome dengan *remote debugging*:
               ```bash
               google-chrome --remote-debugging-port=9222 --user-data-dir="$HOME/.chrome-ig-session" &
               ```
               *(Di Windows, sesuaikan path ke `chrome.exe`)*
            2. Login ke akun Instagram di jendela Chrome tersebut, lalu jalankan skrip *scraping* kamu hingga menghasilkan `dataset_komentar_ig.csv`.
            3. *Upload* file CSV tersebut di *sidebar* kiri untuk langsung dianalisis di aplikasi ini.
            """
        )