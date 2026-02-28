import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================================
# KONFIGURASI HALAMAN
# ==========================================================
st.set_page_config(page_title="Dashboard Analisis Tes Siswa", layout="wide")
st.title("📊 Dashboard Analisis Hasil Tes Siswa")
st.markdown("Analisis data 50 siswa dengan 20 soal")

# ==========================================================
# LOAD DATA
# ==========================================================
df = pd.read_excel("data_simulasi_50_siswa_20_soal.xlsx")
soal = df.columns

# ==========================================================
# KPI NILAI
# ==========================================================
mean_scores = df.mean()
nilai_rata2 = mean_scores.mean()

def kategori_nilai(x):
    if x >= 3.25: return "Sangat Baik"
    elif x >= 2.5: return "Baik"
    elif x >= 1.75: return "Cukup"
    else: return "Kurang"

col1, col2, col3 = st.columns(3)
col1.metric("📈 Nilai Rata-rata", f"{nilai_rata2:.2f}")
col2.metric("🏷️ Kategori", kategori_nilai(nilai_rata2))
col3.metric("👥 Jumlah Siswa", len(df))

st.divider()

# ==========================================================
# 3️⃣ ANALISIS KESULITAN SOAL
# ==========================================================
st.header("3️⃣ Analisis Tingkat Kesulitan Soal")

kesulitan = 4 - mean_scores
soal_tersulit = kesulitan.idxmax()

fig_gap, ax_gap = plt.subplots(figsize=(8,4))
ax_gap.bar(kesulitan.index, kesulitan.values)
ax_gap.set_ylabel("Indeks Kesulitan")
ax_gap.set_title("Tingkat Kesulitan per Soal")
ax_gap.set_xticklabels(kesulitan.index, rotation=45)
ax_gap.grid(axis="y", linestyle="--", alpha=0.6)

for i, v in enumerate(kesulitan.values):
    ax_gap.text(i, v + 0.03, f"{v:.2f}", ha="center")

st.pyplot(fig_gap)
st.info(f"📌 Soal paling sulit: **{soal_tersulit}**")

st.divider()

# ==========================================================
# 4️⃣ HEATMAP KORELASI
# ==========================================================
st.header("4️⃣ Korelasi Antar Soal")

corr = df.corr()

fig_corr, ax_corr = plt.subplots(figsize=(7,6))
im = ax_corr.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(im, ax=ax_corr)

ax_corr.set_xticks(range(len(corr.columns)))
ax_corr.set_yticks(range(len(corr.columns)))
ax_corr.set_xticklabels(corr.columns, rotation=45, ha="right")
ax_corr.set_yticklabels(corr.columns)

for i in range(len(corr)):
    for j in range(len(corr)):
        ax_corr.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center", fontsize=6)

ax_corr.set_title("Heatmap Korelasi Pearson")
st.pyplot(fig_corr)

st.divider()

# ==========================================================
# 5️⃣ ANALISIS REGRESI
# ==========================================================
st.header("5️⃣ Analisis Regresi (Pengaruh Soal terhadap Nilai Total)")

df["Total"] = df.sum(axis=1)

X = sm.add_constant(df.drop(columns=["Total"]))
y = df["Total"]

model = sm.OLS(y, X).fit()
coef = model.params[1:]
r2 = model.rsquared

fig_reg, ax_reg = plt.subplots(figsize=(8,4))
bars = ax_reg.bar(coef.index, coef.values)
ax_reg.axhline(0, linestyle="--")
ax_reg.set_ylabel("Koefisien")
ax_reg.set_title("Pengaruh Soal terhadap Nilai Total")
ax_reg.set_xticklabels(coef.index, rotation=45)

for bar in bars:
    h = bar.get_height()
    ax_reg.text(bar.get_x()+bar.get_width()/2, h, f"{h:.2f}", ha="center", fontsize=8)

st.pyplot(fig_reg)
st.info(f"📈 Nilai R²: {r2:.2f}")

faktor_dominan = coef.abs().idxmax()
st.success(f"🔑 Soal paling berpengaruh: **{faktor_dominan}**")

st.divider()

# ==========================================================
# 6️⃣ CLUSTERING SISWA (VERSI DIPBAIKI)
# ==========================================================
st.header("6️⃣ Segmentasi Kemampuan Siswa")

# Gunakan hanya kolom numerik (Soal)
fitur = df.drop(columns=["Total"])

# Standarisasi data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(fitur)

# KMeans clustering
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# Hitung rata-rata tiap cluster
cluster_mean = df.groupby("Cluster")[fitur.columns].mean()

# Urutkan cluster dari kemampuan tinggi ke rendah
cluster_mean["Rata2"] = cluster_mean.mean(axis=1)
cluster_mean = cluster_mean.sort_values("Rata2", ascending=False)

# Label cluster
label_map = {
    cluster_mean.index[0]: "Kemampuan Tinggi",
    cluster_mean.index[1]: "Kemampuan Sedang",
    cluster_mean.index[2]: "Kemampuan Rendah"
}

cluster_mean["Segment"] = cluster_mean.index.map(label_map)

st.subheader("📊 Profil Rata-rata Tiap Cluster")
st.dataframe(cluster_mean)

# ==========================================================
# RADAR CHART (AMAN UNTUK STREAMLIT)
# ==========================================================
st.subheader("📈 Radar Chart Segmentasi")

labels_soal = fitur.columns.tolist()
angles = np.linspace(0, 2*np.pi, len(labels_soal), endpoint=False).tolist()
angles += angles[:1]

fig_rad = plt.figure(figsize=(6,6))
ax = plt.subplot(111, polar=True)

for idx, row in cluster_mean.iterrows():
    values = row[labels_soal].tolist()
    values += values[:1]
    ax.plot(angles, values, label=row["Segment"])
    ax.fill(angles, values, alpha=0.15)

ax.set_thetagrids(np.degrees(angles[:-1]), labels_soal)
ax.set_ylim(0, 4)
ax.set_title("Radar Chart Segmentasi Kemampuan Siswa")
ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

st.pyplot(fig_rad)

st.success("📌 Segmentasi siswa berhasil dibuat tanpa error.")