# Proyek Akhir: Menyelesaikan Permasalahan Jaya Jaya Institut

## Business Understanding


Jaya Jaya Institut merupakan institusi pendidikan yang perlu menjaga keberhasilan studi mahasiswanya sekaligus menekan angka dropout. Oleh karena itu, institusi membutuhkan pendekatan berbasis data untuk memahami karakteristik mahasiswa, mengidentifikasi faktor-faktor yang berkaitan dengan risiko dropout, serta mendeteksi mahasiswa yang berpotensi tidak menyelesaikan pendidikannya agar tindakan pencegahan dapat dilakukan lebih awal.


### Permasalahan Bisnis

Permasalahan utama yang dihadapi Jaya Jaya Institut adalah tingginya jumlah mahasiswa yang mengalami dropout. Institusi belum memiliki sistem yang dapat membantu 
mengidentifikasi mahasiswa beresiko dropout secara lebih dini dan mengetahui faktor-faktor yang berkontribusi 
terhadap resiko tersebut. Akibatnya, pihak institusi berpotensi terlambat memberikan pendampingan atau intervensi kepada mahasiswa yang membutuhkan.
Oleh karena itu, diperlukan identifikasi dan intervensi dini untuk mencegah dropout dan meningkatan angka kelulusa.

### Cakupan Proyek

1. Memahami dataset performa mahasiswa dan melakukan pemeriksaan kualitas data.
2. Melakukan exploratory data analysis (EDA) untuk mempelajari distribusi status mahasiswa dan hubungan sejumlah fitur dengan dropout.
3. Menyiapkan data untuk pemodelan, termasuk melakukan one-hot encoding pada fitur kategorikal.
4. Mengembangkan model untuk memperkirakan status graduate/dropout pada mahasiswa.
5. Membuat dashboard menggunakan Looker Studio.
6. Membuat prototype prediksi dan melakukan deployment melalui Streamlit.

### Persiapan

**Sumber data:** [Students' Performance Dataset](https://github.com/dicodingacademy/dicoding_dataset/tree/main/students_performance)

**Setup environment**


```bash
python -m venv venv
```

```bash
venv\Scripts\activate
```
Install library yang dibutuhkan:

```bash
pip install -r requirements.txt
```

RUN notebook:
```bash
jupyter notebook
```

Run streamlit:

```bash
streamlit run app.py
```


## Business Dashboard

Dashboard dibuat menggunakan Looker Studio untuk membantu Jaya Jaya Institut memantau kondisi mahasiswa. Dashboard menampilkan jumlah mahasiswa, distribusi berdasarkan program studi, perbandingan nilai semester 1 dan semester 2, serta distribusi berdasarkan gender, status pembayaran UKT, beasiswa, usia saat pendaftaran, dan utang.

Contoh dashboard ketika filter dropout:
<img width="662" height="832" alt="image" src="https://github.com/user-attachments/assets/9469960f-0b38-4f31-ad27-fcca6da8e86d" />


1. Total Students: Menunjukkan total mahasiswa yang sedang dianalisis
2. Total Dropout: Menunjukkan jumlah mahasiswa yang mengalami dropout.
3. Total Graduate: Menunjukkan jumlah mahasiswa yang berhasil menyelesaikan pendidikan.
4. Total Enrolled: Menunjukkan jumlah mahasiswa yang masih aktif menjalani pendidikan. 
5. Student Status Distribution: Menunjukkan distribusi status mahasiswa. 
6. Student Distribution by Course: Menunjukkan jumlah mahasiswa dropout berdasarkan program studi. Grafik ini membantu mengidentifikasi program studi dengan jumlah dropout terbanyak sehingga dapat menjadi fokus evaluasi akademik.
7. Average Grade: Semester 1 vs Semester 2: Menunjukkan perbandingan performa akademik mahasiswa dropout antara semester 1 dan semester 2. Grafik ini dapat membantu melihat gambaran performa akademik mahasiswa selama masa studi.
8. Student Distribution by Gender: (filter dropout) Menunjukkan komposisi gender mahasiswa dropout, yaitu sekitar 50,7% perempuan dan 49,3% laki-laki. Hasilnya menunjukkan bahwa jumlah dropout antara kedua gender relatif seimbang.
9. Student Distribution by Tuition Status: Menunjukkan distribusi mahasiswa berdasarkan status pembayaran UKT. Sekitar 67,8% berada pada kategori Yes (selesai bayar) dan 32,2% pada kategori No (blm selesai bayar).
10. Student Distribution by Scholarship: Menunjukkan bahwa sekitar 90,6% mahasiswa dropout tidak menerima beasiswa, sedangkan 9,4% lainnya menerima beasiswa. Hal ini mdapat kita interpretasi bahwa mahasiswa yg dropout kemungkinan memiliki kesulitan finasial.
11. Student Distribution by Age Enrollment: Menunjukkan distribusi mahasiswa dropout berdasarkan usia saat mendaftar. Kelompok usia 20 tahun atau lebih muda memiliki jumlah dropout paling banyak dibandingkan kelompok usia lainnya.
12. Student Distribution by Debt: Menunjukkan bahwa sekitar 78% mahasiswa dropout tidak memiliki utang, sedangkan 22% lainnya memiliki utang. Hal ini menunjukkan bahwa permasalahan dropout tidak hanya ditemukan pada mahasiswa yang memiliki utang.
    
**Link dashboard:** [Student Performance & Dropout Analysis](https://datastudio.google.com/reporting/fac44dc2-049c-461e-bde4-014bf64af2f5)

## Menjalankan Sistem Machine Learning

Prototype dibuat menggunakan Streamlit untuk membantu pengguna memperkirakan status mahasiswa berdasarkan informasi yang dimasukkan, seperti data demografis, finansial, dan akademik.

Model yang digunakan adalah Random Forest Classifier untuk membedakan mahasiswa `Graduate` dan `Dropout`. Model menggunakan threshold 0,49.

Untuk menjalani sistem bisa langsung saja run streamlit:

```bash
streamlit run app.py
```

**Link prototype:** [Student Dropout Prediction](https://student-dropout-submission-akhir.streamlit.app/)


Hasil evaluasi model pada data uji:


## Conclusion

Berdasarkan hasil analisis, performa akademik, khususnya jumlah mata kuliah yang berhasil diselesaikan pada semester pertama dan kedua serta nilai akademik semester kedua, menjadi faktor yang paling berkontribusi terhadap prediksi dropout. Model Random Forest yang dibangun menghasilkan akurasi 90,1% dan ROC-AUC 95,33%, dengan kemampuan mendeteksi 81,3% mahasiswa yang benar-benar mengalami dropout. Model juga mengidentifikasi 372 dari 794 mahasiswa berstatus Enrolled sebagai dropout. Oleh karena itu, Jaya Jaya Institut disarankan untuk prioritasi pemantauan performa akademik, memberikan pendampingan kepada mahasiswa yg berpotensi dropout, serta menyediakan dukungan finansial bagi mahasiswa yang mengalami kendala pembayaran. Dengan menggabungkan model prediksi dan dashboard monitoring, institusi diharapkan dapat melakukan intervensi lebih dini untuk menekan risiko dropout dan meningkatkan keberhasilan studi mahasiswa.

### Rekomendasi Action Items

1. Memantau nilai dan perkembangan akademik mahasiswa secara berkala.
2. Menghubungi mahasiswa yang mengalami penurunan performa untuk diberikan pendampingan.
3. Memberikan perhatian lebih kepada mahasiswa yang mengalami kendala pembayaran atau finansial.
4. Mengevaluasi program studi dengan tingkat dropout yang relatif tinggi.
5. Menggunakan hasil prediksi sebagai bantuan untuk menentukan prioritas pendampingan, lalu mengevaluasi model secara berkala.
