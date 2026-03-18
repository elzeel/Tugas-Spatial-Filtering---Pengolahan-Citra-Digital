import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import (uniform_filter, gaussian_filter, median_filter,
                            minimum_filter, maximum_filter)
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from skimage.color import rgb2gray
from skimage.filters import sobel
from skimage.transform import resize
from PIL import Image
import time
import warnings
warnings.filterwarnings('ignore')

#1 LOAD FOTO KITA

def buka_foto(path, ukuran=(256, 256)):
    """Buka foto dari file terus konversi ke grayscale 256x256"""
    foto = Image.open(path).convert('RGB')
    foto_array = np.array(foto)
    foto_gray = rgb2gray(foto_array)           # RGB -> grayscale
    foto_resize = resize(foto_gray, ukuran, anti_aliasing=True)
    return (foto_resize * 255).astype(np.uint8)

foto_asli = buka_foto('Minggu 5/spatial.jpg')

print("=" * 60)
print("  EVALUASI SPATIAL FILTERING - RESTORASI CITRA")
print("=" * 60)
print(f"\n[+] Foto berhasil dibuka! Ukuran: {foto_asli.shape}, tipe: {foto_asli.dtype}")

#2 RUSAK FOTONYA PAKE NOISE

np.random.seed(42)

def tambahin_gaussian(foto, rata_rata=0, std=25):
    """Gaussian noise — noise paling umum, kayak sinyal TV jadul"""
    noise = np.random.normal(rata_rata, std, foto.shape)
    hasil = np.clip(foto.astype(np.float64) + noise, 0, 255)
    return hasil.astype(np.uint8)

def tambahin_saltpepper(foto, prob_salt=0.05, prob_pepper=0.05):
    """Salt & pepper — piksel random jadi putih (salt) atau hitam (pepper)"""
    foto_rusak = foto.copy().astype(np.float64)
    jml_salt   = int(foto.size * prob_salt)
    jml_pepper = int(foto.size * prob_pepper)
    # tambahin titik putih (salt)
    koordinat = [np.random.randint(0, d, jml_salt) for d in foto.shape]
    foto_rusak[koordinat[0], koordinat[1]] = 255
    # tambahin titik hitam (pepper)
    koordinat = [np.random.randint(0, d, jml_pepper) for d in foto.shape]
    foto_rusak[koordinat[0], koordinat[1]] = 0
    return foto_rusak.astype(np.uint8)

def tambahin_speckle(foto, variansi=0.04):
    """Speckle noise — noise multiplikatif, makin terang pikselnya makin kena noise"""
    noise    = np.random.randn(*foto.shape)
    foto_rusak = foto.astype(np.float64) + foto.astype(np.float64) * noise * np.sqrt(variansi)
    return np.clip(foto_rusak, 0, 255).astype(np.uint8)

# kumpulin semua versi foto yang udah dirusak
foto_noise = {
    'Gaussian Noise':  tambahin_gaussian(foto_asli, std=25),
    'Salt-and-Pepper': tambahin_saltpepper(foto_asli),
    'Speckle Noise':   tambahin_speckle(foto_asli, variansi=0.04),
}
print(f"[+] 3 variasi noise berhasil dibuat, foto udah dirusak semua ")

#3 FILTER LINEAR

def filter_mean(foto, ukuran_kernel):
    """Mean filter — tiap piksel diganti rata-rata tetangganya"""
    mulai = time.perf_counter()
    hasil = uniform_filter(foto.astype(np.float64), size=ukuran_kernel)
    selesai = time.perf_counter() - mulai
    return hasil.astype(np.uint8), selesai

def filter_gaussian(foto, sigma):
    """Gaussian filter — mirip mean tapi bobotnya distribusi normal (tengah lebih penting)"""
    mulai = time.perf_counter()
    hasil = gaussian_filter(foto.astype(np.float64), sigma=sigma)
    selesai = time.perf_counter() - mulai
    return np.clip(hasil, 0, 255).astype(np.uint8), selesai

#4 FILTER NON-LINEAR

def filter_median(foto, ukuran_kernel):
    """Median filter — tiap piksel diganti nilai tengah tetangganya, bagus buat salt & pepper"""
    mulai = time.perf_counter()
    hasil = median_filter(foto.astype(np.float64), size=ukuran_kernel)
    selesai = time.perf_counter() - mulai
    return hasil.astype(np.uint8), selesai

def filter_min(foto, ukuran_kernel):
    """Min filter — tiap piksel diganti nilai terkecil tetangganya (efek erosi/menggelapkan)"""
    mulai = time.perf_counter()
    hasil = minimum_filter(foto.astype(np.float64), size=ukuran_kernel)
    selesai = time.perf_counter() - mulai
    return hasil.astype(np.uint8), selesai

def filter_max(foto, ukuran_kernel):
    """Max filter — tiap piksel diganti nilai terbesar tetangganya (efek dilasi/mencerahkan)"""
    mulai = time.perf_counter()
    hasil = maximum_filter(foto.astype(np.float64), size=ukuran_kernel)
    selesai = time.perf_counter() - mulai
    return hasil.astype(np.uint8), selesai

#5 HITUNG METRIK EVALUASI

def hitung_metrik(foto_asli, foto_hasil):
    """Hitung PSNR, MSE, dan SSIM — makin bagus filter, PSNR & SSIM makin tinggi, MSE makin kecil"""
    asli_float  = foto_asli.astype(np.float64)
    hasil_float = foto_hasil.astype(np.float64)
    nilai_mse  = float(np.mean((asli_float - hasil_float) ** 2))
    nilai_psnr = float(psnr(foto_asli, foto_hasil, data_range=255))
    nilai_ssim = float(ssim(foto_asli, foto_hasil, data_range=255))
    return {
        'MSE':  round(nilai_mse,  4),
        'PSNR': round(nilai_psnr, 4),
        'SSIM': round(nilai_ssim, 4),
    }

#6 VISUAL INSPECTION: KETAJAMAN & TEPI

def kekuatan_tepi(foto):
    """Hitung kekuatan tepi pake Sobel — makin tinggi = tepi makin kuat/tajam"""
    foto_normal = foto.astype(np.float64) / 255.0
    tepi = sobel(foto_normal)
    return float(np.mean(tepi))

def skor_ketajaman(foto):
    """Hitung ketajaman pake variance of Laplacian — makin tinggi = makin tajam"""
    f = foto.astype(np.float64)
    laplacian = (
        -f[:-2, 1:-1] - f[2:, 1:-1]
        - f[1:-1, :-2] - f[1:-1, 2:]
        + 4 * f[1:-1, 1:-1]
    )
    return float(np.var(laplacian))

def visual_inspection(foto_asli, foto_hasil):
    """Gabungin semua metrik visual inspection jadi satu dict"""
    return {
        'Edge_Strength': round(kekuatan_tepi(foto_hasil), 6),
        'Sharpness':     round(skor_ketajaman(foto_hasil), 4),
        'Edge_Ratio':    round(kekuatan_tepi(foto_hasil) / (kekuatan_tepi(foto_asli) + 1e-9), 4),
    }

#7 EKSPERIMEN UTAMA

daftar_filter = {
    'Mean 3x3':       ('mean',     {'ukuran_kernel': 3}),
    'Mean 5x5':       ('mean',     {'ukuran_kernel': 5}),
    'Gaussian σ=1':   ('gaussian', {'sigma': 1}),
    'Gaussian σ=2':   ('gaussian', {'sigma': 2}),
    'Median 3x3':     ('median',   {'ukuran_kernel': 3}),
    'Median 5x5':     ('median',   {'ukuran_kernel': 5}),
    'Min Filter 3x3': ('min',      {'ukuran_kernel': 3}),
    'Max Filter 3x3': ('max',      {'ukuran_kernel': 3}),
}

semua_hasil = {}  # nyimpen semua hasil eksperimen

for nama_noise, foto_rusak in foto_noise.items():
    metrik_noise = hitung_metrik(foto_asli, foto_rusak)
    vi_noise     = visual_inspection(foto_asli, foto_rusak)

    print(f"\n{'─'*60}")
    print(f"Noise: {nama_noise}")
    print(f"Sebelum difilter → MSE={metrik_noise['MSE']:.2f}, "
          f"PSNR={metrik_noise['PSNR']:.2f} dB, SSIM={metrik_noise['SSIM']:.4f}")
    print(f"   Visual → Edge={vi_noise['Edge_Strength']:.5f}, Sharp={vi_noise['Sharpness']:.2f}")

    semua_hasil[nama_noise] = {
        '_noise_metrik': {**metrik_noise, **vi_noise},
        '_foto_rusak':   foto_rusak
    }

    for nama_filter, (tipe, params) in daftar_filter.items():
        if tipe == 'mean':
            foto_bersih, waktu = filter_mean(foto_rusak, params['ukuran_kernel'])
        elif tipe == 'gaussian':
            foto_bersih, waktu = filter_gaussian(foto_rusak, params['sigma'])
        elif tipe == 'median':
            foto_bersih, waktu = filter_median(foto_rusak, params['ukuran_kernel'])
        elif tipe == 'min':
            foto_bersih, waktu = filter_min(foto_rusak, params['ukuran_kernel'])
        elif tipe == 'max':
            foto_bersih, waktu = filter_max(foto_rusak, params['ukuran_kernel'])

        metrik = hitung_metrik(foto_asli, foto_bersih)
        vi     = visual_inspection(foto_asli, foto_bersih)
        metrik['Waktu_ms'] = round(waktu * 1000, 3)
        metrik['_foto']    = foto_bersih
        semua_hasil[nama_noise][nama_filter] = {**metrik, **vi}

        print(f"   {nama_filter:20s} PSNR={metrik['PSNR']:6.2f}dB  "
              f"SSIM={metrik['SSIM']:.4f}  MSE={metrik['MSE']:8.2f}  "
              f"Edge={vi['Edge_Ratio']:.3f}  Sharp={vi['Sharpness']:7.2f}  "
              f"t={metrik['Waktu_ms']:.2f}ms")

print("\n[+] Eksperimen selesai! Sekarang bikin grafik.")

#8 VISUALISASI SEMUA HASIL

nama_semua_filter = list(daftar_filter.keys())
nama_semua_noise  = list(foto_noise.keys())
x = np.arange(len(nama_semua_filter))

# ── Grafik 1: Foto asli vs 3 jenis noise ──
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
fig.suptitle('Foto Asli vs 3 Variasi Noise', fontsize=13, fontweight='bold')
axes[0].imshow(foto_asli, cmap='gray', vmin=0, vmax=255)
axes[0].set_title('Foto Asli\n(sebelum dirusak)', fontweight='bold')
axes[0].axis('off')
for ax, (nama, foto) in zip(axes[1:], foto_noise.items()):
    m = semua_hasil[nama]['_noise_metrik']
    ax.imshow(foto, cmap='gray', vmin=0, vmax=255)
    ax.set_title(f'{nama}\nPSNR={m["PSNR"]:.1f}dB | SSIM={m["SSIM"]:.3f}', fontsize=9)
    ax.axis('off')
plt.tight_layout()
plt.savefig('fig1_noise_comparison.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close()
print("[+] Grafik 1 tersimpan: fig1_noise_comparison.png")

# ── Grafik 2: Hasil semua filter per noise ──
for nama_noise in nama_semua_noise:
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    fig.suptitle(f'Perbandingan Hasil Filter — {nama_noise}', fontsize=13, fontweight='bold')

    axes[0,0].imshow(foto_asli, cmap='gray', vmin=0, vmax=255)
    axes[0,0].set_title('Foto Asli', fontweight='bold'); axes[0,0].axis('off')

    foto_rusak = semua_hasil[nama_noise]['_foto_rusak']
    m_noise = semua_hasil[nama_noise]['_noise_metrik']
    axes[0,1].imshow(foto_rusak, cmap='gray', vmin=0, vmax=255)
    axes[0,1].set_title(f'Setelah Noise\nPSNR={m_noise["PSNR"]:.1f}dB', fontsize=9)
    axes[0,1].axis('off')
    axes[0,2].axis('off') 

    posisi = [(1,0),(1,1),(1,2),(2,0),(2,1),(2,2)]
    for pos, nama_f in zip(posisi, nama_semua_filter[:6]):
        r, c = pos
        m2 = semua_hasil[nama_noise][nama_f]
        axes[r,c].imshow(m2['_foto'], cmap='gray', vmin=0, vmax=255)
        axes[r,c].set_title(f'{nama_f}\nPSNR={m2["PSNR"]:.1f} | SSIM={m2["SSIM"]:.3f}', fontsize=8)
        axes[r,c].axis('off')

    plt.tight_layout()
    nama_file = nama_noise.replace(' ','_').replace('-','_')
    plt.savefig(f'fig2_hasil_filter_{nama_file}.png', dpi=100, bbox_inches='tight')
    plt.show()
    plt.close()
    print(f"[+] Grafik 2 tersimpan: fig2_hasil_filter_{nama_file}.png")

# ── Grafik 3: Bar chart PSNR, SSIM, MSE ──
warna_bar = ['#2196F3', '#F44336', '#4CAF50']
info_metrik = [
    ('PSNR', 'PSNR (dB)',  'makin tinggi makin bagus'),
    ('SSIM', 'SSIM',       'makin tinggi makin bagus'),
    ('MSE',  'MSE',        'makin kecil makin bagus'),
]
fig, axes = plt.subplots(3, 3, figsize=(18, 14))
fig.suptitle('Perbandingan Metrik Evaluasi per Filter dan Noise', fontsize=13, fontweight='bold')

for kol, (metrik, label_y, catatan) in enumerate(info_metrik):
    for baris, nama_noise in enumerate(nama_semua_noise):
        ax = axes[baris, kol]
        nilai = [semua_hasil[nama_noise][nf][metrik] for nf in nama_semua_filter]
        bars  = ax.bar(x, nilai, color=warna_bar[baris], alpha=0.8, edgecolor='white')
        ax.set_title(f'{nama_noise}\n{label_y} ({catatan})', fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(nama_semua_filter, rotation=45, ha='right', fontsize=7)
        ax.set_ylabel(label_y, fontsize=8)
        ax.grid(axis='y', alpha=0.3)
        idx_terbaik = nilai.index(max(nilai)) if metrik != 'MSE' else nilai.index(min(nilai))
        bars[idx_terbaik].set_edgecolor('gold')
        bars[idx_terbaik].set_linewidth(2.5)

plt.tight_layout()
plt.savefig('fig3_metrik_perbandingan.png', dpi=110, bbox_inches='tight')
plt.show()
plt.close()
print("[+] Grafik 3 tersimpan: fig3_metrik_perbandingan.png")

# ── Grafik 4: Visual Inspection — Edge & Sharpness ──
warna_filter = ['#2196F3','#1565C0','#4CAF50','#2E7D32','#F44336','#B71C1C','#9C27B0','#FF9800']
metrik_vi = [
    ('Edge_Ratio', 'Edge Preservation Ratio\n(1.0 = sama kayak foto asli)'),
    ('Sharpness',  'Sharpness Score (Var. Laplacian)\n(makin tinggi makin tajam)'),
]
fig, axes = plt.subplots(3, 2, figsize=(14, 15))
fig.suptitle('Visual Inspection: Edge Preservation & Sharpness', fontsize=13, fontweight='bold')

for kol, (vi_key, vi_label) in enumerate(metrik_vi):
    for baris, nama_noise in enumerate(nama_semua_noise):
        ax = axes[baris, kol]
        nilai = [semua_hasil[nama_noise][nf][vi_key] for nf in nama_semua_filter]
        bars  = ax.bar(x, nilai, color=warna_filter, alpha=0.85, edgecolor='white')
        ref = 1.0 if vi_key == 'Edge_Ratio' else visual_inspection(foto_asli, foto_asli)[vi_key]
        ax.axhline(y=ref, color='gold', linestyle='--', linewidth=1.5, label='Referensi foto asli')
        ax.set_title(f'{nama_noise}\n{vi_label}', fontsize=9, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(nama_semua_filter, rotation=45, ha='right', fontsize=7)
        ax.set_ylabel(vi_key, fontsize=8)
        ax.grid(axis='y', alpha=0.3)
        ax.legend(fontsize=7)
        idx_terbaik = int(np.argmin(np.abs(np.array(nilai) - ref)))
        bars[idx_terbaik].set_edgecolor('gold')
        bars[idx_terbaik].set_linewidth(2.5)

plt.tight_layout()
plt.savefig('fig4_visual_inspection.png', dpi=110, bbox_inches='tight')
plt.show()
plt.close()
print("[+] Grafik 4 tersimpan: fig4_visual_inspection.png")

# ── Grafik 5: Sobel Edge Map ──
def buat_edge_map(foto):
    """Buat peta tepi pake Sobel operator"""
    return sobel(foto.astype(np.float64) / 255.0)

noise_demo  = 'Gaussian Noise'
filter_demo = ['Mean 3x3', 'Gaussian σ=1', 'Median 3x3', 'Max Filter 3x3']

fig, axes = plt.subplots(2, 5, figsize=(20, 8))
fig.suptitle(f'Peta Tepi Sobel — {noise_demo}\n(baris atas: foto hasil filter | baris bawah: peta tepinya)',
             fontsize=12, fontweight='bold')

# baris atas: foto
axes[0,0].imshow(foto_asli, cmap='gray', vmin=0, vmax=255)
axes[0,0].set_title('Foto Asli', fontweight='bold'); axes[0,0].axis('off')
axes[0,1].imshow(semua_hasil[noise_demo]['_foto_rusak'], cmap='gray', vmin=0, vmax=255)
axes[0,1].set_title('Setelah Noise'); axes[0,1].axis('off')
for i, nf in enumerate(filter_demo):
    axes[0, i+1].imshow(semua_hasil[noise_demo][nf]['_foto'], cmap='gray', vmin=0, vmax=255)
    axes[0, i+1].set_title(nf, fontsize=9); axes[0, i+1].axis('off')

# baris bawah: edge map
axes[1,0].imshow(buat_edge_map(foto_asli), cmap='hot')
axes[1,0].set_title('Edge: Foto Asli', fontweight='bold'); axes[1,0].axis('off')
axes[1,1].imshow(buat_edge_map(semua_hasil[noise_demo]['_foto_rusak']), cmap='hot')
axes[1,1].set_title('Edge: Noisy'); axes[1,1].axis('off')
for i, nf in enumerate(filter_demo):
    em    = buat_edge_map(semua_hasil[noise_demo][nf]['_foto'])
    ratio = semua_hasil[noise_demo][nf]['Edge_Ratio']
    axes[1, i+1].imshow(em, cmap='hot')
    axes[1, i+1].set_title(f'Edge: {nf}\nRatio={ratio:.3f}', fontsize=8)
    axes[1, i+1].axis('off')

plt.tight_layout()
plt.savefig('fig5_edge_maps.png', dpi=110, bbox_inches='tight')
plt.show()
plt.close()
print("[+] Grafik 5 tersimpan: fig5_edge_maps.png")

# ── Grafik 6: Trade-off kernel vs kualitas vs kecepatan ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Trade-off: Ukuran Kernel vs Kualitas vs Kecepatan', fontsize=13, fontweight='bold')

nn = 'Gaussian Noise'
axes[0].plot([3,5], [semua_hasil[nn]['Mean 3x3']['PSNR'],     semua_hasil[nn]['Mean 5x5']['PSNR']],
             'o-', label='Mean Filter',   color='#2196F3', lw=2, ms=8)
axes[0].plot([3,5], [semua_hasil[nn]['Median 3x3']['PSNR'],   semua_hasil[nn]['Median 5x5']['PSNR']],
             's-', label='Median Filter', color='#F44336', lw=2, ms=8)
axes[0].plot([1,2], [semua_hasil[nn]['Gaussian σ=1']['PSNR'], semua_hasil[nn]['Gaussian σ=2']['PSNR']],
             '^-', label='Gaussian (σ)',  color='#4CAF50', lw=2, ms=8)
axes[0].set_xlabel('Parameter (ukuran kernel / sigma)')
axes[0].set_ylabel('PSNR (dB)')
axes[0].set_title(f'PSNR vs Parameter\n({nn})')
axes[0].legend(); axes[0].grid(alpha=0.3)

waktu_semua = [semua_hasil[nn][nf]['Waktu_ms'] for nf in nama_semua_filter]
warna_waktu = ['#2196F3','#2196F3','#4CAF50','#4CAF50','#F44336','#F44336','#9C27B0','#FF9800']
axes[1].bar(range(len(nama_semua_filter)), waktu_semua, color=warna_waktu, edgecolor='white')
axes[1].set_xticks(range(len(nama_semua_filter)))
axes[1].set_xticklabels(nama_semua_filter, rotation=45, ha='right', fontsize=8)
axes[1].set_ylabel('Waktu Komputasi (ms)')
axes[1].set_title('Seberapa Lama Tiap Filter Jalan?')
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('fig6_tradeoff.png', dpi=110, bbox_inches='tight')
plt.show()
plt.close()
print("[+] Grafik 6 tersimpan: fig6_tradeoff.png")

#9 RINGKASAN AKHIR

print("\n" + "="*65)
print("  KESIMPULAN: FILTER TERBAIK PER JENIS NOISE")
print("="*65)

for nama_noise in nama_semua_noise:
    psnr_terbaik, filter_terbaik = -1, None
    for nf in nama_semua_filter:
        if semua_hasil[nama_noise][nf]['PSNR'] > psnr_terbaik:
            psnr_terbaik   = semua_hasil[nama_noise][nf]['PSNR']
            filter_terbaik = nf
    m = semua_hasil[nama_noise][filter_terbaik]
    print(f"  {nama_noise:20s} → {filter_terbaik:20s} "
          f"| PSNR={m['PSNR']:.2f}dB | SSIM={m['SSIM']:.4f} "
          f"| Edge={m['Edge_Ratio']:.3f} | Sharp={m['Sharpness']:.2f}")

print("\n[✓] Selesai! Semua grafik udah tersimpan:")
print("     fig1_noise_comparison.png   → foto asli vs noise")
print("     fig2_hasil_filter_*.png     → hasil tiap filter (3 file)")
print("     fig3_metrik_perbandingan.png → bar chart PSNR/SSIM/MSE")
print("     fig4_visual_inspection.png  → edge preservation & sharpness")
print("     fig5_edge_maps.png          → peta tepi Sobel")
print("     fig6_tradeoff.png           → trade-off kernel vs kualitas")