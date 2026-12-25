# SimNow 2 veri hazırlama

SimNow 2 ekran kayıtlarını egzersizlere ayırır, her egzersizin sonunda görünen Score Report ekranını OCR ile okur ve analiz tablosu ile grafikleri üretir.

## Çalıştırma sırası

| Adım | Komut | Çıktı |
|---|---|---|
| 1 | `python3 envanter.py <klasör>` | `envanter.csv`: video özellikleri, xlsx eşleşmesi |
| 2 | `python simnow_isle.py <klasör>` | `islenmis/video/*.mp4`, `islenmis/segmentler.csv`, `islenmis/skor_ocr.csv` |
| 3 | `python3 rapor_tablosu.py <klasör>/islenmis` | `islenmis/raporlar.csv`: rapor başına bir satır |
| 4 | `python3 grafik_verileri.py <klasör>` | `islenmis/dogrulama.csv`, `<klasör>/matlab/veri/` (repoda `../matlab/veri/`) |
| 5 | MATLAB'da `../matlab/grafikler.m` | `../matlab/cikti/`: G1–G5 (.fig, .pdf, .png) |

`simnow_veri_anlama.ipynb`: iki tabloya ilk bakış (alet yolu ile sol el payının ilişkisi, sabit kameralı egzersizler). Çıktılarıyla duruyor.

`<klasör>`: videoların ve `simnow-skorlari.xlsx`'in bulunduğu klasör.

## Gereksinimler

- Python 3, pandas, numpy, openpyxl, opencv-python, ffmpeg/ffprobe
- `simnow_isle.py` OCR için Apple Vision'ı (`ocrmac`) kullanır, yalnızca macOS'ta çalışır.
- MATLAB R2020a veya sonrası, toolbox gerekmez.

Videolar ve `simnow-skorlari.xlsx` kişisel veri içerdiği için repoda yoktur.

## Bilinen sınırlamalar

- Dosya adı yalnızca kaydın ilk egzersizini söyler; çoğu video birden fazla egzersiz içerir. Analizde ekrandan okunan egzersiz adı kullanılır.
- 5 videoda skor raporu yoktur, kayıt rapordan önce bitmiştir.
- Tek haneli ceza değerlerinin bir kısmı (özellikle 640×480 kayıtlarda) okunamaz ve tabloya yazılmaz.
- Egzersiz 10 ve 11'de "All instruments" path length değeri okunamamıştır.
- Alet süreleri ekranda dakika cinsinden tek ondalıkla yazar (en fazla 6 sn hassasiyet).
- xlsx ile doğrulama (iki rapor): 24 değerin 23'ü eşit. Fark Total Time'da (xlsx 243 sn, ekran 223 sn). xlsx'in "Endoscope" sütunları ekrandaki "All instruments" satırına karşılık gelir.
