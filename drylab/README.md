# Dry-lab uygulaması: Peg Transfer

SimNow 2'de doğrulanan hattı, simülatörün olmadığı dry-lab kayıtlarında çalıştırır. Kamerası sabit 4 kayıt kullanılır (p1018, p1039, p1042, p1086).

| Sıra | Notebook | Ne yapar | GPU |
|---|---|---|---|
| 1 | `d1_drylab_pilot_peg_transfer.ipynb` | SAM 2.1 ile sol (Maryland Bipolar) ve sağ (Large Needle Driver) aleti takip eder | T4, ≈2 saat |
| 2 | `d1b_p1018_sag_duzeltme.ipynb` | p1018'de halkaya kayan sağ maskeyi elle kutularla yeniden takip eder | T4, ≈20 dk |
| 3 | `d2_drylab_metrikler.ipynb` | El bazlı yol, kullanım oranı, temas; denetim kareleri ve sıçramalar | yok |
| 4 | `d3_drylab_etiket_dogrulama.ipynb` | 40 etiketli karede kesinlik, kapsama, Dice, kimlik ve uç hatası | yok |
| 5 | `d4_geri_bildirim_raporu.ipynb` | Kayıt başına bir sayfalık el bazlı geri bildirim raporu (PDF) | yok |
| 6 | `d5_eldiven_dogrulama.ipynb` | Sol el payını ve hız eğrilerini cerrahın Rokoko eldiveniyle karşılaştırır | yok |

Notebook'lar çıktılarıyla birlikte duruyor; görseller yer kazanmak için küçültüldü.

- `etiketler/`: 40 kare ve etiketleri (`annotations_drylab.xml`, CVAT for images 1.1). Etiketleri bir yapay zekâ aracı çizdi; bağımsız insan etiketi değildir.

**Sonuç:** 40 etiketli karede iki alet de düzeltilmiş maskelerde %100, otomatik maskelerde %85,5 (kare sayısıyla ağırlıklı) doğru atandı. Kesinlik 0,92; uç hatası görüntü genişliğinin %1,9'u. Dice 0,27, çünkü SAM 2 gövdeyi çoğunlukla almıyor.

**Eldivenle karşılaştırma:** sol el payı ortalama 0,96 puan hatalı; sabit %50 tahmini 4,64. Eldiven eli ölçtüğü için alet yolunu doğrulamaz. Yol, görüntü genişliği cinsindendir ve mutlak hatası bilinmez.

- `sonuclar/`: D5'in çıktıları. `pXXXX_adimlar.csv` 0,2 saniyelik adımlarda video (görüntü genişliği) ve eldiven (metre) yolu. Ham eldiven kayıtları depoda değildir.
