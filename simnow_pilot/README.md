# SimNow 2 pilotu: videodan el bazlı ölçüm ve doğrulama

Kavrama modülünün Repositioning egzersizinde (p1036, p1042, p1084) sol ve sağ aletin yolunu yalnız videodan ölçer ve simülatörün kendi değeriyle karşılaştırır.

| Sıra | Notebook | Ne yapar | GPU |
|---|---|---|---|
| 1 | `m3_segmentasyon_v2.ipynb` | SAM 2.1 ile iki aleti takip eder; geçiş ekranlarını çıkarır, sol–sağ karışmasını ve kayan maskeleri düzeltir | T4, ≈6 saat |
| 2 | `m4_el_bazli_metrikler_v2.ipynb` | Maskelerden yol, kullanım oranı, aktif süre ve teması hesaplar; kimlik hatasının etkisini ölçer | yok |
| 3 | `m5_pilot_dogrulama_v2.ipynb` | Yolu metreye çevirip SimNow 2 ile karşılaştırır (MAE, RMSE, R², Bland–Altman) | yok |
| 4 | `m3b_etiket_kareleri.ipynb` | Etiketlenecek 60 kareyi seçer | yok |
| 5 | `m3c_etiket_dogrulama.ipynb` | IoU, Dice, kimlik ve uç hatasını etiketli karelerde ölçer | yok |
| 6 | `kare_hizi_duyarliligi.py` | Kare hızının ve yumuşatmanın yol hatasına etkisi | yok |

- `sonuclar/`: metrik tabloları (CSV) ve grafikler. `*_iz.csv` dosyaları her karedeki uç konumudur.
- `etiketler/`: 60 kare ve etiketleri (`annotations.xml`, CVAT for images 1.1). Etiketleri bir yapay zekâ aracı çizdi, yazar gözle kontrol etti; bağımsız insan etiketi değildir.

**Ana sonuç:** el bazlı yolun ortalama mutlak hatası 0,085 m (%3,3); videoya bakmayan baz çizgisi 1,62 m. Düzeltilmiş maskelerde sol–sağ ataması 59/59 karede doğru, düzeltme yapılmadan %42, yalnız otomatik sağ–sol kuralıyla %67.

**Çalıştırma:** notebook'lar Kaggle için yazıldı ve çıktılarıyla birlikte duruyor. Görseller yer kazanmak için küçültüldü. Kaggle, M3'ün indirilen dosyasını 50 MB'ta kestiği için 10. bölümün görselleri aynı çalıştırmanın çıktı klasöründen eklendi, son özet hücresinin çıktısı eksik. Her birinin başında hangi girdilerin ekleneceği yazar; girdi bir önceki notebook'un çıktısıdır. Kaynak videolar repoda yok.
