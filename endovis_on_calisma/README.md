# EndoVis 2017 ön çalışması — kol bazında alet metrikleri

SimNow 2 verisi gelmeden, açık EndoVis 2017 verisiyle videodan sol ve sağ kolun yol uzunluğu ve temasının ne kadar doğru ölçülebildiğini ve hataların nereden geldiğini sınar.

| Dosya | İçerik |
|---|---|
| `calistir.ipynb` | Bütün analizleri sırayla çalıştırır, yazdırır, kaydeder (Colab) |
| `config.py` | Yollar, sabitler, kol ataması, analiz parametreleri |
| `data.py` | EndoVis okuma, kol haritası, GT maskeleri |
| `sam.py` | SAM 2 takibi (önbellekli), giriş/çıkış işaretleme |
| `measures.py` | Nokta, yol, mesafe, F1 ölçüleri |
| `analyses.py` | GT denetimi, uçtan yol, temas eşiği, müdahale protokolleri, model karşılaştırması, maskesiz tutarlılık |
| `store.py` | Tablo kaydetme, kurulum kontrolü, eski çıktılarla karşılaştırma |

**Veri repoda yok.** EndoVis 2017 sekansları ve SAM önbelleği Google Drive'da `MyDrive/CEK/` altında durur (`config.py` → `DRIVE_CEK`, `WORK`). Çıktılar `MyDrive/CEK/endovis_on_calisma/sonuclar/` altına yazılır.

**Çalıştırma:** `calistir.ipynb`'yi Colab'da aç, Kurulum hücresini ve istediğin bölümü çalıştır. Kurulum repoyu kendisi indirir. GPU yalnız SAM 2 önbellekte yoksa gerekir (Bölüm 4'teki K=2 ve Bölüm 5).
