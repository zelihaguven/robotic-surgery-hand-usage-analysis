# Literatür tarama protokolü

> **Not:** Bu dosyanın ilk sürümü Ekim 2026'da yazılmış, depoya eklenmeden kaybolmuştu. Bu sürüm 8 Aralık 2026'da `literatur-matrisi.xlsx` dosyasının "Tarama Günlüğü" sayfasına dayanılarak yeniden yazıldı, 25 Aralık'ta sistematik sorguların sonuçlarıyla güncellendi. İlk sürümdeki araştırma sorularının tam metni kurtarılamadı; aşağıdaki sorular eksenlerden yeniden yazıldı.

Matris: [`literatur-matrisi.xlsx`](literatur-matrisi.xlsx).

## 1. Eksenler ve sorular

| Eksen | Konu | Soru |
|---|---|---|
| A | Yöntemler | Robotik cerrahi videolarında alet segmentasyonu nasıl yapılıyor? |
| B | Örnek ve kimlik | Aynı türden aletler birbirinden nasıl ayrılıyor, kimlik videoda nasıl korunuyor? |
| C | Nesnel göstergeler | Hangi nesnel performans göstergeleri kullanılıyor ve nasıl tanımlanıyor? |
| D | Görüntüden metrik ve doğrulama | Videodan hareket metriği nasıl çıkarılıyor, neye karşı ve nasıl doğrulanıyor? |
| E | Simülasyon ve veri | Hangi simülasyon platformları ve yer gerçeği içeren veri setleri var? |
| F | Temel modeller | SAM ve SAM 2 cerrahi segmentasyonda nasıl kullanılıyor? |
| S | Atıf takibi | Anahtar derlemelerin kaynakçasında başka hangi çalışmalar var? |

Kasım 2026'da danışmanın sorusu üzerine bir konu daha eklendi: etiket yokken segmentasyon kalitesi nasıl değerlendirilir? Bu konu eksen D altında izlendi.

## 2. Tarama

### 2.1 Hedefli taramalar

L01–L27 bu taramalardan geldi. Dönen kayıt sayısı tutulmadı; yalnız tam metni okunan ve dahil edilen sayılar kayıtlı.

| No | Tarih | Kaynak | Eksen | Sorgu | Tam metin | Dahil | Dahil edilen |
|---|---|---|---|---|---|---|---|
| K01 | 2026-10-08 | Google Scholar / arXiv | A | surgical instrument segmentation deep learning survey EndoVis | 3 | 3 | L01, L02, L03 |
| K02 | 2026-10-08 | arXiv | F | SurgicalSAM SAM2 surgical instrument segmentation zero-shot | 3 | 3 | L10, L11, L12 |
| K03 | 2026-10-08 | Google Scholar / PubMed | D | video-based surgical skill assessment path length economy of motion instrument tracking | 2 | 2 | L04, L05 |
| K04 | 2026-10-08 | Google Scholar / PubMed | C | da Vinci simulator objective performance metrics instrument collisions bimanual dexterity | 2 | 0 | — (kuyruğa alındı) |
| K05 | 2026-10-08 | arXiv / GitHub | E | SurRoL dVRK simulation platform surgical robot learning open source | 1 | 1 | SurRoL (Veri Setleri) |
| K06 | 2026-10-08 | arXiv | E | SAR-RARP50 dataset instrument segmentation kinematics JIGSAWS skill assessment | 2 | 2 | SAR-RARP50, JIGSAWS |
| K07 | 2026-10-08 | PubMed | C | bimanual asymmetry dominant non-dominant hand usage robotic surgery skill metric | 2 | 0 | — (tanım kaynağı) |
| K08 | 2026-10-16 | Google Scholar + kurum arşivi | D | O'Driscoll Hisey object detection skill assessment central venous catheterization Perk Lab | 1 | 1 | L05 |
| K09 | 2026-10-20 | arXiv | B | TraSeTR track-to-segment transformer contrastive query instance-level instrument segmentation | 2 | 2 | L17, L18 |
| K10 | 2026-10-20 | arXiv | B | ISINet instance-based approach surgical instrument segmentation MICCAI 2020 | 1 | 1 | L16 |
| K11 | 2026-10-20 | arXiv / bioRxiv | A | Shvets automatic instrument segmentation robot-assisted surgery TernausNet LinkNet 2018 | 1 | 1 | L15 |
| K12 | 2026-10-20 | PMC / CVF | B | Kurmann mask then classify multi-instance segmentation surgical instruments IJCARS | 2 | 0 | — (kuyruğa alındı) |
| K13 | 2026-10-20 | arXiv | A | MF-TAPNet motion flow temporal prior surgical instrument segmentation MICCAI 2019 | 2 | 1 | L19 |
| K14 | 2026-10-20 | PMC / UCL Discovery | A | Du articulated multi-instrument 2D pose estimation fully convolutional networks TMI | 1 | 0 | — (kuyruğa alındı) |
| K15 | 2026-10-20 | arXiv | F | SurgSAM-2 real-time segment anything efficient frame pruning surgical video | 1 | 1 | L13 |
| K16 | 2026-10-20 | arXiv | F | SAM 2 in Robotic Surgery empirical evaluation robustness generalization | 2 | 2 | L11, L14 |
| K17 | 2026-10-20 | IEEE DataPort / GitHub | E | Heredia Perez levels of realism synthetic images segmentation robotic instruments head phantom | 1 | 1 | L09 |
| S01 | 2026-10-08 → 10-20 | Atıf takibi (L01, L02, L03 kaynakçaları) | S | Geriye doğru atıf takibi (backward snowballing) | 6 | 3 | L06, L07, L08 |
| K18 | 2026-12-01 | Web araması | D | forward-backward error automatic detection of tracking failures Kalal | 1 | 1 | L27 |
| K19 | 2026-12-25 | Web araması | D | orthogonal cameras / tooltip tracking / hand tracking, path length validation | 2 | 2 | L32, L33 |

L20, L22, L23 ve L25 etiketsiz değerlendirme konusundaki aramalardan ve okuma kuyruğundan geldi; bu aramalar günlüğe ayrı satır olarak girilmedi.

### 2.2 Sistematik sorgular (17 Aralık 2026)

Her eksen için bir sorgu üç veri tabanında çalıştırıldı (F01–F18). Filtre: 2015–2026, İngilizce; eksen F için 2023–2026. Eksen F'nin ilk PubMed sorgusu 1.722 kayıt döndürdüğü için daraltıldı.

| Eksen | Sorgu | IEEE Xplore | Scopus | PubMed |
|---|---|---|---|---|
| A | ("surgical instrument segmentation" OR "surgical tool segmentation" OR "instrument segmentation") AND ("robotic surgery" OR "robot-assisted" OR "minimally invasive" OR "da Vinci") AND ("deep learning" OR "neural network*" OR convolutional OR transformer) | 63 | 132 | 32 |
| B | ("instance segmentation" OR "instance-level" OR "multi-instance" OR "instrument tracking" OR "re-identification") AND ("surgical instrument" OR "surgical tool") AND ("robotic surgery" OR "minimally invasive" OR "da Vinci") | 30 | 107 | 18 |
| C | ("objective performance indicator*" OR "automated performance metric*" OR "economy of motion" OR "path length" OR "bimanual dexterity" OR "instrument collision*") AND ("robotic surgery" OR "da Vinci" OR "surgical skill") | 24 | 277 | 171 |
| D | ("video-based" OR "vision-based" OR "image-based") AND ("skill assessment" OR "performance metric*" OR "motion analysis") AND ("surgical" OR "robotic surgery" OR laparoscop*) AND (validation OR "ground truth" OR correlation) | 9 | 63 | 53 |
| E | ("surgical simulation" OR "virtual reality simulator" OR "dry-lab" OR dVRK OR "synthetic data" OR "sim-to-real") AND ("instrument segmentation" OR "ground truth" OR dataset) AND ("robotic surgery" OR "da Vinci") | 40 | 72 | 10 |
| F | ("Segment Anything" OR SAM OR SAM2 OR "foundation model") AND (surgical OR "instrument segmentation" OR "surgical video") | 139 | 502 | 120 |

Toplam 1.862 kayıt döndü. 609 yinelenen kayıt çıkınca 1.253 kayıt kaldı; 13'ü zaten matristeydi.

### 2.3 Eleme (25 Aralık 2026)

1.253 kaydın hepsine karar verildi. Kararları yazarın isteğiyle bir yapay zekâ aracı verdi; ikinci bir kişi kontrol etmedi. Önce başlıklar elendi, yakın görülen kayıtların özeti de okundu. Tam metin için kaydın şu üç ölçütten birini karşılaması arandı:

1. Videodan alet ya da el hareketi metriği üretiyor.
2. İki eli ayrı ele alıyor ya da simülatör veya dry-lab metriklerini kullanıyor.
3. SAM 2 ile ya da kimliği koruyarak cerrahi videoda takip yapıyor.

| Aşama | Kayıt |
|---|---|
| Yinelemesiz kayıt | 1.253 |
| Zaten matriste | 13 |
| Başlık ve özetle elenen | 1.194 |
| Tam metin adayı | 46 |
| – okunup matrise eklenen (L28–L31, L33) | 5 |
| – raporda atıf verilen, matriste satırı olmayan | 2 |
| – tam metni henüz okunmayan | 39 |

Adayların özgün değer iddiasına en yakın olanları kontrol edilirken yapılan web aramasında (K19) Oropesa 2013 (L32) bulundu. Bu çalışma 2015 öncesi olduğu için sistematik taramaya girmemişti.

## 3. Dahil etme ve dışlama

- Kaynak, eksenlerdeki sorulardan en az birine doğrudan katkı vermeli.
- Robotik ya da minimal invaziv cerrahi; yöntemi aktarılabiliyorsa cerrahi dışı alan da olabilir (L23, L27).
- Bir kaynak matrise yalnız tam metni okunduktan sonra girer. Adaylar "Okuma Kuyruğu" sayfasında bekler.
- Tam metnine erişilemeyen ya da okununca katkısı olmadığı görülen kaynaklar dışarıda kalır.

## 4. Veri çıkarma

Her kaynak matriste bir satırdır: künye, yöntem, veri seti ve türü, yer gerçeği kaynağı, çıkarılan metrikler, sağ-sol ayrımı, sayısal sonuçlar, katkı, sınırlılık ve projedeki kullanımı. Rapora yazılabilecek ifadeler "Atıf Bankası" sayfasındadır.

## 5. Sınırlılıklar

- Tam metin adaylarının 39'u henüz okunmadı. Raporun özgün değer değerlendirmesi okunan kaynaklarla sınırlıdır.
- Eleme kararlarını yapay zekâ aracı verdi ve kararların çoğu başlığa dayanıyor. Alakalı bir kayıt elenmiş olabilir.
- 2015 filtresi, derin öğrenme öncesi videodan ölçüm çalışmalarını dışarıda bırakıyor (örnek: L32).
- Tarama tek kişi tarafından yapıldı.

## 6. Durum

Matriste 33 kaynak (L01–L33) ve 63 atıf ifadesi var.
