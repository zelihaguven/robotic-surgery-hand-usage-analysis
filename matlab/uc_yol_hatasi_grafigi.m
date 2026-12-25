%% Ara rapor, Bölüm 3.2 (Metrik Doğruluğu) için şekil:
%  Önerilen protokolde (çıkış K = 2) sekans ve el bazında uçtan yol uzunluğu hatası.
%
%  Kullanım: bu dosyayı MATLAB Online'a yükle, adının tam olarak
%  uc_yol_hatasi_grafigi.m olduğundan emin ol, Run'a bas.
%  Oluşan uc_yol_hatasi.pdf dosyasını gönder.
%
%  Veri kaynağı: cek_3.ipynb
%   - Bölüm 23.5, "sekans başına — çıkış K=2" satırları: sol uç PL %, sağ uç PL %
%   - Sekans 2: Other çakışma çıkarmalı değer (Bölüm 23.3, K=0). Sekans 2'de
%     K=0 ile çıkış K=2 aynı sonucu veriyor (23.5), çıkarma olmadan sol el %47,7.
%  Hata = (SAM 2 − temiz GT) / temiz GT × 100; pozitif = fazla tahmin.

clear; close all;

%% 1. Veri
sekans_no = 1:8;
sol = [ 3.22  5.84  1.16  4.68 15.58 -0.58  4.89 16.66];   % sol el, uç PL hatası (%)
sag = [ 0.35  1.75 -5.20  0.79  1.86 -3.74 10.62 -0.22];   % sağ el, uç PL hatası (%)

sekans = categorical(string(sekans_no));
sekans = reordercats(sekans, string(sekans_no));

%% 2. Çiz
fig = figure('Units', 'centimeters', 'Position', [2 2 14 6.5], 'Color', 'w');
b = bar(sekans, [sol' sag'], 'grouped', 'BarWidth', 0.8);
b(1).FaceColor = [0.00 0.45 0.70];   % sol el: koyu mavi
b(2).FaceColor = [0.84 0.37 0.00];   % sağ el: turuncu
b(1).EdgeColor = 'none';
b(2).EdgeColor = 'none';

hold on
yline(0, '-', 'Color', [0.2 0.2 0.2], 'LineWidth', 0.6, 'HandleVisibility', 'off');
yline( 5, '--', 'Color', [0.45 0.45 0.45], 'LineWidth', 0.8, 'HandleVisibility', 'off');
yline(-5, '--', 'Color', [0.45 0.45 0.45], 'LineWidth', 0.8, 'HandleVisibility', 'off');
hold off

ax = gca;
ax.FontName = 'Times New Roman';
ax.FontSize = 9;
ax.Box = 'off';
ax.YGrid = 'on';
ax.GridAlpha = 0.15;
ax.TickDir = 'out';
ylim([-10 20]);

xlabel('Sekans');
ylabel('Uçtan yol uzunluğu hatası (%)');
legend({'Sol el', 'Sağ el'}, 'Location', 'northwest', 'Box', 'off');

%% 3. Kaydet
exportgraphics(fig, 'uc_yol_hatasi.pdf', 'ContentType', 'vector');
exportgraphics(fig, 'uc_yol_hatasi.png', 'Resolution', 300);
disp('Kaydedildi: uc_yol_hatasi.pdf ve uc_yol_hatasi.png');
