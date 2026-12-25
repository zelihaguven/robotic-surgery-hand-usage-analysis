% g5_korelasyon.m : Metrikler arası Spearman korelasyonu (SimNow 2, Kavrama + Kamera Kontrolü)
%
% Veriler bu dosyanın içinde: matlab/veri/g5_rho.csv ve g5_n.csv.
% Çalıştır: MATLAB'da Run. Çıktı: g5_cikti/ klasöründe .fig (düzenlenebilir), .pdf ve .png.
clear; close all;
klasor = fileparts(mfilename('fullpath'));
if isempty(klasor), klasor = pwd; end
cikti = fullfile(klasor, 'g5_cikti');
if ~exist(cikti, 'dir'), mkdir(cikti); end

R = [ 1.0000  0.6344  0.4616  0.1813  0.0591
      0.6344  1.0000  0.4123 -0.0895 -0.0630
      0.4616  0.4123  1.0000  0.4233 -0.1826
      0.1813 -0.0895  0.4233  1.0000 -0.0445
      0.0591 -0.0630 -0.1826 -0.0445  1.0000];
N = [40 39 34 39 39; 39 39 34 39 39; 34 34 34 34 34; 39 39 34 39 39; 39 39 34 39 39];
metrik = {'Toplam süre (sn)', 'El kontrolcüsü clutch (adet)', 'Tüm aletler açısal yol (rad)', ...
          'Master çalışma alanı (mm)', 'Sol el hareket payı (%)'};
cm = [linspace(0.15, 1, 64)' linspace(0.35, 1, 64)' ones(64, 1); ...
      ones(64, 1) linspace(1, 0.35, 64)' linspace(1, 0.15, 64)'];

f = figure('Color', 'w', 'Position', [100 100 760 640]);
imagesc(R); colormap(gca, cm); caxis([-1 1]); axis square;
cb = colorbar;
cb.TickLabels = strrep(arrayfun(@(v) sprintf('%g', v), cb.Ticks, 'UniformOutput', false), '.', ',');
for i = 1:5
    for j = 1:5
        text(j, i, {strrep(sprintf('%.2f', R(i, j)), '.', ','), sprintf('n=%d', N(i, j))}, ...
             'HorizontalAlignment', 'center', 'FontSize', 11);
    end
end
set(gca, 'XTick', 1:5, 'XTickLabel', metrik, 'YTick', 1:5, 'YTickLabel', metrik, 'TickLength', [0 0], 'FontSize', 10);
xtickangle(35);
title({'Metrikler arası Spearman korelasyonu', '(değerler egzersiz içinde standartlaştırılmış)'});

yol = fullfile(cikti, 'g5_korelasyon');
savefig(f, [yol '.fig']);
exportgraphics(f, [yol '.pdf'], 'ContentType', 'vector');
exportgraphics(f, [yol '.png'], 'Resolution', 300);
fprintf('Kaydedildi: %s\n', cikti);
