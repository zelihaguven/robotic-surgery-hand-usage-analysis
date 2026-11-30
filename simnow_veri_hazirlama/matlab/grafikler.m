%% SimNow 2 veri analizi grafikleri
% grafik_verileri.py'nin ürettiği matlab/veri/ dosyalarını okur ve grafikleri
% matlab/grafikler/ altına .fig (düzenlenebilir), .pdf (vektör) ve .png (300 dpi) olarak yazar.
% Temel MATLAB (R2020a ve sonrası) yeterli, toolbox gerekmez.
clear; close all;

kok = fileparts(mfilename('fullpath'));
veri = fullfile(kok, 'veri');
cikti = fullfile(kok, 'grafikler');
if ~exist(cikti, 'dir'), mkdir(cikti); end
oku = @(ad) readmatrix(fullfile(veri, ad), 'FileType', 'text', 'NumHeaderLines', 0);
etiket = @(ad) strsplit(strtrim(fileread(fullfile(veri, ad))), char(10));
sekiller = {}; adlar = {};

%% G1 - Veri kapsamı: hangi katılımcının hangi egzersiz için skor raporu var
K = oku('g1_kapsam.csv');            % 0 rapor yok, 1 geçti/tamamlandı, 2 geçemedi
satir = etiket('g1_satir.txt');
sutun = etiket('g1_sutun.txt');
renk = [0.93 0.93 0.93; 0.30 0.60 0.85; 0.90 0.45 0.35];

f = figure('Color', 'w', 'Position', [100 100 1000 480]);
imagesc(K); colormap(gca, renk); caxis([-0.5 2.5]); hold on;
for x = 0.5:1:numel(sutun) + 0.5, plot([x x], [0.5 numel(satir) + 0.5], 'w-', 'LineWidth', 2); end
for y = 0.5:1:numel(satir) + 0.5, plot([0.5 numel(sutun) + 0.5], [y y], 'w-', 'LineWidth', 2); end
h = zeros(1, 3);
for i = 1:3
    h(i) = plot(NaN, NaN, 's', 'MarkerSize', 10, 'MarkerFaceColor', renk(i, :), 'MarkerEdgeColor', 'none');
end
legend(h, {'Rapor yok', 'Geçti / tamamlandı', 'Geçemedi'}, 'Location', 'eastoutside');
set(gca, 'XTick', 1:numel(sutun), 'XTickLabel', sutun, 'YTick', 1:numel(satir), ...
    'YTickLabel', satir, 'TickLength', [0 0]);
xtickangle(40);
ylabel('Katılımcı');
title('Skor raporu okunan katılımcı - egzersiz çiftleri');
sekiller{end + 1} = f; adlar{end + 1} = 'g1_veri_kapsami';

%% G2, G3 - Modül bazında egzersiz metrikleri (Kavrama, Kamera Kontrolü)
D = oku('g23_modul.csv');            % sütunlar: modül, egzersiz sırası, katılımcı no, metrikler
metrik = etiket('g23_metrik.txt');
egzersiz = etiket('g23_egzersiz.txt');
modul = etiket('g23_modul.txt');
gri = [0.62 0.62 0.62];

for m = 1:numel(modul)
    Dm = D(D(:, 1) == m, :);
    ex = strsplit(egzersiz{m}, ';');
    kat = unique(Dm(:, 3))';
    f = figure('Color', 'w', 'Position', [100 100 1150 680]);
    for k = 1:numel(metrik)
        subplot(2, 3, k); hold on;
        y = Dm(:, 3 + k);
        for p = kat
            s = find(Dm(:, 3) == p & ~isnan(y));
            [xs, o] = sort(Dm(s, 2));
            plot(xs, y(s(o)), '-o', 'Color', gri, 'MarkerFaceColor', gri, 'MarkerSize', 4);
        end
        n = zeros(1, numel(ex)); med = nan(1, numel(ex));
        for e = 1:numel(ex)
            ye = y(Dm(:, 2) == e & ~isnan(y));
            n(e) = numel(ye);
            if n(e) > 0, med(e) = median(ye); end
        end
        plot(1:numel(ex), med, 'k-s', 'LineWidth', 2, 'MarkerFaceColor', 'k', 'MarkerSize', 6);
        if ~isempty(strfind(metrik{k}, '%'))
            plot([0.5 numel(ex) + 0.5], [50 50], 'r--', 'LineWidth', 1);
        end
        xt = cell(1, numel(ex));
        for e = 1:numel(ex), xt{e} = sprintf('%s (n=%d)', ex{e}, n(e)); end
        set(gca, 'XTick', 1:numel(ex), 'XTickLabel', xt);
        xlim([0.5 numel(ex) + 0.5]); xtickangle(30);
        title(metrik{k}); grid on; box on;
    end
    subplot(2, 3, 6); axis off;
    text(0, 0.7, {'Gri: tek katılımcı (aynı kişi çizgiyle bağlı)', ...
        'Siyah: egzersiz medyanı', 'Kırmızı kesikli: %50 (eşit el kullanımı)', ...
        'n: değeri okunabilen rapor sayısı'}, 'FontSize', 10, 'VerticalAlignment', 'top');
    sgtitle(sprintf('%s modülü: egzersiz bazında SimNow metrikleri', modul{m}));
    sekiller{end + 1} = f; adlar{end + 1} = sprintf('g%d_modul_%d', m + 1, m);
end

%% G4 - Rapor tipine göre puan dağılımı (tavan etkisi)
P = oku('g4_puan.csv');              % sütunlar: rapor tipi (1 Safety, 2 Efficiency), puan
tipad = {'Safety', 'Efficiency'};
f = figure('Color', 'w', 'Position', [100 100 560 460]); hold on;
xt = cell(1, 2);
for t = 1:2
    v = P(P(:, 1) == t, 2);
    for u = unique(v)'
        k = sum(v == u);
        aralik = min(0.07, 0.7 / k);
        x = t + ((1:k) - (k + 1) / 2) * aralik;
        plot(x, repmat(u, 1, k), 'o', 'MarkerSize', 6, 'MarkerFaceColor', renk(t + 1, :), ...
            'MarkerEdgeColor', 'k');
    end
    xt{t} = sprintf('%s tipi rapor (n=%d)', tipad{t}, numel(v));
end
set(gca, 'XTick', 1:2, 'XTickLabel', xt); xlim([0.4 2.6]); ylim([-5 105]);
ylabel('SimNow puanı'); grid on; box on;
title('Rapor tipine göre SimNow puanları');
sekiller{end + 1} = f; adlar{end + 1} = 'g4_puan_dagilimi';

%% G5 - Metrikler arası Spearman korelasyonu
R = oku('g5_rho.csv');
N = oku('g5_n.csv');
cm = [linspace(0.15, 1, 64)' linspace(0.35, 1, 64)' ones(64, 1); ...
      ones(64, 1) linspace(1, 0.35, 64)' linspace(1, 0.15, 64)'];
f = figure('Color', 'w', 'Position', [100 100 760 640]);
imagesc(R); colormap(gca, cm); caxis([-1 1]); colorbar; axis square;
for i = 1:size(R, 1)
    for j = 1:size(R, 2)
        text(j, i, {sprintf('%.2f', R(i, j)), sprintf('n=%d', N(i, j))}, ...
            'HorizontalAlignment', 'center', 'FontSize', 9);
    end
end
set(gca, 'XTick', 1:numel(metrik), 'XTickLabel', metrik, 'YTick', 1:numel(metrik), ...
    'YTickLabel', metrik, 'TickLength', [0 0]);
xtickangle(35);
title({'Metrikler arası Spearman korelasyonu', ...
    '(Kavrama + Kamera Kontrolü, değerler egzersiz içinde z-puanlanmış)'});
sekiller{end + 1} = f; adlar{end + 1} = 'g5_korelasyon';

%% Kaydet
for i = 1:numel(sekiller)
    yol = fullfile(cikti, adlar{i});
    savefig(sekiller{i}, [yol '.fig']);
    exportgraphics(sekiller{i}, [yol '.pdf'], 'ContentType', 'vector');
    exportgraphics(sekiller{i}, [yol '.png'], 'Resolution', 300);
end
fprintf('%d grafik kaydedildi: %s\n', numel(sekiller), cikti);
