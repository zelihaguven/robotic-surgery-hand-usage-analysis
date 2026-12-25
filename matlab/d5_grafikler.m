% d5_grafikler.m : dry lab'de video ile eldiven (Rokoko) karşılaştırması
%
% Girdi: veri/d5_p1086_adimlar.csv ve veri/d5_pencere30.csv (D5 notebook'unun çıktısı)
% Çalıştır: MATLAB'da Run. Çıktı: cikti/d5_eldiven (.fig, .pdf, .png). Toolbox gerekmez.

clear; close all;
klasor = fileparts(mfilename('fullpath'));
if isempty(klasor), klasor = pwd; end
S = readtable(fullfile(klasor, 'veri', 'd5_p1086_adimlar.csv'));
P = readtable(fullfile(klasor, 'veri', 'd5_pencere30.csv'));
cikti = fullfile(klasor, 'cikti');
if ~exist(cikti, 'dir'), mkdir(cikti); end

yesil = [0.20 0.60 0.20]; kirmizi = [0.80 0.15 0.15]; gri = [0.35 0.35 0.35];
hiz = @(v) movmean(v, 5) / mean(v);          % 1 saniyelik ortalama, kendi ortalamasına bölünmüş

f = figure('Color', 'w', 'Position', [100 100 1100 400]);
eller = {'sol', 'sag'}; adlar = {'Sol el', 'Sağ el'}; renk = [yesil; kirmizi];
for i = 1:2
    subplot(2, 3, (i - 1) * 3 + (1:2)); hold on; box on;
    plot(S.t_sn, hiz(S.(['eldiven_' eller{i}])), '-', 'Color', gri, 'LineWidth', 0.8);
    plot(S.t_sn, hiz(S.(['video_' eller{i}])), '-', 'Color', renk(i, :), 'LineWidth', 1.1);
    xlim([0 max(S.t_sn)]); ylabel('Göreli hız'); title([adlar{i} ' (p1086)']);
    legend({'eldiven', 'video'}, 'Location', 'northwest', 'Orientation', 'horizontal', 'Box', 'off');
    if i == 2, xlabel('Süre (sn)'); end
end
subplot(2, 3, [3 6]); hold on; box on; axis square;
kayitlar = unique(P.kayit); isaret = {'o', 's', '^', 'd'}; h = gobjects(1, numel(kayitlar));
for k = 1:numel(kayitlar)
    d = P(strcmp(P.kayit, kayitlar{k}), :);
    h(k) = plot(d.eldiven, d.video, isaret{k}, 'MarkerSize', 6, 'LineWidth', 1.2);
end
plot([10 80], [10 80], 'k--'); xlim([10 80]); ylim([10 80]);
xlabel('Eldiven: sol el payı (%)'); ylabel('Video: sol el payı (%)'); title('30 saniyelik pencereler');
legend(h, kayitlar, 'Location', 'northwest', 'Box', 'off');

ad = fullfile(cikti, 'd5_eldiven');
savefig(f, [ad '.fig']);
exportgraphics(f, [ad '.pdf'], 'ContentType', 'vector');
exportgraphics(f, [ad '.png'], 'Resolution', 200);
fprintf('Pencere sayısı %d, r = %.2f\n', height(P), corr2_basit(P.eldiven, P.video));

function r = corr2_basit(x, y)
c = corrcoef(x, y); r = c(1, 2);
end
