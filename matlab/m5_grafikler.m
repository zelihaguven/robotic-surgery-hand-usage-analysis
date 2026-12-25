% m5_grafikler.m : M5 pilot doğrulama grafikleri (SimNow 2, Kavrama Repositioning)
%
% Veriler bu dosyanın içinde: Kaggle m5_pilot_dogrulama_v2 çıktısı (19 Aralık 2026,
% girdisi M4 v2). Başka dosya ya da klasör gerekmez, toolbox gerekmez.
% Çalıştır: MATLAB'da Run. Çıktı: bu dosyanın yanındaki m5_grafikler_cikti/ klasörüne
% her grafik için .fig (düzenlenebilir), .pdf ve .png.
%
% Grafikler:
%   m5_1_yol          Videodan tahmin edilen yol ile SimNow yolu (uç ve çene merkezi)
%   m5_2_bland_altman Yol için Bland–Altman (uç ve çene merkezi)
%   m5_3_kullanim     Sol el payı: video ve iki SimNow referansı
%   m5_4_aktif_sure   Videodan aktif süre ile SimNow alet süresi (betimsel)

clear; close all;
klasor = fileparts(mfilename('fullpath'));
if isempty(klasor), klasor = pwd; end
cikti = fullfile(klasor, 'm5_grafikler_cikti');
if ~exist(cikti, 'dir'), mkdir(cikti); end

% ---------------- Veriler ----------------
% yol: katılımcı, el (1 sol, 2 sağ), nokta (1 uç, 2 çene), video (gw), tahmin (m), SimNow (m), baz tahmin (m)
yol = [
    1036 1 1 14.085 4.47744 4.5 1.825
    1036 2 1 13.262 4.21582 4   1.825
    1042 1 1 6.264  1.94487 2.1 2.925
    1042 2 1 6.317  1.96133 2   2.925
    1084 1 1 5.222  1.63796 1.6 3.15
    1084 2 1 5.224  1.63859 1.6 3.15
    1036 1 2 13.859 4.47325 4.5 1.825
    1036 2 2 12.19  3.93455 4   1.825
    1042 1 2 6.186  2.00332 2.1 2.925
    1042 2 2 6.144  1.98972 2   2.925
    1084 1 2 5.329  1.74448 1.6 3.15
    1084 2 2 5.021  1.64366 1.6 3.15];
% kul: katılımcı, video uç (%), video çene (%), SimNow sol kontrolcü (%), Cadiere yol payı (%)
kul = [
    1036 51.5 53.2 53.3 52.9
    1042 49.8 50.2 51.8 51.2
    1084 50.0 51.5 50.9 50.0];
% sure: katılımcı, el, SimNow alet süresi (sn), video aktif süre (sn) eşik 0,01 / 0,02 / 0,05
sure = [
    1036 1 198 174.8 144.6 91.8
    1036 2 174 155.4 127.6 78.2
    1042 1 78  58.2  48.4  34.2
    1042 2 72  54.6  44.0  32.8
    1084 1 84  82.2  66.2  36.6
    1084 2 90  81.8  65.6  37.0];
esik = [0.01 0.02 0.05];

renk  = [0.20 0.60 0.20; 0.80 0.15 0.15];   % sol yeşil, sağ kırmızı
elAd  = {'sol el', 'sağ el'};
nokAd = {'uç', 'çene merkezi'};
set(0, 'DefaultAxesFontSize', 10);

% ---------------- 1. Yol: tahmin ve SimNow ----------------
f = figure('Color', 'w', 'Position', [100 100 900 400]);
for n = 1:2
    subplot(1, 2, n); hold on; box on;
    d = yol(yol(:,3) == n, :);
    ust = ceil(max([d(:,5); d(:,6)]) * 1.15);
    plot([0 ust], [0 ust], 'k--', 'LineWidth', 0.8);
    h = zeros(1, 2);
    for e = 1:2
        s = d(d(:,2) == e, :);
        h(e) = plot(s(:,6), s(:,5), 'o', 'MarkerSize', 7, ...
                    'MarkerFaceColor', renk(e,:), 'MarkerEdgeColor', 'k');
    end
    for k = unique(d(:,1))'                       % etiket: katılımcı başına bir kez, iki elin ortası
        s = d(d(:,1) == k, :);
        text(mean(s(:,6)) + 0.04*ust, mean(s(:,5)), sprintf('p%d', k), 'FontSize', 9);
    end
    axis([0 ust 0 ust]); axis square;
    xlabel('SimNow yol (m)'); ylabel('Videodan tahmin (m)');
    title(sprintf('Yol, %s', nokAd{n}));
    legend(h, elAd, 'Location', 'northwest');
end
kaydet(f, cikti, 'm5_1_yol');

% ---------------- 2. Bland–Altman: yol ----------------
f = figure('Color', 'w', 'Position', [100 100 900 380]);
for n = 1:2
    subplot(1, 2, n); hold on; box on;
    d = yol(yol(:,3) == n, :);
    ort = (d(:,5) + d(:,6)) / 2;  fark = d(:,5) - d(:,6);
    b = mean(fark);  s = std(fark);  alt = b - 1.96*s;  ust = b + 1.96*s;
    x = [0 ceil(max(ort)) + 0.5];
    plot(x, [0 0], '-', 'Color', [0.6 0.6 0.6]);
    plot(x, [b b], 'k-', 'LineWidth', 1);
    plot(x, [alt alt], 'k--', x, [ust ust], 'k--');
    for e = 1:2
        k = d(:,2) == e;
        plot(ort(k), fark(k), 'o', 'MarkerSize', 7, 'MarkerFaceColor', renk(e,:), 'MarkerEdgeColor', 'k');
    end
    y = max(abs([alt ust])) * 1.6;
    axis([x -y y]);
    text(x(2), b,   [' ort. ' virgul(b)],   'HorizontalAlignment', 'right', 'VerticalAlignment', 'bottom', 'FontSize', 9);
    text(x(2), ust, ['+1,96 SS ' virgul(ust)], 'HorizontalAlignment', 'right', 'VerticalAlignment', 'bottom', 'FontSize', 9);
    text(x(2), alt, ['−1,96 SS ' virgul(alt)], 'HorizontalAlignment', 'right', 'VerticalAlignment', 'top', 'FontSize', 9);
    yt = get(gca, 'YTick');                         % ondalık ayırıcı virgül
    set(gca, 'YTickLabel', strrep(arrayfun(@(v) sprintf('%g', v), yt, 'UniformOutput', false), '.', ','));
    xlabel('Ortalama (m)'); ylabel('Tahmin − SimNow (m)');
    title(sprintf('Bland–Altman, yol (%s)', nokAd{n}));
end
kaydet(f, cikti, 'm5_2_bland_altman');

% ---------------- 3. Kullanım oranı ----------------
f = figure('Color', 'w', 'Position', [100 100 560 400]);
hold on; box on;
x = 1:size(kul, 1);  kay = [-0.15 -0.05 0.05 0.15];
isaret = {'s', 'd', 'o', '^'};
ad = {'SimNow sol kontrolcü', 'SimNow Cadiere yol payı', 'video, uç', 'video, çene merkezi'};
sut = [4 5 2 3];
rk = [0.3 0.3 0.3; 0.55 0.55 0.55; 0.10 0.35 0.75; 0.95 0.55 0.10];
h = zeros(1, 4);
for j = 1:4
    h(j) = plot(x + kay(j), kul(:, sut(j)), isaret{j}, 'MarkerSize', 8, ...
                'MarkerFaceColor', rk(j,:), 'MarkerEdgeColor', 'k');
end
plot([0.5 numel(x) + 0.5], [50 50], 'r--', 'LineWidth', 0.8);
set(gca, 'XTick', x, 'XTickLabel', arrayfun(@(k) sprintf('p%d', k), kul(:,1), 'UniformOutput', false));
xlim([0.5 numel(x) + 0.5]);
ylim([floor(min(min(kul(:,2:5)))) - 1, ceil(max(max(kul(:,2:5)))) + 1]);
ylabel('Sol el payı (%)'); title('Kullanım oranı (kesikli: %50)');
legend(h, ad, 'Location', 'northeast', 'FontSize', 8);
kaydet(f, cikti, 'm5_3_kullanim');

% ---------------- 4. Aktif süre (betimsel) ----------------
f = figure('Color', 'w', 'Position', [100 100 560 420]);
hold on; box on;
ust = ceil(max(max(sure(:, 3:6))) * 1.1 / 50) * 50;
plot([0 ust], [0 ust], 'k--', 'LineWidth', 0.8);
isaret = {'^', 'o', 'v'};
h = zeros(1, numel(esik));
for j = 1:numel(esik)
    for e = 1:2
        s = sure(sure(:,2) == e, :);
        hh = plot(s(:,3), s(:,3 + j), isaret{j}, 'MarkerSize', 7, ...
                  'MarkerFaceColor', renk(e,:), 'MarkerEdgeColor', 'k');
        if e == 1, h(j) = hh; end
    end
end
axis([0 ust 0 ust]); axis square;
xlabel('SimNow alet süresi (sn)'); ylabel('Videodan aktif süre (sn)');
title('Aktif süre (betimsel)');
legend(h, arrayfun(@(e) ['eşik ' virgul(e)], esik, 'UniformOutput', false), 'Location', 'northwest');
text(0.03*ust, 0.62*ust, {'yeşil: sol el', 'kırmızı: sağ el'}, 'FontSize', 8);
kaydet(f, cikti, 'm5_4_aktif_sure');

fprintf('Grafikler kaydedildi: %s\n', cikti);

% ---------------- Yardımcı fonksiyonlar ----------------
function s = virgul(v)
% Sayıyı iki ondalıkla, ondalık ayırıcı virgül olarak yazar.
if abs(v) < 0.005, v = 0; end                 % -0,00 yazmasın
s = strrep(sprintf('%.2f', v), '.', ',');
end

function kaydet(f, klasor, ad)
% .fig (düzenlenebilir), .pdf ve .png olarak kaydeder.
yol = fullfile(klasor, ad);
if exist('savefig', 'file') || exist('savefig', 'builtin')
    savefig(f, [yol '.fig']);
end
if exist('exportgraphics', 'file') || exist('exportgraphics', 'builtin')
    exportgraphics(f, [yol '.pdf'], 'ContentType', 'vector');
    exportgraphics(f, [yol '.png'], 'Resolution', 200);
else
    print(f, [yol '.pdf'], '-dpdf', '-bestfit');
    print(f, [yol '.png'], '-dpng', '-r150');
end
end
