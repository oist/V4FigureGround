function myTSKCCA2_all_show
% Display myTSKCCA2.m output (cell features + 2D-hist kernels).

names = {'allori', 'allcrv'}
names = {'allori'}
fig7_components = 1:1; % canonical components for Fig7 Euclidean distance
fig8_components = 1:6; % canonical components for Fig8 feature contribution


for i =1:size(names, 2)

        filename =['/Users/yukako/V4_patch/Paper/KCCA11/lat5_',names{1, i},'.mat'];
        permfilename = ['/Users/yukako/V4_patch/Paper/KCCA11/results_perm/lat5_perm_',names{1, i},'.mat'];
        permfilename = '';
        outputfilename=['/Users/yukako/V4_patch/Paper/',names{1,i}] ;
       
        R=LoadShapeData(filename, permfilename);
        %{
        ShowFig1(R, outputfilename);
        
        ShowFig2(R, outputfilename);
        ShowFig3(R, outputfilename);
        ShowFig4(R, outputfilename);
        ShowFig5(R, outputfilename);
        ShowFig6(R, outputfilename);
        ShowFig7(R, outputfilename, fig7_components); % Euclidean mirror distance, selected components, per run
        ShowFig8(R, outputfilename, fig8_components); % per-component feature kernel contribution
        ShowFig10(R, outputfilename); % kernel weight (feature and latent) per run
        ShowFig11(R, outputfilename); % per-feature mirror distance before CCA
        ShowFig12(R, outputfilename); % per-latent mirror distance before CCA
     
        ShowFig13(R, outputfilename); % pixel base stimulus difference of each feature
        %}
  
        %ShowFig14(R, outputfilename); % per-latent pix distance before CCA ( pix distance base で２グループに分けた時のCCA まえのlatent）
        % これは　pixel  ditance におうじて　distance が変わっていることをしめしてしまっている。

        ShowFig15(R, outputfilename); % low lkn: pixel dist, mirror vs bw-reversed mirror
        
      
end

end


function Out = ShapeData(R, P)


num_compo = size(R.CC,1);
num_name = R.num_name;
num_f_features = size(R.KWf, 1);
num_n_features = size(R.KWn, 1);
num_tstamp = R.num_tstamp;
num_lat = R.num_lat;
if isfield(R, 'num_cmb')
    num_cmb = R.num_cmb;
else
    num_cmb = size(R.KWf, 4);
end
if num_cmb < 1
    num_cmb = 1;
end

% remove duplicated components
Flg = ones([num_compo, num_tstamp, num_name, num_cmb]);
for c  =1:num_cmb
for m  =1:num_name
    for k = 1:num_tstamp
       
        for i = 1:num_compo
            for j = i+1:num_compo
                if (R.CC(i,k, m, c)+R.CC(j,k,  m, c))<0.000001
                    if(all(abs(R.COEFn(:, i, k, m, c))-abs(R.COEFn(:, j, k, m, c))<0.00001))
                        if(all(abs(R.COEFf(:, i,k, m, c))-abs(R.COEFf(:, j,k, m, c))<0.00001))
                            Flg(j,k,  m, c)=0;
                            
                        end
                    end
    
                end
            end
        end
    end
end
end

num_selected = num_compo;
for c = 1:num_cmb
for i = 1:num_name
    for j = 1:num_tstamp
        ind = find(Flg(:,j,  i, c));
        num_selected=min([num_selected, size(ind, 1)]);
    end
end
end
for c = 1:num_cmb
for i = 1:num_name
    for j=1:num_tstamp
        ind = find(Flg(:,j,  i, c));
        Out.R.CC(:, j,i, c)=R.CC(ind(1:num_selected),j, i, c);
        Out.R.COEFf(:, :, j,i, c)=R.COEFf(:, ind(1:num_selected), j,i, c);
        Out.R.COEFn(:, :, j,i, c)=R.COEFn(:, ind(1:num_selected), j,i, c);
        Out.R.Tf(:, :, j,i, c)=R.Tf(:, ind(1:num_selected), j,i, c);
        Out.R.Tn(:, :,j, i, c)=R.Tn(:, ind(1:num_selected), j,i, c);
    end
end
end
Out.R.KWf=R.KWf;
Out.R.KWn=R.KWn;
Out.R.M=R.M;
Out.P=P.TSKCCA;
Out.R.num_compo = size(Out.R.CC, 1);
Out.R.num_name = double(num_name);
Out.R.num_f_features = double(num_f_features);
Out.R.num_n_features = double(num_n_features);
Out.R.num_compo = double(num_selected);
Out.R.num_name = double(R.num_name);
Out.R.num_lat = double(R.num_lat);
Out.R.num_cmb = double(num_cmb);
Out.num_tstamp = double(R.num_tstamp);
Out.x = double(R.x);
Out.feature_types = normalize_feature_types(R.feature_types);
if isfield(R, 'features')
    Out.features = R.features;
end
if isfield(R, 'ori_deg')
    Out.ori_deg = R.ori_deg;
end
   


end

function OUT = LoadShapeData(filename, permfilename)

if nargin < 2
    permfilename = '';
end

Tp = load(filename);


Out = ShapeData(Tp.R, Tp.P);


Info ={};
Info.m_ind_low = double(Tp.MirrInfo.m_ind_low+1);
Info.m_ind_high = double(Tp.MirrInfo.m_ind_high+1);
Info.m_ind_all = double(Tp.MirrInfo.m_ind_all+1);
Info.c_ind_low = double(Tp.MirrInfo.c_ind_low+1);
Info.c_ind_high = double(Tp.MirrInfo.c_ind_high+1);
Info.c_ind_all = double(Tp.MirrInfo.c_ind_all+1);


OUT.out = Out;
OUT.mirrinfo = Info;
OUT.pixinfo = load_pixinfo_for_show(Tp);
OUT.features = load_features_for_show(Tp, Out.feature_types);
if isfield(Tp, 'P')
    OUT.P = Tp.P;
else
    OUT.P = struct();
end
OUT.Mus = load_mus_for_show(Tp);
OUT.pCC = [];
if ~isempty(permfilename)
    if exist(permfilename, 'file')
        OUT.pCC = collect_perm_cc(permfilename);
    else
        warning('LoadShapeData: perm file not found: %s', permfilename);
    end
end


end


function ShowFig1(OUT, outfname)

R=OUT.out;

num_compo = R.R.num_compo;
num_name = R.R.num_name;
num_cmb = get_num_cmb(R);
has_perm = isfield(OUT, 'pCC') && ~isempty(OUT.pCC);
xsec = R.x(:)';

%%%%%%%%%%
% Fig1: CC
%%%%%%%%%%
num_show = min(25, num_compo);
if has_perm
    num_show = min(num_show, size(OUT.pCC, 2));
end
cols = 1;
rows = 1;

for c=1:num_cmb
fig=figure(Position=[328 792 577 527]);


ct=1;
for i=1:num_show
    subplot(rows,cols,ct);
    hold on;
    hperm = [];
    if has_perm
        ncmb_p = size(OUT.pCC, 5);
        cuse = min(c, max(ncmb_p, 1));
        Xp = perm_abscc_sessmean(OUT.pCC, i, cuse);
        nt = size(Xp, 2);
        x = time_axis_sec(xsec, nt);
        mu = mean(Xp, 1);
        sd = std(Xp, 0, 1);
        fill([x, fliplr(x)], [mu + sd, fliplr(mu - sd)], [0.7 0.7 0.7], ...
            'FaceAlpha', 0.35, 'EdgeColor', 'none');
        hperm = plot(x, mu, 'Color', [0.4 0.4 0.4], 'LineWidth', 1.5);
    end
    hobs = [];
    for m =1:num_name
        yobs = abs(squeeze(R.R.CC(i, :, m, c)));
        yobs = yobs(:)';
        xobs = time_axis_sec(xsec, numel(yobs));
        hobs = plot(xobs, yobs, color ='blue');
    end
    if has_perm && ~isempty(hperm) && ~isempty(hobs)
        legend([hobs, hperm], {'observed', 'perm mean\pmSD'}, 'Location', 'best');
    end
    title(['CC (compo:', num2str(i-1), ', cmb:', num2str(c), ')']);
    ylim([0, 1]);
    xlabel('time(sec)');
    ct=ct+1;
end


saveas(fig, [outfname, cmb_suffix(c, num_cmb), '_Fig1.png']);
exportgraphics(fig, [outfname, cmb_suffix(c, num_cmb), '_Fig1.pdf'], 'ContentType', 'vector');
clf;

%%%%%%%%%%
% Fig1: Fisher z of |CC|
%%%%%%%%%%
fig=figure(Position=[328 792 577 527]);
ct=1;
for i=1:num_show
    subplot(rows,cols,ct);
    hold on;
    hperm = [];
    if has_perm
        ncmb_p = size(OUT.pCC, 5);
        cuse = min(c, max(ncmb_p, 1));
        Zp = perm_fisherz_sessmean(OUT.pCC, i, cuse);
        nt = size(Zp, 2);
        x = time_axis_sec(xsec, nt);
        mu = mean(Zp, 1);
        sd = std(Zp, 0, 1);
        fill([x, fliplr(x)], [mu + sd, fliplr(mu - sd)], [0.7 0.7 0.7], ...
            'FaceAlpha', 0.35, 'EdgeColor', 'none');
        hperm = plot(x, mu, 'Color', [0.4 0.4 0.4], 'LineWidth', 1.5);
    end
    hobs = [];
    for m =1:num_name
        yobs = fisher_z_cc(abs(squeeze(R.R.CC(i, :, m, c))));
        yobs = yobs(:)';
        xobs = time_axis_sec(xsec, numel(yobs));
        hobs = plot(xobs, yobs, color ='blue');
    end
    if has_perm && ~isempty(hperm) && ~isempty(hobs)
        legend([hobs, hperm], {'observed', 'perm mean\pmSD'}, 'Location', 'best');
    end
    title(['Fisher z |CC| (compo:', num2str(i-1), ', cmb:', num2str(c), ')']);
    ylabel('atanh(|CC|)');
    xlabel('time(sec)');
    ct=ct+1;
end
saveas(fig, [outfname, cmb_suffix(c, num_cmb), '_Fig1_fisherz.png']);
exportgraphics(fig, [outfname, cmb_suffix(c, num_cmb), '_Fig1_fisherz.pdf'], 'ContentType', 'vector');
clf;

%%%%%%%%%%
% Fig1: Fisher z |CC| minus perm baseline
%%%%%%%%%%
if has_perm
fig=figure(Position=[328 792 577 527]);
ct=1;
for i=1:num_show
    subplot(rows,cols,ct);
    hold on;
    ncmb_p = size(OUT.pCC, 5);
    cuse = min(c, max(ncmb_p, 1));
    Zp = perm_fisherz_sessmean(OUT.pCC, i, cuse);
    zbase = mean(Zp, 1);
    nt = numel(zbase);
    x = time_axis_sec(xsec, nt);
    d = zeros(num_name, nt);
    for m =1:num_name
        zobs = fisher_z_cc(abs(squeeze(R.R.CC(i, :, m, c))));
        zobs = zobs(:)';
        nuse = min(nt, numel(zobs));
        d(m, 1:nuse) = zobs(1:nuse) - zbase(1:nuse);
    end
    mu = mean(d, 1);
    se = std(d, 0, 1) ./ sqrt(num_name);
    fill([x, fliplr(x)], [mu + se, fliplr(mu - se)], 'yellow', ...
        'FaceAlpha', 0.4, 'EdgeColor', 'none');
    %hobs = [];
    %for m =1:num_name
    %    hobs = plot(x, d(m, :), 'Color', 'blue');
    %end
    hmean = plot(x, mu, 'Color', 'red', 'LineWidth', 1.5);
    plot(x, zeros(size(x)), 'Color', [0.5 0.5 0.5], 'LineStyle', '--');
    %legend([hobs, hmean], {'session', 'mean\pmSEM'}, 'Location', 'best');
    ylabel('atanh(|CC|) - atanh(|CC|_{perm})');
    xlabel('time(sec)');
    title(['Fisher z |CC| - perm baseline (compo:', num2str(i-1), ', cmb:', num2str(c), ')']);
    ylim([-0.01, 1.0])
    ct=ct+1;
end
%saveas(fig, [outfname, cmb_suffix(c, num_cmb), '_Fig1_fisherz_excess.png']);
exportgraphics(fig, [outfname, cmb_suffix(c, num_cmb), '_Fig1_fisherz_excess.pdf'], 'ContentType', 'vector');
clf;
end
end
end

function ShowFig2(OUT, outfname)


R=OUT.out;

num_name = R.R.num_name;
num_features = R.R.num_f_features;
num_cmb = get_num_cmb(R);
x = R.x;

Colors = {'red', 'blue', 'green', 'magenta', 'cyan', 'black', 'yellow'};
featlab = get_feat_labels(R.feature_types, num_features);
for c=1:num_cmb
%%%%%%%%%%
% kernel weight (feature)
%%%%%%%%%%
fig=figure();
for i =1:num_features
    subplot(2,3,i)
    col = Colors{1, min(i, numel(Colors))};
    for m =1:num_name
        plot(squeeze(R.R.KWf(i, :, m, c)), color = col);
        hold on;
    end
    title(['KWf ', featlab{i}, ' cmb', num2str(c)]);
    ylim([0, 1.1]);
    xlabel('time');

end

saveas(fig, [outfname, cmb_suffix(c, num_cmb), '_fig2.png']);
clf;


%%%%%%%%%%
% kernel weight (feature) mean
%%%%%%%%%%
fig=figure();
for i =1:num_features
    pl = squeeze(mean(R.R.KWf(i, :, :, c),3 ));
    hold on
    plot(x, pl(:), color = Colors{1, min(i, numel(Colors))});
end

legend(featlab);
for i =1:num_features
    pl = squeeze(mean(R.R.KWf(i, :, :, c),3 ));
    pl = pl(:)';
    pl_e = squeeze(std(R.R.KWf(i, :, :, c),[],3))./sqrt(num_name);
    pl_e = pl_e(:)';
    fill([x(:)', fliplr(x(:)')], [pl+pl_e, fliplr(pl-pl_e)], Colors{1, min(i, numel(Colors))}, 'FaceAlpha', 0.3, 'EdgeColor', 'none');
    hold on;
end
title(['KWf cmb', num2str(c)]);
ylim([0, 1.1]);
xlabel('time');
saveas(fig, [outfname, cmb_suffix(c, num_cmb), '_fig2-2.png']);
exportgraphics(fig, [outfname, cmb_suffix(c, num_cmb), '_fig2-2.pdf'], 'ContentType', 'vector');
clf;
end

end

function ShowFig3(OUT, outfname)


R=OUT.out;

num_name = R.R.num_name;
num_lat = R.R.num_lat;
num_cmb = get_num_cmb(R);

%%%%%%%%%%
% kernel weight (neural)
%%%%%%%%%%
for c=1:num_cmb
fig=figure();
for i =1:num_lat
    subplot(2,3,i)
    for m =1:num_name
        plot(squeeze(R.R.KWn(i, :, m, c)), color = 'black');
        hold on;
    end
    title(['KWn lat',num2str(i), ' cmb', num2str(c)]);
    ylim([0, 1.1]);
    xlabel('time');

end

saveas(fig, [outfname, cmb_suffix(c, num_cmb), '_fig3.png']);
clf;
end

end

function ShowFig4(OUT, outfname)

R=OUT.out;
MirrInfo = OUT.mirrinfo;

num_name=R.R.num_name;
num_compo_show = min(10, size(R.R.Tf, 2));
num_cmb = get_num_cmb(R);

%%%%%%%%%%
% Fig4: transformed data 
%%%%%%%%%%
for c=1:num_cmb
fig=figure('Position', [100,100, 1000, 800]);

subplot(2,2,1);
for i=1:num_compo_show
    pl1 = mean(abs(R.R.Tf(MirrInfo.m_ind_high(:, 1),i,:, :, c)-R.R.Tf(MirrInfo.m_ind_high(:, 2),i,:, :, c)), 3);
    pl2 = mean(abs(R.R.Tf(MirrInfo.m_ind_low(:, 1),i,:, :, c)-R.R.Tf(MirrInfo.m_ind_low(:, 2),i, :,:, c)), 3);

    p(i)= signrank(squeeze(mean(pl1, 1)),squeeze(mean(pl2, 1)));

    tp = [squeeze(mean(pl1, 1)), squeeze(mean(pl2, 1))];
    for j=1:num_name
        plot([i-0.2, i+0.2],  tp(j, :), 'black'); % mean across stims
    hold on;
    end


    scatter(ones([num_name])*i-0.2,  squeeze(mean(pl1, 1)), 'MarkerEdgeColor','red'); % mean across stims
    hold on;
    scatter(ones([num_name])*i+0.2,  squeeze(mean(pl2, 1)), 'MarkerEdgeColor','blue'); % mean across stims
    scatter([i-0.2],  mean(squeeze(mean(pl1, 1))), 'MarkerEdgeColor','red', 'Marker', '+'); 
    scatter([i+0.2],  mean(squeeze(mean(pl2, 1))), 'MarkerEdgeColor','blue', 'Marker', '+');
    
end
title(['t data mirror diff (f) cmb', num2str(c)]);
xlabel('components');
ylabel('mean mirrir diff');


subplot(2,2,2);
for i =1:num_compo_show
    text(0, num_compo_show-i, sprintf('%d: p = %.4f',i, p(i)));
end
ylim([0, num_compo_show])
axis('off');


subplot(2,2,3);
for i=1:num_compo_show
    pl1 = mean(abs(R.R.Tn(MirrInfo.m_ind_high(:, 1),i, :,:, c)-R.R.Tn(MirrInfo.m_ind_high(:, 2),i, :,:, c)), 3);
    pl2 = mean(abs(R.R.Tn(MirrInfo.m_ind_low(:, 1),i, :, :, c)-R.R.Tn(MirrInfo.m_ind_low(:, 2),i, :, :, c)), 3);
    p(i)= signrank(squeeze(mean(pl1, 1)), squeeze(mean(pl2, 1)));
    
    tp = [squeeze(mean(pl1, 1)), squeeze(mean(pl2, 1))];
    for j=1:num_name
        plot([i-0.2, i+0.2],  tp(j, :), 'black'); % mean across stims
    hold on;
    end

    scatter(ones([num_name])*i-0.2,  squeeze(mean(pl1, 1)), 'MarkerEdgeColor','red'); % mean across stims
    hold on;
    scatter(ones([num_name])*i+0.2,  squeeze(mean(pl2, 1)), 'MarkerEdgeColor','blue'); % mean across stims
    
    scatter([i-0.2],  mean(squeeze(mean(pl1, 1))), 'MarkerEdgeColor','red', 'Marker', '+'); 
    scatter([i+0.2],  mean(squeeze(mean(pl2, 1))), 'MarkerEdgeColor','blue', 'Marker', '+');
    
end
title(['t data mirror diff (n) cmb', num2str(c)]);
xlabel('components');
ylabel('mean mirrir diff');



subplot(2,2,4);
for i =1:num_compo_show
    text(0, num_compo_show-i, sprintf('%d: p = %.4f',i, p(i)));
end
ylim([0, num_compo_show])
axis('off');


saveas(fig, [outfname, cmb_suffix(c, num_cmb), '_fig4.png']);
exportgraphics(fig, [outfname, cmb_suffix(c, num_cmb), '_fig4.pdf'], 'ContentType', 'vector');
clf;
end

end

function ShowFig11(OUT, outfname)
% CCA前の特徴ごとの鏡像距離
% kernel: sqrt(K_ii + K_jj - 2 K_ij) （未中心化RBF。KCCAが見る類似度）
% Euclid: カーネル入力ベクトル間距離（特徴ごとに尺度が違う）

R = OUT.out;
MirrInfo = OUT.mirrinfo;
feats = [];
if isfield(OUT, 'features') && ~isempty(OUT.features)
    feats = OUT.features;
elseif isfield(R, 'features') && ~isempty(R.features)
    feats = R.features;
end
if isempty(feats)
    warning('ShowFig11: feature values not found.');
    return;
end
if isfield(OUT, 'P')
    Pshow = OUT.P;
else
    Pshow = struct();
end

num_feat = R.R.num_f_features;
num_stim = size(R.R.Tf, 1);
featlab = get_feat_labels(R.feature_types, num_feat);
Xs = feature_vectors_show(feats, R.feature_types, Pshow, num_stim);
Kf = rebuild_feature_kernels_raw(feats, R.feature_types, Pshow, num_stim);

pairs = {MirrInfo.m_ind_high, MirrInfo.m_ind_low};
cols = {'red', 'blue'};
pairlab = {'high lkn', 'low lkn'};

dK = cell(num_feat, 2);
dX = cell(num_feat, 2);
muK = zeros(num_feat, 2);
seK = zeros(num_feat, 2);
muX = zeros(num_feat, 2);
seX = zeros(num_feat, 2);
pK = nan(num_feat, 1);
pX = nan(num_feat, 1);
dltK = nan(num_feat, 1);
dltX = nan(num_feat, 1);
for m = 1:num_feat
    name = get_feat_name(R.feature_types, m);
    for t = 1:2
        ind = pairs{t};
        dK{m, t} = kernel_pair_dist(Kf(:, :, m), ind(:, 1), ind(:, 2));
        dX{m, t} = euclid_pair_dist(Xs{m}, ind(:, 1), ind(:, 2), name);
        muK(m, t) = mean(dK{m, t});
        seK(m, t) = std(dK{m, t}) / sqrt(numel(dK{m, t}));
        muX(m, t) = mean(dX{m, t});
        seX(m, t) = std(dX{m, t}) / sqrt(numel(dX{m, t}));
    end
    if numel(dK{m, 1}) > 0 && numel(dK{m, 2}) > 0
        [pK(m), dltK(m)] = ranksum_cliff(dK{m, 1}, dK{m, 2});
        [pX(m), dltX(m)] = ranksum_cliff(dX{m, 1}, dX{m, 2});
    end
end

fig = figure('Position', [80, 80, 900, 820]);
subplot(2, 1, 1);
hold on;
h = [];
for t = 1:2
    for m = 1:num_feat
        jitter = (rand(size(dK{m, t})) - 0.5) * 0.12;
        scatter(m + (t - 1.5) * 0.22 + jitter, dK{m, t}, 18, cols{t}, 'filled', 'MarkerFaceAlpha', 0.25);
    end
    h(t) = errorbar((1:num_feat) + (t - 1.5) * 0.18, muK(:, t), seK(:, t), 'o', 'Color', cols{t}, ...
        'LineWidth', 1.5, 'MarkerFaceColor', cols{t}, 'CapSize', 8);
end
xlim([0.5, num_feat + 0.5]);
set(gca, 'XTick', 1:num_feat, 'XTickLabel', featlab);
ylabel('kernel distance');
title('mirror dist per feature (kernel, pre-CCA)');
legend(h, pairlab, 'Location', 'best');
annotate_ranksum(pK, dltK);

subplot(2, 1, 2);
hold on;
h = [];
for t = 1:2
    for m = 1:num_feat
        jitter = (rand(size(dX{m, t})) - 0.5) * 0.12;
        scatter(m + (t - 1.5) * 0.22 + jitter, dX{m, t}, 18, cols{t}, 'filled', 'MarkerFaceAlpha', 0.25);
    end
    h(t) = errorbar((1:num_feat) + (t - 1.5) * 0.18, muX(:, t), seX(:, t), 'o', 'Color', cols{t}, ...
        'LineWidth', 1.5, 'MarkerFaceColor', cols{t}, 'CapSize', 8);
end
xlim([0.5, num_feat + 0.5]);
set(gca, 'XTick', 1:num_feat, 'XTickLabel', featlab);
ylabel('Euclid distance');
title('mirror dist per feature (input vector, pre-CCA; scale differs)');
legend(h, pairlab, 'Location', 'best');
annotate_ranksum(pX, dltX);

saveas(fig, [outfname, '_fig11.png']);
exportgraphics(fig, [outfname, '_fig11.pdf'], 'ContentType', 'vector');
clf;
end


function ShowFig13(OUT, outfname)
% ShowFig11 と同じ（CCA前・特徴ごとの距離）だが、
% LKN の mirror 対ではなく pixel distance で分けた original vs inverted-mirror 対。

R = OUT.out;
if ~isfield(OUT, 'pixinfo') || isempty(OUT.pixinfo) ...
        || ~isfield(OUT.pixinfo, 'p_ind_high') || ~isfield(OUT.pixinfo, 'p_ind_low')
    warning('ShowFig13: PixInfo not found in TSKCCA result. Re-run myTSKCCA2.m.');
    return;
end
PixInfo = OUT.pixinfo;
feats = [];
if isfield(OUT, 'features') && ~isempty(OUT.features)
    feats = OUT.features;
elseif isfield(R, 'features') && ~isempty(R.features)
    feats = R.features;
end
if isempty(feats)
    warning('ShowFig13: feature values not found.');
    return;
end
if isfield(OUT, 'P')
    Pshow = OUT.P;
else
    Pshow = struct();
end

num_feat = R.R.num_f_features;
num_stim = size(R.R.Tf, 1);
featlab = get_feat_labels(R.feature_types, num_feat);
Xs = feature_vectors_show(feats, R.feature_types, Pshow, num_stim);
Kf = rebuild_feature_kernels_raw(feats, R.feature_types, Pshow, num_stim);

% p_ind_high = high pix sim = low pix dist（LKN high の counterpart）
pairs = {PixInfo.p_ind_high, PixInfo.p_ind_low};
cols = {[1.0 0.5 0.0], [0.0 0.6 0.2]};
pairlab = {'low pix dist', 'high pix dist'};

dK = cell(num_feat, 2);
dX = cell(num_feat, 2);
muK = zeros(num_feat, 2);
seK = zeros(num_feat, 2);
muX = zeros(num_feat, 2);
seX = zeros(num_feat, 2);
pK = nan(num_feat, 1);
pX = nan(num_feat, 1);
dltK = nan(num_feat, 1);
dltX = nan(num_feat, 1);
for m = 1:num_feat
    name = get_feat_name(R.feature_types, m);
    for t = 1:2
        ind = pairs{t};
        if isempty(ind)
            dK{m, t} = [];
            dX{m, t} = [];
            muK(m, t) = nan;
            seK(m, t) = nan;
            muX(m, t) = nan;
            seX(m, t) = nan;
            continue;
        end
        dK{m, t} = kernel_pair_dist(Kf(:, :, m), ind(:, 1), ind(:, 2));
        dX{m, t} = euclid_pair_dist(Xs{m}, ind(:, 1), ind(:, 2), name);
        muK(m, t) = mean(dK{m, t});
        seK(m, t) = std(dK{m, t}) / sqrt(numel(dK{m, t}));
        muX(m, t) = mean(dX{m, t});
        seX(m, t) = std(dX{m, t}) / sqrt(numel(dX{m, t}));
    end
    if numel(dK{m, 1}) > 0 && numel(dK{m, 2}) > 0
        [pK(m), dltK(m)] = ranksum_cliff(dK{m, 1}, dK{m, 2});
        [pX(m), dltX(m)] = ranksum_cliff(dX{m, 1}, dX{m, 2});
    end
end

fig = figure('Position', [80, 80, 900, 820]);
subplot(2, 1, 1);
hold on;
h = [];
for t = 1:2
    for m = 1:num_feat
        if isempty(dK{m, t})
            continue;
        end
        jitter = (rand(size(dK{m, t})) - 0.5) * 0.12;
        scatter(m + (t - 1.5) * 0.22 + jitter, dK{m, t}, 18, cols{t}, 'filled', 'MarkerFaceAlpha', 0.25);
    end
    h(t) = errorbar((1:num_feat) + (t - 1.5) * 0.18, muK(:, t), seK(:, t), 'o', 'Color', cols{t}, ...
        'LineWidth', 1.5, 'MarkerFaceColor', cols{t}, 'CapSize', 8);
end
xlim([0.5, num_feat + 0.5]);
set(gca, 'XTick', 1:num_feat, 'XTickLabel', featlab);
ylabel('kernel distance');
title('orig vs inv-mirror dist per feature (kernel, pre-CCA)');
legend(h, pairlab, 'Location', 'best');
annotate_ranksum(pK, dltK);

subplot(2, 1, 2);
hold on;
h = [];
for t = 1:2
    for m = 1:num_feat
        if isempty(dX{m, t})
            continue;
        end
        jitter = (rand(size(dX{m, t})) - 0.5) * 0.12;
        scatter(m + (t - 1.5) * 0.22 + jitter, dX{m, t}, 18, cols{t}, 'filled', 'MarkerFaceAlpha', 0.25);
    end
    h(t) = errorbar((1:num_feat) + (t - 1.5) * 0.18, muX(:, t), seX(:, t), 'o', 'Color', cols{t}, ...
        'LineWidth', 1.5, 'MarkerFaceColor', cols{t}, 'CapSize', 8);
end
xlim([0.5, num_feat + 0.5]);
set(gca, 'XTick', 1:num_feat, 'XTickLabel', featlab);
ylabel('Euclid distance');
title('orig vs inv-mirror dist per feature (input vector, pre-CCA; scale differs)');
legend(h, pairlab, 'Location', 'best');
annotate_ranksum(pX, dltX);

saveas(fig, [outfname, '_fig13.png']);
exportgraphics(fig, [outfname, '_fig13.pdf'], 'ContentType', 'vector');
clf;
end

function [p, delta] = ranksum_cliff(x, y)
% Wilcoxon rank-sum の p と Cliff's delta。delta が正なら x は y より大きい傾向。
n1 = numel(x);
n2 = numel(y);
[p, ~, st] = ranksum(x, y);
U = st.ranksum - n1 * (n1 + 1) / 2;
delta = (2 * U) / (n1 * n2) - 1;
end

function annotate_ranksum(p, delta)
yl = ylim;
span = yl(2) - yl(1);
if span == 0
    span = 1;
end
ylim([yl(1), yl(2) + 0.22 * span]);
for m = 1:numel(p)
    text(m, yl(2) + 0.02 * span, sprintf('p=%.3f\n\\delta=%.2f', p(m), delta(m)), ...
        'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'FontSize', 8);
end
end


function ShowFig12(OUT, outfname)
% CCA前の潜在空間での鏡像距離
% Euclid: 各時刻・runで刺激方向z-scoreした潜在
% kernel: 同じz-scoreに対する未中心化RBF（CreateKernelsのKnと同じ入力）

R = OUT.out;
MirrInfo = OUT.mirrinfo;
if ~isfield(OUT, 'Mus') || isempty(OUT.Mus)
    warning('ShowFig12: Mus not found. Keep P.matfile (kcca_inputs) accessible.');
    return;
end
Mus = double(OUT.Mus);
[num_name, ~, num_tstamp, num_lat] = size(Mus);
x = R.x(:)';
if numel(x) ~= num_tstamp
    x = (1:num_tstamp);
end
ih = MirrInfo.m_ind_high;
il = MirrInfo.m_ind_low;
nh = size(ih, 1);
nl = size(il, 1);

Z = zeros(size(Mus));
for k = 1:num_name
    for j = 1:num_tstamp
        for i = 1:num_lat
            Z(k, :, j, i) = zscore_col(squeeze(Mus(k, :, j, i)));
        end
    end
end

% run x latent : mean over time and pairs
muE_h = zeros(num_name, num_lat);
muE_l = zeros(num_name, num_lat);
muK_h = zeros(num_name, num_lat);
muK_l = zeros(num_name, num_lat);
% time x run : full-latent Euclid, mean over pairs
tE_h = zeros(num_tstamp, num_name);
tE_l = zeros(num_tstamp, num_name);

for k = 1:num_name
    accE_h = zeros(num_lat, 1);
    accE_l = zeros(num_lat, 1);
    accK_h = zeros(num_lat, 1);
    accK_l = zeros(num_lat, 1);
    for j = 1:num_tstamp
        Zt = squeeze(Z(k, :, j, :));
        dvec_h = zeros(nh, 1);
        dvec_l = zeros(nl, 1);
        for i = 1:num_lat
            z = Zt(:, i);
            dEh = abs(z(ih(:, 1)) - z(ih(:, 2)));
            dEl = abs(z(il(:, 1)) - z(il(:, 2)));
            dKh = rbf_pair_dist_1d(z, ih(:, 1), ih(:, 2));
            dKl = rbf_pair_dist_1d(z, il(:, 1), il(:, 2));
            accE_h(i) = accE_h(i) + mean(dEh);
            accE_l(i) = accE_l(i) + mean(dEl);
            accK_h(i) = accK_h(i) + mean(dKh);
            accK_l(i) = accK_l(i) + mean(dKl);
            dvec_h = dvec_h + (z(ih(:, 1)) - z(ih(:, 2))).^2;
            dvec_l = dvec_l + (z(il(:, 1)) - z(il(:, 2))).^2;
        end
        tE_h(j, k) = mean(sqrt(dvec_h));
        tE_l(j, k) = mean(sqrt(dvec_l));
    end
    muE_h(k, :) = accE_h / num_tstamp;
    muE_l(k, :) = accE_l / num_tstamp;
    muK_h(k, :) = accK_h / num_tstamp;
    muK_l(k, :) = accK_l / num_tstamp;
end

pE = nan(num_lat, 1);
pK = nan(num_lat, 1);
for i = 1:num_lat
    if num_name > 1
        pE(i) = signrank(muE_h(:, i), muE_l(:, i));
        pK(i) = signrank(muK_h(:, i), muK_l(:, i));
    end
end

fig = figure('Position', [80, 80, 1000, 820]);
subplot(2, 2, 1);
hold on;
for i = 1:num_lat
    for j = 1:num_name
        plot([i - 0.2, i + 0.2], [muK_h(j, i), muK_l(j, i)], 'black');
    end
    scatter(ones(num_name, 1) * i - 0.2, muK_h(:, i), 'MarkerEdgeColor', 'red');
    scatter(ones(num_name, 1) * i + 0.2, muK_l(:, i), 'MarkerEdgeColor', 'blue');
    scatter(i - 0.2, mean(muK_h(:, i)), 'MarkerEdgeColor', 'red', 'Marker', '+');
    scatter(i + 0.2, mean(muK_l(:, i)), 'MarkerEdgeColor', 'blue', 'Marker', '+');
end
xlim([0.5, num_lat + 0.5]);
xlabel('latents');
ylabel('kernel distance');
title('mirror dist per latent (kernel, pre-CCA)');

subplot(2, 2, 2);
axis('off');
for i = 1:num_lat
    text(0.05, 1 - i / (num_lat + 1), sprintf('lat%d kernel p = %.4f', i, pK(i)));
end
ylim([0, 1]);

subplot(2, 2, 3);
hold on;
for i = 1:num_lat
    for j = 1:num_name
        plot([i - 0.2, i + 0.2], [muE_h(j, i), muE_l(j, i)], 'black');
    end
    scatter(ones(num_name, 1) * i - 0.2, muE_h(:, i), 'MarkerEdgeColor', 'red');
    scatter(ones(num_name, 1) * i + 0.2, muE_l(:, i), 'MarkerEdgeColor', 'blue');
    scatter(i - 0.2, mean(muE_h(:, i)), 'MarkerEdgeColor', 'red', 'Marker', '+');
    scatter(i + 0.2, mean(muE_l(:, i)), 'MarkerEdgeColor', 'blue', 'Marker', '+');
end
xlim([0.5, num_lat + 0.5]);
xlabel('latents');
ylabel('Euclid |z_a-z_b|');
title('mirror dist per latent (z-scored, pre-CCA)');

subplot(2, 2, 4);
hold on;
h1 = plot_pair_mean_sem(x, tE_h', 'red');
h2 = plot_pair_mean_sem(x, tE_l', 'blue');
xlabel('time(sec)');
ylabel('Euclid all latents');
title('mirror dist latent vector (pre-CCA)');
legend([h1, h2], {'high lkn', 'low lkn'}, 'Location', 'best');

saveas(fig, [outfname, '_fig12.png']);
exportgraphics(fig, [outfname, '_fig12.pdf'], 'ContentType', 'vector');
clf;


fig = figure();
hold on;
h1 = plot_pair_mean_sem(x, tE_h', 'red');
h2 = plot_pair_mean_sem(x, tE_l', 'blue');
xlabel('time(sec)');
ylabel('Euclid all latents');
title('mirror dist latent vector (pre-CCA)');
legend([h1, h2], {'high lkn', 'low lkn'}, 'Location', 'best');

saveas(fig, [outfname, '_fig12_latent.png']);
set(fig, 'Renderer', 'painters')
exportgraphics(fig, [outfname, '_fig12_latent.pdf'], 'ContentType', 'vector');
clf;

end


function ShowFig14(OUT, outfname)
% ShowFig12 と同じ（CCA前・潜在距離）だが、
% LKN の mirror 対ではなく pixel distance で分けた original vs inverted-mirror 対。

R = OUT.out;
if ~isfield(OUT, 'pixinfo') || isempty(OUT.pixinfo) ...
        || ~isfield(OUT.pixinfo, 'p_ind_high') || ~isfield(OUT.pixinfo, 'p_ind_low')
    warning('ShowFig14: PixInfo not found in TSKCCA result. Re-run myTSKCCA2.m.');
    return;
end
if ~isfield(OUT, 'Mus') || isempty(OUT.Mus)
    warning('ShowFig14: Mus not found. Keep P.matfile (kcca_inputs) accessible.');
    return;
end
PixInfo = OUT.pixinfo;
Mus = double(OUT.Mus);
[num_name, ~, num_tstamp, num_lat] = size(Mus);
x = R.x(:)';
if numel(x) ~= num_tstamp
    x = (1:num_tstamp);
end
% p_ind_high = high pix sim = low pix dist
ih = PixInfo.p_ind_high;
il = PixInfo.p_ind_low;
if isempty(ih) || isempty(il)
    warning('ShowFig14: empty high/low pix pairs.');
    return;
end
nh = size(ih, 1);
nl = size(il, 1);
col_lo = [1.0 0.5 0.0];
col_hi = [0.0 0.6 0.2];

Z = zeros(size(Mus));
for k = 1:num_name
    for j = 1:num_tstamp
        for i = 1:num_lat
            Z(k, :, j, i) = zscore_col(squeeze(Mus(k, :, j, i)));
        end
    end
end

muE_h = zeros(num_name, num_lat);
muE_l = zeros(num_name, num_lat);
muK_h = zeros(num_name, num_lat);
muK_l = zeros(num_name, num_lat);
tE_h = zeros(num_tstamp, num_name);
tE_l = zeros(num_tstamp, num_name);

for k = 1:num_name
    accE_h = zeros(num_lat, 1);
    accE_l = zeros(num_lat, 1);
    accK_h = zeros(num_lat, 1);
    accK_l = zeros(num_lat, 1);
    for j = 1:num_tstamp
        Zt = squeeze(Z(k, :, j, :));
        dvec_h = zeros(nh, 1);
        dvec_l = zeros(nl, 1);
        for i = 1:num_lat
            z = Zt(:, i);
            dEh = abs(z(ih(:, 1)) - z(ih(:, 2)));
            dEl = abs(z(il(:, 1)) - z(il(:, 2)));
            dKh = rbf_pair_dist_1d(z, ih(:, 1), ih(:, 2));
            dKl = rbf_pair_dist_1d(z, il(:, 1), il(:, 2));
            accE_h(i) = accE_h(i) + mean(dEh);
            accE_l(i) = accE_l(i) + mean(dEl);
            accK_h(i) = accK_h(i) + mean(dKh);
            accK_l(i) = accK_l(i) + mean(dKl);
            dvec_h = dvec_h + (z(ih(:, 1)) - z(ih(:, 2))).^2;
            dvec_l = dvec_l + (z(il(:, 1)) - z(il(:, 2))).^2;
        end
        tE_h(j, k) = mean(sqrt(dvec_h));
        tE_l(j, k) = mean(sqrt(dvec_l));
    end
    muE_h(k, :) = accE_h / num_tstamp;
    muE_l(k, :) = accE_l / num_tstamp;
    muK_h(k, :) = accK_h / num_tstamp;
    muK_l(k, :) = accK_l / num_tstamp;
end

pE = nan(num_lat, 1);
pK = nan(num_lat, 1);
for i = 1:num_lat
    if num_name > 1
        pE(i) = signrank(muE_h(:, i), muE_l(:, i));
        pK(i) = signrank(muK_h(:, i), muK_l(:, i));
    end
end

fig = figure('Position', [80, 80, 1000, 820]);
subplot(2, 2, 1);
hold on;
for i = 1:num_lat
    for j = 1:num_name
        plot([i - 0.2, i + 0.2], [muK_h(j, i), muK_l(j, i)], 'black');
    end
    scatter(ones(num_name, 1) * i - 0.2, muK_h(:, i), 'MarkerEdgeColor', col_lo);
    scatter(ones(num_name, 1) * i + 0.2, muK_l(:, i), 'MarkerEdgeColor', col_hi);
    scatter(i - 0.2, mean(muK_h(:, i)), 'MarkerEdgeColor', col_lo, 'Marker', '+');
    scatter(i + 0.2, mean(muK_l(:, i)), 'MarkerEdgeColor', col_hi, 'Marker', '+');
end
xlim([0.5, num_lat + 0.5]);
xlabel('latents');
ylabel('kernel distance');
title('orig vs inv-mirror dist per latent (kernel, pre-CCA)');

subplot(2, 2, 2);
axis('off');
for i = 1:num_lat
    text(0.05, 1 - i / (num_lat + 1), sprintf('lat%d kernel p = %.4f', i, pK(i)));
end
ylim([0, 1]);

subplot(2, 2, 3);
hold on;
for i = 1:num_lat
    for j = 1:num_name
        plot([i - 0.2, i + 0.2], [muE_h(j, i), muE_l(j, i)], 'black');
    end
    scatter(ones(num_name, 1) * i - 0.2, muE_h(:, i), 'MarkerEdgeColor', col_lo);
    scatter(ones(num_name, 1) * i + 0.2, muE_l(:, i), 'MarkerEdgeColor', col_hi);
    scatter(i - 0.2, mean(muE_h(:, i)), 'MarkerEdgeColor', col_lo, 'Marker', '+');
    scatter(i + 0.2, mean(muE_l(:, i)), 'MarkerEdgeColor', col_hi, 'Marker', '+');
end
xlim([0.5, num_lat + 0.5]);
xlabel('latents');
ylabel('Euclid |z_a-z_b|');
title('orig vs inv-mirror dist per latent (z-scored, pre-CCA)');

subplot(2, 2, 4);
hold on;
h1 = plot_pair_mean_sem(x, tE_h', col_lo);
h2 = plot_pair_mean_sem(x, tE_l', col_hi);
xlabel('time(sec)');
ylabel('Euclid all latents');
title('orig vs inv-mirror latent vector (pre-CCA)');
legend([h1, h2], {'low pix dist', 'high pix dist'}, 'Location', 'best');

saveas(fig, [outfname, '_fig14.png']);
exportgraphics(fig, [outfname, '_fig14.pdf'], 'ContentType', 'vector');
clf;

fig = figure();
hold on;
h1 = plot_pair_mean_sem(x, tE_h', col_lo);
h2 = plot_pair_mean_sem(x, tE_l', col_hi);
xlabel('time(sec)');
ylabel('Euclid all latents');
title('orig vs inv-mirror latent vector (pre-CCA)');
legend([h1, h2], {'low pix dist', 'high pix dist'}, 'Location', 'best');

saveas(fig, [outfname, '_fig14_latent.png']);
set(fig, 'Renderer', 'painters');
exportgraphics(fig, [outfname, '_fig14_latent.pdf'], 'ContentType', 'vector');
clf;
end


function ShowFig15(OUT, outfname)
% low-lkn mirror pairs: pixel RMSE of original vs mirror (not inverted)
% against original vs black-white-reversed mirror.
% One point per pair, using the member stored in m_ind_low(:,1).

if ~isfield(OUT, 'mirrinfo') || ~isfield(OUT.mirrinfo, 'm_ind_low') || isempty(OUT.mirrinfo.m_ind_low)
    warning('ShowFig15: m_ind_low not found.');
    return;
end
[d_inv, d_mirr] = pix_dists_for_show(OUT);
if isempty(d_inv) || isempty(d_mirr)
    warning('ShowFig15: pix_dist or pix_dist_mirr not found. Re-run Variability_GPFA_create_input_kcca.py.');
    return;
end
ind = OUT.mirrinfo.m_ind_low(:, 1);
ok = isfinite(ind) & ind >= 1 & ind <= numel(d_inv) & ind <= numel(d_mirr);
ind = round(ind(ok));
x = d_inv(ind);
y = d_mirr(ind);
keep = isfinite(x) & isfinite(y);
x = x(keep);
y = y(keep);
if isempty(x)
    warning('ShowFig15: no finite pixel distances for low lkn.');
    return;
end

fig = figure('Position', [40, 40, 1100, 820]);
subplot(2, 2, 1);
scatter(x, y, 36, [0.00 0.45 0.74]);
xlabel('pixel distance, original vs bw-reversed mirror');
ylabel('pixel distance, original vs mirror');
title(sprintf('low lkn pixels (n=%d)', numel(x)));
axis square;
grid on;

subplot(2, 2, 2);
plot_fig15_pix_by_lkn(OUT, d_inv, d_mirr);
subplot(2, 2, 3);
plot_fig15_latent_overlay(OUT);
subplot(2, 2, 4);
plot_fig15_vector_time(OUT);
saveas(fig, [outfname, '_fig15.png']);
set(fig, 'Renderer', 'painters');
exportgraphics(fig, [outfname, '_fig15.pdf'], 'ContentType', 'vector');
clf;
end


function plot_fig15_pix_by_lkn(OUT, d_inv, d_mirr)
% high/low lkn ごとに、original-mirror と original-bw-reversed-mirror の画素距離。
if ~isfield(OUT, 'mirrinfo') || ~isfield(OUT.mirrinfo, 'm_ind_high') || ~isfield(OUT.mirrinfo, 'm_ind_low')
    warning('ShowFig15: lkn groups not found for pixel distances.');
    axis off;
    return;
end
ind_h = fig15_pair_ind(OUT.mirrinfo.m_ind_high(:, 1), d_inv, d_mirr);
ind_l = fig15_pair_ind(OUT.mirrinfo.m_ind_low(:, 1), d_inv, d_mirr);
vm_h = d_mirr(ind_h); vm_h = vm_h(isfinite(vm_h));
vm_l = d_mirr(ind_l); vm_l = vm_l(isfinite(vm_l));
vi_h = d_inv(ind_h); vi_h = vi_h(isfinite(vi_h));
vi_l = d_inv(ind_l); vi_l = vi_l(isfinite(vi_l));
col_hm = [0.85 0.15 0.15];
col_lm = [0.15 0.35 0.75];
col_hi = [1.00 0.50 0.00];
col_li = [0.00 0.60 0.20];
hold on;
h = gobjects(4, 1);
h(1) = plot_pix_strip(vm_h, 1, col_hm);
h(2) = plot_pix_strip(vm_l, 2, col_lm);
h(3) = plot_pix_strip(vi_h, 3, col_hi);
h(4) = plot_pix_strip(vi_l, 4, col_li);
xlim([0.5, 4.5]);
set(gca, 'XTick', 1:4, 'XTickLabel', {'high lkn, mirror', 'low lkn, mirror', ...
    'high lkn, bw-rev', 'low lkn, bw-rev'});
xtickangle(25);
ylabel('pixel distance');
title('pixel distance by lkn');
legend(h, {'high lkn, mirror', 'low lkn, mirror', ...
    'high lkn, bw-rev mirror', 'low lkn, bw-rev mirror'}, 'Location', 'best');
fig15_annotate_pair(vm_h, vm_l, 1.5);
fig15_annotate_pair(vi_h, vi_l, 3.5);
end


function fig15_annotate_pair(x, y, xpos)
if numel(x) < 1 || numel(y) < 1
    return;
end
[p, delta] = ranksum_cliff(x(:), y(:));
yl = ylim;
span = yl(2) - yl(1);
if span == 0
    span = 1;
end
ytext = yl(2) + 0.06 * span;
ylim([yl(1), yl(2) + 0.18 * span]);
text(xpos, ytext, sprintf('p=%.3g\n\\delta=%.2f', p, delta), ...
    'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'FontSize', 8);
end


function ind = fig15_pair_ind(raw, d_inv, d_mirr)
ind = round(raw(:));
ok = isfinite(ind) & ind >= 1 & ind <= numel(d_inv) & ind <= numel(d_mirr);
ind = ind(ok);
keep = isfinite(d_inv(ind)) & isfinite(d_mirr(ind));
ind = ind(keep);
end


function h = plot_pix_strip(v, xpos, col)
v = v(:);
v = v(isfinite(v));
jitter = (rand(size(v)) - 0.5) * 0.16;
scatter(xpos + jitter, v, 18, col, 'filled', 'MarkerFaceAlpha', 0.35, 'HandleVisibility', 'off');
plot(xpos, mean(v), '+', 'Color', col, 'MarkerSize', 10, 'LineWidth', 1.4, 'HandleVisibility', 'off');
h = scatter(nan, nan, 18, col, 'filled');
end


function plot_fig15_latent_overlay(OUT)
% 塗りつぶし・白抜きとも lkn で分ける（m_ind_high / m_ind_low）。
% 塗りつぶし: original vs geometric mirror。
% 白抜き: 同じ刺激の original vs bw-reversed mirror。
if ~isfield(OUT, 'mirrinfo') || ~isfield(OUT.mirrinfo, 'm_ind_high') || ~isfield(OUT.mirrinfo, 'm_ind_low')
    warning('ShowFig15: lkn mirror groups not found.');
    axis off;
    return;
end
if ~isfield(OUT, 'pixinfo') || isempty(OUT.pixinfo) || ~isfield(OUT.pixinfo, 'invmirr_ind')
    warning('ShowFig15: invmirr_ind not found.');
    axis off;
    return;
end
if ~isfield(OUT, 'Mus') || isempty(OUT.Mus)
    warning('ShowFig15: Mus not found. Keep P.matfile (kcca_inputs) accessible.');
    axis off;
    return;
end
Mus = double(OUT.Mus);
[num_name, nstim, num_tstamp, num_lat] = size(Mus);
[ia_h, im_h, ii_h] = lkn_mirr_and_inv(OUT.mirrinfo.m_ind_high, OUT.pixinfo.invmirr_ind, nstim);
[ia_l, im_l, ii_l] = lkn_mirr_and_inv(OUT.mirrinfo.m_ind_low, OUT.pixinfo.invmirr_ind, nstim);
if isempty(ia_h) || isempty(ia_l)
    warning('ShowFig15: empty high/low lkn pairs after matching bw-reversed mirrors.');
    axis off;
    return;
end

Z = zeros(size(Mus));
for k = 1:num_name
    for j = 1:num_tstamp
        for i = 1:num_lat
            Z(k, :, j, i) = zscore_col(squeeze(Mus(k, :, j, i)));
        end
    end
end
mu_hm = latent_euclid_pair_mean(Z, ia_h, im_h);
mu_hi = latent_euclid_pair_mean(Z, ia_h, ii_h);
mu_lm = latent_euclid_pair_mean(Z, ia_l, im_l);
mu_li = latent_euclid_pair_mean(Z, ia_l, ii_l);

col_hm = [0.85 0.15 0.15];
col_lm = [0.15 0.35 0.75];
col_hi = [1.00 0.50 0.00];
col_li = [0.00 0.60 0.20];
hold on;
h = gobjects(4, 1);
h(1) = plot_run_means(mu_hm, -0.27, col_hm, 'filled');
h(2) = plot_run_means(mu_lm, -0.09, col_lm, 'filled');
h(3) = plot_run_means(mu_hi, 0.09, col_hi, 'open');
h(4) = plot_run_means(mu_li, 0.27, col_li, 'open');
xlim([0.5, num_lat + 0.5]);
set(gca, 'XTick', 1:num_lat);
xlabel('latents');
ylabel('Euclid |z_a-z_b|');
title('latent dist by lkn');
legend(h, {'high lkn, mirror', 'low lkn, mirror', ...
    'high lkn, bw-rev mirror', 'low lkn, bw-rev mirror'}, 'Location', 'best');
end


function plot_fig15_vector_time(OUT)
% 5次元まとめたユークリッド距離の時間経過。run 平均 ± SEM。
if ~isfield(OUT, 'mirrinfo') || ~isfield(OUT.mirrinfo, 'm_ind_high') || ~isfield(OUT.mirrinfo, 'm_ind_low')
    warning('ShowFig15: lkn mirror groups not found.');
    axis off;
    return;
end
if ~isfield(OUT, 'pixinfo') || isempty(OUT.pixinfo) || ~isfield(OUT.pixinfo, 'invmirr_ind')
    warning('ShowFig15: invmirr_ind not found.');
    axis off;
    return;
end
if ~isfield(OUT, 'Mus') || isempty(OUT.Mus)
    warning('ShowFig15: Mus not found. Keep P.matfile (kcca_inputs) accessible.');
    axis off;
    return;
end
Mus = double(OUT.Mus);
nstim = size(Mus, 2);
[ia_h, im_h, ii_h] = lkn_mirr_and_inv(OUT.mirrinfo.m_ind_high, OUT.pixinfo.invmirr_ind, nstim);
[ia_l, im_l, ii_l] = lkn_mirr_and_inv(OUT.mirrinfo.m_ind_low, OUT.pixinfo.invmirr_ind, nstim);
if isempty(ia_h) || isempty(ia_l)
    warning('ShowFig15: empty high/low lkn pairs after matching bw-reversed mirrors.');
    axis off;
    return;
end
[num_name, ~, num_tstamp, num_lat] = size(Mus);
Z = zeros(size(Mus));
for k = 1:num_name
    for j = 1:num_tstamp
        for i = 1:num_lat
            Z(k, :, j, i) = zscore_col(squeeze(Mus(k, :, j, i)));
        end
    end
end
t_hm = latent_vector_time(Z, ia_h, im_h);
t_lm = latent_vector_time(Z, ia_l, im_l);
t_hi = latent_vector_time(Z, ia_h, ii_h);
t_li = latent_vector_time(Z, ia_l, ii_l);

x = 1:num_tstamp;
if isfield(OUT, 'out') && isfield(OUT.out, 'x') && numel(OUT.out.x) == num_tstamp
    x = OUT.out.x(:)';
end
col_hm = [0.85 0.15 0.15];
col_lm = [0.15 0.35 0.75];
col_hi = [1.00 0.50 0.00];
col_li = [0.00 0.60 0.20];
hold on;
h1 = plot_pair_mean_sem(x, t_hm, col_hm);
h2 = plot_pair_mean_sem(x, t_lm, col_lm);
h3 = plot_pair_mean_sem(x, t_hi, col_hi);
h4 = plot_pair_mean_sem(x, t_li, col_li);
xlabel('time(sec)');
ylabel('Euclid all latents');
title('5D latent distance');
legend([h1, h2, h3, h4], {'high lkn, mirror', 'low lkn, mirror', ...
    'high lkn, bw-rev mirror', 'low lkn, bw-rev mirror'}, 'Location', 'best');
end


function [ia, ib_m, ib_i] = lkn_mirr_and_inv(pairs, inv_ind, nstim)
ia = [];
ib_m = [];
ib_i = [];
if isempty(pairs)
    return;
end
a = round(pairs(:, 1));
b_m = round(pairs(:, 2));
b_i = zeros(size(a));
ok = a >= 1 & a <= numel(inv_ind);
b_i(ok) = round(inv_ind(a(ok)));
good = ok & b_m >= 1 & b_m <= nstim & b_i >= 1 & b_i <= nstim;
ia = a(good);
ib_m = b_m(good);
ib_i = b_i(good);
end


function mu = latent_euclid_pair_mean(Z, ia, ib)
[num_name, ~, num_tstamp, num_lat] = size(Z);
mu = nan(num_name, num_lat);
for k = 1:num_name
    acc = zeros(num_lat, 1);
    for j = 1:num_tstamp
        for i = 1:num_lat
            z = squeeze(Z(k, :, j, i));
            z = z(:);
            acc(i) = acc(i) + mean(abs(z(ia) - z(ib)));
        end
    end
    mu(k, :) = acc / num_tstamp;
end
end


function tE = latent_vector_time(Z, ia, ib)
% run x time. 各時刻で全潜在の差をまとめたユークリッド距離を、ペアで平均。
[num_name, ~, num_tstamp, num_lat] = size(Z);
tE = nan(num_name, num_tstamp);
for k = 1:num_name
    for j = 1:num_tstamp
        acc = zeros(numel(ia), 1);
        for i = 1:num_lat
            z = squeeze(Z(k, :, j, i));
            z = z(:);
            acc = acc + (z(ia) - z(ib)).^2;
        end
        tE(k, j) = mean(sqrt(acc));
    end
end
end


function h = plot_run_means(mu, shift, col, style)
% mu: run x latent. One point per run, plus the mean across runs.
num_lat = size(mu, 2);
for i = 1:num_lat
    xx = i + shift;
    if strcmp(style, 'filled')
        scatter(ones(size(mu, 1), 1) * xx, mu(:, i), 22, col, 'filled', ...
            'MarkerFaceAlpha', 0.35, 'HandleVisibility', 'off');
    else
        scatter(ones(size(mu, 1), 1) * xx, mu(:, i), 22, col, ...
            'LineWidth', 1, 'HandleVisibility', 'off');
    end
    plot(xx, mean(mu(:, i)), '+', 'Color', col, 'MarkerSize', 8, ...
        'LineWidth', 1.4, 'HandleVisibility', 'off');
end
if strcmp(style, 'filled')
    h = scatter(nan, nan, 22, col, 'filled');
else
    h = scatter(nan, nan, 22, col, 'LineWidth', 1);
end
end


function [d_inv, d_mirr] = pix_dists_for_show(OUT)
d_inv = [];
d_mirr = [];
if isfield(OUT, 'pixinfo') && ~isempty(OUT.pixinfo)
    if isfield(OUT.pixinfo, 'pix_dist')
        d_inv = double(OUT.pixinfo.pix_dist(:));
    end
    if isfield(OUT.pixinfo, 'pix_dist_mirr')
        d_mirr = double(OUT.pixinfo.pix_dist_mirr(:));
    end
end
if ~isempty(d_inv) && ~isempty(d_mirr)
    return;
end
if ~(isfield(OUT, 'P') && isfield(OUT.P, 'matfile'))
    return;
end
matfile = resolve_input_matfile(OUT.P.matfile);
if isempty(matfile)
    return;
end
Din = load(matfile, 'Out');
if ~(isfield(Din, 'Out') && isfield(Din.Out, 'PixInfo'))
    return;
end
src = Din.Out.PixInfo;
if isempty(d_inv) && isfield(src, 'pix_dist')
    d_inv = double(src.pix_dist(:));
end
if isempty(d_mirr) && isfield(src, 'pix_dist_mirr')
    d_mirr = double(src.pix_dist_mirr(:));
end
end


function ShowFig5(OUT, outfname)

R=OUT.out;
MirrInfo = OUT.mirrinfo;

num_compo_show = min(3, size(R.R.Tf, 2));
num_cmb = get_num_cmb(R);
num_name = R.R.num_name;
x = R.x;
%%%%%%%%%%;
% Fig5: transformed data --- time sep, one figure per run
%%%%%%%%%%
for c=1:num_cmb
for k=1:num_name
fig=figure('Position', [100,100, 1000, 800]);


ct=1;
for i=1:num_compo_show
    subplot(2,num_compo_show,ct);
    pl1 = abs(R.R.Tf(MirrInfo.m_ind_high(:, 1),i,:, k, c)-R.R.Tf(MirrInfo.m_ind_high(:, 2),i,:, k, c));
    pl2 = abs(R.R.Tf(MirrInfo.m_ind_low(:, 1),i,:, k, c)-R.R.Tf(MirrInfo.m_ind_low(:, 2),i, :, k, c));

    plot(x, squeeze(mean(pl1, 1)), 'Color', 'red'); hold on;
    plot(x, squeeze(mean(pl2, 1)), 'Color', 'blue');
    title(sprintf('compo %d  feature side (Tf)\nmirror |T(a)-T(b)|  cmb%d  run%d', i, c, k));
    xlabel('time(sec)');
    if i == 1
        ylabel('mean mirror diff');
        legend({'high lkn', 'low lkn'}, 'Location', 'best');
    end
    ct=ct+1;
end

for i=1:num_compo_show
    subplot(2,num_compo_show,ct);
    pl1 = abs(R.R.Tn(MirrInfo.m_ind_high(:, 1),i,:, k, c)-R.R.Tn(MirrInfo.m_ind_high(:, 2),i,:, k, c));
    pl2 = abs(R.R.Tn(MirrInfo.m_ind_low(:, 1),i,:, k, c)-R.R.Tn(MirrInfo.m_ind_low(:, 2),i, :, k, c));

    plot(x, squeeze(mean(pl1, 1)), 'Color', 'red'); hold on;
    plot(x, squeeze(mean(pl2, 1)), 'Color', 'blue');
    title(sprintf('compo %d  neural side (Tn)\nmirror |T(a)-T(b)|  cmb%d  run%d', i, c, k));
    xlabel('time(sec)');
    if i == 1
        ylabel('mean mirror diff');
        legend({'high lkn', 'low lkn'}, 'Location', 'best');
    end
    ct=ct+1;
end

saveas(fig, [outfname, cmb_suffix(c, num_cmb), '_fig5_run', num2str(k), '.png']);
exportgraphics(fig, [outfname, cmb_suffix(c, num_cmb), '_fig5_run', num2str(k), '.pdf'], 'ContentType', 'vector');
clf;
end
end

%%%%%%%%%%
% Fig5: session-mean time course (mean ± SEM across runs)
%%%%%%%%%%
x = x(:)';
for c=1:num_cmb
fig=figure('Position', [100,100, 1000, 800]);
ct=1;
for i=1:num_compo_show
    subplot(2,num_compo_show,ct);
    hold on;
    d1 = zeros(num_name, numel(x));
    d2 = zeros(num_name, numel(x));
    for k=1:num_name
        pl1 = abs(R.R.Tf(MirrInfo.m_ind_high(:, 1),i,:, k, c)-R.R.Tf(MirrInfo.m_ind_high(:, 2),i,:, k, c));
        pl2 = abs(R.R.Tf(MirrInfo.m_ind_low(:, 1),i,:, k, c)-R.R.Tf(MirrInfo.m_ind_low(:, 2),i, :, k, c));
        v1 = squeeze(mean(pl1, 1));
        v2 = squeeze(mean(pl2, 1));
        d1(k, :) = v1(:)';
        d2(k, :) = v2(:)';
    end
    h1 = plot_pair_mean_sem(x, d1, 'red');
    h2 = plot_pair_mean_sem(x, d2, 'blue');
    title(sprintf('compo %d  feature side (Tf)\nmirror |T(a)-T(b)|  cmb%d  session mean', i, c));
    xlabel('time(sec)');
    if i == 1
        ylabel('mean mirror diff');
        legend([h1, h2], {'high lkn', 'low lkn'}, 'Location', 'best');
    end
    ct=ct+1;
end
for i=1:num_compo_show
    subplot(2,num_compo_show,ct);
    hold on;
    d1 = zeros(num_name, numel(x));
    d2 = zeros(num_name, numel(x));
    for k=1:num_name
        pl1 = abs(R.R.Tn(MirrInfo.m_ind_high(:, 1),i,:, k, c)-R.R.Tn(MirrInfo.m_ind_high(:, 2),i,:, k, c));
        pl2 = abs(R.R.Tn(MirrInfo.m_ind_low(:, 1),i,:, k, c)-R.R.Tn(MirrInfo.m_ind_low(:, 2),i, :, k, c));
        v1 = squeeze(mean(pl1, 1));
        v2 = squeeze(mean(pl2, 1));
        d1(k, :) = v1(:)';
        d2(k, :) = v2(:)';
    end
    h1 = plot_pair_mean_sem(x, d1, 'red');
    h2 = plot_pair_mean_sem(x, d2, 'blue');
    title(sprintf('compo %d  neural side (Tn)\nmirror |T(a)-T(b)|  cmb%d  session mean', i, c));
    xlabel('time(sec)');
    if i == 1
        ylabel('mean mirror diff');
        legend([h1, h2], {'high lkn', 'low lkn'}, 'Location', 'best');
    end
    ct=ct+1;
end
saveas(fig, [outfname, cmb_suffix(c, num_cmb), '_fig5.png']);
exportgraphics(fig, [outfname, cmb_suffix(c, num_cmb), '_fig5.pdf'], 'ContentType', 'vector');
clf;
end

end


function ShowFig6(OUT, outfname)
% kernel weight time course scaled by first-stage HSIC strength
% d(t) = u(t)' * M(t) * v(t), plotted quantity is u(t)*d(t)

R=OUT.out;

num_name = R.R.num_name;
num_tstamp = R.num_tstamp;
num_features = R.R.num_f_features;
num_lat = R.R.num_lat;
num_cmb = get_num_cmb(R);
x = R.x(:)';

Colors = {'red', 'blue', 'green', 'magenta', 'cyan', 'black', 'yellow'};

for c=1:num_cmb
d = zeros(num_tstamp, num_name);
KWf_s = zeros(num_features, num_tstamp, num_name);
KWn_s = zeros(num_lat, num_tstamp, num_name);
for k = 1:num_name
    for j = 1:num_tstamp
        u = R.R.KWf(:, j, k, c);
        v = R.R.KWn(:, j, k, c);
        Mt = R.R.M(:, :, j, k);
        d(j, k) = u' * Mt * v;
        KWf_s(:, j, k) = u * d(j, k);
        KWn_s(:, j, k) = v * d(j, k);
    end
end

%%%%%%%%%%
% KWf * d, mean across runs
%%%%%%%%%%
fig=figure();
for i =1:num_features
    pl = squeeze(mean(KWf_s(i, :, :), 3))';
    pl = pl(:)';
    plot(x, pl, 'color', Colors{1,i});
    hold on;
end
featlab = get_feat_labels(R.feature_types, num_features);
legend(featlab);
for i =1:num_features
    pl = squeeze(mean(KWf_s(i, :, :), 3))';
    pl = pl(:)';
    pl_e = squeeze(std(KWf_s(i, :, :), [], 3))' ./ sqrt(num_name);
    pl_e = pl_e(:)';
    fill([x, fliplr(x)], [pl+pl_e, fliplr(pl-pl_e)], Colors{1,i}, 'FaceAlpha', 0.3, 'EdgeColor', 'none');
    hold on;
end
title(['KWf scaled by HSIC (u d) cmb', num2str(c)]);
ylabel('KWf \times d');
xlabel('time');
saveas(fig, [outfname, cmb_suffix(c, num_cmb), '_fig6.png']);
exportgraphics(fig, [outfname, cmb_suffix(c, num_cmb), '_fig6.pdf'], 'ContentType', 'vector');
clf;

%%%%%%%%%%
% d(t) = u' M v
%%%%%%%%%%
fig=figure();
pl = mean(d, 2)';
pl_e = std(d, [], 2)' ./ sqrt(num_name);
plot(x, pl, 'color', 'black');
hold on;
fill([x, fliplr(x)], [pl+pl_e, fliplr(pl-pl_e)], 'black', 'FaceAlpha', 0.3, 'EdgeColor', 'none');
title(['d(t) = u^T M v cmb', num2str(c)]);
ylabel('HSIC of selected kernels');
xlabel('time');
saveas(fig, [outfname, cmb_suffix(c, num_cmb), '_fig6-2.png']);
exportgraphics(fig, [outfname, cmb_suffix(c, num_cmb), '_fig6-2.pdf'], 'ContentType', 'vector');
clf;

%%%%%%%%%%
% KWn * d, mean across runs (all latents in one panel)
%%%%%%%%%%
fig=figure();
hold on;
hlat = [];
latlab = cell(1, num_lat);
for i =1:num_lat
    pl = squeeze(mean(KWn_s(i, :, :), 3))';
    pl = pl(:)';
    pl_e = squeeze(std(KWn_s(i, :, :), [], 3))' ./ sqrt(num_name);
    pl_e = pl_e(:)';
    col = Colors{1, min(i, size(Colors, 2))};
    fill([x, fliplr(x)], [pl+pl_e, fliplr(pl-pl_e)], col, 'FaceAlpha', 0.2, 'EdgeColor', 'none');
    hlat(i) = plot(x, pl, 'color', col);
    latlab{i} = ['lat', num2str(i)];
end
legend(hlat, latlab, 'Location', 'best');
title(['KWn \times d cmb', num2str(c)]);
ylabel('KWn \times d');
xlabel('time');
saveas(fig, [outfname, cmb_suffix(c, num_cmb), '_fig6-3.png']);
exportgraphics(fig, [outfname, cmb_suffix(c, num_cmb), '_fig6-3.pdf'], 'ContentType', 'vector');
clf;
end

end


function ShowFig7(OUT, outfname, compo_idx)
% Euclidean mirror distance of selected canonical components over time, one panel per run
% mean ± SEM across stimulus pairs
% compo_idx: vector of component indices, e.g. 1:3 or [1 2]

R = OUT.out;
MirrInfo = OUT.mirrinfo;
if nargin < 3 || isempty(compo_idx)
    compo_idx = 1:min(3, size(R.R.Tf, 2));
end
compo_idx = compo_idx(:)';
compo_idx = compo_idx(compo_idx >= 1 & compo_idx <= size(R.R.Tf, 2));
if isempty(compo_idx)
    warning('ShowFig7: no valid components');
    return;
end
num_cmb = get_num_cmb(R);
num_name = R.R.num_name;
x = R.x(:)';
compo_str = sprintf('%d-', compo_idx);
compo_str = compo_str(1:end-1);
title_compo = ['compo ', strrep(strtrim(num2str(compo_idx)), '  ', ',')];

for c = 1:num_cmb
    fig = figure('Position', [80, 80, 1000, max(180 * num_name, 500)]);
    for k = 1:num_name
        subplot(num_name, 2, 2 * k - 1);
        hold on;
        d1 = vecnorm(R.R.Tf(MirrInfo.m_ind_high(:, 1), compo_idx, :, k, c) ...
            - R.R.Tf(MirrInfo.m_ind_high(:, 2), compo_idx, :, k, c), 2, 2);
        d2 = vecnorm(R.R.Tf(MirrInfo.m_ind_low(:, 1), compo_idx, :, k, c) ...
            - R.R.Tf(MirrInfo.m_ind_low(:, 2), compo_idx, :, k, c), 2, 2);
        h1 = plot_pair_mean_sem(x, d1, 'red');
        h2 = plot_pair_mean_sem(x, d2, 'blue');
        ylabel(['run', num2str(k)]);
        if k == 1
            title(sprintf('Euclid %s  feature (Tf)  cmb%d', title_compo, c));
            legend([h1, h2], {'high lkn', 'low lkn'}, 'Location', 'best');
        end
        if k == num_name
            xlabel('time(sec)');
        end

        subplot(num_name, 2, 2 * k);
        hold on;
        d1 = vecnorm(R.R.Tn(MirrInfo.m_ind_high(:, 1), compo_idx, :, k, c) ...
            - R.R.Tn(MirrInfo.m_ind_high(:, 2), compo_idx, :, k, c), 2, 2);
        d2 = vecnorm(R.R.Tn(MirrInfo.m_ind_low(:, 1), compo_idx, :, k, c) ...
            - R.R.Tn(MirrInfo.m_ind_low(:, 2), compo_idx, :, k, c), 2, 2);
        h1 = plot_pair_mean_sem(x, d1, 'red');
        h2 = plot_pair_mean_sem(x, d2, 'blue');
        if k == 1
            title(sprintf('Euclid %s  neural (Tn)  cmb%d', title_compo, c));
            legend([h1, h2], {'high lkn', 'low lkn'}, 'Location', 'best');
        end
        if k == num_name
            xlabel('time(sec)');
        end
    end
    saveas(fig, [outfname, cmb_suffix(c, num_cmb), '_fig7_c', compo_str, '.png']);
    exportgraphics(fig, [outfname, cmb_suffix(c, num_cmb), '_fig7_c', compo_str, '.pdf'], 'ContentType', 'vector');
    clf;
end

end


function h = plot_pair_mean_sem(x, d, col)
pl = squeeze(mean(d, 1));
pl = pl(:)';
n = size(d, 1);
pl_e = squeeze(std(d, [], 1)) ./ sqrt(n);
pl_e = pl_e(:)';
fill([x, fliplr(x)], [pl + pl_e, fliplr(pl - pl_e)], col, 'FaceAlpha', 0.3, 'EdgeColor', 'none');
h = plot(x, pl, 'Color', col);
end


function ShowFig10(OUT, outfname)
% kernel weight (feature and latent) per GPFA run (time-separated)

R = OUT.out;
num_cmb = get_num_cmb(R);
num_name = R.R.num_name;
num_lat = R.R.num_lat;
num_feat = R.R.num_f_features;
x = R.x(:)';
Colors_f = {'red', 'blue', 'green', 'magenta', 'cyan', 'black', 'yellow'};
Colors_n = {'red', 'blue', 'green', 'magenta', 'cyan', 'black', 'yellow'};

featlab = get_feat_labels(R.feature_types, num_feat);
latlab = arrayfun(@(v) sprintf('lat%d', v), 1:num_lat, 'UniformOutput', false);

for c = 1:num_cmb
    fig = figure('Position', [80, 80, 1100, max(180 * num_name, 500)]);
    for k = 1:num_name
        subplot(num_name, 2, 2 * k - 1);
        hold on;
        for i = 1:num_feat
            col = Colors_f{1, min(i, size(Colors_f, 2))};
            plot(x, squeeze(R.R.KWf(i, :, k, c)), 'Color', col);
        end
        ylim([0, 1.1]);
        ylabel(['run', num2str(k)]);
        if k == 1
            title(['KWf cmb', num2str(c)]);
            legend(featlab, 'Location', 'northeast');
        end
        if k == num_name
            xlabel('time(s)');
        end

        subplot(num_name, 2, 2 * k);
        hold on;
        for i = 1:num_lat
            col = Colors_n{1, min(i, size(Colors_n, 2))};
            plot(x, squeeze(R.R.KWn(i, :, k, c)), 'Color', col);
        end
        ylim([0, 1.1]);
        if k == 1
            title(['KWn cmb', num2str(c)]);
            legend(latlab, 'Location', 'northeast');
        end
        if k == num_name
            xlabel('time(s)');
        end
    end
    saveas(fig, [outfname, cmb_suffix(c, num_cmb), '_fig10.png']);
    exportgraphics(fig, [outfname, cmb_suffix(c, num_cmb), '_fig10.pdf'], 'ContentType', 'vector');
    clf;
end

end


function ShowFigX(R, outfname)


%%%%%%%%%%
% Fig2: COEFf
%%%%%%%%%%


num_show = 25;
cols = 5;
rows = 5;


fig=figure(Position=[328 281 935 1038]);


ct=1;
for i=1:num_show
    subplot(rows,cols,ct);
    for m =1:num_name
        plot(R.R.COEFf(:, i,  15, m), 'color','black');
        hold on;
    end
    title(['CC (compo:', num2str(i-1), ')']);
    ylim([0, 1]);
    xlabel('time');
    ct=ct+1;
end

saveas(fig, [outfname, '_fig2.png']);
clf;








%%%%%%%%%%
% kernel weight(loading)
%%%%%%%%%%
Colors = {'red', 'blue', 'green', 'magenta', 'cyan', 'black'};

subplot(rows,cols,ct);
for i =1:num_lat
    for m =1:num_name
        plot(R.R.KWn(i, :, m), color = Colors{1,i});
        hold on;
    end
end
title(['KWn']);
ylim([0, 1.1]);
xlabel('time');
ct=ct+1;


%%%%%%%%%%
% HSIC (M) dependency of kernels
%%%%%%%%%%

subplot(rows,cols,ct);
tp = squeeze(mean(mean(R.R.M, 3), 4));
imagesc(tp);
title(['M']);

ylabel('features');
xlabel('latents');

ct=ct+1;


saveas(fig, [outfname, '_Fig1.png']);
close;




end


function ShowFig8(OUT, outfname, compo_idx)
% Per-component feature contribution in the KCCA feature view
% share_m = <w_m K_m A, Tf> / ||Tf||^2
% fig8-2: linear corr(feature, Tf) across stimuli

R = OUT.out;
if nargin < 3 || isempty(compo_idx)
    compo_idx = 1:min(6, R.R.num_compo);
end
compo_idx = compo_idx(:)';
compo_idx = compo_idx(compo_idx >= 1 & compo_idx <= R.R.num_compo);
if isempty(compo_idx)
    warning('ShowFig8: no valid components');
    return;
end

feats = [];
if isfield(OUT, 'features') && ~isempty(OUT.features)
    feats = OUT.features;
elseif isfield(R, 'features') && ~isempty(R.features)
    feats = R.features;
end
if isempty(feats)
    warning('ShowFig8: feature values not found. Re-run myTSKCCA2 or keep P.matfile accessible.');
    return;
end

if isfield(OUT, 'P')
    Pshow = OUT.P;
else
    Pshow = struct();
end

num_cmb = get_num_cmb(R);
num_name = R.R.num_name;
num_tstamp = R.num_tstamp;
num_feat = R.R.num_f_features;
num_stim = size(R.R.Tf, 1);
num_show = numel(compo_idx);
x = R.x(:)';
Colors = {'red', 'blue', 'green', 'magenta', 'cyan', 'black', 'yellow'};
featlab = get_feat_labels(R.feature_types, num_feat);

Kf = rebuild_feature_kernels_show(feats, R.feature_types, Pshow, num_stim);

rows = ceil(num_show / 3);
cols = min(num_show, 3);

for c = 1:num_cmb
    share = nan(num_feat, num_tstamp, num_name, num_show);
    rlin = nan(num_feat, num_tstamp, num_name, num_show);
    for k = 1:num_name
        for j = 1:num_tstamp
            w = R.R.KWf(:, j, k, c);
            for ii = 1:num_show
                i = compo_idx(ii);
                A = R.R.COEFf(:, i, j, k, c);
                Tf = R.R.Tf(:, i, j, k, c);
                den = Tf' * Tf;
                for m = 1:num_feat
                    contrib = w(m) * (Kf(:, :, m) * A);
                    if den > 0
                        share(m, j, k, ii) = (contrib' * Tf) / den;
                    end
                    xm = scalar_feat_for_corr(get_feat_item(feats, m));
                    if ~isempty(xm) && std(xm) > 0 && std(Tf) > 0
                        tmp = corrcoef(xm, Tf);
                        rlin(m, j, k, ii) = tmp(1, 2);
                    end
                end
            end
        end
    end

    fig = figure('Position', [80, 80, 1100, 280 * rows]);
    hfeat = [];
    for ii = 1:num_show
        subplot(rows, cols, ii);
        hold on;
        hfeat = [];
        for m = 1:num_feat
            col = Colors{1, min(m, size(Colors, 2))};
            hfeat(m) = plot_pair_mean_sem(x, squeeze(share(m, :, :, ii))', col);
        end
        title(sprintf('kernel share  compo %d  cmb%d', compo_idx(ii), c));
        xlabel('time(sec)');
        if ii == 1
            ylabel('<w K A, T_f> / ||T_f||^2');
            legend(hfeat, featlab, 'Location', 'best');
        end
    end
    saveas(fig, [outfname, cmb_suffix(c, num_cmb), '_fig8.png']);
    exportgraphics(fig, [outfname, cmb_suffix(c, num_cmb), '_fig8.pdf'], 'ContentType', 'vector');
    clf;

    fig = figure('Position', [80, 80, 1100, 280 * rows]);
    for ii = 1:num_show
        subplot(rows, cols, ii);
        hold on;
        hfeat = [];
        for m = 1:num_feat
            col = Colors{1, min(m, size(Colors, 2))};
            hfeat(m) = plot_pair_mean_sem(x, squeeze(rlin(m, :, :, ii))', col);
        end
        ylim([-1.05, 1.05]);
        title(sprintf('corr(feature, T_f)  compo %d  cmb%d', compo_idx(ii), c));
        xlabel('time(sec)');
        if ii == 1
            ylabel('linear corr');
            legend(hfeat, featlab, 'Location', 'best');
        end
    end
    saveas(fig, [outfname, cmb_suffix(c, num_cmb), '_fig8-2.png']);
    exportgraphics(fig, [outfname, cmb_suffix(c, num_cmb), '_fig8-2.pdf'], 'ContentType', 'vector');
    clf;
end

end


function pCC = collect_perm_cc(permfilename)
Tp = load(permfilename);
pCC = [];
if ~isfield(Tp, 'R') || isempty(Tp.R)
    warning('collect_perm_cc: R not found in %s', permfilename);
    return;
end
Rp = Tp.R;
if ~iscell(Rp)
    Rp = {Rp};
end
nperm = numel(Rp);
cc0 = Rp{1}.CC;
ncompo = size(cc0, 1);
nt = size(cc0, 2);
nname = size(cc0, 3);
ncmb = size(cc0, 4);
if ncmb < 1
    ncmb = 1;
end
pCC = zeros(nperm, ncompo, nt, nname, ncmb);
for k = 1:nperm
    cc = Rp{k}.CC;
    nc = min(ncompo, size(cc, 1));
    nt2 = min(nt, size(cc, 2));
    nn = min(nname, size(cc, 3));
    ncb = min(ncmb, max(size(cc, 4), 1));
    if size(cc, 4) < 1
        pCC(k, 1:nc, 1:nt2, 1:nn, 1) = cc(1:nc, 1:nt2, 1:nn);
    else
        pCC(k, 1:nc, 1:nt2, 1:nn, 1:ncb) = cc(1:nc, 1:nt2, 1:nn, 1:ncb);
    end
end
end


function X = perm_abscc_sessmean(pCC, icompo, cmb)
% session-mean |CC| for each permutation: nperm x ntime
nperm = size(pCC, 1);
nt = size(pCC, 3);
X = zeros(nperm, nt);
cmb = min(cmb, max(size(pCC, 5), 1));
for p = 1:nperm
    sl = abs(squeeze(pCC(p, icompo, :, :, cmb)));
    if isvector(sl)
        X(p, :) = sl(:)';
    else
        X(p, :) = mean(sl, 2)';
    end
end
end


function X = perm_fisherz_sessmean(pCC, icompo, cmb)
% session ごとに atanh(|CC|) してから session 平均: nperm x ntime
nperm = size(pCC, 1);
nt = size(pCC, 3);
X = zeros(nperm, nt);
cmb = min(cmb, max(size(pCC, 5), 1));
for p = 1:nperm
    sl = fisher_z_cc(abs(squeeze(pCC(p, icompo, :, :, cmb))));
    if isvector(sl)
        X(p, :) = sl(:)';
    else
        X(p, :) = mean(sl, 2)';
    end
end
end


function z = fisher_z_cc(r)
r = abs(r);
r(~isfinite(r)) = 0;
r = min(r, 0.999);
z = atanh(r);
end


function x = time_axis_sec(xsec, nt)
xsec = xsec(:)';
if nargin < 2 || isempty(nt)
    nt = numel(xsec);
end
if numel(xsec) >= nt && nt > 0
    x = xsec(1:nt);
elseif numel(xsec) > 1
    x = linspace(xsec(1), xsec(end), nt);
else
    x = 1:nt;
end
end


function feats = load_features_for_show(Tp, feature_types)
feats = [];
if isfield(Tp.R, 'features') && ~isempty(Tp.R.features)
    feats = Tp.R.features;
    return;
end
if ~(isfield(Tp, 'P') && isfield(Tp.P, 'matfile') && exist(Tp.P.matfile, 'file'))
    return;
end
Din = load(Tp.P.matfile);
if ~isfield(Din, 'Out') || ~isfield(Din.Out, 'features')
    return;
end
allf = Din.Out.features;
if isstruct(allf)
    nsel = numel(feature_types);
    feats = cell(nsel, 1);
    for i = 1:nsel
        name = get_feat_name(feature_types, i);
        if isfield(allf, name)
            feats{i, 1} = allf.(name);
        end
    end
    return;
end
if ~isnumeric(allf)
    return;
end
alln = Din.Out.feature_types;
nsel = numel(feature_types);
if ~iscell(feature_types)
    nsel = size(feature_types, 1);
end
feats = zeros(size(allf, 1), nsel);
for i = 1:nsel
    name = get_feat_name(feature_types, i);
    hit = [];
    for j = 1:size(alln, 1)
        cand = strtrim(alln(j, :));
        if ~isempty(strfind(cand, name)) || ~isempty(strfind(name, cand))
            hit = j;
            break;
        end
    end
    if isempty(hit)
        feats = [];
        return;
    end
    feats(:, i) = double(allf(:, hit));
end
end


function ft = normalize_feature_types(ft)
if iscell(ft)
    if size(ft, 1) > 1 && size(ft, 2) == 1
        ft = ft';
    end
    return;
end
n = size(ft, 1);
c = cell(1, n);
for i = 1:n
    c{i} = strtrim(ft(i, :));
end
ft = c;
end


function name = get_feat_name(ft, i)
if iscell(ft)
    if size(ft, 1) == 1
        name = ft{1, i};
    else
        name = ft{i, 1};
    end
    if iscell(name)
        name = name{1};
    end
else
    name = strtrim(ft(i, :));
end
if ~ischar(name) && ~isstring(name)
    name = '';
end
name = char(strtrim(name));
end


function labs = get_feat_labels(ft, n)
labs = cell(1, n);
for i = 1:n
    labs{i} = strrep(get_feat_name(ft, i), '_', ' ');
end
end


function feat = get_feat_item(feats, m)
if iscell(feats)
    if size(feats, 1) == 1
        feat = feats{1, m};
    else
        feat = feats{m, 1};
    end
else
    feat = feats(:, m);
end
end


function x = scalar_feat_for_corr(feat)
x = [];
if iscell(feat)
    return;
end
if isnumeric(feat) && isvector(feat)
    x = feat(:);
end
end


function Kf = rebuild_feature_kernels_show(feats, feat_types, P, num_stim)
if ~isfield(P, 'hist_n_ori') || isempty(P.hist_n_ori)
    P.hist_n_ori = 18;
end
if ~isfield(P, 'hist_n_crv') || isempty(P.hist_n_crv)
    P.hist_n_crv = 15;
end
num_feat = numel(feat_types);
Kf = zeros(num_stim, num_stim, num_feat);
for m = 1:num_feat
    name = get_feat_name(feat_types, m);
    feat = get_feat_item(feats, m);
    if strcmp(name, 'all_curvature_orientation')
        H = stim_hists_crv_ori_show(feat, P);
        Kf(:, :, m) = center_kernel_show(compute_rbf_kernel_nd_show(H));
    elseif strcmp(name, 'all_curvature')
        H = stim_hists_crv_show(feat, P);
        Kf(:, :, m) = center_kernel_show(compute_rbf_kernel_nd_show(H));
    elseif strcmp(name, 'all_orientation')
        H = stim_hists_energy_show(feat);
        Kf(:, :, m) = center_kernel_show(compute_rbf_kernel_nd_show(H));
    else
        x = feat(:);
        n = lower(name);
        isori = ~isempty(strfind(n, 'ori')) && isempty(strfind(n, 'curv'));
        if isori && max(abs(x)) > 1.5
            Kf(:, :, m) = center_kernel_show(compute_axial_rbf_kernel_show(x));
        else
            Kf(:, :, m) = center_kernel_show(compute_rbf_kernel_show(x));
        end
    end
end
end


function H = stim_hists_crv_ori_show(feat, P)
nstim = numel(feat);
nori = P.hist_n_ori;
ncrv = P.hist_n_crv;
ori_edges = linspace(0, 180, nori + 1);
allc = [];
for j = 1:nstim
    pts = feat{j};
    if ~isempty(pts)
        allc = [allc; pts(:, 1)]; %#ok<AGROW>
    end
end
if isempty(allc)
    crv_edges = linspace(-1, 1, ncrv + 1);
else
    lo = prctile(allc, 1);
    hi = prctile(allc, 99);
    if lo == hi
        lo = lo - 1;
        hi = hi + 1;
    end
    crv_edges = linspace(lo, hi, ncrv + 1);
end
H = zeros(nstim, nori * ncrv);
for j = 1:nstim
    pts = feat{j};
    if isempty(pts)
        h = ones(nori, ncrv) / (nori * ncrv);
    else
        h = histcounts2(pts(:, 2), pts(:, 1), ori_edges, crv_edges);
        s = sum(h(:));
        if s == 0
            h = ones(nori, ncrv) / (nori * ncrv);
        else
            h = h / s;
        end
    end
    H(j, :) = h(:)';
end
end


function H = stim_hists_crv_show(feat, P)
nstim = numel(feat);
ncrv = P.hist_n_crv;
allc = [];
for j = 1:nstim
    pts = feat{j};
    if ~isempty(pts)
        allc = [allc; pts(:)]; %#ok<AGROW>
    end
end
if isempty(allc)
    crv_edges = linspace(-1, 1, ncrv + 1);
else
    lo = prctile(allc, 1);
    hi = prctile(allc, 99);
    if lo == hi
        lo = lo - 1;
        hi = hi + 1;
    end
    crv_edges = linspace(lo, hi, ncrv + 1);
end
H = zeros(nstim, ncrv);
for j = 1:nstim
    pts = feat{j};
    pts = pts(:);
    if isempty(pts)
        h = ones(1, ncrv) / ncrv;
    else
        h = histcounts(pts, crv_edges);
        s = sum(h);
        if s == 0
            h = ones(1, ncrv) / ncrv;
        else
            h = h / s;
        end
    end
    H(j, :) = h;
end
end


function H = stim_hists_energy_show(feat)
nstim = numel(feat);
dim = 0;
for j = 1:nstim
    h = feat{j};
    if ~isempty(h)
        dim = numel(h);
        break;
    end
end
if dim == 0
    H = ones(nstim, 1);
    return;
end
H = zeros(nstim, dim);
for j = 1:nstim
    h = feat{j};
    h = h(:);
    if numel(h) < dim
        h(dim, 1) = 0;
    else
        h = h(1:dim);
    end
    h(h < 0) = 0;
    s = sum(h);
    if s == 0
        h = ones(dim, 1) / dim;
    else
        h = h / s;
    end
    H(j, :) = h';
end
end


function K = compute_rbf_kernel_show(X)
if size(X, 1) == 1
    X = X(:);
end
D = pdist2(X, X, 'euclidean').^2;
sigma = median(reshape(D, 1, []));
if sigma == 0 || isnan(sigma)
    sigma = 1;
end
K = exp(-D / (2 * sigma^2));
end


function K = compute_rbf_kernel_nd_show(X)
D2 = pdist2(X, X, 'euclidean').^2;
sigma = median(D2(:));
if sigma == 0 || isnan(sigma)
    sigma = 1;
end
K = exp(-D2 / (2 * sigma^2));
end


function K = compute_axial_rbf_kernel_show(theta)
theta = theta(:);
th = mod(theta, 180);
dlt = abs(th - th');
d = min(dlt, 180 - dlt);
D = d.^2;
sigma = median(D(:));
if sigma == 0
    sigma = 1;
end
K = exp(-D / (2 * sigma^2));
end


function Kc = center_kernel_show(K)
N = size(K, 1);
H = eye(N) - ones(N) / N;
Kc = H * K * H;
end


function Mus = load_mus_for_show(Tp)
Mus = [];
if isfield(Tp, 'R') && isfield(Tp.R, 'Mus') && ~isempty(Tp.R.Mus)
    Mus = Tp.R.Mus;
    return;
end
if ~(isfield(Tp, 'P') && isfield(Tp.P, 'matfile'))
    return;
end
matfile = resolve_input_matfile(Tp.P.matfile);
if isempty(matfile)
    warning('load_mus_for_show: input mat not found: %s', char(Tp.P.matfile));
    return;
end
Din = load(matfile);
if isfield(Din, 'Out') && isfield(Din.Out, 'Mus')
    Mus = Din.Out.Mus;
end
end


function Pix = load_pixinfo_for_show(Tp)
Pix = [];
if ~(isfield(Tp, 'PixInfo') && ~isempty(Tp.PixInfo) ...
        && isfield(Tp.PixInfo, 'p_ind_high') && isfield(Tp.PixInfo, 'p_ind_low'))
    return;
end
src = Tp.PixInfo;
Pix.p_ind_low = pix_pairs_matlab(src.p_ind_low);
Pix.p_ind_high = pix_pairs_matlab(src.p_ind_high);
if isfield(src, 'p_ind_all')
    Pix.p_ind_all = pix_pairs_matlab(src.p_ind_all);
end
if isfield(src, 'pix_dist')
    Pix.pix_dist = double(src.pix_dist(:));
end
if isfield(src, 'pix_sim')
    Pix.pix_sim = double(src.pix_sim(:));
end
if isfield(src, 'pix_dist_mirr')
    Pix.pix_dist_mirr = double(src.pix_dist_mirr(:));
end
if isfield(src, 'mirr_ind')
    Pix.mirr_ind = double(src.mirr_ind(:)) + 1;
end
if isfield(src, 'invmirr_ind')
    Pix.invmirr_ind = double(src.invmirr_ind(:)) + 1;
end
end


function ind = pix_pairs_matlab(raw)
raw = double(raw);
if isempty(raw)
    ind = zeros(0, 2);
    return;
end
if size(raw, 1) == 2 && size(raw, 2) ~= 2
    raw = raw';
end
ind = raw + 1;
ok = all(isfinite(ind), 2) & all(ind >= 1, 2);
ind = round(ind(ok, :));
end


function p = resolve_input_matfile(matfile)
p = '';
if isempty(matfile)
    return;
end
matfile = char(matfile);
if exist(matfile, 'file')
    p = matfile;
    return;
end
[folder, name, ext] = fileparts(matfile);
fname = [name, ext];
parent = fileparts(folder);
cands = {fullfile(folder, fname), fullfile(parent, fname)};
if exist(parent, 'dir')
    dd = dir(parent);
    for i = 1:numel(dd)
        if dd(i).isdir && ~isempty(dd(i).name) && dd(i).name(1) ~= '.'
            cands{end+1} = fullfile(parent, dd(i).name, fname); %#ok<AGROW>
        end
    end
end
for i = 1:numel(cands)
    if exist(cands{i}, 'file')
        p = cands{i};
        warning('load_mus_for_show: %s not found, using %s', matfile, p);
        return;
    end
end
end


function x = zscore_col(x)
x = x(:);
s = std(x, 0);
if s == 0 || isnan(s)
    x = zeros(size(x));
else
    x = (x - mean(x)) / s;
end
end


function d = rbf_pair_dist_1d(z, i1, i2)
z = z(:);
dd = pdist(z);
if isempty(dd)
    d = zeros(numel(i1), 1);
    return;
end
sigma = median(dd.^2);
if sigma == 0 || isnan(sigma)
    sigma = 1;
end
n = numel(i1);
d = zeros(n, 1);
for p = 1:n
    dij2 = (z(i1(p)) - z(i2(p))).^2;
    Kij = exp(-dij2 / (2 * sigma^2));
    d(p) = sqrt(max(2 - 2 * Kij, 0));
end
end


function Xs = feature_vectors_show(feats, feat_types, P, num_stim)
if ~isfield(P, 'hist_n_ori') || isempty(P.hist_n_ori)
    P.hist_n_ori = 18;
end
if ~isfield(P, 'hist_n_crv') || isempty(P.hist_n_crv)
    P.hist_n_crv = 15;
end
num_feat = numel(feat_types);
Xs = cell(num_feat, 1);
for m = 1:num_feat
    name = get_feat_name(feat_types, m);
    feat = get_feat_item(feats, m);
    if strcmp(name, 'all_curvature_orientation')
        Xs{m} = stim_hists_crv_ori_show(feat, P);
    elseif strcmp(name, 'all_curvature')
        Xs{m} = stim_hists_crv_show(feat, P);
    elseif strcmp(name, 'all_orientation')
        Xs{m} = stim_hists_energy_show(feat);
    else
        x = feat(:);
        if numel(x) ~= num_stim
            x = x(1:min(numel(x), num_stim));
            x(num_stim, 1) = 0;
        end
        Xs{m} = x(:);
    end
end
end


function Kf = rebuild_feature_kernels_raw(feats, feat_types, P, num_stim)
if ~isfield(P, 'hist_n_ori') || isempty(P.hist_n_ori)
    P.hist_n_ori = 18;
end
if ~isfield(P, 'hist_n_crv') || isempty(P.hist_n_crv)
    P.hist_n_crv = 15;
end
num_feat = numel(feat_types);
Kf = zeros(num_stim, num_stim, num_feat);
for m = 1:num_feat
    name = get_feat_name(feat_types, m);
    feat = get_feat_item(feats, m);
    if strcmp(name, 'all_curvature_orientation')
        H = stim_hists_crv_ori_show(feat, P);
        Kf(:, :, m) = compute_rbf_kernel_nd_show(H);
    elseif strcmp(name, 'all_curvature')
        H = stim_hists_crv_show(feat, P);
        Kf(:, :, m) = compute_rbf_kernel_nd_show(H);
    elseif strcmp(name, 'all_orientation')
        H = stim_hists_energy_show(feat);
        Kf(:, :, m) = compute_rbf_kernel_nd_show(H);
    else
        x = feat(:);
        n = lower(name);
        isori = ~isempty(strfind(n, 'ori')) && isempty(strfind(n, 'curv'));
        if isori && max(abs(x)) > 1.5
            Kf(:, :, m) = compute_axial_rbf_kernel_show(x);
        else
            Kf(:, :, m) = compute_rbf_kernel_show(x);
        end
    end
end
end


function d = kernel_pair_dist(K, i1, i2)
n = numel(i1);
d = zeros(n, 1);
for p = 1:n
    a = i1(p);
    b = i2(p);
    d(p) = sqrt(max(K(a, a) + K(b, b) - 2 * K(a, b), 0));
end
end


function d = euclid_pair_dist(X, i1, i2, name)
n = numel(i1);
d = zeros(n, 1);
nm = lower(char(name));
isori = ~isempty(strfind(nm, 'ori')) && isempty(strfind(nm, 'curv')) && size(X, 2) == 1;
for p = 1:n
    xa = X(i1(p), :);
    xb = X(i2(p), :);
    if isori
        th = abs(mod(xa, 180) - mod(xb, 180));
        d(p) = min(th, 180 - th);
    else
        d(p) = sqrt(sum((xa - xb).^2));
    end
end
end


function n = get_num_cmb(R)
if isfield(R.R, 'num_cmb')
    n = R.R.num_cmb;
else
    n = size(R.R.KWf, 4);
end
if isempty(n) || n < 1
    n = 1;
end
end

function s = cmb_suffix(c, num_cmb)
if num_cmb <= 1
    s = '';
else
    s = ['_cmb', num2str(c)];
end
end 
