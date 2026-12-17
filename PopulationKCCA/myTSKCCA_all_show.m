
function myTSKCCA_all_show

names = { 'maxori','mediancrv', 'close', 'symmet'}
names = { 'close', 'symmet'}
names = { 'close'}

fig7_components = 1:1; % canonical components for Fig7 Euclidean distance
fig8_components = 1:1; % canonical components for Fig8 feature contribution

% Fig12 subplot 4: paired permutation across GPFA runs (sign-flip of the whole high-low waveform).
%   'cluster_mass'  : cluster mass (Maris & Oostenveld 2007)
%   'max_t'         : Westfall-Young max-|t| (FWER over time, no cluster mass)
%   'pointwise_fdr' : timewise permutation p, Benjamini-Hochberg FDR
% cell array なら複数を重ねて表示（例: {'cluster_mass','max_t','pointwise_fdr'}）
P.fig12.perm_test = 'pointwise_fdr';
P.fig12.alpha = 0.05;


for i =1:size(names, 2)
        
        filename =['/Users/yukako/V4_patch/Paper/KCCA/results/lat5_',names{1, i},'.mat'];
        permfilename = ['/Users/yukako/V4_patch/Paper/KCCA/results_perm/lat5_perm_',names{1, i},'.mat'];
        %permfilename = '';
        outputfilename=['/Users/yukako/V4_patch/Paper/KCCA/',names{1,i}] ;
        outputfilename=['/Users/yukako/V4_patch/Paper/',names{1,i}, 'pointwise_fdr'] ;
       
 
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
        ShowFig11(R, outputfilename);
        

        ShowFig12(R, outputfilename, P);
        %}
        
        ShowFig12(R, outputfilename, P);
        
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
Out.feature_types = R.feature_types;
if isfield(R, 'features')
    Out.features = double(R.features);
end
if isfield(R, 'ori_deg')
    Out.ori_deg = double(R.ori_deg);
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
OUT.features = load_features_for_show(Tp, Out.feature_types);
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
    title(['Fisher z |CC| - perm baseline (compo:', num2str(i-1), ', cmb:', num2str(c), ')']);
    ylabel('atanh(|CC|) - atanh(|CC|_{perm})');
    xlabel('time(sec)');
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

Colors = {'red', 'blue', 'green', 'magenta', 'cyan'};
for c=1:num_cmb
%%%%%%%%%%
% kernel weight (feature)
%%%%%%%%%%
fig=figure();
for i =1:num_features
    subplot(2,3,i)
    for m =1:num_name
        plot(squeeze(R.R.KWf(i, :, m, c)), color = Colors{1,i});
        hold on;
    end
    title(['KWf ', strrep(R.feature_types(i, :), '_', ' '), ' cmb', num2str(c)]);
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
    plot(x, pl(:), color = Colors{1,i});
end

legend(R.feature_types);
for i =1:num_features
    pl = squeeze(mean(R.R.KWf(i, :, :, c),3 ));
    pl = pl(:)';
    pl_e = squeeze(std(R.R.KWf(i, :, :, c),[],3))./sqrt(num_name);
    pl_e = pl_e(:)';
    fill([x(:)', fliplr(x(:)')], [pl+pl_e, fliplr(pl-pl_e)], Colors{1,i}, 'FaceAlpha', 0.3, 'EdgeColor', 'none');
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
% CCA前の特徴ごとの鏡像距離（myTSKCCA2_all_show.m と同じ）
% kernel: sqrt(K_ii + K_jj - 2 K_ij) （未中心化RBF）
% Euclid: カーネル入力の距離（方位は180deg軸対称）

R = OUT.out;
MirrInfo = OUT.mirrinfo;
feats = [];
if isfield(OUT, 'features') && ~isempty(OUT.features)
    feats = OUT.features;
elseif isfield(R, 'features') && ~isempty(R.features)
    feats = R.features;
end
if isempty(feats) || iscell(feats)
    warning('ShowFig11: numeric feature matrix not found.');
    return;
end

num_feat = R.R.num_f_features;
featlab = get_feat_labels(R.feature_types, num_feat);
ori_deg = [];
if isfield(R, 'ori_deg') && ~isempty(R.ori_deg)
    ori_deg = R.ori_deg(:);
elseif isfield(OUT, 'out') && isfield(OUT.out, 'ori_deg')
    ori_deg = OUT.out.ori_deg(:);
end

Xs = cell(num_feat, 1);
Kf = zeros(size(feats, 1), size(feats, 1), num_feat);
for m = 1:num_feat
    fname = get_feat_name(R.feature_types, m);
    n = lower(fname);
    isori = ~isempty(strfind(n, 'ori')) && isempty(strfind(n, 'curv'));
    if isori && ~isempty(ori_deg)
        Xs{m} = ori_deg;
        Kf(:, :, m) = compute_axial_rbf_kernel_show(ori_deg);
    else
        Xs{m} = feats(:, m);
        Kf(:, :, m) = compute_rbf_kernel_show(feats(:, m));
    end
end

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


function ShowFig12(OUT, outfname, P)
% CCA前の潜在空間での鏡像距離
% Euclid: 各時刻・runで刺激方向z-scoreした潜在
% kernel: 同じz-scoreに対する未中心化RBF（CreateKernelsのKnと同じ入力）
if nargin < 3
    P = struct();
end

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
if num_name > 1
    [methods, alpha] = fig12_perm_options(P);
    ttl = overlay_fig12_perm_tests(x, tE_h, tE_l, methods, alpha);
    title({'mirror dist latent vector (pre-CCA)', ttl});
end
legend([h1, h2], {'high lkn', 'low lkn'}, 'Location', 'best');

saveas(fig, [outfname, '_fig12.png']);
exportgraphics(fig, [outfname, '_fig12.pdf'], 'ContentType', 'vector');
clf;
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
legend(R.feature_types);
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


function [methods, alpha] = fig12_perm_options(P)
methods = {'cluster_mass'};
alpha = 0.05;
if nargin < 1 || isempty(P)
    return;
end
if isfield(P, 'fig12')
    if isfield(P.fig12, 'perm_test') && ~isempty(P.fig12.perm_test)
        methods = P.fig12.perm_test;
    end
    if isfield(P.fig12, 'alpha') && ~isempty(P.fig12.alpha)
        alpha = P.fig12.alpha;
    end
elseif isfield(P, 'fig12_perm_test') && ~isempty(P.fig12_perm_test)
    methods = P.fig12_perm_test;
end
if ~iscell(methods)
    methods = {methods};
end
for i = 1:numel(methods)
    methods{i} = normalize_fig12_perm_name(methods{i});
end
end


function name = normalize_fig12_perm_name(name)
name = lower(strtrim(char(name)));
name = strrep(name, '-', '_');
switch name
    case {'cluster', 'mass', 'cluster_perm'}
        name = 'cluster_mass';
    case {'maxt', 'max_t', 'westfall_young'}
        name = 'max_t';
    case {'fdr', 'pointwise', 'pointwise_fdr', 'bh_fdr'}
        name = 'pointwise_fdr';
end
end


function ttl = overlay_fig12_perm_tests(x, Xh, Xl, methods, alpha)
nmet = numel(methods);
bits = cell(1, nmet);
perm = [];
for i = 1:nmet
    m = methods{i};
    if i == 1
        [res, perm] = paired_time_perm(Xh, Xl, m, alpha, []);
    else
        [res, perm] = paired_time_perm(Xh, Xl, m, alpha, perm);
    end
    yfrac = 0.05 + (i - 1) * 0.07;
    switch m
        case 'cluster_mass'
            col = [0 0 0];
            lab = 'cluster mass';
        case 'max_t'
            col = [0.70 0 0.70];
            lab = 'max-T';
        case 'pointwise_fdr'
            col = [0 0.50 0];
            lab = 'FDR';
        otherwise
            error('overlay_fig12_perm_tests: unknown method %s', m);
    end
    overlay_sig_clusters(x, res.clus, col, yfrac);
    bits{i} = sprintf('%s: %s', lab, res.summary);
end
ttl = strjoin(bits, '; ');
end


function [res, perm] = paired_time_perm(Xh, Xl, method, alpha, perm)
% Paired permutation across GPFA runs. perm caches sign-flips / t-stats.
if nargin < 4 || isempty(alpha)
    alpha = 0.05;
end
if nargin < 5
    perm = [];
end
method = normalize_fig12_perm_name(method);
D = Xh - Xl;
[nt, nr] = size(D);
res = struct('method', method, 'clus', struct('idx', {}, 'mass', {}, 'p', {}, 'sig', {}), ...
    'summary', 'n/a');
if nr < 2 || nt < 2
    return;
end
if isempty(perm)
    perm = build_paired_perm(D);
end
t_obs = perm.t_obs;
Tperm = perm.Tperm;
is_exact = perm.is_exact;
switch method
    case 'cluster_mass'
        tcrit = tinv(1 - alpha / 2, nr - 1);
        clus = form_t_clusters(t_obs, tcrit);
        if isempty(clus)
            res.summary = '0 sig cluster';
            return;
        end
        nperm = size(Tperm, 1);
        max_mass = zeros(nperm, 1);
        for p = 1:nperm
            max_mass(p) = max_abs_cluster_mass(Tperm(p, :), tcrit);
        end
        for k = 1:numel(clus)
            clus(k).p = perm_p_from_null(max_mass, abs(clus(k).mass), is_exact);
            clus(k).sig = clus(k).p < alpha;
        end
        res.clus = clus;
        res.summary = sprintf('%d sig cluster(s)', sum([clus.sig]));
    case 'max_t'
        maxabs = max(abs(Tperm), [], 2);
        p_fwer = zeros(1, nt);
        for j = 1:nt
            p_fwer(j) = perm_p_from_null(maxabs, abs(t_obs(j)), is_exact);
        end
        mask = p_fwer < alpha;
        res.clus = sigmask_to_clus(mask, p_fwer);
        res.summary = sprintf('%d sig time(s)', sum(mask));
    case 'pointwise_fdr'
        p_unc = zeros(1, nt);
        for j = 1:nt
            p_unc(j) = perm_p_from_null(abs(Tperm(:, j)), abs(t_obs(j)), is_exact);
        end
        p_adj = fdr_bh_adjust(p_unc);
        mask = p_adj < alpha;
        res.clus = sigmask_to_clus(mask, p_adj);
        res.summary = sprintf('%d sig time(s)', sum(mask));
    otherwise
        error('paired_time_perm: unknown method %s', method);
end
end


function perm = build_paired_perm(D)
[nt, nr] = size(D);
t_obs = paired_tstats(D);
if nr <= 12
    nperm = 2^nr;
    Tperm = zeros(nperm, nt);
    for p = 0:(nperm - 1)
        flip = 1 - 2 * bitget(p, 1:nr);
        Tperm(p + 1, :) = paired_tstats(D .* flip);
    end
    is_exact = true;
else
    nperm = 5000;
    Tperm = zeros(nperm, nt);
    for p = 1:nperm
        flip = 2 * (rand(1, nr) > 0.5) - 1;
        Tperm(p, :) = paired_tstats(D .* flip);
    end
    is_exact = false;
end
perm = struct('t_obs', t_obs, 'Tperm', Tperm, 'is_exact', is_exact);
end


function p = perm_p_from_null(null_vals, obs, is_exact)
null_vals = null_vals(:);
if is_exact
    p = mean(null_vals >= obs);
else
    p = (1 + sum(null_vals >= obs)) / (1 + numel(null_vals));
end
end


function padj = fdr_bh_adjust(p)
p = p(:)';
n = numel(p);
[ps, ord] = sort(p);
adj = min(1, ps .* n ./ (1:n));
for i = (n - 1):-1:1
    adj(i) = min(adj(i), adj(i + 1));
end
padj = zeros(size(p));
padj(ord) = adj;
end


function clus = sigmask_to_clus(mask, pvals)
mask = mask(:)';
pvals = pvals(:)';
clus = struct('idx', {}, 'mass', {}, 'p', {}, 'sig', {});
d = diff([false, mask, false]);
st = find(d == 1);
en = find(d == -1) - 1;
for k = 1:numel(st)
    idx = st(k):en(k);
    clus(k).idx = idx;
    clus(k).mass = sum(pvals(idx));
    clus(k).p = min(pvals(idx));
    clus(k).sig = true;
end
end


function t = paired_tstats(D)
n = size(D, 2);
mu = mean(D, 2)';
se = std(D, 0, 2)' ./ sqrt(n);
t = zeros(size(mu));
ok = se > 0;
t(ok) = mu(ok) ./ se(ok);
end


function clus = form_t_clusters(tstat, tcrit)
tstat = tstat(:)';
clus = [runs_from_mask(tstat > tcrit, tstat), runs_from_mask(tstat < -tcrit, tstat)];
end


function clus = runs_from_mask(mask, tstat)
clus = struct('idx', {}, 'mass', {}, 'p', {}, 'sig', {});
d = diff([false, mask(:)', false]);
st = find(d == 1);
en = find(d == -1) - 1;
for k = 1:numel(st)
    idx = st(k):en(k);
    clus(k).idx = idx;
    clus(k).mass = sum(tstat(idx));
    clus(k).p = nan;
    clus(k).sig = false;
end
end


function m = max_abs_cluster_mass(tstat, tcrit)
clus = form_t_clusters(tstat, tcrit);
if isempty(clus)
    m = 0;
else
    m = max(abs([clus.mass]));
end
end


function overlay_sig_clusters(x, clus, col, yfrac)
x = x(:)';
if nargin < 3 || isempty(col)
    col = [0 0 0];
end
if nargin < 4 || isempty(yfrac)
    yfrac = 0.06;
end
yl = ylim;
ybar = yl(1) + yfrac * (yl(2) - yl(1));
for k = 1:numel(clus)
    if ~clus(k).sig
        continue;
    end
    idx = clus(k).idx;
    xx = x(idx);
    plot(xx, ybar * ones(size(xx)), 'Color', col, 'LineWidth', 4);
    if isfield(clus, 'p') && ~isempty(clus(k).p) && isfinite(clus(k).p)
        text(mean(xx), ybar, sprintf('p=%.3f', clus(k).p), ...
            'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', ...
            'FontSize', 8, 'Color', col);
    end
end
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

featlab = cell(1, num_feat);
for i = 1:num_feat
    if iscell(R.feature_types)
        featlab{i} = strrep(R.feature_types{i}, '_', ' ');
    else
        featlab{i} = strrep(strtrim(R.feature_types(i, :)), '_', ' ');
    end
end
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
    warning('ShowFig8: feature values not found. Re-run TSKCCA or keep P.matfile accessible.');
    return;
end

num_cmb = get_num_cmb(R);
num_name = R.R.num_name;
num_tstamp = R.num_tstamp;
num_feat = R.R.num_f_features;
num_show = numel(compo_idx);
x = R.x(:)';
Colors = {'red', 'blue', 'green', 'magenta', 'cyan', 'black', 'yellow'};
featlab = cell(1, num_feat);
for i = 1:num_feat
    if iscell(R.feature_types)
        featlab{i} = strrep(R.feature_types{i}, '_', ' ');
    else
        featlab{i} = strrep(strtrim(R.feature_types(i, :)), '_', ' ');
    end
end

Kf = zeros(size(feats, 1), size(feats, 1), num_feat);
ori_deg = [];
if isfield(R, 'ori_deg') && ~isempty(R.ori_deg)
    ori_deg = R.ori_deg;
elseif isfield(OUT, 'out') && isfield(OUT.out, 'ori_deg')
    ori_deg = OUT.out.ori_deg;
end
for m = 1:num_feat
    if iscell(R.feature_types)
        fname = R.feature_types{m};
    else
        fname = R.feature_types(m, :);
    end
    n = lower(strtrim(fname));
    isori = ~isempty(strfind(n, 'ori')) && isempty(strfind(n, 'curv'));
    if isori && ~isempty(ori_deg)
        Kf(:, :, m) = center_kernel_show(compute_axial_rbf_kernel_show(ori_deg));
    else
        Kf(:, :, m) = center_kernel_show(compute_rbf_kernel_show(feats(:, m)));
    end
end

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
                    if std(feats(:, m)) > 0 && std(Tf) > 0
                        tmp = corrcoef(feats(:, m), Tf);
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
    feats = double(Tp.R.features);
    return;
end
if ~(isfield(Tp, 'P') && isfield(Tp.P, 'matfile') && exist(Tp.P.matfile, 'file'))
    return;
end
Din = load(Tp.P.matfile);
allf = double(Din.Out.features);
alln = Din.Out.feature_types;
nsel = size(feature_types, 1);
feats = zeros(size(allf, 1), nsel);
for i = 1:nsel
    if iscell(feature_types)
        name = strtrim(feature_types{i});
    else
        name = strtrim(feature_types(i, :));
    end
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
    feats(:, i) = allf(:, hit);
end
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
name = char(strtrim(name));
end


function labs = get_feat_labels(ft, n)
labs = cell(1, n);
for i = 1:n
    labs{i} = strrep(get_feat_name(ft, i), '_', ' ');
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
if size(X, 1) == 1
    X = X(:);
end
nm = lower(char(name));
isori = ~isempty(strfind(nm, 'ori')) && isempty(strfind(nm, 'curv')) && size(X, 2) == 1;
for p = 1:n
    xa = X(i1(p), :);
    xb = X(i2(p), :);
    if isori && max(abs(X(:))) > 1.5
        th = abs(mod(xa, 180) - mod(xb, 180));
        d(p) = min(th, 180 - th);
    else
        d(p) = sqrt(sum((xa - xb).^2));
    end
end
end


function K = compute_rbf_kernel_show(X)
if size(X, 1) == 1
    X = X(:);
end
D = pdist2(X, X, 'euclidean').^2;
sigma = median(reshape(D, 1, []));
K = exp(-D / (2 * sigma^2));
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
