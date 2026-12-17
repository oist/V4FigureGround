function F_myTSKCCA_show
% Display TSKCCA output 

thisdir = fileparts(mfilename('fullpath'));
addpath(thisdir);
addpath(fullfile(thisdir, 'third_party', 'TSKCCA'));

names = {'allori', 'allcrv', 'close', 'symmet'};


P.kccainputfile = fullfile(thisdir, '..', '..', 'Data', 'KCCA', 'kcca_inputs.mat');
P.ll_filename = fullfile(thisdir, '..', '..', 'Data', 'GPFA_out', 'llf','lat5_ll.h5');

    
for i =1:size(names, 2)

    P.filename =fullfile(thisdir, '..', '..', 'Data', 'KCCA', ['lat5_',names{1, i},'.mat']);
    P.permfilename = fullfile(thisdir, '..', '..', 'Data', 'KCCA', ['lat5_perm_',names{1, i},'.mat']);
    P.outputfilename=fullfile(thisdir, '..', '..', 'Figs/Fig5/',names{1, i});
    

    P.Fig_projected.n_perm =1000;
    P.Fig_projected.alpha = 0.05;
    P.Fig_projected.lkn_thres = [0.755, 0.745];

    P.Fig_mirrdist.n_perm =1000;
    P.Fig_mirrdist.alpha = 0.05;
    P.Fig_mirrdist.latents =[1];
    P.Fig_mirrdist.lkn_thres = [0.755, 0.745];
    P.Fig_mirrdist.runs = [];
    P.Fig_mirrdist.zscore = true;
    P.Fig_mirrdist.zscore_per_time = true;
    P.Fig_mirrdist.fdr=true;

    P.ll_softmax = false; 

    % Load lat5_*.mat. Drop duplicate canonical components, and attach related values. If P.permfilename is set,
    % also load permutation CC into R.pCC.
    R=LoadShapeData(P);

    % Pre-CCA Euclidean distance of each feature's input vector.
    % Comparison of High vs low PC.
    ShowFig_feature(R, P.outputfilename);

    
    % Euclidean distance between
    % mirror stimuli in the latents, as a time course. Comparison of
    % high/low PC. (runs only when the feature is allori)
    ShowFig_mirrdist(R, P.outputfilename);

    % HSIC of the kernels, d(t) = u' M v.
    % u is the feature-kernel weight, v the latent-kernel weight, M the HSIC matrix.
    % Mean ± SEM across sessions. 
    ShowFig_hsic(R, P.outputfilename);

    % Correlation between projected feature and latents in Fisher z (the mean of the permutation CC was subtracted). 
    % Mean ± SEM across sessions. Skipped when permutation data is not given.
    ShowFig_CC(R, P.outputfilename);

    % mirror distance of the neural projection.
    % weighted by log-likelihood.
    % Gray marks times whose pair-label permutation survives FDR. 
    ShowFig_projected(R, P.outputfilename);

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
if isfield(R, 'feature_types')
    Out.feature_types = normalize_feature_types(R.feature_types);
end
if isfield(R, 'features')
    Out.features = R.features;
end

end

function OUT = LoadShapeData(Pshow)

if ~isfield(Pshow, 'filename') || isempty(Pshow.filename)
    error('F_myTSKCCA_show: P.filename must be set.');
end
filename = Pshow.filename;
permfilename = '';
if isfield(Pshow, 'permfilename') && ~isempty(Pshow.permfilename)
    permfilename = Pshow.permfilename;
end
if isfield(Pshow, 'll_filename') && ~isempty(Pshow.ll_filename)
    ll = h5read(Pshow.ll_filename, '/mean_gain_nat_per_spike');
    Pshow.ll = double(ll(:));
end

Tp = load(filename);


Out = ShapeData(Tp.R, Tp.P);


if isfield(Tp, 'P')
    OUTP = Tp.P;
else
    OUTP = struct();
end
if ~isempty(Pshow)
    fns = fieldnames(Pshow);
    for i = 1:numel(fns)
        OUTP.(fns{i}) = Pshow.(fns{i});
    end
end

Info ={};
Info.m_ind_low = double(Tp.MirrInfo.m_ind_low+1);
Info.m_ind_high = double(Tp.MirrInfo.m_ind_high+1);
Info.m_ind_all = double(Tp.MirrInfo.m_ind_all+1);
Info.lkn = load_mirr_lkn_for_show(Tp, OUTP);


OUT.out = Out;
OUT.mirrinfo = Info;
OUT.P = OUTP;
OUT.Mus = load_mus_for_show(Tp, OUTP);
OUT.pCC = [];
if ~isempty(permfilename)
    if exist(permfilename, 'file')
        OUT.pCC = collect_perm_cc(permfilename);
    else
        warning('LoadShapeData: perm file not found: %s', permfilename);
    end
end


end

function ShowFig_feature(OUT, outfname)

% Euclidean distance between mirror stimuli in each feature's input vector.
% High PC (red) vs low PC (blue). Writes *_Fig_feature.pdf.

R = OUT.out;
MirrInfo = OUT.mirrinfo;
feats = R.features;
Pshow = OUT.P;

num_feat = R.R.num_f_features;
num_stim = size(R.R.Tf, 1);
featlab = get_feat_labels(R.feature_types, num_feat);
Xs = feature_vectors_show(feats, R.feature_types, Pshow, num_stim);

pairs = {MirrInfo.m_ind_high, MirrInfo.m_ind_low};
cols = {'red', 'blue'};
pairlab = {'high lkn', 'low lkn'};

dX = cell(num_feat, 2);
muX = zeros(num_feat, 2);
seX = zeros(num_feat, 2);
pX = nan(num_feat, 1);
dltX = nan(num_feat, 1);
for m = 1:num_feat
    name = get_feat_name(R.feature_types, m);
    for t = 1:2
        ind = pairs{t};
        dX{m, t} = euclid_pair_dist(Xs{m}, ind(:, 1), ind(:, 2), name);
        muX(m, t) = mean(dX{m, t});
        seX(m, t) = std(dX{m, t}) / sqrt(numel(dX{m, t}));
    end
    if numel(dX{m, 1}) > 0 && numel(dX{m, 2}) > 0
        [pX(m), dltX(m)] = ranksum_cliff(dX{m, 1}, dX{m, 2});
    end
end

fig = figure('Position', [80, 80, 900, 420]);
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
title('mirror dist per feature (input vector, pre-CCA)');
legend(h, pairlab, 'Location', 'best');
annotate_ranksum(pX, dltX);

exportgraphics(fig, [outfname, '_Fig_feature.pdf'], 'ContentType', 'vector');
close(fig);
end

function ShowFig_mirrdist(OUT, outfname)

% As latent mirror distace is same across features, create figure only when
% feature is allori
[~, stem] = fileparts(outfname);
if ~strcmp(stem, 'allori')
    return;
end
n_perm = OUT.P.Fig_mirrdist.n_perm;
alpha_perm = OUT.P.Fig_mirrdist.alpha;

lat_idx = require_fig_latents(OUT, 'Fig_mirrdist');
thres = require_fig_lkn_thres(OUT, 'Fig_mirrdist');
[ih, il] = fig13_pairs_from_lkn(OUT, thres);
run_idx = fig_runs_from_p(OUT, 'Fig_mirrdist');
do_zscore = fig_zscore_from_p(OUT, 'Fig_mirrdist');
zscore_per_time = fig_zscore_per_time_from_p(OUT, 'Fig_mirrdist');
show_precca_latent_euclid(OUT, outfname, n_perm, alpha_perm, lat_idx, 'Fig_mirrdist', ih, il, run_idx, do_zscore, zscore_per_time);
end

function ShowFig_hsic(OUT, outfname)

R=OUT.out;

num_name = R.R.num_name;
num_tstamp = R.num_tstamp;
num_cmb = get_num_cmb(R);
x = R.x(:)';

for c=1:num_cmb
d = zeros(num_tstamp, num_name);
for k = 1:num_name
    for j = 1:num_tstamp
        u = R.R.KWf(:, j, k, c); % feature kernel
        v = R.R.KWn(:, j, k, c); % neural latent kernel
        Mt = R.R.M(:, :, j, k); % HSIC
        d(j, k) = u' * Mt * v; % weighted HSIC 
    end
end

fig=figure();
pl = mean(d, 2)';
pl_e = std(d, [], 2)' ./ sqrt(num_name);
plot(x, pl, 'color', 'black');
hold on;
fill([x, fliplr(x)], [pl+pl_e, fliplr(pl-pl_e)], 'black', 'FaceAlpha', 0.3, 'EdgeColor', 'none');
title(['d(t) = u^T M v cmb', num2str(c)]);
ylabel('HSIC of selected kernels');
xlabel('time');
set(fig, 'Renderer', 'painters');
exportgraphics(fig, [outfname, cmb_suffix(c, num_cmb), '_Fig_hsic.pdf'], 'ContentType', 'vector');
close(fig);
end

end

function ShowFig_CC(OUT, outfname)
% Fisher z |CC| minus permutation baseline only (*_Fig_CC_fisherz_excess.pdf).

R=OUT.out;

num_compo = R.R.num_compo;
num_name = R.R.num_name;
num_cmb = get_num_cmb(R);

% needs permutation test result to show the figure
has_perm = isfield(OUT, 'pCC') && ~isempty(OUT.pCC);
xsec = R.x(:)';
if ~has_perm
    warning('ShowFig_CC: permutation CC not found; fisherz_excess skipped.');
    return;
end

for c=1:num_cmb
fig=figure(Position=[328 792 577 527]);
ct=1;
for i=1:num_compo
    subplot(1, 1, ct);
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
    plot(x, mu, 'Color', 'red', 'LineWidth', 1.5);
    plot(x, zeros(size(x)), 'Color', [0.5 0.5 0.5], 'LineStyle', '--');
    ylabel('atanh(|CC|) - atanh(|CC|_{perm})');
    xlabel('time(sec)');
    title(['Fisher z |CC| - perm baseline (compo:', num2str(i-1), ', cmb:', num2str(c), ')']);
    ylim([-0.01, 1.0])
    ct=ct+1;
end
exportgraphics(fig, [outfname, cmb_suffix(c, num_cmb), '_Fig_CC_fisherz_excess.pdf'], 'ContentType', 'vector');
close(fig);
end
end

function ShowFig_projected(OUT, outfname)

n_perm = OUT.P.Fig_projected.n_perm;
alpha_perm = OUT.P.Fig_projected.alpha;

R=OUT.out;
MirrInfo = OUT.mirrinfo;

num_compo_show = min(3, size(R.R.Tn, 2));
num_cmb = get_num_cmb(R);
num_name = R.R.num_name;
x = R.x(:)';
nH = size(MirrInfo.m_ind_high, 1);
nL = size(MirrInfo.m_ind_low, 1);
perm_idx = make_pair_label_perms(nH + nL, n_perm, 42);
ll_use = fig_ll_from_p(OUT, 'Fig_projected', 1:num_name, num_name);
use_sm = fig_ll_softmax_from_p(OUT, 'Fig_projected');

if isempty(ll_use)
    warning('ShowFig_projected: P.Fig_projected.ll (or P.ll) not set; LL-weighted figure skipped.');
    return;
end
if use_sm
    wlab_ll = 'LL-weighted (softmax)';
else
    wlab_ll = 'LL-weighted (w\propto ll)';
end
for c=1:num_cmb
    export_fig5_neural(outfname, c, num_cmb, x, R.R.Tn, MirrInfo, num_compo_show, ...
        num_name, perm_idx, nH, alpha_perm, ll_use, wlab_ll, '_llw', use_sm);
end

end





function show_precca_latent_euclid(OUT, outfname, n_perm, alpha_perm, lat_idx, tag, ih, il, run_idx, do_zscore, zscore_per_time)
R = OUT.out;
MirrInfo = OUT.mirrinfo;
Mus_all = double(OUT.Mus);
sz = size(Mus_all);
if numel(sz) < 4
    sz(end+1:4) = 1;
end
num_name_all = sz(1);
nstim = sz(2);
num_tstamp = sz(3);
num_lat_all = sz(4);
if nargin < 9 || isempty(run_idx)
    run_idx = 1:num_name_all;
end
run_idx = unique(run_idx(:)', 'stable');
ll_use = fig_ll_from_p(OUT, tag, run_idx, num_name_all);
num_name = numel(run_idx);
Mus_all = reshape(Mus_all(run_idx, :, :, :), [num_name, nstim, num_tstamp, num_lat_all]);
if isempty(lat_idx)
    lat_idx = 1:num_lat_all;
end
lat_idx = unique(lat_idx(:)', 'stable');
nuse = numel(lat_idx);
Mus = reshape(Mus_all(:, :, :, lat_idx), [num_name, nstim, num_tstamp, nuse]);

x = R.x(:)';
if numel(x) ~= num_tstamp
    x = (1:num_tstamp);
end
if nargin < 7 || isempty(ih) || isempty(il)
    ih = MirrInfo.m_ind_high;
    il = MirrInfo.m_ind_low;
end
nh = size(ih, 1);
nl = size(il, 1);
do_zscore = logical(do_zscore(1));
zscore_per_time = logical(zscore_per_time(1));

Z = zscore_mus_for_show(Mus, do_zscore, zscore_per_time);

dH = zeros(nh, num_tstamp, num_name);
dL = zeros(nl, num_tstamp, num_name);
for k = 1:num_name
    for j = 1:num_tstamp
        Zt = reshape(Z(k, :, j, :), [nstim, nuse]);
        dvec_h = zeros(nh, 1);
        dvec_l = zeros(nl, 1);
        for i = 1:nuse
            z = Zt(:, i);
            dvec_h = dvec_h + (z(ih(:, 1)) - z(ih(:, 2))).^2;
            dvec_l = dvec_l + (z(il(:, 1)) - z(il(:, 2))).^2;
        end
        dH(:, j, k) = sqrt(dvec_h);
        dL(:, j, k) = sqrt(dvec_l);
    end
end

lat_str = sprintf('%d-', lat_idx);
lat_str = lat_str(1:end-1);
th = [];
if isfield(OUT, 'P') && isfield(OUT.P, 'Fig_mirrdist') && isfield(OUT.P.Fig_mirrdist, 'lkn_thres')
    th = OUT.P.Fig_mirrdist.lkn_thres(:)';
end
run_str = sprintf('%d-', run_idx);
run_str = run_str(1:end-1);
if do_zscore && zscore_per_time
    zlab = 'zscore per time';
elseif do_zscore
    zlab = 'zscore pool time';
else
    zlab = 'no zscore';
end
fbase = [outfname, '_Fig_mirrdist'];
if numel(th) == 2
    latlab = sprintf('latents [%s]  LKN>=%g / <=%g  nH=%d nL=%d  runs [%s]  %s', ...
        strrep(lat_str, '-', ' '), th(1), th(2), nh, nl, strrep(run_str, '-', ' '), zlab);
else
    latlab = sprintf('latents [%s]  nH=%d nL=%d  runs [%s]  %s', ...
        strrep(lat_str, '-', ' '), nh, nl, strrep(run_str, '-', ' '), zlab);
end
ylab = sprintf('Euclid latents [%s]', strrep(lat_str, '-', ' '));

perm_idx = make_pair_label_perms(nh + nl, n_perm, 42);
if isempty(ll_use)
    warning('%s: P.%s.ll (or P.ll) not set; LL-weighted figure skipped.', tag, tag);
    return;
end
show_fig13_ll_summary(x, dH, dL, ll_use, perm_idx, nh, ...
    alpha_perm, fbase, ylab, latlab, fig_ll_softmax_from_p(OUT, tag));
end

function export_fig5_neural(outfname, c, num_cmb, x, Tn, MirrInfo, num_compo_show, ...
    num_name, perm_idx, nH, alpha_perm, wrun, wlab, suffix, use_softmax)
if nargin < 15 || isempty(use_softmax)
    use_softmax = false;
end
fig = figure('Position', [100, 100, 500, 500]);
for i = 1:num_compo_show
    subplot(1, num_compo_show, i);
    hold on;
    [~, ~, dH, dL] = fig5_run_pair_means(Tn, MirrInfo, i, c, num_name, numel(x));
    dH_p = collapse_runs_for_pairs(dH, wrun, use_softmax);
    dL_p = collapse_runs_for_pairs(dL, wrun, use_softmax);
    h1 = plot_pair_mean_sem(x, dH_p, 'red');
    h2 = plot_pair_mean_sem(x, dL_p, 'blue');
    p = perm_lkn_pair_label_diff(dH, dL, perm_idx, nH, wrun, use_softmax);
    q = fdr_bh_adjust(p);
    title(sprintf('compo %d  neural side (Tn)\nmirror |T(a)-T(b)|  cmb%d  %s  pair SEM\nFDR min q=%.4f  n_{q<%g}=%d', ...
        i, c, wlab, min(q), alpha_perm, sum(q < alpha_perm)));
    xlabel('time(sec)');
    if i == 1
        ylabel('mean mirror diff');
        legend([h1, h2], {'high lkn', 'low lkn'}, 'Location', 'best');
    end
    overlay_fig5_perm(x, q, alpha_perm);
end
set(fig, 'Renderer', 'painters');
exportgraphics(fig, [outfname, cmb_suffix(c, num_cmb), '_Fig_projected', suffix, '.pdf'], ...
    'ContentType', 'vector');
close(fig);
end

function Dw = collapse_runs_for_pairs(D, wrun, use_softmax)
% D: npair x ntime x nrun -> npair x ntime after equal or LL-weighted run mean.
if nargin < 3 || isempty(use_softmax)
    use_softmax = false;
end
nrun = size(D, 3);
np = size(D, 1);
nt = size(D, 2);
if nargin < 2 || isempty(wrun)
    Dw = reshape(mean(D, 3), [np, nt]);
else
    w = ll_run_weights(wrun, use_softmax);
    Dw = reshape(reshape(D, [np * nt, nrun]) * w, [np, nt]);
end
end

function h = plot_pair_mean_sem(x, d, col)
pl = squeeze(mean(d, 1));
pl = pl(:)';
n = size(d, 1);
pe = squeeze(std(d, [], 1)) ./ sqrt(max(n, 1));
pe = pe(:)';
fill([x, fliplr(x)], [pl + pe, fliplr(pl - pe)], col, 'FaceAlpha', 0.3, 'EdgeColor', 'none');
h = plot(x, pl, 'Color', col);
end

function [d1, d2, dH, dL] = fig5_run_pair_means(T, MirrInfo, icompo, icmb, num_name, nt)
% Previous Fig_projected summary: for each run, mean |T(a)-T(b)| over pairs.
% d1/d2: nrun x ntime (plot). dH/dL: npair x ntime x nrun (permutation).
ih = MirrInfo.m_ind_high;
il = MirrInfo.m_ind_low;
nH = size(ih, 1);
nL = size(il, 1);
d1 = zeros(num_name, nt);
d2 = zeros(num_name, nt);
dH = zeros(nH, nt, num_name);
dL = zeros(nL, nt, num_name);
for k = 1:num_name
    pl1 = abs(T(ih(:, 1), icompo, :, k, icmb) - T(ih(:, 2), icompo, :, k, icmb));
    pl2 = abs(T(il(:, 1), icompo, :, k, icmb) - T(il(:, 2), icompo, :, k, icmb));
    pl1 = reshape(pl1, [nH, nt]);
    pl2 = reshape(pl2, [nL, nt]);
    dH(:, :, k) = pl1;
    dL(:, :, k) = pl2;
    v1 = squeeze(mean(pl1, 1));
    v2 = squeeze(mean(pl2, 1));
    d1(k, :) = v1(:)';
    d2(k, :) = v2(:)';
end
end

function lat_idx = require_fig_latents(OUT, field)
if ~(isfield(OUT, 'P') && isfield(OUT.P, field) ...
        && isfield(OUT.P.(field), 'latents') && ~isempty(OUT.P.(field).latents))
    error('F_myTSKCCA_show: P.%s.latents must be set explicitly.', field);
end
lat_idx = OUT.P.(field).latents;
end

function run_idx = fig_runs_from_p(OUT, field)
run_idx = [];
if ~(isfield(OUT, 'P') && isfield(OUT.P, field) ...
        && isfield(OUT.P.(field), 'runs') && ~isempty(OUT.P.(field).runs))
    return;
end
run_idx = OUT.P.(field).runs;
end

function ll = fig_ll_from_p(OUT, field, run_idx, n_all)
ll = [];
v = [];
if isfield(OUT, 'P') && isfield(OUT.P, field) ...
        && isfield(OUT.P.(field), 'll') && ~isempty(OUT.P.(field).ll)
    v = double(OUT.P.(field).ll(:));
elseif isfield(OUT, 'P') && isfield(OUT.P, 'll') && ~isempty(OUT.P.ll)
    v = double(OUT.P.ll(:));
end
if isempty(v)
    return;
end
if numel(v) == n_all
    ll = v(run_idx);
elseif numel(v) == numel(run_idx)
    ll = v;
else
    error('F_myTSKCCA_show: P.%s.ll / P.ll length %d must be %d (all runs) or %d (selected runs).', ...
        field, numel(v), n_all, numel(run_idx));
end
end

function use_sm = fig_ll_softmax_from_p(OUT, field)
use_sm = false;
if isfield(OUT, 'P') && isfield(OUT.P, 'll_softmax') && ~isempty(OUT.P.ll_softmax)
    use_sm = logical(OUT.P.ll_softmax(1));
end
if nargin >= 2 && ~isempty(field) ...
        && isfield(OUT, 'P') && isfield(OUT.P, field) ...
        && isfield(OUT.P.(field), 'll_softmax') && ~isempty(OUT.P.(field).ll_softmax)
    use_sm = logical(OUT.P.(field).ll_softmax(1));
end
end

function w = ll_run_weights(ll, use_softmax)
ll = double(ll(:));
if any(~isfinite(ll))
    error('F_myTSKCCA_show: GPFA ll weights must be finite.');
end
if nargin < 2 || isempty(use_softmax)
    use_softmax = false;
end
if use_softmax
    z = ll - max(ll);
    w = exp(z);
    w = w / sum(w);
    return;
end
if all(ll > 0)
    w = ll / sum(ll);
    return;
end
u = ll - min(ll);
if sum(u) == 0
    w = ones(size(ll)) / numel(ll);
else
    w = u / sum(u);
end
end

function do_zscore = fig_zscore_from_p(OUT, field)
do_zscore = logical(OUT.P.(field).zscore(1));
end

function zscore_per_time = fig_zscore_per_time_from_p(OUT, field)
zscore_per_time = logical(OUT.P.(field).zscore_per_time(1));
end

function thres = require_fig_lkn_thres(OUT, field)
if ~(isfield(OUT, 'P') && isfield(OUT.P, field) ...
        && isfield(OUT.P.(field), 'lkn_thres') && ~isempty(OUT.P.(field).lkn_thres))
    error('F_myTSKCCA_show: P.%s.lkn_thres must be set explicitly.', field);
end
thres = OUT.P.(field).lkn_thres(:)';
if numel(thres) ~= 2
    error('F_myTSKCCA_show: P.%s.lkn_thres must be [high, low].', field);
end
if thres(1) < thres(2)
    error('F_myTSKCCA_show: P.%s.lkn_thres(1) (high) must be >= lkn_thres(2) (low).', field);
end
end

function Z = zscore_mus_for_show(Mus, do_zscore, zscore_per_time)
[num_name, nstim, num_tstamp, nuse] = size(Mus);
Z = zeros(size(Mus));
if do_zscore && ~zscore_per_time
    for k = 1:num_name
        for i = 1:nuse
            X = reshape(Mus(k, :, :, i), nstim, num_tstamp);
            mu = mean(X(:));
            s = std(X(:), 0);
            if s == 0 || isnan(s)
                Z(k, :, :, i) = 0;
            else
                Z(k, :, :, i) = (X - mu) / s;
            end
        end
    end
    return;
end
for k = 1:num_name
    for j = 1:num_tstamp
        for i = 1:nuse
            z = reshape(Mus(k, :, j, i), [], 1);
            if do_zscore
                s = std(z, 0);
                if s == 0 || isnan(s)
                    z = zeros(size(z));
                else
                    z = (z - mean(z)) / s;
                end
            end
            Z(k, :, j, i) = z;
        end
    end
end
end

function [ih, il] = fig13_pairs_from_lkn(OUT, thres)
if ~(isfield(OUT, 'mirrinfo') && isfield(OUT.mirrinfo, 'lkn') && ~isempty(OUT.mirrinfo.lkn))
    error('F_myTSKCCA_show: MirrInfo.lkn not found. Put it in kcca_inputs Out.MirrInfo.lkn.');
end
if ~(isfield(OUT.mirrinfo, 'm_ind_all') && ~isempty(OUT.mirrinfo.m_ind_all))
    error('F_myTSKCCA_show: MirrInfo.m_ind_all is required for Fig_mirrdist LKN thresholds.');
end
lkn = double(OUT.mirrinfo.lkn(:));
pairs = OUT.mirrinfo.m_ind_all;
if numel(lkn) == size(pairs, 1)
    pv = lkn;
else
    if max(pairs(:)) > numel(lkn)
        error('F_myTSKCCA_show: MirrInfo.lkn length %d does not cover pair indices.', numel(lkn));
    end
    pv = lkn(pairs(:, 1));
end
ih = pairs(pv >= thres(1), :);
il = pairs(pv <= thres(2), :);
if isempty(ih) || isempty(il)
    error('F_myTSKCCA_show: no pairs at P.Fig_mirrdist.lkn_thres=[%g, %g] (n_high=%d, n_low=%d).', ...
        thres(1), thres(2), size(ih, 1), size(il, 1));
end
end

function perm_idx = make_pair_label_perms(nP, n_perm, seed)
% Each row is a permutation of pair indices (high/low labels shuffled).
rng(seed, 'twister');
perm_idx = zeros(n_perm, nP);
for b = 1:n_perm
    perm_idx(b, :) = randperm(nP);
end
end

function p = perm_lkn_pair_label_diff(dH, dL, perm_idx, nH, wrun, use_softmax)
% Pointwise permutation p for T(t) = mean_run(mean_pair_H - mean_pair_L).
% If wrun is given, T(t) = sum_k w_k (mean_pair_H - mean_pair_L)_k.
% perm_idx rows shuffle pair labels; first nH of each row are "high".
if nargin < 5
    wrun = [];
end
if nargin < 6 || isempty(use_softmax)
    use_softmax = false;
end
D = cat(1, dH, dL);
n_perm = size(perm_idx, 1);
nt = size(D, 2);
nrun = size(D, 3);
if isempty(wrun)
    w = ones(nrun, 1) / nrun;
else
    w = ll_run_weights(wrun, use_softmax);
end
muH = mean(dH, 1);
muL = mean(dL, 1);
T_obs = reshape(reshape(muH - muL, [nt, nrun]) * w, [1, nt]);
T_perm = zeros(n_perm, nt);
for b = 1:n_perm
    ih = perm_idx(b, 1:nH);
    il = perm_idx(b, nH+1:end);
    mH = mean(D(ih, :, :), 1);
    mL = mean(D(il, :, :), 1);
    T_perm(b, :) = reshape(reshape(mH - mL, [nt, nrun]) * w, [1, nt]);
end
p = (1 + sum(T_perm >= T_obs, 1)) / (n_perm + 1);
p = p(:);
end

function overlay_fig5_perm(x, q, alpha)
% Mark times with BH-FDR q < alpha, and write q at each time.
q = q(:);
x = x(:)';
n = numel(x);
if numel(q) ~= n
    n = min(n, numel(q));
    x = x(1:n);
    q = q(1:n);
end
sig = q < alpha;
yl = ylim;
span = yl(2) - yl(1);
if span <= 0
    span = 1;
end
if any(sig)
    y0 = yl(1) + 0.04 * span;
    plot(x(sig), y0 * ones(sum(sig), 1), 'k.', 'MarkerSize', 12);
end
y_txt = yl(2) + 0.04 * span;
text(x(1), y_txt, 'q ', 'HorizontalAlignment', 'right', ...
    'VerticalAlignment', 'middle', 'FontSize', 7, 'Color', [0.2 0.2 0.2], ...
    'Clipping', 'off');
for t = 1:n
    if sig(t)
        col = [0.75 0 0];
        fw = 'bold';
    else
        col = [0.25 0.25 0.25];
        fw = 'normal';
    end
    text(x(t), y_txt, sprintf('%.3f', q(t)), ...
        'HorizontalAlignment', 'left', 'VerticalAlignment', 'middle', ...
        'FontSize', 6, 'Rotation', 90, 'Color', col, 'FontWeight', fw, ...
        'Clipping', 'off');
end
ylim([yl(1), yl(2) + 0.30 * span]);
end

function padj = fdr_bh_adjust(p)
% Benjamini-Hochberg FDR across time points (returns q-values).
p = p(:)';
n = numel(p);
[ps, ord] = sort(p);
adj = min(1, ps .* n ./ (1:n));
for i = (n - 1):-1:1
    adj(i) = min(adj(i), adj(i + 1));
end
padj = zeros(size(p));
padj(ord) = adj;
padj = padj(:);
end

function pCC = collect_perm_cc(permfilename)
% CC is perm x component x time x session x kernel combination.
Tp = load(permfilename);
pCC = [];
if isfield(Tp, 'CC') && ~isempty(Tp.CC)
    pCC = Tp.CC;
    return;
end
if ~isfield(Tp, 'R') || isempty(Tp.R)
    warning('collect_perm_cc: CC not found in %s', permfilename);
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

function X = perm_fisherz_sessmean(pCC, icompo, cmb)
% atanh(|CC|) within each session, then the session mean: nperm x ntime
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

function show_fig13_ll_summary(x, dH, dL, ll_use, perm_idx, nh, ...
    alpha_perm, fbase, ylab, latlab, use_softmax)
% LL-weighted across runs, then pair mean ± SEM.
if nargin < 11 || isempty(use_softmax)
    use_softmax = false;
end
dH_p = collapse_runs_for_pairs(dH, ll_use, use_softmax);
dL_p = collapse_runs_for_pairs(dL, ll_use, use_softmax);
p = perm_lkn_pair_label_diff(dH, dL, perm_idx, nh, ll_use, use_softmax);
q = fdr_bh_adjust(p);

fig = figure('Position', [50, 50, 900, 420]);
hold on;
h1 = plot_pair_mean_sem(x, dH_p, 'red');
h2 = plot_pair_mean_sem(x, dL_p, 'blue');
xlabel('time(sec)');
ylabel(ylab);
if use_softmax
    wlab = 'softmax';
else
    wlab = 'w\propto ll';
end
title(sprintf(['mirror dist  %s  LL-weighted (%s) then pair SEM\n', ...
    'FDR min q=%.4f  n_{q<%g}=%d'], ...
    latlab, wlab, min(q), alpha_perm, sum(q < alpha_perm)));
legend([h1, h2], ...
    {'high lkn (LL-w, pair SEM)', 'low lkn (LL-w, pair SEM)'}, ...
    'Location', 'best');
overlay_fig5_perm(x, q, alpha_perm);

set(fig, 'Renderer', 'painters');
exportgraphics(fig, [fbase, '_llsum.pdf'], 'ContentType', 'vector');
close(fig);
end

function lkn = load_mirr_lkn_for_show(Tp, Pshow)
lkn = [];
matfile = show_input_matfile(Pshow, false);
if ~isempty(matfile)
    Din = load(matfile);
    if isfield(Din, 'Out') && isfield(Din.Out, 'MirrInfo') ...
            && isfield(Din.Out.MirrInfo, 'lkn') && ~isempty(Din.Out.MirrInfo.lkn)
        lkn = double(Din.Out.MirrInfo.lkn(:));
        return;
    end
end
if isfield(Tp, 'MirrInfo') && isfield(Tp.MirrInfo, 'lkn') && ~isempty(Tp.MirrInfo.lkn)
    lkn = double(Tp.MirrInfo.lkn(:));
end
end

function Mus = load_mus_for_show(Tp, Pshow)
Mus = [];
matfile = show_input_matfile(Pshow, true);
if ~isempty(matfile)
    Din = load(matfile);
    if isfield(Din, 'Out') && isfield(Din.Out, 'Mus') && ~isempty(Din.Out.Mus)
        Mus = Din.Out.Mus;
        return;
    end
    error('F_myTSKCCA_show: Mus not found in P.kccainputfile: %s', matfile);
end
if isfield(Tp, 'R') && isfield(Tp.R, 'Mus') && ~isempty(Tp.R.Mus)
    Mus = Tp.R.Mus;
end
end

function matfile = show_input_matfile(Pshow, required)
matfile = '';
if nargin < 2
    required = false;
end
if ~(isfield(Pshow, 'kccainputfile') && ~isempty(Pshow.kccainputfile))
    if required
        error('F_myTSKCCA_show: P.kccainputfile (kcca_inputs) must be set explicitly.');
    end
    return;
end
matfile = resolve_input_matfile(Pshow.kccainputfile);
if isempty(matfile)
    error('F_myTSKCCA_show: P.kccainputfile not found: %s', char(Pshow.kccainputfile));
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


function [p, delta] = ranksum_cliff(x, y)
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
