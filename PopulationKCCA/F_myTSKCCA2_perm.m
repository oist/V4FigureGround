function CC=F_myTSKCCA2_perm(P, indices)
% Permutation version of the same computation as F_myTSKCCA2.
% Reorders the neural kernel Kn along stimuli (the feature kernel Kf stays fixed).
% The saved file contains CC and P. Coefficients, projections, and HSIC weights are not stored.
%
% ex Parameters
%P.outputfilename=['/Users/yukako/V4_patch/FromAka/....mat'] ;
%P.kernel_sigma = '';% sigma is determined by the data
%P.TSKCCA.No_Prj = 3; % the number of canonical variables
%P.TSKCCA.No_Cmb = 1; number of kernel combinations (sparse SVD of HSIC)
%specification
%P.TSKCCA.c1= 1.2; %sparse parameter for kernel selection
%P.TSKCCA.c2= 1.2;
%P.TSKCCA.kappa= 0.00001;%0.02; %regularization parameter for KCCA
%P.matfile =['/Users/yukako/V4_patch/FromAka/....mat'] ;

if ~isfield(P, 'num_perm') || isempty(P.num_perm)
    P.num_perm = size(indices, 1);
end
D = GetData(P);
K0 = CreateKernels(D, P);
nstim = size(K0.Kn, 1);
if size(indices, 2) ~= nstim
    error('F_myTSKCCA2_perm: indices must have %d columns (nstim).', nstim);
end
% CC is perm x component x time x session x kernel combination.
% The last size is written explicitly so a combination count of 1 stays a dimension.
num_compo = P.TSKCCA.No_Prj;
if ~isfield(P.TSKCCA, 'No_Cmb') || isempty(P.TSKCCA.No_Cmb)
    num_cmb = 1;
else
    num_cmb = P.TSKCCA.No_Cmb;
end
sz = [num_compo, D.num_tstamp, D.num_name, num_cmb];
CC = zeros([P.num_perm, sz]);
for i = 1:P.num_perm
    display(['perm ', num2str(i), '/', num2str(P.num_perm)]);
    ind = indices(i, :);
    K = K0;
    K.Kn = K0.Kn(ind, ind, :, :, :);
    cc = runTSKCCA(D, K, P);
    CC(i, :, :, :, :) = reshape(cc, [1, sz]);
end
save(P.outputfilename, "CC", "P", "-mat", '-v7.3');
end

function Out = GetData(P)
% Load the requested features from the input .mat and pack histogram cells and scalars.

D = load(P.matfile);

Out = D.Out;
features = Out.features;

% select features use
num_features = length(P.targetfeatures);


Tp_feature = cell(num_features, 1);
for i=1:num_features
    if(strcmp(P.targetfeatures{1, i}, 'all_curvature'))
        crv = getfield(features, 'all_curvature');
        err = getfield(features, 'all_curvature_err');
        alen = get_curvature_arclen(features);
        nstim = numel_stim_cell(crv);
        tp = cell(nstim, 1);
        for j = 1:nstim
            cj = cell_item(crv, j);
            ej = cell_item(err, j);
            cj = cj(:);
            ej = ej(:);
            aj = cell_item(alen, j);
            aj = aj(:);
            n = min([numel(cj), numel(ej), numel(aj)]);
            % error threshold: compare err/arc_length with P.curve_err_thres
            nerr = curve_err_norm(ej(1:n), aj);
            ind = find(nerr < P.curve_err_thres);
            tp{j, 1} = cj(ind);
        end
        Tp_feature{i, 1}=tp;


    elseif(strcmp(P.targetfeatures{1, i}, 'all_orientation'))
        tpori=getfield(features, 'all_energy');
        nstim = size(tpori, 1);
        if iscell(tpori)
            nstim = numel_stim_cell(tpori);
        end
        tp = cell(nstim, 1);
        for j = 1:nstim
            if iscell(tpori)
                tp{j, 1} = cell_item(tpori, j);
            else
                tp{j, 1} = squeeze(tpori(j, :, :));
            end
        end
        Tp_feature{i, 1}=tp;
    else
        error('F_myTSKCCA2: ''%s'' is a scalar feature. Use F_myTSKCCA.', P.targetfeatures{1, i});
    end
end

Out.features = Tp_feature;
Out.feature_types = P.targetfeatures;
Out.feature_type = P.targetfeatures;
if isfield(features, 'oris') && ~isempty(features.oris)
    Out.gabor_n_ori = numel(features.oris);
end
if isfield(features, 'scale') && ~isempty(features.scale)
    Out.gabor_n_scale = numel(features.scale);
end
Out = select_mus_latents(Out, P);
if isfield(Out, 'latents')
    display(['latents ', num2str(Out.latents)]);
end

end

function alen = get_curvature_arclen(features)
% all_curvature_arclen from kcca_inputs3 (arc length per stimulus and curve). Errors if missing.
if ~(isstruct(features) && isfield(features, 'all_curvature_arclen'))
    error('myTSKCCA2: missing Out.features.all_curvature_arclen. Use kcca_inputs3.mat (or a mat that contains arc length).');
end
alen = features.all_curvature_arclen;
if isempty(alen)
    error('myTSKCCA2: Out.features.all_curvature_arclen is empty.');
end
end

function nerr = curve_err_norm(ej, aj)
% Divide fitting error by arc length so curves of different lengths can be compared.
ej = double(ej(:));
if isempty(aj)
    error('myTSKCCA2: arc length is missing for a stimulus; cannot normalize curvature error.');
end
aj = double(aj(:));
n = min(numel(ej), numel(aj));
ej = ej(1:n);
aj = aj(1:n);
aj(~isfinite(aj) | aj <= 0) = NaN;
nerr = ej ./ aj;
end

function K = compute_rbf_kernel(X, sigma)
% RBF kernel from between-stimulus Euclidean distances of a 1D feature (sigma is the median).
    if size(X, 1) == 1
        X = X(:);  % column vector (N x 1)
    end
    X = double(X);
    X(~isfinite(X)) = 0;
    D = pdist2(X, X, 'euclidean').^2;
    sigma = median(D(isfinite(D)));
    if isempty(sigma) || ~isfinite(sigma) || sigma == 0
        sigma = 1;
    end
    K = exp(-D / (2 * sigma^2));
    K(~isfinite(K)) = 0;
end

function x = zscore_stim(x)
% Z-score across stimuli (non-finite values become 0).
x = double(x(:));
ok = isfinite(x);
if ~any(ok)
    x = zeros(size(x));
    return;
end
mu = mean(x(ok));
s = std(x(ok), 0);
if s == 0 || isnan(s)
    x = zeros(size(x));
    return;
end
x(ok) = (x(ok) - mu) / s;
x(~ok) = 0;
end

function K = compute_rbf_kernel_nd(X)
% RBF kernel from Euclidean distances of histogram vectors (N stimuli x D bins).
% X: N stimuli x D hist bins
X = double(X);
X(~isfinite(X)) = 0;
D2 = pdist2(X, X, 'euclidean').^2;
sigma = median(D2(isfinite(D2)));
if isempty(sigma) || ~isfinite(sigma) || sigma == 0
    sigma = 1;
end
K = exp(-D2 / (2 * sigma^2));
K(~isfinite(K)) = 0;
end


function H = gabor_energy_hists_circ(feat, P, D)
% Turn Gabor energy into an L1 histogram, circularly smooth only the orientation axis, and return it.
nstim_f = numel(feat);
nori = P.hist_n_ori;
if nargin >= 3 && isfield(D, 'gabor_n_ori') && ~isempty(D.gabor_n_ori)
    nori = D.gabor_n_ori;
end
w = [1 2 1];
dim = 0;
for j = 1:nstim_f
    h = feat{j};
    if ~isempty(h)
        dim = numel(h);
        break;
    end
end
if dim == 0
    H = ones(nstim_f, 1);
    return;
end
H = zeros(nstim_f, dim);
warned = false;
for j = 1:nstim_f
    h = feat{j};
    if isempty(h)
        H(j, :) = ones(1, dim) / dim;
        continue;
    end
    h = double(h);
    h(~isfinite(h)) = 0;
    h(h < 0) = 0;
    [Hsc, ok] = energy_as_scale_ori(h, nori, dim);
    if ok
        for s = 1:size(Hsc, 1)
            Hsc(s, :) = circ_smooth_1d(Hsc(s, :), w);
        end
        v = Hsc(:);
    else
        if ~warned
            warning(['F_myTSKCCA2: all_energy size is not n_scale x n_ori ', ...
                '(n_ori=%d). Circular ori smooth skipped.'], nori);
            warned = true;
        end
        v = h(:);
    end
    if numel(v) < dim
        v(dim, 1) = 0;
    else
        v = v(1:dim);
    end
    s = sum(v);
    if s == 0
        v = ones(dim, 1) / dim;
    else
        v = v / s;
    end
    H(j, :) = v';
end
end


function [Hsc, ok] = energy_as_scale_ori(h, nori, dim)
% Reshape energy to n_scale x n_ori (orientation along columns).
ok = false;
Hsc = [];
nori = double(nori(1));
if ~(isfinite(nori) && nori >= 2 && nori == round(nori))
    return;
end
if size(h, 1) > 1 && size(h, 2) > 1
    if size(h, 2) == nori
        Hsc = h;
        ok = true;
        return;
    end
    if size(h, 1) == nori
        Hsc = h';
        ok = true;
        return;
    end
end
v = h(:);
if numel(v) ~= dim
    if numel(v) < dim
        v(dim, 1) = 0;
    else
        v = v(1:dim);
    end
end
if mod(numel(v), nori) ~= 0
    return;
end
nsc = numel(v) / nori;
Hsc = reshape(v, [nsc, nori]);
ok = true;
end


function y = circ_smooth_1d(x, w)
% Periodic 1D smoothing. The length of w must be odd.
x = double(x(:)');
w = double(w(:)');
if numel(x) < 2 || numel(w) < 2
    y = x;
    return;
end
sw = sum(w);
if sw == 0
    y = x;
    return;
end
w = w / sw;
k = numel(w);
n = numel(x);
if mod(k, 2) == 0
    error('F_myTSKCCA2: smoothing weight length must be odd.');
end
pad = (k - 1) / 2;
xp = [x((n - pad + 1):n), x, x(1:pad)];
y = conv(xp, w, 'valid');
end

function n = numel_stim_cell(C)
% Number of stimuli in a row or column cell.
if size(C, 1) == 1
    n = size(C, 2);
else
    n = size(C, 1);
end
end

function v = cell_item(C, j)
% Contents of stimulus j from a row or column cell.
if size(C, 1) == 1
    v = C{1, j};
else
    v = C{j, 1};
end
end

function n = infer_num_stim(features)
% If Mus is missing, infer the stimulus count from the feature cell or vector.
feat = features{1, 1};
if iscell(feat)
    n = numel(feat);
else
    n = numel(feat);
end
end

function Kcs = center_kernels(Ks)
% Center each N x N kernel (H K H).
% Center each kernel matrix in a 3D array Ks of size (N x N x M)

[N, ~, M] = size(Ks);
H = eye(N) - ones(N) / N;
Kcs = zeros(N, N, M);

for m = 1:M
    Kcs(:, :, m) = H * Ks(:, :, m) * H;
end
end

function Out = CreateKernels(D, P)
% Build the feature subkernels Kf and the latent subkernels Kn, center them, and return them.

num_lat = D.num_lat;
num_name = D.num_name;
num_tstamp = D.num_tstamp;
num_feat = numel(D.features);
if isfield(D, 'Mus')
    num_stim = size(D.Mus, 2);
else
    num_stim = infer_num_stim(D.features);
end

if ~isfield(P, 'hist_n_ori') || isempty(P.hist_n_ori)
    P.hist_n_ori = 18;
end
if ~isfield(P, 'hist_n_crv') || isempty(P.hist_n_crv)
    P.hist_n_crv = 15;
end

ft = D.feature_types;

Kf = zeros(num_stim, num_stim, num_feat);
for i=1:num_feat
    name = ft{1, i};
    if isempty(name)
        name = ft{i, 1};
    end
    feat = D.features{i, 1};
    if strcmp(name, 'all_curvature')
        display(['1D hist kernel (curvature): ', name]);
        nstim_f = numel(feat);
        ncrv = P.hist_n_crv;
        allc = [];
        for j = 1:nstim_f
            pts = feat{j};
            if isempty(pts)
                continue;
            end
            if size(pts, 2) >= 1 && ~isvector(pts)
                pts = pts(:, 1);
            end
            allc = [allc; pts(:)]; %#ok<AGROW>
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
        H = zeros(nstim_f, ncrv);
        for j = 1:nstim_f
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
        Kf(:,:,i) = compute_rbf_kernel_nd(H);
    elseif strcmp(name, 'all_orientation')
        display(['2D hist kernel (gabor energy, circ-smooth ori): ', name]);
        H = gabor_energy_hists_circ(feat, P, D);
        Kf(:,:,i) = compute_rbf_kernel_nd(H);
    else
        error('F_myTSKCCA2: ''%s'' is a scalar feature. Use F_myTSKCCA.', name);
    end
end

Kn = zeros(num_stim, num_stim, num_lat, num_tstamp, num_name);
for k=1:num_name
    for j=1:num_tstamp
        for i=1:num_lat
            Tp=compute_rbf_kernel(zscore_stim(D.Mus(k, :, j, i)), P.kernel_sigma);
            Kn(:,:, i, j,  k)=center_kernels(Tp);
        end
    end
end

Out.Kf = center_kernels(Kf);
Out.Kn = Kn;
end

function CC = runTSKCCA(D, K, P)
% Canonical correlations only: component x time x session x kernel combination.
num_compo = P.TSKCCA.No_Prj;
if ~isfield(P.TSKCCA, 'No_Cmb') || isempty(P.TSKCCA.No_Cmb)
    num_cmb = 1;
else
    num_cmb = P.TSKCCA.No_Cmb;
end
num_name = D.num_name;
num_tstamp = D.num_tstamp;

CC = zeros([num_compo, num_tstamp, num_name, num_cmb]);
for k=1:num_name
    for j=1:num_tstamp
        display(['sess_', num2str(k), ' time_', num2str(j)]);
        r = TSKCCA(K.Kf, K.Kn(:,:, :, j, k), P.TSKCCA);
        for c=1:num_cmb
            CC(:, j, k, c) = r(:, c);
        end
    end
end
end


function Out = select_mus_latents(Out, P)
if ~isfield(Out, 'Mus') || isempty(Out.Mus)
    return;
end
sz = size(Out.Mus);
if numel(sz) < 4
    sz(end+1:4) = 1;
end
nlat = sz(4);
if ~isfield(P, 'latents') || isempty(P.latents)
    lat_idx = 1:nlat;
else
    lat_idx = unique(P.latents(:)', 'stable');
    if any(lat_idx < 1 | lat_idx > nlat | lat_idx ~= round(lat_idx))
        error('F_myTSKCCA2: P.latents must be integer indices in 1:%d.', nlat);
    end
end
Out.Mus = reshape(Out.Mus(:, :, :, lat_idx), [sz(1), sz(2), sz(3), numel(lat_idx)]);
Out.num_lat = numel(lat_idx);
Out.latents = lat_idx;
end

