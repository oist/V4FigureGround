function CC=F_myTSKCCA_perm(P, indices)
% Permutation version of the same computation as F_myTSKCCA.
% Reorders the neural kernel Kn along stimuli (the feature kernel Kf stays fixed).
% The saved file contains CC and P. Coefficients, projections, and HSIC weights are not stored.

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
    error('F_myTSKCCA_perm: indices must have %d columns (nstim).', nstim);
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

D = load(P.matfile);

Out = D.Out;
names = P.targetfeatures;
if ischar(names)
    names = cellstr(names);
end
names = names(:);

if ~isstruct(Out.features)
    error('F_myTSKCCA: Out.features must be a struct (kcca_inputs.mat). Histogram features: F_myTSKCCA2.');
end

feat_struct = Out.features;
if isfield(Out, 'Mus') && ~isempty(Out.Mus)
    nstim = size(Out.Mus, 2);
else
    nstim = [];
end
nfeat = numel(names);
X = zeros(nstim, nfeat);
for i = 1:nfeat
    name = names{i};
    if ~isfield(feat_struct, name)
        error('F_myTSKCCA: feature ''%s'' not found in Out.features. Use F_myTSKCCA2 for histogram features.', name);
    end
    x = double(getfield(feat_struct, name));
    if iscell(x) || (~ismatrix(x)) || (numel(x) ~= nstim)
        error('F_myTSKCCA: ''%s'' is not a per-stimulus scalar (numel=%d, nstim=%d). Use F_myTSKCCA2.', name, numel(x), nstim);
    end
    x = x(:);
    % As in kcca_inputs1: z-score scalars before the RBF (std uses 1/N).
    ok = isfinite(x);
    xz = zeros(size(x));
    if any(ok)
        mu = mean(x(ok));
        s = std(x(ok), 0);
        if ~(s == 0 || isnan(s))
            xz(ok) = (x(ok) - mu) / s;
        end
    end
    X(:, i) = xz;
end
Out.features = X;
Out.feature_types = char(names(:));

Out = select_mus_latents(Out, P);

display('selected')
display(Out.feature_types)
if isfield(Out, 'latents')
    display(['latents ', num2str(Out.latents)]);
end

end

function K = compute_rbf_kernel(X, sigma)
    if size(X, 1) == 1
        X = X(:);  % column vector (N x 1)
    end
    D = pdist2(X, X, 'euclidean').^2;
    sigma = median(reshape(D,1,[]));
    %disp(['sigma is median of the distance...', num2str(sigma)]);
    K = exp(-D / (2 * sigma^2));
end

function tf = feat_name_is(n, target)
tf = strcmp(n, lower(strtrim(char(target))));
end

function Kcs = center_kernels(Ks)
% Center each kernel matrix in a 3D array Ks of size (N x N x M)

[N, ~, M] = size(Ks);
H = eye(N) - ones(N) / N;
Kcs = zeros(N, N, M);

for m = 1:M
    Kcs(:, :, m) = H * Ks(:, :, m) * H;
end
end

function Out = CreateKernels(D, P)

num_lat = D.num_lat;
num_name = D.num_name;
num_tstamp = D.num_tstamp;
num_stim = size(D.features, 1);
num_feat = size(D.features, 2);

Kf = zeros(num_stim, num_stim, num_feat);
for i=1:num_feat
    n = D.feature_types(i, :);
    if iscell(n)
        n = n{1};
    end
    n = lower(strtrim(char(n)));
    x = D.features(:, i);
    if feat_name_is(n, 'normalized_symmetry')
        display(['Euclidean RBF kernel: ', n]);
        Kf(:,:,i)=compute_rbf_kernel(x, P.kernel_sigma);
    elseif feat_name_is(n, 'closure')
        display(['Euclidean RBF kernel: ', n]);
        Kf(:,:,i)=compute_rbf_kernel(x, P.kernel_sigma);
    elseif feat_name_is(n, 'lkn')
        display(['Euclidean RBF kernel: ', n]);
        Kf(:,:,i)=compute_rbf_kernel(x, P.kernel_sigma);
    else
        display(['Euclidean RBF kernel (unlisted name): ', n]);
        Kf(:,:,i)=compute_rbf_kernel(x, P.kernel_sigma);
    end
end

Kn = zeros(num_stim, num_stim, num_lat, num_tstamp, num_name);
for k=1:num_name
    for j=1:num_tstamp
        for i=1:num_lat
            Tp=compute_rbf_kernel(zscore(D.Mus(k, :, j, i)), P.kernel_sigma);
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
        error('F_myTSKCCA: P.latents must be integer indices in 1:%d.', nlat);
    end
end
Out.Mus = reshape(Out.Mus(:, :, :, lat_idx), [sz(1), sz(2), sz(3), numel(lat_idx)]);
Out.num_lat = numel(lat_idx);
Out.latents = lat_idx;
end
