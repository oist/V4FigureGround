function [r,U,V,As,Bs,M, Ta, Tb]=TSKCCA(Ks,Kc,param)
% this function performs Two-Stage KCCA
%
% [r,U,V,As,Bs,M]=TSKCCA(Ks,Kc,param)
%
% inputs:
% Ks :series of sub-kernel matrices (NxNxMs)
% Kc :series of sub-kernel matrices (NxNxMc)
% param :
%   No_Prj :the number of canonical variables
%   No_Cmb :the number of combinations of kernels
%   c1,c2  :sparse parameter for kernel selection
%   kappa  :regularization parameter for KCCA
%   frovnormalization : if true, Frobenius-normalize mixed kernels before KCCA
% outputs:
% r  :correlation coefficients
% U  :weight of sub-kernels (MsxNo_Cmb)
% V  :weight of sub-kernels (McxNo_Cmb)
% As/Bs :coefficient of KCCA (NxNo_Prj
% Ta/b : projected data 
if ~exist('param')
    param.No_Prj=1;
    param.No_Cmb=1;
    param.c1=1.2;
    param.c2=1.2;
    param.kappa=0.02;
end
if ~isfield(param,'No_Prj')
    param.No_Prj=1;
end
if ~isfield(param,'No_Cmb')
    param.No_Cmb=1;
end
if ~isfield(param,'c1')
    param.c1=1.2;
end
if ~isfield(param,'c2')
    param.c2=1.2;
end
if ~isfield(param,'kappa')
    param.kappa=0.02;
end
if ~isfield(param,'frovnormalization') || isempty(param.frovnormalization)
    param.frovnormalization = false;
end

r=zeros(param.No_Prj,param.No_Cmb);
As=cell(1,param.No_Cmb);
Bs=cell(1,param.No_Cmb);
Ta=cell(1,param.No_Cmb);
Tb=cell(1,param.No_Cmb);


% HSIC ---- kernel weight selection 
M=Fnorm(Ks,Kc); %Fnorm returns HSIC value
M(~isfinite(M)) = 0;
[U,~,V,~]=MatDecomp_Sparse_nonneg(M,param.c1,param.c2,param.No_Cmb); % get weight for kernel 
U = repair_kernel_weights(U);
V = repair_kernel_weights(V);

for Cmb=1:param.No_Cmb
    optKs=getOptKernel(Ks,U(:,Cmb)); % using weight, get optimal kernel 
    optKc=getOptKernel(Kc,V(:,Cmb));
    if frovnorm_on(param)
        ns = norm(optKs, 'fro');
        nc = norm(optKc, 'fro');
        if ns > 0
            optKs = optKs / ns;
        end
        if nc > 0
            optKc = optKc / nc;
        end
    end
    [~,A,B]=KCCA(optKs,optKc,param); %A and B is projection matrix
    As{Cmb}=A; % projection matrix 
    Bs{Cmb}=B;
    r(:,Cmb)=diag(corr(optKs*A,optKc*B));
    Ta{Cmb} = optKs*A;% added by yy
    Tb{Cmb} = optKc*B;% added by yy
end

end

function W = repair_kernel_weights(W)
W(~isfinite(W)) = 0;
W(W < 0) = 0;
for i = 1:size(W, 2)
    nrm = norm(W(:, i), 2);
    if nrm == 0 || ~isfinite(nrm)
        W(:, i) = ones(size(W, 1), 1) / sqrt(size(W, 1));
    else
        W(:, i) = W(:, i) / nrm;
    end
end
end

function tf = frovnorm_on(param)
v = param.frovnormalization;
if ischar(v) || isstring(v)
    tf = strcmpi(strtrim(char(v)), 'true');
    return;
end
tf = logical(v);
end

