function optK=getOptKernel(K,d)
% this function returns weighted summation of base kernels
%
% optK=getOptKernel(K,d,r)
%
% inputs:
% d :weight vector of base kernels

[N1,N2,N3]=size(K);
d = d(:);
d(~isfinite(d)) = 0;
if all(d == 0)
    d = ones(N3, 1) / N3;
end

optK=zeros(N1,N2);
for i=1:N3
    Ki = K(:,:,i);
    Ki(~isfinite(Ki)) = 0;
    optK=optK+Ki*d(i);
end
optK(~isfinite(optK)) = 0;
end
