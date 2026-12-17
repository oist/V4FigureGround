function [U,D,V,E]=MatDecomp_Sparse_nonneg(X,c1,c2,k)
% this function returns non-negative singular matrix decomposition 
% with L1 reg.
%
% [U,D,V,E]=MatDecomp_Sparse_nonneg(X,K)
%
% inputs:
% X :n*p matrix
% k :specified #components
% c1,c2:upper bound of L1 norm
%
% outputs:
% U :n*k matrix
% D :k*k matrix whose diagnal elements are singular values
% V :p*k matrix

[n,p]=size(X);

if ~exist('k','var') 
    k=min(n,p);
end

U=zeros(n,k);
D=zeros(k,k);
V=zeros(p,k);

for i=1:k
   [X,d,u,v]=SparseSingleMD(X,c1,c2); 
   D(i,i)=d;
   U(:,i)=u;
   V(:,i)=v;
end
E=X;
[d,id]=sort(diag(D),'descend');
D=diag(d);
U=U(:,id);
V=V(:,id);
end


function  [X,d,u,v]=SparseSingleMD(X,c1,c2)
% this function returns rank-1 non-negative singular value decomposition 
% with L1 reg.
%
% [X,d,u,v]=SparseSinglMD(X)
%
% X:input
% c1,c2:upper bound of L1 norm
%
% d:first singular value
% u,v:first singular vectors

nn=1;
tol=1e-4;
MaxIt=10000;

%initilize
if ~any(isfinite(X(:))) || max(abs(X(:))) == 0
    u = ones(size(X, 1), 1) / sqrt(size(X, 1));
    v = ones(size(X, 2), 1) / sqrt(size(X, 2));
    d = 0;
    return;
end
X(~isfinite(X)) = 0;
[~,~,v_old]=svds(X,1);
if isempty(v_old) || ~all(isfinite(v_old)) || norm(v_old, 2) == 0
    v_old = ones(size(X, 2), 1);
end
v_old=abs(v_old/norm(v_old,2));
xv = X*v_old;
nxv = norm(xv,2);
if nxv == 0 || ~isfinite(nxv)
    u = ones(size(X, 1), 1) / sqrt(size(X, 1));
    v = v_old;
    d = 0;
    return;
end
u_old=xv/nxv;

for i=1:MaxIt
    %update u
    argu=X*v_old;
    lmbd1=BinarySearch(argu,c1,nn);
    su=l1_softth(argu,lmbd1);
    su(su<0)=0;
    nsu = norm(su,2);
    if nsu == 0 || ~isfinite(nsu)
        su = max(argu, 0);
        nsu = norm(su, 2);
    end
    if nsu == 0 || ~isfinite(nsu)
        u = u_old;
    else
        u=su/nsu;
    end
    %update v
    argv=X'*u;
    lmbd2=BinarySearch(argv,c2,nn);
    sv=l1_softth(argv,lmbd2);
    sv(sv<0)=0;
    nsv = norm(sv,2);
    if nsv == 0 || ~isfinite(nsv)
        sv = max(argv, 0);
        nsv = norm(sv, 2);
    end
    if nsv == 0 || ~isfinite(nsv)
        v = v_old;
    else
        v=sv/nsv;
    end
    if norm(u_old-u,2)<tol && norm(v_old-v,2)<tol
        break;
    end
    u_old=u;
    v_old=v;
end

d=u'*X*v;
X=X-d*u*v';
end
