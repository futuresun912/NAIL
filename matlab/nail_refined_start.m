function [views,rows,warm,rel] = nail_refined_start(X,Y,Ox,Oy,opts)
%NAIL_REFINED_START Build a centered feature kernel and estimate weak labels.
% [views,rows,warm,rel] = nail_refined_start(X,Y,Ox,Oy,opts)
% Only rows selected by Ox and labels selected by Oy are used. Each returned
% feature matrix contains the observed rows of that view in source order.
% rel is a row vector of view reliabilities, normalized to sum to one.
% opts.ridge defaults to 8, opts.maxDim to 50. Setting opts.variant to
% 'uniform' averages observed view kernels with equal weights.
% opts.mode='transfer' sets ridge to 4 by default, transfers soft label
% residuals through the kernel, then conditions on remaining residuals.
% In this mode opts.nonempty defaults to false and can be enabled for
% datasets with a guaranteed positive label in every sample.
if nargin<5, opts=struct(); end
if ~isscalar(opts) || ~isstruct(opts)
    error('NAIL:Options','opts must be a scalar structure.');
end
if ~iscell(X) || isempty(X) || ~ismatrix(Y) || isempty(Y) || ~isreal(Y)
    error('NAIL:Data','Expected a cell of real views and a real label matrix.');
end
[n,c] = size(Y);
m = numel(X);
if ~isequal(size(Ox),[n,m]) || ~isequal(size(Oy),[n,c]) || ...
        ~all(Ox(:)==0 | Ox(:)==1) || ~all(Oy(:)==0 | Oy(:)==1)
    error('NAIL:Mask','Expected binary n x m and n x c masks.');
end
Ox = logical(Ox); Oy = logical(Oy);
if ~all(any(Ox,2)) || ~all(any(Ox,1)) || ~any(Oy(:))
    error('NAIL:Empty','Require one view per row, data per view and some observed labels.');
end
observed = Y(Oy);
if ~all(ismember(observed,[-1,0,1]))
    error('NAIL:Label','Observed labels must be 0/1 or -1/+1.');
end
y = zeros(n,c); y(Oy) = observed>0;
known = double(Oy);
prior = (sum(y,1)+0.5)./(sum(known,1)+1);
opts.transfer=isfield(opts,'mode') && strcmpi(opts.mode,'transfer');
if ~isfield(opts,'ridge')
    if opts.transfer, opts.ridge=4; else, opts.ridge=8; end
end
if opts.transfer
    if ~isfield(opts,'nonempty'), opts.nonempty=false; end
    if ~isfield(opts,'propagate'), opts.propagate=true; end
    if ~isfield(opts,'sharpen'), opts.sharpen=true; end
    validateattributes(opts.nonempty,{'logical'},{'scalar'});
    validateattributes(opts.propagate,{'logical'},{'scalar'});
    validateattributes(opts.sharpen,{'logical'},{'scalar'});
end
if ~isfield(opts,'maxDim'), opts.maxDim=50; end
opts.adaptive=~(isfield(opts,'variant') && strcmp(opts.variant,'uniform'));
validateattributes(opts.ridge,{'numeric'},{'scalar','real','finite','positive'});
validateattributes(opts.maxDim,{'numeric'},{'scalar','positive','finite','integer'});
[views,rows,K,rel] = prepare_views(X,Ox,y,known,prior,opts);
if opts.transfer
    warm = transfer_start(K,y,known,prior,opts);
    return
end
f = feature_scores(K,y,known,prior,opts.ridge);
clear K
if c<=16
    correction = conditional(y,known,prior,f,0.1,0.5);
elseif c<=32
    correction = association(y,known,prior,f,6,0.25,0);
else
    correction = association(y,known,prior,f,4,0.05,0.5);
end
warm = min(1-1e-4,max(1e-4,prior+f+correction));
end

function warm=transfer_start(K,y,known,prior,o)
% Transfer estimates only during initialization. The optimizer's label
% mask never includes the soft entries.
c=size(y,2);
if c<=16
    [A,d]=conditional_map(y,known,prior,0.1);
    estimate=@(r) condition_rows(A,d,r,known);
    scale=1.5;
else
    if c<=32
        [delta,denom]=association_map(y,known,prior,6,0.25);
    else
        [delta,denom]=association_map(y,known,prior,4,0.05);
    end
    estimate=@(r) (r*delta)./denom;
    scale=2;
end
seen=any(known,2);
residual=(y-prior).*known;
rhs=residual(seen,:);
if o.propagate
    soft=estimate(residual).*(1-known);
    rhs=rhs+soft(seen,:);
end
G=K(seen,seen);
G(1:size(G,1)+1:end)=diag(G)+o.ridge;
coef=G\rhs;
f=zeros(size(y));
% K_LL * coef equals rhs - ridge * coef on the labeled rows.
f(seen,:)=rhs-o.ridge*coef;
if any(~seen), f(~seen,:)=K(~seen,seen)*coef; end
correction=estimate((y-prior-f).*known);
warm=min(1-1e-4,max(1e-4,prior+scale*f+correction));
if o.nonempty
    % Approximate conditioning on at least one missing positive, restricted
    % to partially labeled rows without any observed positive.
    rows=seen & ~all(known,2) & ~any(y,2);
    if any(rows)
        missing=~known(rows,:);
        p=warm(rows,:);
        mass=max(0.1,1-prod(1-p.*missing,2));
        adjusted=min(1-1e-4,p./mass);
        p(missing)=adjusted(missing);
        warm(rows,:)=p;
    end
end
end

function [views,rows,K,rel] = prepare_views(X,Ox,y,known,prior,o)
[n,m]=size(Ox);
target = (y-prior).*known./sqrt(prior.*(1-prior)+0.03);
T = target*target';
T(1:n+1:end)=0;
parts = cell(1,m);
views = cell(1,m);
rows = cell(1,m);
align = zeros(1,m);
for v=1:m
    x=X{v};
    if ~ismatrix(x) || size(x,1)~=n || size(x,2)==0 || ~isreal(x)
        error('NAIL:View','Misaligned feature view %d.',v);
    end
    ix=find(Ox(:,v));
    rows{v}=ix;
    wide = size(x,2)>128;
    if wide
        a=single(x(ix,:));
    else
        a=double(x(ix,:));
    end
    if ~all(isfinite(a(:)))
        error('NAIL:View','Nonfinite observed entries in view %d.',v);
    end
    if (wide || m>=4) && min(a(:))>=0
        a=sqrt(a./max(sum(a,2),1e-12));
        a=a-mean(a,1);
    else
        a=max(-4,min(4,standardize(a)));
    end
    g=double(a*a');
    d=diag(g);
    dist=max(d+d'-2*g,0);
    dist(1:numel(ix)+1:end)=0;
    h=exp(-dist/max(mean(dist(:)),1e-8));
    mu=mean(h,1);
    h=h+mean(mu)-mu'-mu;
    h=h/max(mean(diag(h)),1e-8);
    % Exclude self-pairs in both factors of the alignment.
    t=T(ix,ix);
    energy=max(1e-12,sum(h(:).^2)-sum(diag(h).^2));
    align(v)=sum(h(:).*t(:))/(sqrt(energy*sum(t(:).^2))+1e-12);
    parts{v}=h;
    if wide
        a=project(a,min(o.maxDim,size(a,2)));
    end
    views{v}=0.5+max(-3,min(3,standardize(a)))/6;
end
if o.adaptive
    strength=max(align,0);
    rel=strength+0.5*mean(strength)+0.001;
    rel=rel/sum(rel);
    if o.transfer && o.sharpen && m>=4
        rel=rel.^4;
        rel=rel/sum(rel);
    end
else
    rel=ones(1,m)/m;
end
K=zeros(n);
for v=1:m
    ix=rows{v};
    K(ix,ix)=K(ix,ix)+rel(v)*parts{v};
end
scale=sqrt(double(Ox)*rel');
K=K./(scale*scale');
end

function b=project(a,h)
% Deterministic signed projection. No random state or missing rows required.
j=(1:size(a,2))';
v=1:h;
signs=sign(sin(j*(v*1.61803398875+0.37)+j.^2*0.13579+v.^2*0.31831));
b=double(a*(single(signs)/single(sqrt(h))));
end

function a=standardize(a)
a=(a-mean(a,1))./max(std(a,1,1),1e-8);
end

function f=feature_scores(K,y,known,prior,ridge)
seen=any(known,2);
A=K(seen,seen);
A(1:size(A,1)+1:end)=diag(A)+ridge;
rhs=(y(seen,:)-prior).*known(seen,:);
f=(K(:,seen)*(A\rhs)).*(nnz(seen)./max(sum(known,1),1));
end

function z=association(y,known,prior,f,shrink,reg,sub)
[delta,denom]=association_map(y,known,prior,shrink,reg);
z=(((y-prior-sub*f).*known)*delta)./denom;
end

function [delta,denom]=association_map(y,known,prior,shrink,reg)
% Shrink the positive-versus-negative differences to the column priors.
joint=y'*y;
present=y'*known;
count=known'*known;
delta=(joint+shrink*prior)./(present+shrink) ...
    -(present'-joint+shrink*prior)./(count-present+shrink);
delta(1:size(y,2)+1:end)=0;
denom=1+reg*(known*abs(delta));
end

function z=conditional(y,known,prior,f,shrink,sub)
[A,d]=conditional_map(y,known,prior,shrink);
z=condition_rows(A,d,(y-prior-sub*f).*known,known);
end

function [A,d]=conditional_map(y,known,prior,shrink)
% Pairwise covariances can be indefinite under missingness. Floor the
% eigenvalues before conditioning each row on its available labels.
c=size(y,2);
r=(y-prior).*known;
covar=(r'*r)./max(known'*known,1);
d=sqrt(max(diag(covar),0.01))';
corr=covar./d'./d;
corr(1:c+1:end)=1;
[V,D]=eig((corr+corr')/2);
A=(V.*max(diag(D)',0.01))*V'+shrink*eye(c);
end

function z=condition_rows(A,d,residual,known)
residual=residual./d;
z=zeros(size(known));
idx=find(any(known,2));
for i=idx'
    ix=find(known(i,:));
    coeff=A(ix,ix)\residual(i,ix)';
    z(i,:)=coeff'*A(ix,:);
end
z=z.*d.*(1-known);
end
