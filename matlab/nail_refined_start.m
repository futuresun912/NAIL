function [views,rows,warm,rel,shift] = nail_refined_start(X,Y,Ox,Oy,opts)
%NAIL_REFINED_START Build a centered feature kernel and estimate weak labels.
% [views,rows,warm,rel] = nail_refined_start(X,Y,Ox,Oy,opts)
% Only rows selected by Ox and labels selected by Oy are used. Each returned
% feature matrix contains the observed rows of that view in source order.
% rel is a row vector of view reliabilities, normalized to sum to one.
% opts.ridge defaults to 8, opts.maxDim to 50. Setting opts.variant to
% 'uniform' averages observed view kernels with equal weights.
% opts.mode='transfer' sets ridge to 4 by default, transfers soft label
% residuals through the kernel, then conditions on remaining residuals.
% opts.mode='evidence' adjusts the conditional correction up to 16 labels,
% and uses observed label likelihoods and a diagonal kernel correction
% for larger label spaces. Mode 'joint' uses the same initialization.
% Mode 'balanced' uses the observed label fractions to adjust both
% estimates above 32 labels. Mode 'support' also compares positive and
% negative conditional likelihoods for 17 to 32 labels (v7).
% Mode 'context' propagates the resulting observed-label evidence and
% compresses nonnegative histograms for 17 to 32 labels. Above 32 labels
% it adapts the blend of feature and label evidence to each entry.
% Mode 'calibrated' uses one pseudo-observation and adjusts missing-label
% mass at 17 to 32 labels. It also compresses histograms above 32 labels
% and uses a fixed blend on rows with no label observations.
% Mode 'recall' adds a support-dependent adjustment above 32 labels.
% With nonempty it mixes in a sharpened single-positive hypothesis on
% rows without visible positives when there are 17 to 32 labels.
% Mode 'ranking' composes two RBF kernels above 32 labels and returns
% a correction for missing rare labels as the optional fifth output.
% It retains recall propagation. With nonempty and 17 to 32
% labels it uses visible positives to adjust the final conditional odds.
% Modes 'precision' and 'cardinality' use the same initialization as
% 'ranking'. The latter fuses the two RBF transforms above 32 labels.
% In all modes opts.nonempty defaults to false.
% Enable it only when every sample has at least one positive label.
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
opts.cardinality=isfield(opts,'mode') && strcmpi(opts.mode,'cardinality');
opts.ranking=opts.cardinality || (isfield(opts,'mode') && any(strcmpi(opts.mode,{'ranking','precision'})));
opts.recall=opts.ranking || (isfield(opts,'mode') && strcmpi(opts.mode,'recall'));
opts.calibrated=opts.recall || (isfield(opts,'mode') && strcmpi(opts.mode,'calibrated'));
opts.context=opts.calibrated || (isfield(opts,'mode') && strcmpi(opts.mode,'context'));
opts.evidence=opts.context || (isfield(opts,'mode') && ...
    any(strcmpi(opts.mode,{'evidence','joint','balanced','support'})));
opts.transfer=opts.evidence || (isfield(opts,'mode') && strcmpi(opts.mode,'transfer'));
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
shift=[];
[views,rows,K,rel] = prepare_views(X,Ox,y,known,prior,opts);
if opts.transfer
    [warm,shift] = transfer_start(K,y,known,prior,opts);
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

function [warm,shift]=transfer_start(K,y,known,prior,o)
shift=[];
% Transfer estimates only during initialization. The optimizer's label
% mask never includes the soft entries.
c=size(y,2);
support=o.context || strcmpi(o.mode,'support');
medium=c>16 && c<=32;
rankMedium=o.ranking && medium && o.nonempty;
if c<=16
    [A,d]=conditional_map(y,known,prior,0.1);
    estimate=@(r) condition_rows(A,d,r,known);
else
    if medium && o.context
        % Only the conditional probabilities are needed in this regime.
        [joint,present,count]=pair_counts(y,known);
    else
        if medium, shrink=6; reg=0.25; else, shrink=4; reg=0.05; end
        [delta,denom,joint,present,count]=association_map(y,known,prior,shrink,reg);
        estimate=@(r) (r*delta)./denom;
    end
    if rankMedium
        [logits,negative]=label_logits(y,known,prior,joint,present,count,true,true);
    elseif o.evidence
        logits=label_logits(y,known,prior,joint,present,count,support && medium,o.calibrated);
    end
end
seen=any(known,2);
residual=(y-prior).*known;
rhs=residual(seen,:);
if o.propagate
    if medium && o.context
        % Propagate bounded residuals on missing entries only. Reuse the
        % original log odds below when combining them with the ridge fit.
        raw=adjust_scores(1./(1+exp(-logits)),seen,y,known,o.nonempty);
        soft=min(0.2,max(-0.2,raw-prior)).*(1-known);
    else
        soft=estimate(residual).*(1-known);
    end
    rhs=rhs+soft(seen,:);
end
G=K(seen,seen);
G(1:size(G,1)+1:end)=diag(G)+o.ridge;
coef=G\rhs;
f=zeros(size(y));
% K_LL * coef equals rhs - ridge * coef on the labeled rows.
f(seen,:)=rhs-o.ridge*coef;
if any(~seen), f(~seen,:)=K(~seen,seen)*coef; end
if c<=16
    correction=estimate((y-prior-f).*known);
    if o.evidence, correction=1.1*correction; end
    warm=prior+1.5*f+correction;
elseif o.evidence
    if rankMedium
        % Propagation above uses recall's 0.75 weight. For the final
        % odds use 0.25 with a visible positive and 1.25 without one.
        havePositive=any(y,2);
        logits=logits+(0.5-havePositive).*negative;
    end
    balanced=c>32 && (support || strcmpi(o.mode,'balanced'));
    coverage=1;
    if balanced
        visible=mean(known,2);
        coverage=mean(visible(seen));
    end
    logits=evidence_logits(diag(K),o.ridge,f,rhs,seen,prior, ...
        logits,coverage,support && medium);
    if o.calibrated && medium
        % Compare predicted and prior positive counts on missing entries.
        % A common logit shift preserves each row's score ordering.
        missing=1-known;
        predicted=max(0.2,sum(missing./(1+exp(-logits)),2));
        expected=max(0.2,sum(missing.*prior,2));
        logits=logits-0.5*log(predicted./expected);
        if rankMedium
            % Shift less frequent labels only after the row mass adjustment.
            logits=logits+havePositive.*(prior-max(prior));
        end
    end
    warm=1./(1+exp(-logits));
    if c>32
        linear=min(1,max(0,prior+2*f+estimate((y-prior-f).*known)));
        if balanced
            % Use evidence to limit downward corrections. Only highly
            % observed rows receive the additional prior contribution.
            linear=max(linear,0.5*warm+max(visible-0.5,0).*prior);
        end
        if o.context
            % Reduce the influence of a small additive correction when
            % both estimates assign little probability to the label.
            blend=min(0.5,warm+linear);
            if o.calibrated, blend(~seen,:)=0.25; end
            warm=warm+blend.*(linear-warm);
        else
            warm=0.5*(warm+linear);
        end
    end
else
    warm=prior+2*f+estimate((y-prior-f).*known);
end
if o.ranking && c>32
    % Form a compact correction from the unboosted, calibrated scores.
    % Only observed positives in the target columns vote. Common labels
    % supply context. No n-by-n similarity matrix is needed.
    support=sum(y,1);
    target=support>0 & support<=5;
    source=support>5;
    if any(target) && any(source)
        base=adjust_scores(warm,seen,y,known,o.nonempty);
        z=base(:,source);
        p=mean(z,1);
        visible=logical(known(:,source));
        src=y(:,source);
        z(visible)=src(visible);
        z=(z-mean(z,1))./sqrt(p.*(1-p)+0.01);
        z=min(4,max(-3,z));
        z=z./(0.1+sqrt(sum(z.^2,2)));
        delta=(z*(z'*y(:,target))).*(0.25./sqrt(1+support(target)));
        delta(logical(known(:,target)))=0;
        shift=struct('target',target,'delta',delta);
    end
end
if o.recall && c>32
    % Apply the correction only where at least one positive was seen.
    % The exponent tends to one as the original score approaches zero.
    support=sum(y,1);
    ix=support>0;
    p=min(1-1e-4,max(1e-4,warm(:,ix)));
    power=1+(0.5+7.5./(5+support(ix))).*min(1,5*p);
    warm(:,ix)=1-(1-p).^power;
end
if o.recall && medium && o.nonempty
    % Use pre-conditioning probabilities and only missing entries.
    rows=~any(y,2) & ~all(known,2);
    missing=~known(rows,:);
    p=min(1-1e-4,max(1e-4,warm(rows,:)));
    odds=missing.*(p./(1-p)).^1.5;
    singlePos=odds./sum(odds,2);
    warm=adjust_scores(warm,seen,y,known,true);
    block=warm(rows,:);
    block(missing)=min(1-1e-4,0.5*(block(missing)+singlePos(missing)));
    warm(rows,:)=block;
else
    warm=adjust_scores(warm,seen,y,known,o.nonempty);
end
end

function warm=adjust_scores(warm,seen,y,known,nonempty)
warm=min(1-1e-4,max(1e-4,warm));
if nonempty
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

function [logits,negative]=label_logits(y,known,prior,joint,present,count,contrast,calibrated)
% Use each target's co-occurrence counts with visible positive and
% negative labels. The diagonal contributes zero log evidence.
c=size(y,2);
if c>32
    shrink=4;
elseif calibrated
    shrink=1;
else
    shrink=5;
end
co=(joint+shrink*prior)./(present+shrink);
co(1:c+1:end)=prior;
if contrast
    % Row j gives P(label i=1 | label j=0) on overlapping observations.
    den=(present'-joint+shrink*prior)./(count-present+shrink);
    den(1:c+1:end)=prior;
    pos=log(co./den)';
    neg=0.75*(log1p(-co')-log1p(-den'));
else
    pos=log(co')-log(prior');
    neg=log1p(-co')-log1p(-prior');
end
negative=(known-y)*neg;
evidence=(y*pos)./max(1,sum(y,2))+negative;
logits=log(prior./(1-prior))+evidence;
% Reuse the same product when ranking needs unweighted negative evidence.
if nargout>1 && contrast, negative=negative/0.75; end
end

function logits=evidence_logits(d,ridge,f,rhs,seen,prior,logits,coverage,contrast)
if numel(prior)<=32
    offset=0.03; center=1;
else
    offset=0.01*coverage^2; center=0.5;
end
% Diagonal approximation using the same right-hand side as the ridge
% solve. Rows excluded from that solve have no self influence.
leverage=d(seen)./(d(seen)+ridge+0.5);
f(seen,:)=(f(seen,:)-leverage.*rhs)./(1-leverage);
feature=min(8,max(-8,f.*(6./sqrt(prior.*(1-prior)+offset))));
% Limit extreme rows' influence on the column center only.
baseline=feature;
if contrast, baseline=min(2,max(-2,baseline)); end
logits=logits+feature-center*log(mean(exp(baseline),1));
end

function [views,rows,K,rel] = prepare_views(X,Ox,y,known,prior,o)
[n,m]=size(Ox);
if o.adaptive
    target=(y-prior).*known./sqrt(prior.*(1-prior)+0.03);
end
parts = cell(1,m);
views = cell(1,m);
rows = cell(1,m);
align = zeros(1,m);
fourthRoot=o.context && numel(prior)>16 && (numel(prior)<=32 || o.calibrated);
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
        if fourthRoot
            a=sqrt(a);
        end
        a=sqrt(a./max(sum(a,2),1e-12));
        a=a-mean(a,1);
    else
        a=max(-4,min(4,standardize(a)));
    end
    % Discard exactly zero columns for the Gram product and projection.
    % Preserve descriptor indices to keep the original projection signs.
    width=size(a,2);
    columns=[];
    if o.context && wide && numel(prior)>16
        active=find(any(a,1));
        if ~isempty(active) && 8*numel(active)<=7*width
            columns=active;
            a=a(:,columns);
        end
    end
    g=double(a*a');
    d=diag(g);
    dist=max(d+d'-2*g,0);
    dist(1:numel(ix)+1:end)=0;
    h=exp(-dist/max(mean(dist(:)),1e-8));
    if o.cardinality && numel(prior)>32
        % The first kernel has unit diagonal, so its squared distances
        % are 2*(1-h). Centering preserves them and scaling cancels in
        % the mean bandwidth. The floor combines the two 1e-8 guards.
        h=h-1;
        h=exp(h/max(-mean(h(:)),5e-17));
    end
    mu=mean(h,1);
    h=h+mean(mu)-mu'-mu;
    h=h/max(mean(diag(h)),1e-8);
    if o.ranking && ~o.cardinality && numel(prior)>32
        % RBF of distances in the original view kernel's feature space.
        d=diag(h);
        dist=max(d+d'-2*h,0);
        h=exp(-dist/max(mean(dist(:)),1e-8));
        mu=mean(h,1);
        h=h+mean(mu)-mu'-mu;
        h=h/max(mean(diag(h)),1e-8);
    end
    if o.adaptive, align(v)=alignment(h,target(ix,:)); end
    parts{v}=h;
    if wide
        a=project(a,min(o.maxDim,width),columns);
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
    parts{v}=[];
end
scale=sqrt(double(Ox)*rel');
K=K./scale;
K=K./scale';
end

function value=alignment(h,z)
% Compare off-diagonal entries. For few labels use the trace identity
% <H,ZZ'> = <Z,HZ> to avoid materializing a sample-by-sample label Gram.
d=diag(h);
energy=max(1e-12,h(:)'*h(:)-d'*d);
if 8*size(z,2)<size(z,1)
    gram=z'*z;
    total=gram(:)'*gram(:);
    norm2=sum(z.^2,2);
    off=total-norm2'*norm2;
    if off>1e-10*total
        hz=h*z;
        value=(z(:)'*hz(:)-d'*norm2)/(sqrt(energy*off)+1e-12);
        return
    end
end
% The direct formula also handles cancellation when labels are sparse.
active=any(z,2);
if nnz(active)<2, value=0; return; end
if 4*nnz(active)<3*size(z,1)
    z=z(active,:);
    h=h(active,active);
end
t=z*z';
t(1:size(t,1)+1:end)=0;
value=(h(:)'*t(:))/(sqrt(energy*(t(:)'*t(:)))+1e-12);
end

function b=project(a,h,columns)
% Deterministic signed projection. No random state or missing rows required.
if isempty(columns), j=(1:size(a,2))'; else, j=columns(:); end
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

function [delta,denom,joint,present,count]=association_map(y,known,prior,shrink,reg)
% Shrink the positive-versus-negative differences to the column priors.
[joint,present,count]=pair_counts(y,known);
delta=(joint+shrink*prior)./(present+shrink) ...
    -(present'-joint+shrink*prior)./(count-present+shrink);
delta(1:size(y,2)+1:end)=0;
denom=1+reg*(known*abs(delta));
end

function [joint,present,count]=pair_counts(y,known)
% Binary counts are exact in single precision through 2^24 rows.
% Fully unlabeled rows contribute zero. Keep smoothing in double precision.
if size(y,2)>32 && size(y,1)<=2^24 && ~issparse(known)
    seen=find(any(known,2));
    pos=single(y(seen,:));
    mask=single(known(seen,:));
    joint=double(pos'*pos);
    present=double(pos'*mask);
    count=double(mask'*mask);
else
    joint=y'*y;
    present=y'*known;
    count=known'*known;
end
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
