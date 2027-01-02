function [P,model] = nail_enhanced(X,Y,Ox,Oy,opts)
%NAIL_ENHANCED NAIL extension with supervised initialization and simplex F.
% [P,model] = nail_enhanced(X,Y,Ox,Oy,opts)
% X{v} contains raw n x d_v rows. True bits in Ox (n x m) and Oy (n x c)
% identify observed rows and labels. Provide Y as 0/1 or -1/+1.
% The initialization uses n x n kernel storage. Wide views are compressed
% by observed-row PCA. Numerical eigensolver choices (signs and degenerate
% bases) may give slightly different results across MATLAB, Octave, SciPy.
% Set opts.mode='refined' for centered kernels, signed projection, reliability
% weighting, masked conditional label estimates and residual offsets (v2).
% Set opts.mode='transfer' for a two-pass initialization and two updates (v3).
% Set opts.mode='evidence' for v4 with the same defaults and ablation flags.
% It adds a stronger conditional correction for small label spaces and
% combines feature and observed label evidence for larger ones.
% Set opts.mode='joint' for the same initialization with rescaled label
% mapping and bias updates above 32 labels (v5).
% Set opts.mode='balanced' for v6. Above 32 labels it adapts the initial
% scores and limits the bias direction using observed label coverage.
% Set opts.mode='support' for v7 conditional evidence at 17 to 32 labels
% and observation-dependent label updates above 32 labels. In this mode
% model.offset includes the learned adjustment to the initial logits.
% Set opts.mode='context' for v8. At 17 to 32 labels it propagates
% conditional probabilities. Above 32 labels it adjusts the evidence
% blend and strengthens the mapping and bias updates.
% Set opts.mode='calibrated' for v9. It adjusts the initial logits by
% missing-label mass at 17 to 32 labels and changes the histogram
% transform and unlabeled-row blend above 32 labels.
% Set opts.mode='recall' for v10. It increases the initial scores of
% supported labels above 32 labels and adds a single-positive component
% on rows without visible positives at 17 to 32 labels with nonempty=true.
% This may increase false positives. Use calibrated to reproduce v9.
% Set opts.mode='ranking' for v11. Above 32 labels it composes the view
% kernels and adjusts missing labels with one to five observed positives.
% At 17 to 32 labels with nonempty=true
% it adjusts negative evidence and label priors after propagation.
% Set opts.mode='precision' for v12. Above 32 labels or at 17 to 32
% labels with nonempty=true, it scales mu by h^2 for Gaussian kernels
% and h for linear kernels, h=max(1,min(64,k-1)). model.options retains
% the requested mu. Missing-label corrections are saved in model.offset.
% Set opts.mode='cardinality' for v13. After the precision pass it uses
% the estimated positive count above 32 labels and conditional label
% associations at 17 to 32 labels with nonempty=true. Both corrections
% apply only to missing labels.
% Set opts.nonempty=true only if samples must have at least one positive
% label. From recall onward it can also affect fully unlabeled rows.
% Transfer ablations accept opts.propagate=false or opts.sharpen=false.
% For the original constraints see nail_fit with opts.mode = 'paper'.
if nargin < 5, opts = struct(); end
o = options(opts);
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
D.idx = find(Oy);
observed = double(Y(D.idx));
if ~all(ismember(observed,[-1 0 1]))
    error('NAIL:Label','Use 0/1 or -1/+1 for observed labels.');
end
D.sign = 2*(observed>0)-1;
y = zeros(n,c); y(D.idx) = observed>0;
prior = (sum(y,1)+0.5)./(sum(Oy,1)+1);
if o.refined
    [D.X,D.rows,warm,rel,rare] = nail_refined_start(X,Y,Ox,Oy,o);
else
    [D.X,D.rows,K] = prepare(X,Ox,o);
    rel = ones(1,m)/m;
end
k = max(1,floor(o.subRatio*min([cellfun(@(a) size(a,2),D.X) c])));
cardinality = strcmp(o.mode,'cardinality');
usePrecision = (cardinality || strcmp(o.mode,'precision')) && (c>32 || (c>16 && o.nonempty));
fit = o;
if usePrecision
    h = max(1,min(64,k-1));
    fit.mu = o.mu*h^(1+o.rbf);
end
if k==1
    % No contrast exists. Keep the rank-one fallback reproducible.
    before = rng; cleanup = onCleanup(@() rng(before)); %#ok<NASGU>
    rng(o.seed,'twister');
    F = ones(n,1);
    U = cell(1,m+1);
    for v = 1:m
        U{v} = (0.5+rand(1,size(D.X{v},2))).*mean(D.X{v},1);
    end
    U{end} = rand(1,c);
    b = log(prior./(1-prior))/2.7 - U{end};
else
    if ~o.refined, warm = warm_scores(K,y,double(Oy),prior,o.ridge); end
    [F,U,b] = initialize(D,warm,k,o.refined);
end
clear K
D.offset = 0;
if o.refined
    p0=0.02+0.96*warm;
    D.offset=o.residual*(log(p0./(1-p0))/2.7-(F*U{end}+b));
end
model.initial = sigmoid(F*U{end}+b+D.offset);
model.reliability = rel;
alpha = rel;
beta = (ones(m+1)-eye(m+1))/sqrt(m);
trace = zeros(o.maxIter,4);
step = 1;
context = any(strcmp(o.mode,{'context','calibrated','recall','ranking','precision','cardinality'}));
support = (context || strcmp(o.mode,'support')) && c>32;
balanced = support || (strcmp(o.mode,'balanced') && c>32);
rescale = balanced || (strcmp(o.mode,'joint') && c>32);
D.design = [];
biasLimit = Inf;
if balanced
    visible = mean(Oy,2);
    coverage = mean(visible(visible>0));
    if ~any(strcmp(o.variant,{'uncapped','squared_uncapped'}))
        biasLimit = 0.04*coverage*sqrt(c);
    end
end
if rescale
    % Only observed labels enter this diagonal variance estimate.
    biasScale = 1;
    if ~strcmp(o.variant,'no_bias_scaling')
        biasScale = 1./(prior.*(1-prior));
        biasScale = biasScale/mean(biasScale);
    end
    headScale = k;
    if support
        strength = min(1,4*(1-coverage)^2);
        if ~strcmp(o.variant,'constant_bias')
            if context
                D.design = 1-strength*(0.25+16*warm);
            else
                D.design = 1-(8*strength)*warm;
            end
        end
        if ~strcmp(o.variant,'constant_head')
            gain = 1+2*context;
            headScale = k*(1+strength*(gain./sqrt(max(prior,1/4096))-1));
        end
    end
    if strcmp(o.variant,'no_head_scaling'), headScale = 1; end
end
for it = 1:o.maxIter
    [base,~,~,gF,gU,gb] = objective(D,fit,F,U,b,alpha,beta);
    % Work in the tangent space before applying simplex projection.
    gF = gF-mean(gF,2);
    gU{end} = gU{end}-mean(gU{end},1);
    scale = 0.25*o.lambda*sum(U{end}(:).^2);
    du = cell(1,m+1);
    for v = 1:m
        scale = scale+sqrt(alpha(v))*sum(U{v}(:).^2);
        du{v} = gU{v}/max(numel(D.rows{v})*k*sqrt(alpha(v)),1);
    end
    df = gF/max(0.1,scale);
    du{end} = gU{end}/max(0.25*o.lambda*n*k,1);
    db = gb/max(0.25*o.lambda*n,1);
    if rescale
        % Scale the proposed directions, keeping the original Armijo slope.
        du{end} = du{end}.*headScale;
        db = db.*biasScale;
        if isfinite(biasLimit)
            % Bound the entire direction before selecting a joint step.
            magnitude = norm(db);
            if magnitude>biasLimit
                db = db*(biasLimit/magnitude);
            end
        end
    end
    % A coefficient step changes logits by -step*db.*design. The ordinary
    % intercept covers its constant part. Retry from the accepted offset.
    if ~isempty(D.design), oldOffset = D.offset; end
    accepted = false;
    ut = cell(1,m+1);
    for trial = 1:28
        ft = simplex(F-step*df);
        bt = b-step*db;
        if ~isempty(D.design)
            D.offset = oldOffset-(step*db).*(D.design-1);
        end
        slope = sum(gF(:).*(ft(:)-F(:))) + gb*(bt-b)';
        for v = 1:m+1
            ut{v} = U{v}-step*du{v};
            if v<=m, ut{v} = max(ut{v},0); end
            slope = slope+sum(gU{v}(:).*(ut{v}(:)-U{v}(:)));
        end
        [val,J,S] = objective(D,fit,ft,ut,bt,alpha,beta);
        if isfinite(val) && val<=base+1e-4*slope
            accepted = true;
            break
        end
        step = step/2;
    end
    if ~accepted, error('NAIL:LineSearch','No descent step at iteration %d.',it); end
    F = ft; U = ut; b = bt;
    [an,bn] = weights(J,S,D,o);
    if o.refined && ~strcmp(o.variant,'uniform')
        an=an.*rel; an=an/sum(an);
    end
    drift = max([abs(an-alpha) abs(bn(:)'-beta(:)')]);
    alpha = an; beta = bn;
    trace(it,:) = [base val step drift];
    step = min(step*1.3,50);
    if base-val<=o.tol*max(1,abs(base)) && drift<=sqrt(o.tol), break; end
end
% Constant shifts cancel through the bias because each row of F sums to k.
shift = min(U{end},[],1);
U{end} = U{end}-shift;
b = b+k*shift;
% Add the post-fit shift only at unknown entries. The observed objective
% and its trace are unchanged. Keep the correction in the saved model.
if o.refined && ~isempty(rare)
    if isscalar(D.offset), D.offset=zeros(n,c)+D.offset; end
    D.offset(:,rare.target)=D.offset(:,rare.target)+rare.delta;
end
head = F*U{end}+b;
if usePrecision
    D.offset = precision_offset(D.offset,head+D.offset,y,Oy);
    if cardinality
        D.offset = cardinality_offset(D.offset,head+D.offset,y,Oy,prior);
    end
end
P = sigmoid(head+D.offset);
model.offset = D.offset;
model.F = F; model.U = U; model.b = b; model.alpha = alpha; model.beta = beta;
model.iterations = it; model.trace = trace(1:it,:); model.loss = trace(1:it,2);
model.options = o; model.residuals = J; model.HSIC = S;
end

function offset = precision_offset(offset,z,y,known)
% Use the fitted logits including v11's rare-label shift. Only missing
% labels compete, and all comparisons use the same unmodified scores.
c = size(z,2);
if c<=32
    rows = ~any(y,2) & sum(~known,2)>=2;
    if ~any(rows), return; end
    scores = z(rows,:);
    missing = ~known(rows,:);
    top = top_missing(scores,missing,2);
    gap = top(:,1)-top(:,2);
    cost = 0.1*max(0,0.5-gap).*min(1,max(0,1+2*scores));
    offset(rows,:) = offset(rows,:)-cost.*missing;
    return
end
support = sum(y,1);
rare = support<=5;
if ~any(rare), return; end
budget = max(1,floor(c*sum(support)/nnz(known)));
seen = sum(y,2);
width = min(c,budget+2);
top = top_missing(z,~known,width);
scores = z(:,rare);
excess = zeros(size(scores));
% Count up to three budget overruns. A strict comparison gives tied
% candidates equal ranks without forming a label-by-label matrix.
for j = budget:budget+2
    bound = rank_threshold(top,j-seen);
    excess = excess+(scores<bound);
end
cost = 0.1*min(1,max(0,1+2*scores)).*excess;
offset(:,rare) = offset(:,rare)-cost.*~known(:,rare);
end

function offset = cardinality_offset(offset,z,y,known,prior)
% Start from the post-precision logits. The shift cannot affect its own
% inputs, the observed-label loss or any observed predictions.
c = size(z,2);
if c<=32
    % Pass centered evidence through conditional probability differences.
    % Each source excludes its own label, with five prior observations.
    mask = double(known);
    joint = y'*y;
    present = y'*mask;
    count = mask'*mask;
    D = (joint+5*prior)./(present+5)-(present'-joint+5*prior)./(count-present+5);
    D(1:c+1:end) = 0;
    evidence = (sigmoid(2.7*z)-prior).*~known;
    shift = 0.2*(evidence*D).*min(1,max(0,1+2*z));
else
    support = sum(y,1);
    budget = max(1,floor(c*sum(support)/nnz(known)));
    left = budget-sum(y,2);
    top = top_missing(z,~known,min(c,budget+1));
    % Compare only the two boundaries. Equal scores share the same rank.
    inside = z>=rank_threshold(top,left);
    outside = z<rank_threshold(top,left+1);
    boost = 0.10+0.15*(support>=1 & support<=5);
    shift = inside.*boost-0.50*outside;
end
shift(known) = 0;
offset = offset+shift;
end

function bound = rank_threshold(top,rank)
[n,width] = size(top);
bound = top((1:n)'+n*(min(width,max(1,rank))-1));
bound(rank<=0) = Inf;
bound(rank>width) = -Inf;
end

function top = top_missing(z,missing,width)
z(~missing) = -Inf;
if exist('maxk','builtin') || exist('maxk','file')
    top = maxk(z,width,2);
else
    % Octave releases without maxk.
    top = sort(z,2,'descend');
    top = top(:,1:width);
end
end

function [views,rows,K] = prepare(X,Ox,o)
[n,m] = size(Ox);
views = cell(1,m); rows = cell(1,m); K = zeros(n);
for v = 1:m
    if ~isreal(X{v}) || ~ismatrix(X{v}) || size(X{v},1)~=n || isempty(X{v})
        error('NAIL:View','Invalid shape or type for view %d.',v);
    end
    idx = find(Ox(:,v));
    rows{v} = idx;
    A = double(X{v}(idx,:));
    if ~all(isfinite(A(:))), error('NAIL:View','Nonfinite observed features.'); end
    wide = size(A,2)>128;
    if wide
        if min(A(:))>=0
            A = sqrt(A./max(sum(A,2),1e-12));
        end
        A = A-mean(A,1);
    else
        A = max(-4,min(4,standardize(A)));
    end
    G = A*A';
    d = diag(G);
    dist = max(d+d'-2*G,0);
    K(idx,idx) = K(idx,idx)+exp(-dist/max(median(dist(:)),1e-9));
    if wide
        h = min([size(A),o.maxDim]);
        [V,L] = eig(G);
        [e,ix] = sort(diag(L),'ascend');
        A = V(:,ix(end-h+1:end)).*sqrt(max(e(end-h+1:end)',0));
    end
    views{v} = 0.5+max(-3,min(3,standardize(A)))/6;
end
scale = sqrt(sum(Ox,2));
K = K./(scale*scale');
end

function Z = standardize(A)
Z = (A-mean(A,1))./max(std(A,1,1),1e-8);
end

function P = warm_scores(K,y,known,prior,ridge)
% Only observed entries contribute to regression and label co-occurrence.
[n,c] = size(y);
residual = (y-prior).*known;
if c<=16
    P = zeros(n,c);
    for j = 1:c
        idx = find(known(:,j));
        if isempty(idx), continue; end
        A = K(idx,idx)+ridge*eye(numel(idx));
        P(:,j) = K(:,idx)*(A\residual(idx,j));
    end
else
    idx = find(any(known,2));
    A = K(idx,idx)+ridge*eye(numel(idx));
    P = K(:,idx)*(A\residual(idx,:));
    P = P.*(numel(idx)./max(sum(known,1),1));
end
P = P+prior;
joint = y'*y;
present = y'*known;
counts = known'*known;
delta = (joint+6*prior)./(present+6)-(present'-joint+6*prior)./(counts-present+6);
delta(1:c+1:end) = 0;
P = P + (((y-P).*known)*delta)./(1+0.25*abs(known*abs(delta)));
P = max(0.0001,min(0.9999,P));
end

function [F,U,b] = initialize(D,warm,k,canonical)
% Embed the leading k-1 logit contrasts in a Helmert basis.
p = 0.02+0.96*warm;
Z = log(p./(1-p))/2.7;
b = mean(Z,1);
Z = Z-b;
[V,L] = eig(Z'*Z);
[~,ix] = sort(diag(L),'ascend');
V = V(:,ix(end-k+2:end));
if canonical
    [~,piv]=max(abs(V),[],1);
    idx=sub2ind(size(V),piv,1:k-1);
    V=V.*(1-2*(V(idx)<0));
end
H = zeros(k,k-1);
for j = 1:k-1
    H(1:j,j) = 1/sqrt(j*(j+1));
    H(j+1,j) = -j/sqrt(j*(j+1));
end
basis = H*V';
raw = Z*basis';
% Linear interpolation at probability .999, matching numpy.quantile.
sorted = sort(-raw(:));
r = 1+0.999*(numel(sorted)-1);
scale = sorted(floor(r))+(r-floor(r))*(sorted(ceil(r))-sorted(floor(r)));
scale = max(scale,1e-4);
F = simplex(1+raw/scale);
m = numel(D.X); U = cell(1,m+1);
for v = 1:m
    f = F(D.rows{v},:);
    A = D.X{v};
    penalty = size(f,1)*0.08;
    U{v} = max((f'*f+penalty*eye(k))\(f'*A+penalty*mean(A,1)/k),0);
end
U{end} = basis*scale;
end

function F = simplex(A)
k = size(A,2);
tau = max((cumsum(sort(A,2,'descend'),2)-k)./(1:k),[],2);
F = max(A-tau,0);
end

function P = sigmoid(z)
P = 0.5+0.5*tanh(z/2);
end

function [value,J,S,gF,gU,gb] = objective(D,o,F,U,b,alpha,beta)
grad = nargout>3;
m = numel(D.X);
J = zeros(1,m);
if grad, gF = zeros(size(F)); gU = cell(1,m+1); end
for v = 1:m
    rows = D.rows{v};
    A = F(rows,:);
    R = A*U{v}-D.X{v};
    sq = sum(R.^2,2);
    if o.squared
        J(v) = sum(sq);
        if grad, T = (2*sqrt(alpha(v)))*R; end
    else
        norms = sqrt(sq+1e-16);
        J(v) = sum(norms);
        if grad, T = R.*(sqrt(alpha(v))./norms); end
    end
    if grad
        gF(rows,:) = gF(rows,:) + T*U{v}';
        gU{v} = A'*T;
    end
end
logits = F*U{end}+b+D.offset;
scores = logits(D.idx);
if o.squared
    p = sigmoid(scores);
    err = p-(D.sign>0);
    label = o.lambda*sum(err.^2);
    if grad, dz = (2*o.lambda)*err.*p.*(1-p); end
else
    gamma = 2*~strcmp(o.variant,'bce');
    margin = D.sign.*scores;
    logq = min(margin,0)-log1p(exp(-abs(margin)));
    r = -expm1(logq);
    w = (0.5*o.lambda)*r.^gamma;
    label = -sum(w.*logq);
    if grad, dz = w.*D.sign.*(gamma*exp(logq).*logq-r); end
end
value = sqrt(alpha)*J'+label;
if grad
    g = zeros(size(logits)); g(D.idx) = dz;
    gF = gF+g*U{end}';
    gU{end} = F'*g;
    if isempty(D.design)
        gb = sum(g,1);
    else
        gb = sum(g.*D.design,1);
    end
end
S = zeros(m+1);
if o.mu==0 || strcmp(o.variant,'no_hsic') || size(F,2)==1, return; end
% One centered k x k Gram matrix per head. Pairwise Frobenius products
% avoid a k x k matrix multiply per ordered pair. No n x n sample Grams.
k = size(F,2);
C = zeros(k*k,m+1);
kernels = cell(1,m+1);
for v = 1:m+1
    K = U{v}*U{v}';
    if o.rbf
        h = diag(K);
        K = exp(-max(h+h'-2*K,0)/(2*o.sigma^2));
        kernels{v} = K;
    end
    z = mean(K,1);
    K = K-z-z'+mean(z);
    C(:,v) = K(:);
end
scale = (k-1)^2;
S = (C'*C)/scale;
S(1:m+2:end) = 0;
value = value + o.mu*sum(beta(:).*S(:));
if grad
    B = (o.mu/scale)*C*(beta+beta');
    for v = 1:m+1
        T = reshape(B(:,v),k,k);
        if o.rbf
            T = kernels{v}.*T;
            H = (2/o.sigma^2)*(T*U{v} - sum(T,2).*U{v});
        else
            H = 2*T*U{v};
        end
        gU{v} = gU{v}+H;
    end
end
end

function [a,beta] = weights(J,S,D,o)
m = numel(J);
if strcmp(o.variant,'uniform')
    a = ones(1,m)/m; beta = (ones(m+1)-eye(m+1))/sqrt(m);
    return;
end
if o.squared
    denom = cellfun(@numel,D.X);
else
    denom = cellfun(@(x) size(x,1)*sqrt(size(x,2)),D.X);
end
a = max(J./denom,1e-7).^(-2);
a = a/sum(a);
S = max(S,0);
norms = sqrt(sum(S.^2,2));
bad = norms<=1e-14;
if any(bad)
    uniform = (ones(m+1)-eye(m+1))/sqrt(m);
    S(bad,:) = uniform(bad,:);
    norms(bad) = 1;
end
beta = S./norms;
end

function o = options(opts)
o = struct('lambda',1,'mu',1,'subRatio',0.8,'sigma',1,'kernel','gaussian', ...
           'maxIter',12,'seed',0,'ridge',1.5,'tol',1e-6,'maxDim',50,'variant','full');
if ~isstruct(opts) || ~isscalar(opts), error('NAIL:Options','opts must be a scalar struct.'); end
if ~isfield(opts,'mode'), opts.mode='enhanced'; end
transfer = any(strcmpi(opts.mode,{'transfer','evidence','joint','balanced','support','context','calibrated','recall','ranking','precision','cardinality'}));
if ~transfer && ~strcmpi(opts.mode,'refined') && ~strcmpi(opts.mode,'enhanced')
    error('NAIL:Options','Use enhanced, refined, transfer, evidence, joint, balanced, support, context, calibrated, recall, ranking, precision or cardinality with nail_enhanced.');
end
o.residual = 1;
if transfer
    o.mu=100; o.maxIter=2; o.ridge=4; o.nonempty=false;
    o.propagate=true; o.sharpen=true;
elseif strcmpi(opts.mode,'refined')
    o.mu=100; o.maxIter=6; o.ridge=8;
end
fields = fieldnames(o);
for j = 1:numel(fields)
    name = fields{j};
    if isfield(opts,name), o.(name) = opts.(name); end
end
o.mode = lower(char(opts.mode));
o.refined = transfer || strcmp(o.mode,'refined');
for name = {'lambda','mu','tol'}
    validateattributes(o.(name{1}),{'numeric'},{'scalar','real','finite','nonnegative'});
end
validateattributes(o.sigma,{'numeric'},{'scalar','real','finite','positive'});
validateattributes(o.subRatio,{'numeric'},{'scalar','real','finite','positive','<=',1});
validateattributes(o.maxIter,{'numeric'},{'scalar','positive','finite','integer'});
validateattributes(o.seed,{'numeric'},{'scalar','nonnegative','finite','integer','<=',2^32-1});
validateattributes(o.maxDim,{'numeric'},{'scalar','positive','finite','integer'});
validateattributes(o.residual,{'numeric'},{'scalar','real','finite','>=',0,'<=',1});
validateattributes(o.ridge,{'numeric'},{'scalar','real','finite','positive'});
variants = {'full','no_hsic','squared','uniform','bce'};
if any(strcmp(o.mode,{'joint','balanced','support','context','calibrated','recall','ranking','precision','cardinality'}))
    variants = [variants {'no_bias_scaling','no_head_scaling'}];
end
if any(strcmp(o.mode,{'support','context','calibrated','recall','ranking','precision','cardinality'}))
    variants = [variants {'constant_bias','constant_head','uncapped','squared_uncapped'}];
end
if ~any(strcmpi(o.kernel,{'gaussian','linear'})) || ~any(strcmp(o.variant,variants))
    error('NAIL:Options','Invalid kernel or ablation variant.');
end
o.rbf = strcmpi(o.kernel,'gaussian');
o.squared = any(strcmp(o.variant,{'squared','squared_uncapped'}));
end
