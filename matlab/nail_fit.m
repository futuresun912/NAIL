function [P, model] = nail_fit(X,Y,Ox,Oy,opts)
%NAIL_FIT Transductive incomplete multi-view weak-label factorization.
% [P,model] = nail_fit(X,Y,Ox,Oy,opts)
% X{v} is n x d(v), Y is n x c, Ox is n x m and Oy is n x c.
% True means observed. Masked feature rows and label entries are never read
% by the optimizer and may contain NaNs. P scores all rows, including rows
% without any observed labels. Threshold only when computing binary metrics.
%
% 'paper' implements nonnegative factors, no bias, and the A11/A14 updates.
% 'bias' adds a free label intercept and downweights high-residual views.
% It is an extension. With no bias every score is at least 0.5 by design.
% Both modes use alternating projected gradient steps with backtracking.
% model.loss is evaluated after reweighting and need not decrease at every
% iteration. model.decrease records fixed-weight improvements for F and U.
% No toolboxes required. Example and option defaults are in test_nail.m.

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
D.rows = cell(1,m);
D.X = cell(1,m);
d = zeros(1,m);
for v = 1:m
    if ~isreal(X{v}) || ~ismatrix(X{v}) || size(X{v},1)~=n || isempty(X{v})
        error('NAIL:View','Invalid shape or type for view %d.',v);
    end
    D.rows{v} = find(Ox(:,v));
    A = double(X{v}(D.rows{v},:));
    if ~all(isfinite(A(:)))
        error('NAIL:View','Observed features must be finite.');
    end
    % Column-wise z-scoring followed by a linear map to [0,1].
    % Retain the fitted transform for inspection and consistent reuse.
    t.mean = mean(A,1);
    t.sd = std(A,0,1); t.sd(t.sd==0) = 1;
    A = (A-t.mean)./t.sd;
    t.lower = min(A,[],1);
    t.span = max(A,[],1)-t.lower; t.span(t.span==0) = 1;
    D.X{v} = (A-t.lower)./t.span;
    model.transform{v} = t;
    d(v) = size(A,2);
end
k = max(1,floor(o.subRatio*min([d c])));
state = rng;
restore = onCleanup(@() rng(state)); %#ok<NASGU>
rng(o.seed,'twister');
F = 0.25 + 0.5*rand(n,k);
U = cell(1,m+1);
for v = 1:m
    U{v} = (0.5+rand(k,d(v))).*(2*mean(D.X{v},1)/k);
end
U{end} = rand(k,c)/k;
b = zeros(1,c);
if o.bias
    pos = zeros(n,c); pos(D.idx) = (D.sign>0);
    prior = (sum(pos,1)+0.5)./(sum(Oy,1)+1);
    b = log(prior./(1-prior))/3 - mean(F,1)*U{end};
end
% Optional initial factors must use the chosen rank and normalized units.
if isfield(opts,'F0')
    validateattributes(opts.F0,{'numeric'},{'size',[n k],'finite','real','nonnegative'});
    F = double(opts.F0);
end
if isfield(opts,'U0')
    if ~iscell(opts.U0) || numel(opts.U0)~=m+1
        error('NAIL:Init','U0 must be a cell of m+1 factors.');
    end
    widths = [d c];
    for v = 1:m+1
        validateattributes(opts.U0{v},{'numeric'},{'size',[k widths(v)],'finite','real','nonnegative'});
        U{v} = double(opts.U0{v});
    end
end
if isfield(opts,'b0')
    validateattributes(opts.b0,{'numeric'},{'size',[1 c],'finite','real'});
    if ~o.bias && any(opts.b0), error('NAIL:Init','Nonzero b0 requires bias mode.'); end
    b = double(opts.b0);
end
alpha = ones(1,m)/m;
beta = (ones(m+1)-eye(m+1))/sqrt(m);
if o.checkGradient
    model.gradientError = check_gradient(D,o,F,U,b,alpha,beta);
end

loss = zeros(o.maxIter,1);
decrease = zeros(o.maxIter,2);
stepF = 1;
stepU = 1/max(1,n);
for it = 1:o.maxIter
    % HSIC is independent of F. Do not compute Gram matrices for this step.
    [base,~,~,gF] = objective(D,o,F,U,b,alpha,[],'F');
    for trial = 1:36
        ft = max(F-stepF*gF,0);
        slope = sum(gF(:).*(ft(:)-F(:)));
        val = objective(D,o,ft,U,b,alpha,[],'F');
        if isfinite(val) && val <= base+1e-4*slope
            F = ft;
            decrease(it,1) = base-val;
            break
        end
        stepF = stepF/2;
    end
    stepF = min(1e5,1.5*stepF);

    % Update all heads together. The gradient includes both occurrences
    % of each ordered HSIC pair and the (possibly signed) intercept.
    [base,J,S,~,gU,gb] = objective(D,o,F,U,b,alpha,beta,'U');
    value = base;
    ut = cell(1,m+1);
    for trial = 1:36
        bt = b-stepU*gb;
        slope = sum(gb.*(bt-b));
        for v = 1:m+1
            ut{v} = max(U{v}-stepU*gU{v},0);
            slope = slope+sum(gU{v}(:).*(ut{v}(:)-U{v}(:)));
        end
        [val,jt,st] = objective(D,o,F,ut,bt,alpha,beta,'U');
        if isfinite(val) && val <= base+1e-4*slope
            U = ut; b = bt; J = jt; S = st; value = val;
            decrease(it,2) = base-val;
            break
        end
        stepU = stepU/2;
    end
    stepU = min(1e5,1.5*stepU);
    [an,bn] = weights(J,S,D,o);
    loss(it) = value + (sqrt(an)-sqrt(alpha))*J' + o.mu*sum((bn(:)-beta(:)).*S(:));
    if ~isfinite(loss(it)), error('NAIL:Finite','Non-finite loss at iteration %d.',it); end
    alpha = an; beta = bn;
    if it>=3 && abs(loss(it)-loss(it-1)) <= o.tol*max(1,abs(loss(it-1))) ...
            && sum(decrease(it,:))<=o.tol*max(1,abs(loss(it-1)))
        break
    end
end
P = 0.5 + 0.5*tanh((F*U{end}+b)/2);
model.F = F; model.U = U; model.b = b;
model.alpha = alpha; model.beta = beta; model.loss = loss(1:it);
model.decrease = decrease(1:it,:); model.iterations = it;
model.options = o; model.residuals = J; model.HSIC = S;
end

function [value,J,S,gF,gU,gb] = objective(D,o,F,U,b,alpha,beta,block)
% The gradient of sum_i ||r_i||_2 is row-normalized R (zero at r_i=0).
m = numel(D.X);
wantF = nargout>3 && ~strcmp(block,'U');
wantU = nargout>3 && ~strcmp(block,'F');
J = zeros(1,m);
gF = []; gU = {}; gb = [];
if wantF, gF = zeros(size(F)); end
if wantU, gU = cell(1,m+1); end
for v = 1:m
    rows = D.rows{v};
    A = F(rows,:);
    R = A*U{v}-D.X{v};
    norms = sqrt(sum(R.^2,2));
    J(v) = sum(norms);
    if wantF || wantU
        norms(norms==0) = 1;
        T = R.*(sqrt(alpha(v))./norms);
        if wantF, gF(rows,:) = gF(rows,:) + T*U{v}'; end
        if wantU, gU{v} = A'*T; end
    end
end
% Positive and negative observations contribute equally (a=.5, gamma=2).
% log(q) = -softplus(-margin), 1-q = -expm1(log(q)).
logits = F*U{end}+b;
margin = D.sign.*logits(D.idx);
logq = min(margin,0) - log1p(exp(-abs(margin)));
r = -expm1(logq);
value = sqrt(alpha)*J' - (0.5*o.lambda)*sum(r.^2.*logq);
if wantF || wantU
    g = zeros(size(logits));
    g(D.idx) = 0.5*o.lambda*D.sign.*r.^2.*(2*exp(logq).*logq-r);
    if wantF, gF = gF + g*U{end}'; end
    if wantU
        gU{end} = F'*g;
        gb = zeros(size(b));
        if o.bias, gb = sum(g,1); end
    end
end
S = zeros(m+1);
if isempty(beta) || o.mu==0 || size(F,2)==1, return; end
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
if wantU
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
% Supplement A11/A14 give stationary or maximizing weights for s=1/2.
% They are reweighting rules, not proofs of a monotone minimization.
if o.bias
    denom = cellfun(@(x) size(x,1)*sqrt(size(x,2)), D.X);
    a = max(J./denom,1e-8).^(-2);
else
    a = J.^2;
end
if ~any(a), a(:) = 1; end
a = a/sum(a);
S = max(S,0);
norms = sqrt(sum(S.^2,2));
bad = norms<=eps;
if any(bad)
    uniform = (ones(size(S))-eye(size(S)))/sqrt(numel(J));
    S(bad,:) = uniform(bad,:);
    norms(bad) = 1;
end
beta = S./norms;
end

function err = check_gradient(D,o,F,U,b,alpha,beta)
% Central differences with frozen weights, including asymmetric beta.
% Deterministic directions leave the caller's RNG and training unchanged.
beta = beta.*(1:size(beta,1)); beta = beta./sqrt(sum(beta.^2,2));
[~,~,~,gF,gU,gb] = objective(D,o,F,U,b,alpha,beta,'all');
h = 1e-5;
err = 0;
for i = 1:3
    dF = reshape(sin(i*(1:numel(F))),size(F))/sqrt(numel(F));
    db = o.bias*cos(i*(1:numel(b)))/sqrt(numel(b));
    exact = sum(gF(:).*dF(:))+sum(gb.*db);
    up = U; um = U;
    for v = 1:numel(U)
        du = reshape(cos((i+v)*(1:numel(U{v}))),size(U{v}))/sqrt(numel(U{v}));
        up{v} = U{v}+h*du; um{v} = U{v}-h*du;
        exact = exact+sum(gU{v}(:).*du(:));
    end
    fp = objective(D,o,F+h*dF,up,b+h*db,alpha,beta,'all');
    fm = objective(D,o,F-h*dF,um,b-h*db,alpha,beta,'all');
    approx = (fp-fm)/(2*h);
    err = max(err,abs(approx-exact)/max([1 abs(approx) abs(exact)]));
end
end

function o = options(opts)
o = struct('lambda',1,'mu',1,'subRatio',0.5,'sigma',1,'kernel','gaussian', ...
           'maxIter',100,'seed',0,'mode','bias','tol',1e-6,'checkGradient',false);
if ~isstruct(opts) || ~isscalar(opts), error('NAIL:Options','opts must be a scalar struct.'); end
fields = fieldnames(o);
for j = 1:numel(fields)
    name = fields{j};
    if isfield(opts,name), o.(name) = opts.(name); end
end
for name = {'lambda','mu','tol'}
    validateattributes(o.(name{1}),{'numeric'},{'scalar','real','finite','nonnegative'});
end
validateattributes(o.sigma,{'numeric'},{'scalar','real','finite','positive'});
validateattributes(o.subRatio,{'numeric'},{'scalar','real','finite','positive','<=',1});
validateattributes(o.maxIter,{'numeric'},{'scalar','positive','finite','integer'});
validateattributes(o.seed,{'numeric'},{'scalar','nonnegative','finite','integer','<=',2^32-1});
if ~any(strcmpi(o.kernel,{'gaussian','linear'})) || ~any(strcmpi(o.mode,{'paper','bias'}))
    error('NAIL:Options','Use kernel gaussian/linear and mode paper/bias.');
end
o.bias = strcmpi(o.mode,'bias');
o.rbf = strcmpi(o.kernel,'gaussian');
end
