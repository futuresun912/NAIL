function [result, detail] = run_alg(method,kernel,dataset,isFixed,lambda,mu,subRatio,sigma,fmr,lmr,repeats,maxIter,mode,pcaWidth,firstSeed)
%RUN_ALG Evaluate NAIL on independent 70/30 transductive splits.
% From the project root:
%   addpath('matlab')
%   [r,d] = run_alg('nail','linear','emotions',false,1,1,.8,1,.5,.5,2,12);
% The first ten inputs match the released code. Trailing defaults:
%   repeats=10, maxIter=12, mode='enhanced' (or 'refined', 'bias', 'paper',
%   'transfer', 'evidence', 'joint', 'balanced', 'support', 'context',
%   'calibrated', 'recall', 'ranking', 'precision' or 'cardinality').
%   From transfer onward,
%   maxIter=[] selects 2 updates and mu=[] selects 100. These modes enable
%   opts.nonempty for Pascal07, assuming at least one positive label per image.
%   pcaWidth=50 for images (0 disables in bias/paper modes), firstSeed=1.
% The legacy isFixed flag no longer controls step sizes. See nail_fit.
%
% result = [lambda mu subRatio sigma meanScores stdScores] with the legacy
% order [HS RS AP AUC NaN]. The old feature reconstruction slot is unused.
% These scores are for HIDDEN ENTRIES WITHIN THE TRAINING ROWS. Full rows
% with no observed labels are evaluated separately in detail.holdout.
% detail.hidden and detail.holdout each have one row per repeat, columns
% [HS RS AP AUC numberOfEntries mixedRows]. Nothing is written to disk.
if nargin < 11 || isempty(repeats), repeats = 10; end
if nargin < 13 || isempty(mode), mode = 'enhanced'; end
transfer = any(strcmpi(mode,{'transfer','evidence','joint','balanced','support','context','calibrated','recall','ranking','precision','cardinality'}));
if nargin < 12 || isempty(maxIter)
    if transfer, maxIter=2; else, maxIter=12; end
end
if transfer && isempty(mu), mu=100; end
if nargin < 14 || isempty(pcaWidth), pcaWidth = 50; end
if nargin < 15 || isempty(firstSeed), firstSeed = 1; end
if ~any(strcmpi(method,{'nail','rimar'}))
    error('NAIL:Method','Expected method nail or its legacy name rimar.');
end
if isFixed
    warning('NAIL:Backtracking','isFixed=true ignored. nail_fit uses backtracking.');
end
validateattributes(repeats,{'numeric'},{'scalar','integer','positive','finite'});
validateattributes(pcaWidth,{'numeric'},{'scalar','integer','nonnegative','finite'});
validateattributes(firstSeed,{'numeric'},{'scalar','integer','nonnegative','<=',2^32-repeats});
validateattributes(fmr,{'numeric'},{'scalar','>=',0,'<',1});
validateattributes(lmr,{'numeric'},{'scalar','>=',0,'<',1});
oldState = rng;
cleanup = onCleanup(@() rng(oldState)); %#ok<NASGU>
[raw, labels, isImage] = load_data(lower(char(dataset)));
n = size(labels,1);
if isImage, n = 2000; else, pcaWidth = 0; end
m = numel(raw);
c = size(labels,2);
opts = struct('lambda',lambda,'mu',mu,'subRatio',subRatio,'sigma',sigma, ...
    'kernel',lower(char(kernel)),'maxIter',maxIter,'mode',lower(char(mode)));
enhanced = strcmpi(mode,'enhanced') || strcmpi(mode,'refined') || transfer;
if transfer
    opts.nonempty=strcmpi(dataset,'pascal07');
    detail.nonempty=opts.nonempty;
end
if enhanced && isImage
    if pcaWidth < 1, error('NAIL:PCA','Enhanced mode requires positive image PCA width.'); end
    opts.maxDim = pcaWidth;
end
detail.columns = {'HS','RS','AP','AUC','entries','mixed'};
detail.hidden = nan(repeats,6);
detail.holdout = nan(repeats,6);
detail.seeds = firstSeed+(0:repeats-1)';
detail.fitSeconds = zeros(repeats,1);
detail.iterations = zeros(repeats,1);
detail.pcaWidth = pcaWidth;
detail.mode = opts.mode;
for trial = 1:repeats
    opts.seed = detail.seeds(trial);
    rng(opts.seed,'twister');
    if isImage, ids = randperm(size(labels,1),n); else, ids = 1:n; end
    Y = labels(ids,:);
    train = false(n,1);
    train(randperm(n,floor(.7*n))) = true;
    Ox = view_mask(n,m,fmr);
    Oy = repmat(train,1,c);
    for j = 1:c
        for val = 0:1
            pool = find(train & Y(:,j)==val);
            count = floor(lmr*numel(pool));
            if count > 0
                Oy(pool(randperm(numel(pool),count)),j) = false;
            end
        end
    end
    X = cell(1,m);
    for v = 1:m
        rows = Ox(:,v);
        A = double(raw{v}(ids(rows),:));
        if ~enhanced && pcaWidth > 0 && size(A,2) > pcaWidth
            A = observed_pca(A,pcaWidth);
        end
        X{v} = nan(n,size(A,2));
        X{v}(rows,:) = A;
    end
    weak = double(Y);
    weak(~Oy) = NaN;
    start = tic;
    if enhanced
        [P,model] = nail_enhanced(X,weak,Ox,Oy,opts);
    else
        [P,model] = nail_fit(X,weak,Ox,Oy,opts);
    end
    detail.fitSeconds(trial) = toc(start);
    detail.iterations(trial) = model.iterations;
    detail.hidden(trial,:) = score(Y,P,train & ~Oy);
    detail.holdout(trial,:) = score(Y,P,repmat(~train,1,c));
end
primary = detail.hidden(:,1:4);
result = [lambda mu subRatio sigma mean(primary,1) NaN std(primary,0,1) NaN];
end

function [X,Y,isImage] = load_data(name)
root = fullfile(fileparts(fileparts(mfilename('fullpath'))),'datasets',name);
switch name
    case 'emotions'
        shape = [593 6]; suffix = {'Timbre','Thythmic'};
    case 'yeast'
        shape = [2417 14]; suffix = {'Genetic','Phylogenetic'};
    case 'corel5k'
        shape = [4999 260]; suffix = {};
    case 'pascal07'
        shape = [9963 20]; suffix = {};
    otherwise
        error('NAIL:Dataset','Use emotions, yeast, corel5k or pascal07.');
end
isImage = isempty(suffix);
if isImage
    a = load(fullfile(root,[name '_six_view.mat']),'X','label');
    X = reshape(a.X,1,[]);
    Y = a.label;
    if ~isequal(sort(cellfun(@(x) size(x,2),X)),[100 512 1000 4096 4096 4096])
        error('NAIL:Shape','Expected six original image feature views.');
    end
else
    X = cell(1,numel(suffix));
    for v = 1:numel(suffix)
        key = [name '_' suffix{v}];
        a = load(fullfile(root,[key '.mat']),key);
        X{v} = a.(key);
    end
    key = [name '_Label'];
    a = load(fullfile(root,[key '.mat']),key);
    Y = a.(key);
end
if ~isequal(size(Y),shape) || any(cellfun(@(x) size(x,1),X)~=shape(1)) ...
        || ~all(ismember(double(Y(:)),[-1,0,1]))
    error('NAIL:Data','Unexpected dimensions or label encoding for %s.',name);
end
Y = Y>0;
end

function mask = view_mask(n,m,r)
keep = n-floor(r*n);
if m*keep<n
    error('NAIL:Coverage','Decrease fmr. One observed view per row is required.');
end
mask = false(n,m);
for v = 1:m
    mask(randperm(n,keep),v) = true;
end
% Reserve one random observed view per covered row. Transfer surplus
% observations to uncovered rows while preserving every column count.
missing = find(~any(mask,2));
if isempty(missing), return; end
[~,reserve] = max(rand(n,m)+mask,[],2);
spare = mask;
spare(sub2ind([n m],(1:n)',reserve)) = false;
donors = find(spare);
chosen = donors(randperm(numel(donors),numel(missing)));
[~,cols] = ind2sub([n m],chosen);
mask(chosen) = false;
mask(sub2ind([n m],missing,cols(:))) = true;
end

function A = observed_pca(A,w)
% Compute exact leading scores from the smaller Gram matrix. The original
% benchmark standardizes features first. Both steps see observed rows only.
A = A-mean(A,1);
scale = std(A,0,1);
scale(scale==0) = 1;
A = A./scale;
w = min(w,size(A,1)-1);
if size(A,1) <= size(A,2)
    [U,D] = eig(A*A');
    [s,order] = sort(diag(D),'descend');
    A = U(:,order(1:w)).*sqrt(max(0,s(1:w)))';
else
    [V,D] = eig(A'*A);
    [~,order] = sort(diag(D),'descend');
    A = A*V(:,order(1:w));
end
% Resolve arbitrary eigenvector signs before the nonnegative transform.
[~,ix] = max(abs(A),[],1);
sgn = sign(A(sub2ind(size(A),ix,1:w)));
sgn(sgn==0) = 1;
A = A.*sgn;
end

function out = score(Y,P,mask)
if ~isequal(size(P),size(Y)) || any(~isfinite(P(mask)))
    error('NAIL:Score','Invalid predictions.');
end
entries = nnz(mask);
hs = NaN;
if entries > 0, hs = mean((P(mask)>.5)==Y(mask)); end
pos = sum(Y & mask,2);
neg = sum(mask,2)-pos;
rows = find(pos>0 & neg>0);
out = [hs NaN NaN NaN entries numel(rows)];
if isempty(rows), return; end
stats = zeros(numel(rows),3);
for k = 1:numel(rows)
    i = rows(k);
    [p,order] = sort(P(i,mask(i,:)),'descend');
    y = Y(i,mask(i,:));
    % Process ties together. AP uses group-end precision, RS penalizes
    % all ties, AUC awards half credit. No positive-negative pair matrix.
    ends = find([diff(p)~=0 true]);
    tp = cumsum(y(order));
    tp = tp(ends);
    hits = diff([0 tp]);
    bad = ends-tp;
    better = [0 bad(1:end-1)];
    pairs = pos(i)*neg(i);
    stats(k,:) = [1-sum(hits.*bad)/pairs, sum(hits.*tp./ends)/pos(i), ...
                  1-sum(hits.*(better+bad))/(2*pairs)];
end
out(2:4) = mean(stats,1);
end
