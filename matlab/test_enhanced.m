function test_enhanced()
%TEST_ENHANCED Exercise both kernel warm-start paths and masked optimization.
state = rng; restore = onCleanup(@() rng(state)); %#ok<NASGU>
rng(17,'twister');
n = 40;
X = {randn(n,10),rand(n,144)};
Ox = rand(n,2)>0.25;
Ox(~any(Ox,2),1) = true;
original = X;
for v = 1:numel(X)
    X{v}(~Ox(:,v),:) = NaN;
end
for c = [6 20]
    Y = double(rand(n,c)<0.3);
    Oy = rand(n,c)<0.6;
    Oy(end-3:end,:) = false;
    Oy(:,end) = false;
    weak = 2*Y-1;
    weak(~Oy) = NaN;
    for kernel = {'linear','gaussian'}
        o = struct('kernel',kernel{1},'maxDim',9,'maxIter',4);
        [P,M] = nail_enhanced(X,weak,Ox,Oy,o);
        Q = nail_enhanced(original,Y,Ox,Oy,o);
        assert(max(abs(P(:)-Q(:)))<1e-11,'Masked values changed predictions.');
        assert(all(isfinite(P(:))) && all(P(:)>=0 & P(:)<=1));
        assert(max(abs(sum(M.F,2)-size(M.F,2)))<1e-10);
        assert(all(M.F(:)>=0) && all(cellfun(@(u) all(u(:)>=0),M.U)));
        assert(abs(sum(M.alpha)-1)<1e-10 && all(M.alpha>=0));
        assert(max(abs(sum(M.beta.^2,2)-1))<1e-10 && all(diag(M.beta)==0));
        assert(all(M.trace(:,1)>=M.trace(:,2)-1e-10));
        assert(size(M.U{2},2)==o.maxDim);
        assert(max(abs(P(:)-M.initial(:)))>1e-8,'Optimizer did not move.');
    end
end
for variant = {'bce','no_hsic','uniform','squared'}
    o = struct('variant',variant{1},'maxIter',3);
    [P,M] = nail_enhanced(X,weak,Ox,Oy,o);
    assert(all(M.trace(:,1)>=M.trace(:,2)-1e-10) && all(isfinite(P(:))));
    if strcmp(o.variant,'no_hsic'), assert(all(M.HSIC(:)==0)); end
    if strcmp(o.variant,'uniform'), assert(all(M.alpha==0.5)); end
end
before = rng;
[P,M] = nail_enhanced(X,weak,Ox,Oy,struct('subRatio',0.01,'maxIter',2));
assert(isequal(before,rng) && all(isfinite(P(:))) && all(M.F(:)==1));
fprintf('NAIL enhanced tests passed.\n');
end
