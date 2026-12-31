function test_nail()
%TEST_NAIL Toolbox-free correctness checks. Run "test_nail" from matlab/.
state = rng; cleanup = onCleanup(@() rng(state)); %#ok<NASGU>
rng(73,'twister');
n = 48; c = 6;
X = {randn(n,9),randn(n,7),randn(n,8)};
Y = double(rand(n,c)<0.35);
Ox = rand(n,3)>0.5;
Ox(~any(Ox,2),1) = true;
Oy = rand(n,c)>0.4;
Oy(end-2:end,:) = false;
Xhidden = X;
for v = 1:3
    Xhidden{v}(~Ox(:,v),:) = NaN;
end
Yhidden = 2*Y-1;
Yhidden(~Oy) = NaN;
o = struct('maxIter',20,'seed',3,'lambda',1.3,'mu',0.8, ...
           'subRatio',0.8,'sigma',0.75,'checkGradient',true);
largest = 0;
for kernel = {'linear','gaussian'}
    for mode = {'bias','paper'}
        o.kernel = kernel{1}; o.mode = mode{1};
        before = rng;
        [P,M] = nail_fit(X,Y,Ox,Oy,o);
        assert(isequal(before,rng),'Solver changed the caller RNG.');
        assert(isequal(size(P),size(Y)) && all(isfinite(P(:))) && all(P(:)>=0 & P(:)<=1));
        assert(all(M.F(:)>=0) && all(cellfun(@(u) all(u(:)>=0),M.U)));
        assert(all(M.alpha>=0) && abs(sum(M.alpha)-1)<1e-12);
        assert(all(M.beta(:)>=0) && all(diag(M.beta)==0));
        assert(max(abs(sum(M.beta.^2,2)-1))<1e-12);
        assert(all(isfinite(M.loss)) && all(M.decrease(:)>=-1e-10));
        assert(M.gradientError<1e-6,'Finite-difference gradient check failed.');
        largest = max(largest,M.gradientError);
        if strcmp(o.mode,'paper')
            assert(all(M.b==0) && all(P(:)>=0.5));
            w = M.residuals.^2;
        else
            assert(any(P(:)<0.5));
            denom = sum(Ox,1).*sqrt(cellfun(@(x) size(x,2),X));
            w = (M.residuals./denom).^(-2);
        end
        assert(max(abs(M.alpha-w/sum(w)))<1e-10);
        assert(max(abs(M.beta(:)-reshape(M.HSIC./sqrt(sum(M.HSIC.^2,2)),[],1)))<1e-10);
        Q = nail_fit(Xhidden,Yhidden,Ox,Oy,o);
        assert(max(abs(P(:)-Q(:)))<1e-12,'Masked data or negative encoding changed results.');
        warm = o; warm.F0 = M.F; warm.U0 = M.U; warm.b0 = M.b;
        warm.maxIter = 1;
        R = nail_fit(X,Y,Ox,Oy,warm);
        assert(all(isfinite(R(:))));
    end
end
% Degenerate rank, constant view, no observations for one label, zero mu.
o = struct('subRatio',0.01,'maxIter',4,'mu',0);
Oy(:,end) = false; X{2}(:) = 1;
[P,M] = nail_fit(X,Y,Ox,Oy,o);
assert(size(M.F,2)==1 && all(isfinite(P(:))) && all(isfinite(M.beta(:))));
assert(all(M.HSIC(:)==0));
bad = Ox; bad(1,:) = false;
try
    nail_fit(X,Y,bad,Oy,o);
    error('test:UnexpectedSuccess','Invalid mask was accepted.');
catch err
    assert(strcmp(err.identifier,'NAIL:Empty'));
end
fprintf('NAIL tests passed. Maximum relative gradient error %.3g.\n',largest);
end
