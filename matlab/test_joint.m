function test_joint()
%TEST_JOINT Check the v5 update, including missing and single-class columns.
state=rng; restore=onCleanup(@() rng(state)); %#ok<NASGU>
rng(604,'twister');
n=73;
X={randn(n,7),rand(n,11)};
Ox=rand(n,2)>0.3;
Ox(~any(Ox,2),1)=true;
masked=X;
for v=1:2, masked{v}(~Ox(:,v),:)=NaN; end
for c=[6 32 33]
    Y=double(rand(n,c)<0.15);
    Y(:,1)=0; Y(:,2)=1;
    Oy=rand(n,c)>0.45;
    Oy(end-4:end,:)=false;
    Oy(:,end)=false;
    weak=2*Y-1; weak(~Oy)=NaN;
    for kernel={'linear','gaussian'}
        opts=struct('mode','joint','kernel',kernel{1});
        [p,m]=nail_enhanced(X,Y,Ox,Oy,opts);
        q=nail_enhanced(masked,weak,Ox,Oy,opts);
        assert(all(isfinite(p(:))) && max(abs(p(:)-q(:)))<1e-10);
        assert(m.options.maxIter==2 && m.options.ridge==4 && m.options.mu==100);
        assert(all(m.trace(:,2)<=m.trace(:,1)+1e-10));
        opts.mode='evidence';
        [prev,v4]=nail_enhanced(X,Y,Ox,Oy,opts);
        assert(max(abs(m.initial(:)-v4.initial(:)))<1e-12);
        if c<=32
            assert(max(abs(p(:)-prev(:)))<1e-12);
        else
            assert(any(abs(p(:)-prev(:))>1e-7));
        end
    end
end

% A single BCE step has a closed-form bias gradient. Undo the final
% nonnegative shift to recover the intercept in the centered coordinates.
opts=struct('mode','joint','variant','bce','maxIter',1);
[~,m]=nail_enhanced(X,Y,Ox,Oy,opts);
p0=m.initial;
b0=mean(log(p0./(1-p0)),1);
prior=(sum(Y.*Oy,1)+0.5)./(sum(Oy,1)+1);
scale=1./(prior.*(1-prior));
gb=0.5*sum((p0-Y).*Oy,1);
expected=b0-m.trace(1,3)*(gb/(0.25*n)).*(scale/mean(scale));
actual=m.b+sum(m.U{end},1);
assert(max(abs(actual-expected))<1e-10);
fprintf('NAIL joint checks passed.\n');
end
