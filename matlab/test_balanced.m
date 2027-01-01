function test_balanced()
%TEST_BALANCED Verify the coverage correction and bounded bias direction.
% A single binary feature gives the normalized centered kernel x*x'.
% No other observed label overlaps label 1, so association and log
% evidence both vanish for this column.
x=[-1;1;1;-1];
c=33; Y=zeros(4,c); Y(1,1)=1;
Oy=false(4,c); Oy([1 3],1)=true; Oy(2,2:end)=true;
cfg=struct('mode','balanced','ridge',0.5);
[~,~,warm]=nail_refined_start({x},Y,true(4,1),Oy,cfg);
r=[1;c-1;1;0]/c;
q=sum(r)/3;
rhs=[0.5;0;-0.5;0];
f=x*(x'*rhs)/(3+cfg.ridge);
corrected=f;
corrected(1:3)=2*f(1:3)-rhs(1:3);
lift=6*corrected/sqrt(0.25+0.01*q^2);
E=1./(1+exp(0.5*log(mean(exp(lift)))-lift));
A=min(1,max(0,0.5+2*f));
floorScore=0.5*E+max(r-0.5,0)*0.5;
assert(A(2)<floorScore(2) && A(4)>floorScore(4));
expected=0.5*(E+max(A,floorScore));
assert(max(abs(warm(:,1)-expected))<1e-11);

state=rng; restore=onCleanup(@() rng(state)); %#ok<NASGU>
rng(804,'twister');
n=83;
X={randn(n,9),rand(n,8)};
Ox=rand(n,2)>0.35;
Ox(~any(Ox,2),1)=true;
masked=X;
for v=1:2, masked{v}(~Ox(:,v),:)=NaN; end
for c=[6 32 33]
    Y=double(rand(n,c)<0.08);
    Y(:,1)=0; Y(:,2)=1;
    Oy=rand(n,c)<0.65;
    Oy(end-7:end,:)=false;
    Oy(:,end)=false;
    weak=2*Y-1; weak(~Oy)=NaN;
    for kernel={'linear','gaussian'}
        opts=struct('mode','balanced','kernel',kernel{1});
        [p,m]=nail_enhanced(X,Y,Ox,Oy,opts);
        maskedP=nail_enhanced(masked,weak,Ox,Oy,opts);
        assert(all(isfinite(p(:))) && max(abs(p(:)-maskedP(:)))<1e-10);
        assert(m.options.maxIter==2 && m.options.ridge==4 && m.options.mu==100);
        assert(all(m.trace(:,2)<=m.trace(:,1)+1e-10));
        opts.mode='joint';
        prev=nail_enhanced(X,Y,Ox,Oy,opts);
        if c<=32
            assert(max(abs(p(:)-prev(:)))<1e-12);
        else
            assert(any(abs(p(:)-prev(:))>1e-7));
        end
    end
end

% Recover the first intercept step after undoing the nonnegative shift.
prior=(sum(Y.*Oy,1)+0.5)./(sum(Oy,1)+1);
scale=1./(prior.*(1-prior));
bound=0.04*nnz(Oy)/(nnz(any(Oy,2))*sqrt(c));
for variant={'bce','squared','full'}
    opts=struct('mode','balanced','variant',variant{1},'maxIter',1);
    [~,m]=nail_enhanced(X,Y,Ox,Oy,opts);
    p=m.initial;
    b0=mean(log(p./(1-p)),1);
    switch variant{1}
        case 'bce'
            d=0.5*(p-Y);
        case 'squared'
            d=2*(p-Y).*p.*(1-p);
        otherwise
            hit=Y.*p+(1-Y).*(1-p);
            d=0.5*(2*Y-1).*(1-hit).^2.*(2*hit.*log(hit)-(1-hit));
    end
    db=(sum(d.*Oy,1)/(0.25*n)).*(scale/mean(scale));
    assert(norm(db)>bound);
    expected=b0-m.trace(1,3)*db*(bound/norm(db));
    actual=m.b+sum(m.U{end},1);
    assert(max(abs(actual-expected))<1e-10);
end
fprintf('NAIL balanced checks passed.\n');
end
