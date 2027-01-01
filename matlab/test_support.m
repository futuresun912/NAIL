function test_support()
%TEST_SUPPORT Verify v7 likelihoods, centering and optimizer integration.
cfg=struct('mode','support');

% A constant feature removes the ridge term. Compute label 4 odds by
% hand for row 1 with two positive and one negative observation.
Y=nan(6,17);
Y(1:5,1:4)=[1 1 0 NaN;1 1 0 1;1 NaN 0 1;0 1 1 0;NaN 0 1 0];
[~,~,p]=nail_refined_start({ones(6,4)},Y,true(6,1),~isnan(Y),cfg);
prior=[3.5 3.5 2.5]./[5 5 6];
yes=([2 1 0]+5*prior)./[7 6 7];
no=([0 1 2]+5*prior)./[6 7 7];
odds=sqrt(prod(yes(1:2)./no(1:2)))*((1-yes(3))/(1-no(3)))^0.75;
assert(abs(p(1,4)-odds/(1+odds))<1e-12);
assert(max(abs(p(6,1:3)-prior))<1e-12);
assert(all(all(p(:,5:end)==0.5)));

% For this rank-one kernel, label 1 never overlaps any other label.
% Only its centering term uses the narrower feature interval.
x=[-1;1;1;-1];
Y=zeros(4,32); Y(1,1)=1;
Oy=false(size(Y)); Oy([1 3],1)=true; Oy(2,2:end)=true;
[~,~,p]=nail_refined_start({x},Y,true(4,1),Oy,struct('mode','support','ridge',0.5));
rhs=[0.5;0;-0.5;0];
f=x*(x'*rhs)/3.5;
f(1:3)=2*f(1:3)-rhs(1:3);
lift=6*f/sqrt(0.25+0.03);
assert(max(lift)>2 && max(lift)<8);
center=log(mean(exp(max(-2,min(2,lift)))));
expected=1./(1+exp(center-lift));
assert(max(abs(p(:,1)-expected))<1e-11);

state=rng; restore=onCleanup(@() rng(state)); %#ok<NASGU>
rng(1024,'twister');
n=87;
X={randn(n,8),rand(n,9)};
Ox=rand(n,2)>0.3;
Ox(~any(Ox,2),1)=true;
masked=X;
for v=1:2, masked{v}(~Ox(:,v),:)=NaN; end
for c=[6 16 17 32 33]
    Y=double(rand(n,c)<0.13);
    Y(:,1)=0; Y(:,2)=1;
    Oy=rand(n,c)<0.55;
    Oy(end-6:end,:)=false;
    Oy(:,end)=false;
    weak=2*Y-1; weak(~Oy)=NaN;
    for kernel={'linear','gaussian'}
        cfg.kernel=kernel{1};
        [p,m]=nail_enhanced(X,Y,Ox,Oy,cfg);
        q=nail_enhanced(masked,weak,Ox,Oy,cfg);
        assert(all(isfinite(p(:))) && max(abs(p(:)-q(:)))<1e-10);
        assert(m.options.maxIter==2 && m.options.ridge==4 && m.options.mu==100);
        assert(all(m.trace(:,2)<=m.trace(:,1)+1e-10));
        [v6,prev]=nail_enhanced(X,Y,Ox,Oy,struct('mode','balanced','kernel',kernel{1}));
        if c<=16
            assert(max(abs(p(:)-v6(:)))<1e-12);
        elseif c<=32
            assert(any(abs(m.initial(:)-prev.initial(:))>1e-7));
        else
            assert(max(abs(m.initial(:)-prev.initial(:)))<1e-12);
            assert(any(abs(p(:)-v6(:))>1e-7));
        end
    end
end
% Recover the one-step BCE coefficient and its nonconstant logit offset.
% Use coverage above half to exercise the continuous attenuation.
Oy(1:end-6,1:12)=true;
cfg=struct('mode','support','variant','bce','maxIter',1);
[p,m]=nail_enhanced(X,Y,Ox,Oy,cfg);
[~,~,warm]=nail_refined_start(X,Y,Ox,Oy,cfg);
[~,base]=nail_enhanced(X,Y,Ox,Oy,struct('mode','balanced','maxIter',1));
prior=(sum(Y.*Oy,1)+0.5)./(sum(Oy,1)+1);
q=nnz(Oy)/(nnz(any(Oy,2))*c);
assert(q>0.5 && q<1);
design=1-32*(1-q)^2*warm;
scale=1./(prior.*(1-prior));
db=(2/n)*sum((m.initial-Y).*Oy.*design,1).*(scale/mean(scale));
db=db*min(1,0.04*q*sqrt(c)/norm(db));
step=m.trace(1,3);
b0=mean(log(m.initial./(1-m.initial)),1);
expected=b0-step*db;
assert(max(abs(m.b+sum(m.U{end},1)-expected))<1e-10);
offset=base.offset-step*db.*(design-1);
assert(max(abs(offset(:)-m.offset(:)))<1e-10);
scores=1./(1+exp(-(m.F*m.U{end}+m.b+m.offset)));
assert(max(abs(scores(:)-p(:)))<1e-12);

% With every label observed, both support adjustments vanish.
a=nail_enhanced(X,Y,Ox,true(size(Y)),struct('mode','support'));
b=nail_enhanced(X,Y,Ox,true(size(Y)),struct('mode','balanced'));
assert(max(abs(a(:)-b(:)))<1e-12);
fprintf('NAIL support checks passed.\n');
end
