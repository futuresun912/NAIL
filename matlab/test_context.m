function test_context()
%TEST_CONTEXT Check v8 conditional propagation, histogram and label steps.
cfg=struct('mode','context');

% Independent rank-one solve. Label 1 never overlaps any other label.
% Its conditional probability on row 2 is 0.5. Nonempty conditioning
% raises it to 0.9999, so its propagated residual is capped at 0.2.
x=[-1;1;1;-1];
Y=zeros(4,17); Y(1,1)=1;
Oy=false(size(Y)); Oy([1 3],1)=true; Oy(2,2:end)=true;
for propagate=[false true]
    for nonempty=[false true]
        opt=struct('mode','context','ridge',0.5, ...
                   'nonempty',nonempty,'propagate',propagate);
        [~,~,warm]=nail_refined_start({x},Y,true(4,1),Oy,opt);
        rhs=[0.5;0.2*(propagate && nonempty);-0.5;0];
        f=x*(x'*rhs)/3.5;
        f(1:3)=2*f(1:3)-rhs(1:3);
        lift=6*f/sqrt(0.25+0.03);
        center=log(mean(exp(max(-2,min(2,lift)))));
        expected=1./(1+exp(center-lift));
        if nonempty
            expected(2)=min(0.9999,expected(2)/max(0.1,expected(2)));
        end
        assert(max(abs(warm(:,1)-expected))<1e-11);
    end
end

% Constant features, all observed labels negative and 50% coverage:
% the linear probability is floored at half the evidence probability.
Oy=[true(10,20) false(10,20)];
[~,~,warm]=nail_refined_start({ones(10,4)},zeros(10,40),true(10,1),Oy,cfg);
e=0.5/11;
assert(max(abs(warm(:,1)-(e-0.75*e^2)))<1e-12);

state=rng; restore=onCleanup(@() rng(state)); %#ok<NASGU>
rng(1201,'twister');
n=78;
X={rand(n,137),randn(n,7),rand(n,5),rand(n,6)};
X{1}(:,2:2:end)=0;
Ox=rand(n,4)>0.28;
Ox(~any(Ox,2),1)=true;
masked=X;
for v=1:4, masked{v}(~Ox(:,v),:)=NaN; end
for c=[16 17 32 33]
    Y=double(rand(n,c)<0.15);
    Oy=rand(n,c)<0.65;
    Oy(end-5:end,:)=false; Oy(:,end)=false;
    weak=2*Y-1; weak(~Oy)=NaN;
    [v,~,warm]=nail_refined_start(X,Y,Ox,Oy,cfg);
    [p,m]=nail_enhanced(X,Y,Ox,Oy,cfg);
    q=nail_enhanced(masked,weak,Ox,Oy,cfg);
    assert(max(abs(p(:)-q(:)))<1e-10);
    assert(all(isfinite(p(:))) && all(m.trace(:,2)<=m.trace(:,1)+1e-10));
    assert(m.options.maxIter==2 && m.options.mu==100 && m.options.ridge==4);
    % Supplying the extra square root explicitly in v7 must reproduce the
    % feature transform, including the original sparse projection indices.
    pre=X;
    if c>16 && c<=32
        pre{1}=sqrt(single(pre{1}));
        for i=3:4, pre{i}=sqrt(pre{i}); end
    end
    old=struct('mode','support');
    [u,~,start]=nail_refined_start(pre,Y,Ox,Oy,old);
    for i=1:4, assert(max(abs(v{i}(:)-u{i}(:)))<1e-6); end
    if c<=16
        q=nail_enhanced(X,Y,Ox,Oy,old);
        assert(max(abs(p(:)-q(:)))<1e-12);
    else
        assert(any(abs(warm(:)-start(:))>1e-7));
    end
end

% Isolate the first BCE bias step at fractional coverage. Setting lambda
% and mu to zero gives the initial mapping and residual for comparison.
opt=struct('mode','context','variant','bce','maxIter',1,'mu',0);
[p,m]=nail_enhanced(X,Y,Ox,Oy,opt);
opt.lambda=0;
[~,zero]=nail_enhanced(X,Y,Ox,Oy,opt);
prior=(sum(Y.*Oy,1)+0.5)./(sum(Oy,1)+1);
q=nnz(Oy)/(nnz(any(Oy,2))*c);
assert(q>0.5 && q<1);
strength=4*(1-q)^2;
design=1-strength*(0.25+16*warm);
scale=1./(prior.*(1-prior));
db=(2/n)*sum((m.initial-Y).*Oy.*design,1).*(scale/mean(scale));
db=db*min(1,0.04*q*sqrt(c)/norm(db));
step=m.trace(1,3);
expected=mean(log(m.initial./(1-m.initial)),1)-step*db;
assert(max(abs(m.b+sum(m.U{end},1)-expected))<1e-10);
offset=zero.offset-step*db.*(design-1);
assert(max(abs(offset(:)-m.offset(:)))<1e-10);
scores=1./(1+exp(-(m.F*m.U{end}+m.b+m.offset)));
assert(max(abs(p(:)-scores(:)))<1e-12);

% Compare centered mapping directions with and without the new multiplier.
opt.lambda=1;
opt.variant='full';
[~,full]=nail_enhanced(X,Y,Ox,Oy,opt);
opt.variant='constant_head';
[~,fixed]=nail_enhanced(X,Y,Ox,Oy,opt);
change=@(model) (model.U{end}-zero.U{end})/model.trace(1,3);
h=1+strength*(3./sqrt(max(prior,1/4096))-1);
diffs=change(full)-change(fixed).*h;
assert(max(max(abs(diffs-mean(diffs,1))))<1e-10);
fprintf('NAIL context checks passed.\n');
end
