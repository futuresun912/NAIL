function test_calibrated()
%TEST_CALIBRATED Verify v9 conditional odds, row calibration and blending.
cfg=struct('mode','calibrated');
old=struct('mode','context');

% Constant features give zero ridge scores. Row 1 is missing only label
% 4, whose odds use two positives and one negative with overlapping data.
Y=nan(6,17);
Y(1:5,1:4)=[1 1 0 NaN;1 1 0 1;1 NaN 0 1;0 1 1 0;NaN 0 1 0];
Y(1,5:end)=0;
[~,~,p]=nail_refined_start({ones(6,4)},Y,true(6,1),~isnan(Y),cfg);
prior=[3.5 3.5 2.5]./[5 5 6];
yes=([2 1 0]+prior)./[3 2 3];
no=([0 1 2]+prior)./[2 3 3];
odds=sqrt(prod(yes(1:2)./no(1:2)))*((1-yes(3))/(1-no(3)))^0.75;
odds=odds/sqrt((odds/(1+odds))/0.5);
assert(abs(p(1,4)-odds/(1+odds))<1e-12);
assert(max(abs(p(6,1:3)-prior))<1e-12);

% Both missing masses fall below 0.2. The shift vanishes and the optional
% nonempty adjustment applies afterwards. Fully observed rows stay finite.
Y=zeros(5,17);
Oy=true(size(Y)); Oy(1,1)=false;
odds=(0.1/0.9)*((1-0.5/6)/(1-0.5/30))^(16*0.75);
for nonempty=[false true]
    opt=struct('mode','calibrated','nonempty',nonempty);
    [~,~,p]=nail_refined_start({ones(5,3)},Y,true(5,1),Oy,opt);
    expected=odds/(1+odds);
    if nonempty, expected=expected/0.1; end
    assert(all(isfinite(p(:))) && abs(p(1,1)-expected)<1e-12);
end

% Rank-one kernel with a single observed label column. In medium label
% spaces the shift also applies to rows with no observed labels.
x=[-1;1;1;-1];
Y=zeros(4,32); Y(1,1)=1;
Oy=false(size(Y)); Oy([1 3],1)=true;
opt=struct('mode','calibrated','ridge',0.5);
[~,~,p]=nail_refined_start({x},Y,true(4,1),Oy,opt);
f=[0.3;-0.4;-0.3;0.4];
lift=6*f/sqrt(0.25+0.03);
g=lift-log(mean(exp(max(-2,min(2,lift)))));
shift=0.5*log((15.5+1./(1+exp(-g([2 4]))))/16);
assert(max(abs(p([2 4],1)-1./(1+exp(shift-g([2 4])))))<1e-12);
assert(max(abs(p([2 4],2)-1./(1+exp(shift))))<1e-12);

% At 33 labels, only rows 2 and 4 get a constant 25% additive weight.
Y(:,33)=0; Oy(:,33)=false;
[~,~,p]=nail_refined_start({x},Y,true(4,1),Oy,opt);
lift=6*f/sqrt(0.25+0.01/33^2);
e=1./(1+exp(0.5*log(mean(exp(lift)))-lift));
a=max(0.5*e,[1;0;0;1]);
blend=min(0.5,e+a); blend([2 4])=0.25;
assert(max(abs(p(:,1)-(e+blend.*(a-e))))<1e-12);

% Check histogram preprocessing, unchanged signed features, hidden-input
% invariance and the exact small-label fallback at both boundaries.
state=rng; restore=onCleanup(@() rng(state)); %#ok<NASGU>
rng(1301,'twister');
n=72;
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
    pre=X;
    if c>32
        pre{1}=sqrt(single(pre{1}));
        for i=3:4, pre{i}=sqrt(pre{i}); end
    end
    [u,~,start]=nail_refined_start(pre,Y,Ox,Oy,old);
    for i=1:4, assert(max(abs(v{i}(:)-u{i}(:)))<1e-12); end
    if c<=16
        assert(isequal(p,nail_enhanced(X,Y,Ox,Oy,old)));
    elseif c>32
        assert(isequal(warm(any(Oy,2),:),start(any(Oy,2),:)));
        assert(any(abs(warm(:)-start(:))>1e-7));
    end
end
fprintf('NAIL calibrated checks passed.\n');
end
