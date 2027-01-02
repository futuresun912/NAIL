function test_ranking()
%TEST_RANKING Check post-propagation evidence, masks and mode boundaries.
cfg=struct('mode','ranking','nonempty',true);
old=struct('mode','recall','nonempty',true);

% Constant descriptors remove the feature term. Labels 5:17 are always
% missing, contributing 13/2 to both masses. Row 1 has visible positives,
% while row 6 has only negatives and label 4 lies outside the missing set.
Y=nan(6,17);
Y(:,1:4)=[1 1 0 NaN;1 1 0 1;1 NaN 0 1;0 1 1 0;NaN 0 1 0;0 0 0 0];
[~,~,p]=nail_refined_start({ones(6,4)},Y,true(6,1),~isnan(Y),cfg);
prior=[3.5 3.5 2.5]./[6 6 7];
yes=([2 1 0]+prior)./[3 2 3];
no=([0 1 2]+prior)./[3 4 4];
ratio=(1-yes)./(1-no);
q=2.5/6;
odds=(q/(1-q))*sqrt(prod(yes(1:2)./no(1:2)))*ratio(3)^0.25;
odds=odds*sqrt((6.5+q)/(6.5+odds/(1+odds)))*exp(q-max(prior));
assert(abs(p(1,4)-odds/(1+odds))<1e-12);
odds=(q/(1-q))*prod(ratio)^1.25;
assert(abs(p(6,4)-odds/(1+odds))<1e-12);

state=rng; restore=onCleanup(@() rng(state)); %#ok<NASGU>
rng(1811,'twister');
n=60;
X={rand(n,9),rand(n,12),rand(n,139)};
Ox=rand(n,3)>0.25;
Ox(~any(Ox,2),1)=true;
masked=X;
for v=1:3, masked{v}(~Ox(:,v),:)=NaN; end
for c=[16 17 32 33]
    Y=double(rand(n,c)<0.15);
    Oy=rand(n,c)<0.55;
    Oy(end-5:end,:)=false; Oy(:,end)=false;
    weak=2*Y-1; weak(~Oy)=NaN;
    [p,m]=nail_enhanced(masked,weak,Ox,Oy,cfg);
    assert(strcmp(m.options.mode,'ranking'));
    assert(m.options.maxIter==2 && m.options.mu==100 && m.options.ridge==4);
    assert(isequal(p,nail_enhanced(X,Y,Ox,Oy,cfg)));
    assert(all(isfinite(p(:))) && all(m.trace(:,2)<=m.trace(:,1)+1e-10));
    if c<=16
        assert(isequal(p,nail_enhanced(X,Y,Ox,Oy,old)));
    elseif c<=32
        assert(~isequal(p,nail_enhanced(X,Y,Ox,Oy,old)));
        off=struct('mode','ranking');
        base=struct('mode','recall','nonempty',false);
        assert(isequal(nail_enhanced(X,Y,Ox,Oy,off),nail_enhanced(X,Y,Ox,Oy,base)));
    else
        [~,~,~,~,shift]=nail_refined_start(masked,weak,Ox,Oy,cfg);
        support=sum(Y.*Oy,1);
        assert(isequal(shift.target,support>0 & support<=5));
        assert(all(shift.delta(Oy(:,shift.target))==0));
        assert(any(shift.delta(:)~=0));
        logits=m.F*m.U{end}+m.b+m.offset;
        pred=1./(1+exp(-logits));
        assert(max(abs(p(:)-pred(:)))<1e-12);
    end
end
disp('NAIL ranking tests passed');
end
