function test_recall()
%TEST_RECALL Conditional odds, support, mask isolation and regime boundaries.
cfg=struct('mode','recall','nonempty',true);
old=struct('mode','calibrated','nonempty',true);
raw=struct('mode','calibrated','nonempty',false);
state=rng; restore=onCleanup(@() rng(state)); %#ok<NASGU>
rng(1710,'twister');
n=60;
X={rand(n,8),rand(n,11),rand(n,5),rand(n,139)};
Ox=rand(n,4)>0.3;
Ox(~any(Ox,2),2)=true;
masked=X;
for v=1:4, masked{v}(~Ox(:,v),:)=NaN; end
for c=[16 17 32 33]
    Y=double(rand(n,c)<0.2);
    Y(1:2,:)=0; Y(:,end)=0;
    Oy=rand(n,c)<0.5;
    Oy(1,:)=true; Oy(2,:)=true; Oy(2,2:3)=false;
    Oy(end-4:end,:)=false;
    weak=Y; weak(~Oy)=NaN;
    [~,~,base]=nail_refined_start(X,Y,Ox,Oy,old);
    [~,~,actual]=nail_refined_start(masked,weak,Ox,Oy,cfg);
    if c<=16
        assert(isequal(base,actual));
    elseif c<=32
        % Constant descriptors remove the propagated feature signal so
        % the raw v9 probabilities can be checked by hand.
        Z={ones(n,4)};
        [~,~,a]=nail_refined_start(Z,Y,true(n,1),Oy,cfg);
        [~,~,b]=nail_refined_start(Z,Y,true(n,1),Oy,old);
        [~,~,p]=nail_refined_start(Z,Y,true(n,1),Oy,raw);
        assert(isequal(a(1,:),b(1,:)));
        for r=[2 n]
            ix=~Oy(r,:);
            odds=(p(r,ix)./(1-p(r,ix))).^1.5;
            expected=min(1-1e-4,0.5*(b(r,ix)+odds/sum(odds)));
            assert(max(abs(a(r,ix)-expected))<1e-12);
        end
        off=cfg; off.nonempty=false;
        [~,~,a]=nail_refined_start(X,Y,Ox,Oy,off);
        [~,~,b]=nail_refined_start(X,Y,Ox,Oy,raw);
        assert(isequal(a,b));
    else
        ix=1;
        support=nnz(Y(:,ix)>0 & Oy(:,ix));
        assert(support>0);
        p=base(end,ix);
        power=1+(0.5+7.5/(5+support))*min(1,5*p);
        assert(abs(actual(end,ix)-min(1-1e-4,1-(1-p)^power))<1e-12);
        assert(actual(end,end)==base(end,end));
    end
    [pred,model]=nail_enhanced(masked,weak,Ox,Oy,cfg);
    assert(isequal(pred,nail_enhanced(X,Y,Ox,Oy,cfg)));
    assert(all(isfinite(pred(:))) && all(model.trace(:,2)<=model.trace(:,1)+1e-10));
end
disp('NAIL recall tests passed');
end
