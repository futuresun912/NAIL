function test_refined_start()
%TEST_REFINED_START Check masked preparation, view weights and label branches.
state=rng; cleanup=onCleanup(@() rng(state)); %#ok<NASGU>
rng(230,'twister');
n=52;
X={randn(n,10),rand(n,6),rand(n,150),randn(n,135)};
Ox=rand(n,numel(X))>0.5;
Ox(~any(Ox,2),1)=true;
hiddenX=X;
for v=1:numel(X)
    hiddenX{v}(~Ox(:,v),:)=NaN;
end
for c=[6,16,17,32,33,70]
    Y=double(rand(n,c)>0.65);
    Oy=rand(n,c)<0.46;
    Oy(end-4:end,:)=false;
    Oy(:,end)=false;
    hiddenY=2*Y-1;
    hiddenY(~Oy)=NaN;
    o=struct('maxDim',19);
    before=rng;
    [V,R,P,w]=nail_refined_start(X,Y,Ox,Oy,o);
    [U,S,Q,u]=nail_refined_start(hiddenX,hiddenY,Ox,Oy,o);
    assert(isequal(before,rng),'Feature projection modified the random stream.');
    assert(isequal(V,U) && isequal(R,S) && isequal(w,u));
    assert(max(abs(P(:)-Q(:)))<1e-10,'Masked entries altered predictions.');
    assert(all(w>0) && abs(sum(w)-1)<1e-12);
    assert(all(isfinite(P(:))) && all(P(:)>0) && all(P(:)<1));
    assert(all(abs(P(:,end)-0.5)<1e-12),'Unknown label should retain its prior.');
    for v=1:numel(V)
        assert(isequal(R{v},find(Ox(:,v))));
        assert(size(V{v},1)==nnz(Ox(:,v)));
        assert(all(isfinite(V{v}(:))) && all(V{v}(:)>=0) && all(V{v}(:)<=1));
    end
    assert(size(V{3},2)==19 && size(V{4},2)==19 && size(V{1},2)==10);
    o.variant='uniform';
    [~,~,~,u]=nail_refined_start(X,Y,Ox,Oy,o);
    assert(isequal(u,ones(1,numel(X))/numel(X)));
end
% Constant features remove the ridge signal. Compare the large-label
% transfer estimate to full double counts including wholly unlabeled rows.
Y=double(rand(187,65)<0.06);
Oy=rand(size(Y))<0.45;
Oy(1:3:end,:)=false;
Oy(:,end)=false;
known=double(Oy);
y=Y.*known;
prior=(sum(y,1)+0.5)./(sum(known,1)+1);
joint=y'*y; present=y'*known; count=known'*known;
delta=(joint+4*prior)./(present+4)-(present'-joint+4*prior)./(count-present+4);
delta(1:size(Y,2)+1:end)=0;
adjust=(((y-prior).*known)*delta)./(1+0.05*(known*abs(delta)));
expected=min(1-1e-4,max(1e-4,prior+adjust));
[~,~,P]=nail_refined_start({ones(187,3)},Y,true(187,1),Oy,struct('mode','transfer'));
assert(max(abs(P(:)-expected(:)))<1e-12);

% A single constant view has zero kernel. Fully unlabelled rows must then
% receive exactly the smoothed label priors, regardless of the ridge value.
Y=[1 1;0 1;1 1;NaN NaN];
[~,~,P,w]=nail_refined_start({ones(4,3)},Y,true(4,1),~isnan(Y));
assert(w==1 && max(abs(P(end,:)-[2.5 3.5]/4))<1e-12);
bad=false;
try
    nail_refined_start({ones(4,3)},Y,true(4,1),true(4,2));
catch err
    bad=strcmp(err.identifier,'NAIL:Label');
end
assert(bad,'An observed NaN label must fail validation.');
fprintf('NAIL refined initialization tests passed.\n');
end
