function test_cardinality()
%TEST_CARDINALITY Verify v13 shifts against a literal v12-based reference.
state=rng; restore=onCleanup(@() rng(state)); %#ok<NASGU>
rng(1913,'twister');
n=64;
X={rand(n,11),randn(n,8),rand(n,144)};
Ox=rand(n,3)>0.25;
Ox(~any(Ox,2),1)=true;
masked=X;
for v=1:numel(X), masked{v}(~Ox(:,v),:)=NaN; end
for c=[16 17 32 33 52]
    Oy=rand(n,c)<0.55; Oy(end-4:end,:)=false;
    Y=double(rand(n,c)<0.07);
    Oy(1,:)=true;
    Y(:,1:3)=rand(n,3)<0.45;
    % Ensure common, rare and unsupported labels.
    Oy(1:8,1:3)=true;
    Y(:,1:3)=0; Y(1:6,1)=1; Y(1:5,2)=1;
    weak=2*Y-1; weak(~Oy)=NaN;
    cfg=struct('mode','cardinality','nonempty',c<=32);
    if c<=32
        off=cfg; off.nonempty=c<=16;
        old=off; old.mode='precision';
        assert(isequal(nail_enhanced(X,Y,Ox,Oy,off),nail_enhanced(X,Y,Ox,Oy,old)));
        if c<=16, continue; end
    end
    for kernel={'gaussian','linear'}
        cfg.kernel=kernel{1};
        [p,m]=nail_enhanced(masked,weak,Ox,Oy,cfg);
        assert(strcmp(m.options.mode,'cardinality'));
        assert(isequal(p,nail_enhanced(X,Y,Ox,Oy,cfg)));
        old=cfg; old.mode='precision';
        [q,b]=nail_enhanced(X,Y,Ox,Oy,old);
        % The fused and explicit RBFs may differ by rounding.
        assert(max(abs(m.initial(:)-b.initial(:)))<1e-9);
        assert(max(abs(m.trace(:)-b.trace(:)))<1e-7);
        assert(max(abs(p(Oy)-q(Oy)))<1e-9);
        assert(any(abs(p(~Oy)-q(~Oy))>1e-8));
        assert(all(m.trace(:,2)<=m.trace(:,1)+1e-10));
        check_shift(m,b,Y,Oy,p);
    end
end

% With identical missing logits, every candidate is inside the budget.
c=33; n=8; X={ones(n,1)}; Ox=true(n,1);
Y=zeros(n,c); Oy=false(n,c); Oy(1:4,:)=true;
cfg=struct('mode','cardinality','lambda',0,'mu',0);
old=cfg; old.mode='precision';
[p,m]=nail_enhanced(X,Y,Ox,Oy,cfg);
[q,b]=nail_enhanced(X,Y,Ox,Oy,old);
check_shift(m,b,Y,Oy,p);
assert(all(p(~Oy)>q(~Oy)));
% With budget one, one observed positive leaves the top candidate at
% the boundary. Two observed positives put every unknown beyond it.
Y(5,1)=1; Oy(5,1)=true;
Y(6,1:2)=1; Oy(6,1:2)=true;
[p,m]=nail_enhanced(X,Y,Ox,Oy,cfg);
[q,b]=nail_enhanced(X,Y,Ox,Oy,old);
check_shift(m,b,Y,Oy,p);
assert(max(p(5,2:end))==max(q(5,2:end)));
assert(all(p(6,3:end)<q(6,3:end)));
disp('NAIL cardinality tests passed');
end

function check_shift(m,b,Y,Oy,p)
z=b.F*b.U{end}+b.b+b.offset;
[n,c]=size(z);
y=double(Y>0 & Oy);
shift=zeros(n,c);
if c<=32
    prior=(sum(y,1)+0.5)./(sum(Oy,1)+1);
    pred=1./(1+exp(-2.7*z));
    for j=1:c
        for h=1:c
            if j==h, continue; end
            pos=Oy(:,j) & y(:,h)>0;
            neg=Oy(:,j) & Oy(:,h) & y(:,h)==0;
            a=(sum(y(pos,j))+5*prior(j))/(sum(pos)+5);
            b0=(sum(y(neg,j))+5*prior(j))/(sum(neg)+5);
            shift(:,j)=shift(:,j)+(pred(:,h)-prior(h)).*~Oy(:,h)*(a-b0);
        end
    end
    shift=0.2*shift.*min(1,max(0,1+2*z));
    shift(Oy)=0;
else
    support=sum(y,1);
    budget=max(1,floor(c*nnz(y)/nnz(Oy)));
    for i=1:n
        ix=find(~Oy(i,:));
        for j=ix
            rank=sum(y(i,:))+nnz(z(i,ix)>z(i,j));
            if rank<budget
                shift(i,j)=0.1+0.15*(support(j)>=1 && support(j)<=5);
            elseif rank>budget
                shift(i,j)=-0.5;
            end
        end
    end
end
expected=1./(1+exp(-(z+shift)));
assert(max(abs(p(:)-expected(:)))<1e-8);
actual=1./(1+exp(-(m.F*m.U{end}+m.b+m.offset)));
assert(max(abs(p(:)-actual(:)))<1e-12);
end
