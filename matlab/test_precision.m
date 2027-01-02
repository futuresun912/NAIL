function test_precision()
%TEST_PRECISION Check HSIC scaling and missing-only penalties against v11.
state=rng; restore=onCleanup(@() rng(state)); %#ok<NASGU>
rng(1912,'twister');
n=60;
X={rand(n,9),rand(n,12),rand(n,139)};
Ox=rand(n,3)>0.25;
Ox(~any(Ox,2),1)=true;
masked=X;
for v=1:3, masked{v}(~Ox(:,v),:)=NaN; end
for c=[16 17 32 33]
    Y=double(rand(n,c)<0.07);
    Y(:,1:4)=rand(n,4)<0.4;
    Oy=rand(n,c)<0.55;
    Oy(end-5:end,:)=false;
    Oy(1:3,:)=true; Oy(2,end)=false; Oy(3,end-1:end)=false;
    Y(2:3,:)=0;
    Y(4:9,1)=1; Oy(4:9,1)=true;
    Y(:,end)=0; Oy(4:end,end)=false;
    weak=2*Y-1; weak(~Oy)=NaN;
    cfg=struct('mode','precision','nonempty',c<=32);
    if c<=32
        off=cfg; off.nonempty=c<=16;
        old=off; old.mode='ranking';
        assert(isequal(nail_enhanced(X,Y,Ox,Oy,off),nail_enhanced(X,Y,Ox,Oy,old)));
        if c<=16, continue; end
    end
    cfg.mu=0;
    [p,m]=nail_enhanced(masked,weak,Ox,Oy,cfg);
    assert(isequal(p,nail_enhanced(X,Y,Ox,Oy,cfg)));
    old=cfg; old.mode='ranking';
    [q,b]=nail_enhanced(X,Y,Ox,Oy,old);
    assert(isequal(p(Oy),q(Oy)) && isequal(m.trace,b.trace));
    assert(isequal(m.offset(Oy),b.offset(Oy)));
    assert(all(isfinite(p(:))) && all(p(:)<=q(:)+1e-12));
    check_penalty(m,b,Y,Oy,p);
    for kernel={'gaussian','linear'}
        cfg.kernel=kernel{1}; cfg.mu=3;
        [p,m]=nail_enhanced(X,Y,Ox,Oy,cfg);
        assert(strcmp(m.options.mode,'precision') && m.options.mu==3);
        h=max(1,min(64,size(m.F,2)-1));
        old=cfg; old.mode='ranking';
        old.mu=cfg.mu*h^(1+strcmp(cfg.kernel,'gaussian'));
        [~,b]=nail_enhanced(X,Y,Ox,Oy,old);
        assert(isequal(m.trace,b.trace) && isequal(m.U,b.U));
        assert(all(m.trace(:,2)<=m.trace(:,1)+1e-10));
        check_penalty(m,b,Y,Oy,p);
    end
end

% Identical unseen candidates have zero gap. In the large regime none
% outranks another, even with budget one and zero positive support.
for c=[17 33]
    n=8; X={ones(n,1)}; Ox=true(n,1);
    Oy=false(n,c); Oy(1,:)=true;
    Y=double(c==17)*ones(n,c);
    cfg=struct('mode','precision','nonempty',true,'lambda',0,'mu',0);
    [p,m]=nail_enhanced(X,Y,Ox,Oy,cfg);
    cfg.mode='ranking';
    [q,b]=nail_enhanced(X,Y,Ox,Oy,cfg);
    check_penalty(m,b,Y,Oy,p);
    if c==17
        assert(all(p(~Oy)<q(~Oy)));
    else
        assert(isequal(p,q));
        % One visible positive uses up a budget of one. Every other
        % label has zero support and receives the same nonzero cost.
        Y(2,1)=1; Oy(2,1)=true;
        [q,b]=nail_enhanced(X,Y,Ox,Oy,cfg);
        cfg.mode='precision';
        [p,m]=nail_enhanced(X,Y,Ox,Oy,cfg);
        check_penalty(m,b,Y,Oy,p);
        assert(all(p(2,2:end)<q(2,2:end)) && p(2,1)==q(2,1));
    end
end
disp('NAIL precision tests passed');
end

function check_penalty(m,b,Y,Oy,p)
% Direct reference using all strictly higher missing scores per candidate.
z=b.F*b.U{end}+b.b+b.offset;
[n,c]=size(z);
y=(Y>0) & Oy;
rare=sum(y,1)<=5;
budget=max(1,floor(c*nnz(y)/nnz(Oy)));
cost=zeros(n,c);
for i=1:n
    ix=find(~Oy(i,:));
    visible=nnz(y(i,:));
    if c>32
        for j=ix(rare(ix))
            higher=nnz(z(i,ix)>z(i,j));
            cost(i,j)=min(3,max(0,visible+higher-budget+1));
        end
    elseif visible==0 && numel(ix)>=2
        top=sort(z(i,ix),'descend');
        cost(i,ix)=max(0,0.5-(top(1)-top(2)));
    end
end
expected=b.offset-0.1*min(1,max(0,1+2*z)).*cost;
assert(max(abs(expected(:)-m.offset(:)))<1e-12);
actual=1./(1+exp(-(m.F*m.U{end}+m.b+m.offset)));
assert(max(abs(p(:)-actual(:)))<1e-12);
end
