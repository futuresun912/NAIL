function test_transfer()
%TEST_TRANSFER Exercise label transfer without downloading benchmark data.
state=rng; restore=onCleanup(@() rng(state)); %#ok<NASGU>
rng(37,'twister');
n=44;
X={randn(n,7),rand(n,144),rand(n,11),rand(n,15)};
Ox=rand(n,4)>0.35;
Ox(~any(Ox,2),1)=true;
maskedX=X;
for v=1:4, maskedX{v}(~Ox(:,v),:)=NaN; end
for c=[6,16,17,32,33]
    Y=double(rand(n,c)<0.20);
    Oy=rand(n,c)<0.5;
    Oy(end-2:end,:)=false;
    Oy(1,:)=false; Oy(1,1:end-1)=true; Y(1,:)=0;
    Oy(2,:)=true;
    maskedY=2*Y-1; maskedY(~Oy)=NaN;
    opts=struct('mode','transfer');
    [~,~,base,w]=nail_refined_start(X,Y,Ox,Oy,opts);
    [~,~,~,w2]=nail_refined_start(X,Y,Ox,Oy);
    expected=w2.^4/sum(w2.^4);
    assert(max(abs(w-expected))<1e-12);
    opts.nonempty=true;
    [~,~,warm]=nail_refined_start(maskedX,maskedY,Ox,Oy,opts);
    eligible=any(Oy,2) & ~any(Oy & (Y>0),2) & ~all(Oy,2);
    affected=eligible & ~Oy;
    assert(max(abs(warm(~affected)-base(~affected)))<1e-12);
    mass=max(.1,1-prod(1-base.*(~Oy),2));
    adjusted=min(1-1e-4,base./mass);
    assert(any(affected(:)) && max(abs(warm(affected)-adjusted(affected)))<1e-12);
    for kernel={'gaussian','linear'}
        opts.kernel=kernel{1};
        [p,m]=nail_enhanced(X,Y,Ox,Oy,opts);
        q=nail_enhanced(maskedX,maskedY,Ox,Oy,opts);
        assert(max(abs(p(:)-q(:)))<1e-10 && all(isfinite(p(:))));
        assert(m.options.mu==100 && m.options.ridge==4 && m.options.maxIter==2);
        assert(m.iterations<=2 && all(m.trace(:,1)>=m.trace(:,2)-1e-10));
        start=.02+.96*warm;
        expected=1./(1+exp(-log(start./(1-start))/2.7));
        assert(max(abs(expected(:)-m.initial(:)))<1e-10);
    end
end
ablation=struct('mode','transfer','propagate',false,'sharpen',false);
[~,~,ablated,w3]=nail_refined_start(X,Y,Ox,Oy,ablation);
assert(max(abs(w3-w2))<1e-12 && any(abs(ablated(:)-base(:))>1e-8));
o=struct('mode','transfer','variant','uniform','ridge',3,'maxIter',3);
[~,m]=nail_enhanced(X,Y,Ox,Oy,o);
assert(isequal(m.reliability,ones(1,4)/4) && ~m.options.nonempty);
assert(m.options.maxIter==3 && m.options.ridge==3);
% A constant view has zero centered kernel. One label has no cross-label
% effect and the warm probability must then be the smoothed prior.
[~,~,p]=nail_refined_start({ones(4,3)},[1;0;1;NaN],true(4,1), ...
                           logical([1;1;1;0]),struct('mode','transfer'));
assert(max(abs(p-2.5/4))<1e-12);
fprintf('NAIL transfer checks passed.\n');
end
