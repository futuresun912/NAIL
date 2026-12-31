function test_refined()
% Native v2 integration smoke test including hidden-row invariance.
state = rng; restore = onCleanup(@() rng(state)); %#ok<NASGU>
rng(31,'twister');
X={rand(50,8),rand(50,161)};
Ox=rand(50,2)>.35; Ox(~any(Ox,2),1)=true;
Y=double(rand(50,6)>.7); Oy=rand(size(Y))<.5;
Z=X; for v=1:2, Z{v}(~Ox(:,v),:)=NaN; end
W=Y; W(~Oy)=NaN;
for kernel={'linear','gaussian'}
    opts=struct('mode','refined','kernel',kernel{1});
    [p,m]=nail_enhanced(X,Y,Ox,Oy,opts);
    q=nail_enhanced(Z,W,Ox,Oy,opts);
    assert(all(isfinite(p(:))) && max(abs(p(:)-q(:)))<1e-10)
    assert(all(m.trace(:,1)>=m.trace(:,2)-1e-10))
    assert(abs(sum(m.alpha)-1)<1e-12 && abs(sum(m.reliability)-1)<1e-12)
    z=m.F*m.U{end}+m.b+m.offset;
    assert(norm(p-1./(1+exp(-z)),'fro')<1e-10)
    assert(m.iterations<=6 && m.options.mu==100 && m.options.ridge==8)
end
fprintf('NAIL refined solver checks passed.\n');
end
