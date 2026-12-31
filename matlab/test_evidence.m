function test_evidence()
%TEST_EVIDENCE Check the evidence initializer, masking and solver integration.
state=rng; restore=onCleanup(@() rng(state)); %#ok<NASGU>
rng(457,'twister');
n=84;
X={randn(n,10),rand(n,16),rand(n,143),rand(n,7)};
Ox=rand(n,4)>0.25;
Ox(~any(Ox,2),1)=true;
masked=X;
for j=1:4, masked{j}(~Ox(:,j),:)=NaN; end
for c=[6 16 17 32 33]
    Y=double(rand(n,c)<0.25);
    Oy=rand(n,c)<0.6;
    Oy(end-7:end,:)=false;
    Oy(:,end)=false;
    Oy(1,1)=true;
    Y(1,:)=0;
    signed=2*Y-1;
    signed(~Oy)=NaN;
    opts=struct('mode','evidence');
    [~,~,p]=nail_refined_start(X,Y,Ox,Oy,opts);
    assert(all(isfinite(p(:))) && all(p(:)>0 & p(:)<1));
    assert(max(abs(p(:,end)-0.5))<1e-12);
    opts.nonempty=true;
    [~,~,q]=nail_refined_start(masked,signed,Ox,Oy,opts);
    affected=any(Oy,2) & ~any(Y>0 & Oy,2) & ~Oy;
    assert(max(abs(q(~affected)-p(~affected)))<1e-12);
    assert(any(q(affected)>p(affected)));
    for kernel={'linear','gaussian'}
        opts.kernel=kernel{1};
        [a,m]=nail_enhanced(X,Y,Ox,Oy,opts);
        b=nail_enhanced(masked,signed,Ox,Oy,opts);
        assert(max(abs(a(:)-b(:)))<1e-10);
        assert(m.options.maxIter==2 && m.options.ridge==4 && m.options.mu==100);
        assert(all(m.trace(:,2)<=m.trace(:,1)+1e-10));
        initial=0.02+0.96*q;
        expected=1./(1+exp(-log(initial./(1-initial))/2.7));
        assert(max(abs(m.initial(:)-expected(:)))<1e-10);
    end
end
opts=struct('mode','evidence','propagate',false,'sharpen',false,'ridge',3);
[~,~,r,w]=nail_refined_start(X,Y,Ox,Oy,opts);
[~,~,~,unsharpened]=nail_refined_start(X,Y,Ox,Oy);
assert(any(abs(p(:)-r(:))>1e-7) && max(abs(w-unsharpened))<1e-12);

% A zero centered kernel isolates the label likelihoods. For the first
% sample, average the positive log ratios and add one negative log ratio.
Y=nan(6,17);
Y(:,1:4)=[1 1 0 NaN; 1 1 0 1; 1 0 0 1; 0 1 1 0; 0 0 1 0; NaN NaN NaN NaN];
[~,~,p]=nail_refined_start({ones(6,4)},Y,true(6,1),~isnan(Y),struct('mode','evidence'));
prior=[3.5 3.5 2.5]/6;
co=([2 1 0]+5*prior)/7;
odds=sqrt(prod(co(1:2)./prior(1:2)))*(1-co(3))/(1-prior(3));
assert(abs(p(1,4)-odds/(1+odds))<1e-12);
assert(max(abs(p(6,1:3)-prior))<1e-12);
fprintf('NAIL evidence checks passed.\n');
end
