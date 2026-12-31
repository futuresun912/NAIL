function threshold = nail_density_cutoff(P,Y,Oy,targets)
% Optional transductive cutoff for labels missing uniformly by class.
% Use P > threshold. Use only the observed entries to estimate prevalence.
if ~isequal(size(P),size(Y),size(Oy),size(targets)) || ...
        any(Oy(:) & targets(:)) || ~any(Oy(:)) || ~any(targets(:))
    error('NAIL:Mask','Select a nonempty subset of unobserved entries.');
end
y=Y(logical(Oy));
z=sort(P(logical(targets)),'ascend');
if ~all(isfinite(z)) || ~all(ismember(y,[-1,0,1]))
    error('NAIL:Input','Invalid scores or observed labels.');
end
k=round(numel(z)*mean(y>0));
if k==numel(z)
    threshold=-Inf;
else
    threshold=z(numel(z)-k);
end
end
