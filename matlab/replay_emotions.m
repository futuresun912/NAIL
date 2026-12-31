function replay_emotions(output)
%REPLAY_EMOTIONS Native v2 Gaussian benchmark on ten independent Twister splits.
if nargin < 1, output = 'native_emotions.csv'; end
[~,d] = run_alg('nail','gaussian','emotions',false,1,100,.8,1,.5,.5,10,6,'refined');
fid = fopen(output,'w');
if fid<0, error('NAIL:IO','Cannot write to the destination.'); end
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'seed,hidden_hs,hidden_rs,hidden_ap,hidden_auc,hidden_entries,hidden_mixed,holdout_hs,holdout_rs,holdout_ap,holdout_auc,holdout_entries,holdout_mixed\n');
for i=1:numel(d.seeds)
    fprintf(fid,'%d',d.seeds(i));
    fprintf(fid,',%.16g',[d.hidden(i,:),d.holdout(i,:)]);
    fprintf(fid,'\n');
end
end
