# Exploratory analysis behind docs/underwater-cv-redesign.md. Run from a scratch directory; outputs go to the cwd.
from pathlib import Path
ROOT=str(Path(__file__).resolve().parents[3])
import json,collections
R=ROOT+'/camera_results/underwater_test1_hoop_tracking.observations.jsonl'
n=0;w=0;v=0;rs=collections.Counter();k=0;clip=0
for l in open(R):
    o=json.loads(l);n+=1;cs=o['candidates'];w+=bool(cs)
    for x in cs:
        k+=1;ver=x.get('verification') or {};clip+=bool(x.get('clipped'));v+=bool(ver.get('passed'))
        for r in ver.get('reasons',[]):rs[r]+=1
        if 'white_support' in ver and ver.get('white_color_passed') is False: rs['_whitefail']+=1
print(n,'frames',w,'with cands',k,'cands',v,'passed',clip,'clipped');print(rs.most_common())
