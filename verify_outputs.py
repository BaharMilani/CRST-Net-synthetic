"""Compare regenerated tables/JSON against the companion dataset archive directory."""
import argparse,csv,hashlib
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('dataset',type=Path);p.add_argument('results',type=Path);p.add_argument('--phase',action='append',type=int)
a=p.parse_args();n=0;issues=[]
for ref in sorted(a.dataset.glob('phase*/*')):
 if a.phase and int(ref.parent.name[5:]) not in a.phase:continue
 if not (ref.suffix=='.csv' or ref.name.startswith(('examples','locked'))):continue
 target=a.results/ref.relative_to(a.dataset)
 if target.is_file() and hashlib.sha256(target.read_bytes()).digest()==hashlib.sha256(ref.read_bytes()).digest():n+=1
 else:issues.append(str(ref.relative_to(a.dataset)))
print('Byte-identical:',n,'missing or differing:',len(issues))
for issue in issues:print(issue)
raise SystemExit(bool(issues))
