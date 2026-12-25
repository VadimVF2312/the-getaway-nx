import sys,collections,re
lines=open(sys.argv[1],errors='replace').read().splitlines()
last=max(i for i,l in enumerate(lines) if l.startswith('[frame]'))
print(lines[last]); tail=lines[last+1:]
print('lines after last frame',len(tail))
at=collections.Counter(re.search(r'at 0x(\w+)',l).group(1) for l in tail if 'ch1 tag' in l)
print('distinct tags',len(at),'most repeated',at.most_common(6))
print('previous frame tags',sum('ch1 tag' in l for l in lines[max(i for i,l in enumerate(lines[:last]) if l.startswith('[frame]')):last]))
print('\n'.join(tail[:25])); print('...'); print('\n'.join(tail[-25:]))
