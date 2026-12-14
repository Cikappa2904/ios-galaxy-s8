"""Recompute all shaders, compare with the cache in use, graft UBSZ trailers."""
import struct,sys,subprocess,os,tempfile,collections
sys.path.insert(0,sys.argv[1])
old,new,out=sys.argv[2:5]
def read(p):
    d=open(p,'rb').read(); n,=struct.unpack_from('<I',d,8); r=[]
    for i in range(n):
        e=12+72*i; o,s=struct.unpack_from('<II',d,e+64); r.append((d[e:e+64].split(b'\0')[0].decode(),d[o:o+s]))
    return r
o=read(old); n=dict()
for p in new.split(','):
    for k,b in read(p): n.setdefault(k,b)
same=diff=miss=0; res=[]; big=[]
T=4+28*4
for k,b in o:
    if k not in n: miss+=1; print('missing',k); res.append((k,b)); continue
    body,tr=n[k][:-T],n[k][-T:]
    assert tr[:4]==b'UBSZ'
    if body==b: same+=1; res.append((k,b+tr))
    else: diff+=1; print('differs',k,len(b),len(body)); res.append((k,b+tr) if k.startswith('fixed_') else (k,b))
    v=struct.unpack('<28I',tr[4:]); big.append((k,{i:(x if x!=0xffffffff else '?') for i,x in enumerate(v) if x}))
print('same',same,'diff',diff,'missing',miss,'of',len(o))
head=12+72*len(res); idx=b'';bl=b'';off=head
for k,b in res:
    idx+=k.encode().ljust(64,b'\0')+struct.pack('<II',off,len(b)); bl+=b; off+=len(b)
open(out,'wb').write(b'S8SC'+struct.pack('<II',1,len(res))+idx+bl)
c=collections.Counter(tuple(sorted(v.items())) for k,v in big)
for a,m in c.most_common(25): print(m,a)
print('unknown:',[k for k,v in big if '?' in v.values()])
